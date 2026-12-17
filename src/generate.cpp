// gfx900-generate: single-user greedy generation for Qwen4-35B-A3B GSQ-RCO IQ3_XXS
// with one optional PNG/JPEG image placed before the prompt. The chat profile is the
// single-turn template embedded in the GGUF, reproduced literally: control tokens are
// pushed explicitly and every literal chunk goes through Tokenizer::encode. No raw
// Jinja template evaluation, no server state, no chat history.

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_MAX_DIMENSIONS 8192 // reject decoded images with larger edges
#include <stb_image.h>

#include "gguf.hpp"
#include "hip_experts.hpp"
#include "text_model.hpp"
#include "tokenizer.hpp"
#include "vision_encoder.hpp"
#include "vision_image.hpp"
#include "vision_patch.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using gfx900::GgufFile;
using gfx900::TextModel;
using gfx900::Tokenizer;
using gfx900::VisionEncoder;
using gfx900::VisionPatch;
using gfx900::VisionPreprocessor;

// Same GGUF filenames as src/inspect.cpp.
constexpr std::string_view weights_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
constexpr std::string_view ngram_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf";
constexpr std::string_view vision_name = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";

constexpr std::size_t default_tokens = 128;
constexpr std::size_t max_tokens = 131072;

// Pinned oracle end-of-generation controls: generation stops before emitting these.
constexpr std::array<std::string_view, 5> eog_controls = {
    "<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"};

constexpr std::string_view usage =
    "Usage: gfx900-generate [--models DIR] [--image FILE [--projector FILE]] [--tokens N] [--hip] -- PROMPT\n"
    "\n"
    "  --models DIR      models directory (default: models)\n"
    "  --image FILE      optional PNG/JPEG image placed before the prompt\n"
    "  --projector FILE  vision projector GGUF (default: DIR/mmproj-Qwen4-35B-A3B-Q8_0.gguf)\n"
    "  --tokens N        generation limit, 1..131072 (default: 128)\n"
    "  --hip             run the IQ3_XXS expert projections and the Q8_0 vision projections\n"
    "                    on the gfx900 GPU (build with -DGFX900_ROCM_SDK; CPU-only builds\n"
    "                    reject the flag)\n"
    "  -- PROMPT         one prompt; a lone prompt not starting with '-' may skip '--'\n";

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Options {
    std::filesystem::path models_dir = "models";
    std::optional<std::filesystem::path> image_path;
    std::optional<std::filesystem::path> projector_path;
    std::size_t tokens = default_tokens;
    bool hip = false;
    std::string prompt;
};

Options parse(int argc, char** argv) {
    Options options;
    bool after_separator = false;
    bool have_prompt = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (after_separator) {
            if (have_prompt) throw UsageError("expected a single prompt");
            options.prompt = arg;
            have_prompt = true;
            continue;
        }
        if (arg == "--") {
            after_separator = true;
        } else if (arg.starts_with("--")) {
            const auto value = [&]() {
                if (i + 1 == argc) throw UsageError(std::string(arg) + " requires a value");
                return std::string_view(argv[++i]);
            };
            if (arg == "--models") {
                options.models_dir = value();
            } else if (arg == "--image") {
                options.image_path = value();
            } else if (arg == "--projector") {
                options.projector_path = value();
            } else if (arg == "--tokens") {
                const auto text = value();
                std::size_t tokens = 0;
                const auto [last, error] = std::from_chars(text.data(), text.data() + text.size(), tokens);
                if (error != std::errc() || last != text.data() + text.size() || tokens == 0 || tokens > max_tokens) {
                    throw UsageError("--tokens must be an integer in 1.." + std::to_string(max_tokens));
                }
                options.tokens = tokens;
            } else if (arg == "--hip") {
                options.hip = true;
            } else {
                throw UsageError("unknown option " + std::string(arg));
            }
        } else if (arg.starts_with('-')) {
            throw UsageError("options must come before '--'; unexpected " + std::string(arg));
        } else {
            if (have_prompt) throw UsageError("expected a single prompt");
            options.prompt = arg;
            have_prompt = true;
        }
    }
    if (!have_prompt) throw UsageError("missing PROMPT");
    if (options.projector_path && !options.image_path) throw UsageError("--projector requires --image");
    return options;
}

double milliseconds(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// Greedy pick; max_element keeps the lowest id on ties.
std::uint32_t greedy(std::span<const float> logits) {
    return static_cast<std::uint32_t>(std::ranges::max_element(logits) - logits.begin());
}

struct VisionResult {
    std::vector<float> rows; // merged nx * ny rows of 2048 floats
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t image_rows = 0;
    std::size_t hip_bytes = 0;   // resident Q8_0 vision weight bytes with --hip
    std::size_t hip_tensors = 0; // resident Q8_0 vision weight count with --hip
    double image_ms = 0;
};

// Decodes the image and runs the full vision path; image_ms covers load plus
// vision including every GPU transfer. With hip, the Q8_0 projections run on
// the gfx900 GPU and the backend frees its VRAM when this function returns,
// before the text weights are uploaded.
VisionResult run_vision(const std::filesystem::path& projector_path, const std::filesystem::path& image_path,
                        bool hip) {
    const auto started = std::chrono::steady_clock::now();
    const GgufFile projector(projector_path);
    int width = 0, height = 0;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels(
        stbi_load(image_path.c_str(), &width, &height, nullptr, 3), stbi_image_free);
    if (!pixels) {
        throw std::runtime_error("cannot decode image " + image_path.string() + ": " + stbi_failure_reason());
    }
    const VisionPreprocessor preprocessor(projector);
    const auto image = preprocessor.prepare({pixels.get(), static_cast<std::size_t>(width) * height * 3},
                                            static_cast<std::size_t>(width), static_cast<std::size_t>(height));
    const std::size_t nx = image.width / 32;
    const std::size_t ny = image.height / 32;
    const VisionPatch patcher(projector);
    auto positioned = patcher.project(image);
    patcher.add_positions(positioned, nx * 2, ny * 2);
    const VisionEncoder encoder(projector, hip);
    VisionResult result;
    result.rows = encoder.project(encoder.encode(positioned, nx * 2, ny * 2));
    result.nx = nx;
    result.ny = ny;
    result.image_rows = nx * ny;
    result.hip_bytes = encoder.hip_resident_bytes();
    result.hip_tensors = encoder.hip_resident_tensors();
    result.image_ms = milliseconds(started, std::chrono::steady_clock::now());
    return result;
}

void generate(const Options& options) {
    auto hip = options.hip ? std::make_unique<gfx900::HipExperts>() : nullptr;
    const GgufFile weights(options.models_dir / weights_name);
    const GgufFile shard(options.models_dir / ngram_name);
    const Tokenizer tokenizer(weights);

    std::array<std::uint32_t, eog_controls.size()> eog;
    std::ranges::transform(eog_controls, eog.begin(),
                           [&](std::string_view text) { return tokenizer.control(text); });

    const VisionResult vision = options.image_path
                                    ? run_vision(options.projector_path.value_or(options.models_dir / vision_name),
                                                *options.image_path, options.hip)
                                    : VisionResult{};

    // Fixed single-turn profile from the GGUF's embedded Jinja template. Literal
    // chunks are encoded as-is; controls are pushed explicitly.
    std::vector<std::uint32_t> before; // cells before the image rows
    std::vector<std::uint32_t> after;  // cells after the image rows
    before.push_back(tokenizer.control("<|im_start|>"));
    const auto system = tokenizer.encode("system\nReasoning effort is set to off.");
    before.insert(before.end(), system.begin(), system.end());
    before.push_back(tokenizer.control("<|im_end|>"));
    const auto newline = tokenizer.encode("\n");
    before.insert(before.end(), newline.begin(), newline.end());
    before.push_back(tokenizer.control("<|im_start|>"));
    const auto user = tokenizer.encode("user\n");
    before.insert(before.end(), user.begin(), user.end());
    if (options.image_path) {
        before.push_back(tokenizer.control("<|vision_start|>"));
        after.push_back(tokenizer.control("<|vision_end|>"));
    }
    const auto prompt = tokenizer.encode(options.prompt);
    after.insert(after.end(), prompt.begin(), prompt.end());
    after.push_back(tokenizer.control("<|im_end|>"));
    after.insert(after.end(), newline.begin(), newline.end());
    after.push_back(tokenizer.control("<|im_start|>"));
    const auto assistant = tokenizer.encode("assistant\n");
    after.insert(after.end(), assistant.begin(), assistant.end());
    after.push_back(tokenizer.control("<think>"));
    after.push_back(tokenizer.control("</think>"));
    const std::size_t text_tokens = before.size() + after.size();

    const auto context = weights.metadata_unsigned("qwen4exp.context_length");
    if (!context) {
        throw std::runtime_error("weights lack qwen4exp.context_length");
    }
    const std::uint64_t cells = text_tokens + vision.image_rows + options.tokens;
    if (cells > *context) {
        throw std::runtime_error("--tokens " + std::to_string(options.tokens) + " plus prompt and image rows exceed the " +
                                 std::to_string(*context) + " token context");
    }

    TextModel model(weights, shard, hip.get());
    if (hip) {
        std::cerr << "hip_resident_bytes=" << hip->resident_bytes()
                  << " hip_resident_tensors=" << hip->resident_tensors() << '\n';
    }
    if (vision.hip_tensors) {
        std::cerr << "hip_vision_bytes=" << vision.hip_bytes
                  << " hip_vision_tensors=" << vision.hip_tensors << '\n';
    }
    std::vector<float> logits(model.vocab_size());

    // Prefill: every cell but the last skips the head projection; the last cell logs
    // the full vocabulary and its greedy pick is the first emitted token.
    const auto prefill_started = std::chrono::steady_clock::now();
    for (const auto token : before) model.step(token);
    if (options.image_path) model.step_image(vision.rows, vision.nx, vision.ny);
    for (std::size_t i = 0; i + 1 < after.size(); ++i) model.step(after[i]);
    model.step(after.back(), logits);
    const double prefill_ms = milliseconds(prefill_started, std::chrono::steady_clock::now());

    // Greedy decode. The first token comes from prefill logits without an extra call;
    // the loop never runs a forward pass whose logits go unused.
    std::uint32_t next = greedy(logits);
    std::size_t decode_steps = 0;
    std::vector<std::uint32_t> generated;
    const auto decode_started = std::chrono::steady_clock::now();
    while (std::ranges::find(eog, next) == eog.end()) {
        generated.push_back(next);
        if (generated.size() == options.tokens) break;
        model.step(next, logits);
        ++decode_steps;
        next = greedy(logits);
    }
    const double decode_ms = milliseconds(decode_started, std::chrono::steady_clock::now());

    std::cout << tokenizer.decode(generated) << '\n';
    std::cerr << std::fixed << std::setprecision(1)
              << "image_ms=" << vision.image_ms << " image_rows=" << vision.image_rows
              << " text_tokens=" << text_tokens << " prefill_ms=" << prefill_ms << " decode_ms=" << decode_ms
              << " decode_steps=" << decode_steps << " generated_tokens=" << generated.size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return EXIT_SUCCESS;
    }
    try {
        generate(parse(argc, argv));
    } catch (const UsageError& error) {
        std::cerr << "gfx900-generate: " << error.what() << '\n' << usage;
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "gfx900-generate: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
