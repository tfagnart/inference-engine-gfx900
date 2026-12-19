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

#include "chat.hpp"
#include "gguf.hpp"
#include "hip_experts.hpp"
#include "hip_fast.hpp"
#include "text_model.hpp"
#include "tokenizer.hpp"
#include "vision_encoder.hpp"
#include "vision_image.hpp"
#include "vision_patch.hpp"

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

using gfx900::ChatPrompt;
using gfx900::GgufFile;
using gfx900::GreedyGenerator;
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

constexpr std::string_view usage =
    "Usage: gfx900-generate [--models DIR] [--image FILE [--projector FILE]] [--tokens N] [--hip] [--exact] -- PROMPT\n"
    "\n"
    "  --models DIR      models directory (default: models)\n"
    "  --image FILE      optional PNG/JPEG image placed before the prompt\n"
    "  --projector FILE  vision projector GGUF (default: DIR/mmproj-Qwen4-35B-A3B-Q8_0.gguf)\n"
    "  --tokens N        generation limit, 1..131072 (default: 128)\n"
    "  --hip             run on the gfx900 GPU (fast mode by default; build with\n"
    "                    -DGFX900_ROCM_SDK; CPU-only builds reject the flag)\n"
    "  --exact           with --hip, use the legacy bit-exact IQ3_XXS/Q6_K path\n"
    "  --spec N          MTP speculative draft length 0..4 (default: 3 with --hip)\n"
    "  --spec-min-p F    MTP confidence gate 0.0..1.0 (default: 0.50 when spec>=2)\n"
    "  -- PROMPT         one prompt; a lone prompt not starting with '-' may skip '--'\n";

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Options {
    std::filesystem::path models_dir = "models";
    std::optional<std::filesystem::path> image_path;
    std::optional<std::filesystem::path> projector_path;
    std::size_t tokens = default_tokens;
    int spec = -1;
    float spec_min_p = -1.0f;
    bool hip = false;
    bool exact = false;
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
            } else if (arg == "--exact") {
                options.exact = true;
            } else if (arg == "--spec") {
                const auto text = value();
                int s = -1;
                const auto [last, error] = std::from_chars(text.data(), text.data() + text.size(), s);
                if (error != std::errc() || last != text.data() + text.size() || s < 0 || s > 4) {
                    throw UsageError("--spec must be an integer in 0..4");
                }
                options.spec = s;
            } else if (arg == "--spec-min-p") {
                const auto text = value();
                float p = -1.0f;
                const auto [last, error] = std::from_chars(text.data(), text.data() + text.size(), p);
                if (error != std::errc() || last != text.data() + text.size() || p < 0.0f || p > 1.0f) {
                    throw UsageError("--spec-min-p must be a float in 0.0..1.0");
                }
                options.spec_min_p = p;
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
    const bool use_exact = options.hip && options.exact;
    const bool use_fast = options.hip && !options.exact;
    auto hip = use_exact ? std::make_unique<gfx900::HipExperts>() : nullptr;
    const GgufFile weights(options.models_dir / weights_name);
    const GgufFile shard(options.models_dir / ngram_name);
    const Tokenizer tokenizer(weights);
    const auto eog = gfx900::eog_ids(tokenizer);

    const VisionResult vision = options.image_path
                                    ? run_vision(options.projector_path.value_or(options.models_dir / vision_name),
                                                *options.image_path, options.hip)
                                    : VisionResult{};

    const ChatPrompt prompt = gfx900::chat_prompt(tokenizer, options.prompt, options.image_path.has_value());

    const auto context = weights.metadata_unsigned("qwen4exp.context_length");
    if (!context) {
        throw std::runtime_error("weights lack qwen4exp.context_length");
    }
    const std::uint64_t cells = prompt.text_tokens + vision.image_rows + options.tokens;
    if (cells > *context) {
        throw std::runtime_error("--tokens " + std::to_string(options.tokens) + " plus prompt and image rows exceed the " +
                                 std::to_string(*context) + " token context");
    }

    auto fast_ctx = use_fast ? std::make_unique<gfx900::HipFastContext>(weights) : nullptr;
    TextModel model = fast_ctx ? TextModel(weights, shard, fast_ctx.get())
                               : TextModel(weights, shard, hip.get());
    if (hip) {
        std::cerr << "hip_resident_bytes=" << hip->resident_bytes()
                  << " hip_resident_tensors=" << hip->resident_tensors() << '\n';
    }
    if (vision.hip_tensors) {
        std::cerr << "hip_vision_bytes=" << vision.hip_bytes
                  << " hip_vision_tensors=" << vision.hip_tensors << '\n';
    }

    GreedyGenerator generator(model, eog);
    const int spec_k = (options.spec >= 0) ? options.spec : (use_fast && !options.image_path ? 3 : 0);
    const float spec_min_p = (options.spec_min_p >= 0.0f) ? options.spec_min_p : (spec_k >= 2 ? 0.50f : 0.0f);
    auto* fast = model.fast_state();
    const bool use_mtp = (spec_k > 0 && fast && fast->has_mtp() && !options.image_path);
    if (use_mtp) fast->set_mtp_enabled(true);

    std::uint32_t next = generator.prefill(prompt, vision.rows, vision.nx, vision.ny);
    std::vector<std::uint32_t> generated;
    double decode_ms = 0.0;
    std::size_t decode_steps = 0;
    if (use_mtp) {
        while (!generator.is_eog(next)) {
            generated.push_back(next);
            if (generated.size() == options.tokens) break;
            const auto t0 = std::chrono::steady_clock::now();
            const auto batch = fast->step_spec(next, spec_k, spec_min_p);
            decode_ms += milliseconds(t0, std::chrono::steady_clock::now());
            ++decode_steps;
            bool stop = false;
            for (std::size_t j = 0; j + 1 < batch.size(); ++j) {
                if (generator.is_eog(batch[j]) || generated.size() == options.tokens) {
                    stop = true;
                    break;
                }
                generated.push_back(batch[j]);
                if (generated.size() == options.tokens) {
                    stop = true;
                    break;
                }
            }
            if (stop) break;
            next = batch.back();
        }
    } else {
        while (!generator.is_eog(next)) {
            generated.push_back(next);
            if (generated.size() == options.tokens) break;
            next = generator.next();
        }
        decode_ms = generator.decode_ms();
        decode_steps = generator.decode_steps();
    }

    std::cout << tokenizer.decode(generated) << '\n';
    std::cerr << std::fixed << std::setprecision(1)
              << "image_ms=" << vision.image_ms << " image_rows=" << vision.image_rows
              << " text_tokens=" << prompt.text_tokens << " prefill_ms=" << generator.prefill_ms()
              << " decode_ms=" << decode_ms << " decode_steps=" << decode_steps
              << " generated_tokens=" << generated.size();
    if (use_mtp) {
        const auto st = fast->spec_stats();
        const double acc_pct = st.drafted ? (100.0 * static_cast<double>(st.accepted) / st.drafted) : 0.0;
        const double tok_per_cyc = st.cycles ? (static_cast<double>(st.emitted) / st.cycles) : 0.0;
        std::cerr << " spec_k=" << spec_k << " spec_accept=" << acc_pct << "% tok_per_cyc=" << std::setprecision(2)
                  << tok_per_cyc;
    }
    std::cerr << '\n';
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
