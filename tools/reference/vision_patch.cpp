#include "mtmd-image.h"
#include "mtmd-subcontext.h"
#include "vision_patch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t embedding_width = 1152;
constexpr std::size_t patch_size = 16;
constexpr int threads = 1;

struct Capture {
    std::vector<float> biased;
    std::vector<float> positioned;
};

struct Case {
    mtmd_image_size source;
    mtmd_image_size target;
};

bool capture_patch(ggml_tensor* tensor, bool ask, void* user) {
    auto& capture = *static_cast<Capture*>(user);
    const std::string_view name = ggml_get_name(tensor);
    auto* out = name == "patch_bias" ? &capture.biased :
                name == "inp_pos_emb" ? &capture.positioned : nullptr;
    if (ask) {
        return out != nullptr;
    }
    if (out && tensor->type == GGML_TYPE_F32 && tensor->ne[0] == embedding_width &&
        tensor->ne[2] == 1 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor)) {
        out->resize(static_cast<std::size_t>(ggml_nelements(tensor)));
        ggml_backend_tensor_get(tensor, out->data(), 0, out->size() * sizeof(float));
    }
    // The pinned CPU scheduler can stop its single split after this checkpoint.
    return out != &capture.positioned;
}

bool compare(std::string_view name, std::span<const float> actual, std::span<const float> expected) {
    if (actual.empty() || actual.size() != expected.size()) {
        std::cerr << name << ": got " << actual.size() << " values, expected " << expected.size() << '\n';
        return false;
    }
    double squared_error = 0.0;
    double max_error = 0.0;
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
            std::cerr << name << ": non-finite value at " << i << '\n';
            return false;
        }
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        squared_error += error * error;
        max_error = std::max(max_error, error);
        mismatches += error > 5e-6 + 2e-6 * std::abs(expected[i]);
    }
    std::cout << "  " << name << ": " << actual.size() << " values, max=" << max_error
              << ", RMS=" << std::sqrt(squared_error / actual.size())
              << ", outside tolerance=" << mismatches << '\n';
    return mismatches == 0;
}

bool check(const gfx900::VisionPatch& patch, const gfx900::VisionPreprocessor& preprocess,
           const mtmd_image_preprocessor_qwen3vl& reference_preprocess, mtmd_subcontext& oracle,
           Capture& capture, mtmd_image_size source, mtmd_image_size target) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(source.width) * source.height * 3);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<std::uint8_t>((i * 37 + i / 7) % 256);
    }
    mtmd_image_u8 input;
    input.set_size(source, false);
    input.cpy_buf(rgb);
    const auto reference = reference_preprocess.preprocess(input);
    if (reference.entries.size() != 1) {
        throw std::runtime_error("expected one reference image");
    }
    const auto actual = preprocess.prepare(rgb, source.width, source.height);
    const auto& image = reference.entries.front();
    if (image.nx() != target.width || image.ny() != target.height ||
        actual.width != static_cast<std::size_t>(target.width) ||
        actual.height != static_cast<std::size_t>(target.height) ||
        !std::ranges::equal(actual.rgb, image.get_ro_buf())) {
        throw std::runtime_error("prepared RGB does not match the reference dimensions or pixels");
    }
    const auto patches_x = actual.width / patch_size;
    const auto patches_y = actual.height / patch_size;
    const auto elements = patches_x * patches_y * embedding_width;
    capture.biased.clear();
    capture.positioned.clear();
    const mtmd_image_f32_batch batch{{image}};
    mtmd_subctx_encode_params parameters;
    parameters.n_threads = threads;
    parameters.imgs = &batch;
    if (!oracle.encode(&parameters) ||
        capture.biased.size() != elements || capture.positioned.size() != elements) {
        throw std::runtime_error("mtmd did not capture both patch checkpoints at the expected shape");
    }
    std::cout << source.width << 'x' << source.height << " -> " << actual.width << 'x' << actual.height << '\n';
    auto rows = patch.project(actual);
    const bool biased_ok = compare("patch_bias", rows, capture.biased);
    auto isolated = capture.biased;
    patch.add_positions(isolated, patches_x, patches_y);
    const bool positions_ok = compare("inp_pos_emb (oracle patches)", isolated, capture.positioned);
    patch.add_positions(rows, patches_x, patches_y);
    const bool chain_ok = compare("inp_pos_emb (engine patches)", rows, capture.positioned);
    return biased_ok && positions_ok && chain_ok;
}

template<typename Operation>
bool rejects(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " MMPROJ.gguf\n";
        return EXIT_FAILURE;
    }
    try {
        const gfx900::GgufFile weights(argv[1]);
        const gfx900::VisionPreprocessor preprocess(weights);
        const gfx900::VisionPatch patch(weights);
        auto* cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu) {
            throw std::runtime_error("pinned ggml build has no CPU backend");
        }
        const auto models = mtmd_model_load(argv[1], {}, ggml_backend_dev_buffer_type(cpu));
        if (!models.v) {
            throw std::runtime_error("mtmd found no vision model");
        }
        Capture capture;
        mtmd_backends backends(nullptr, threads, models.v->max_nodes, capture_patch, &capture);
        mtmd_subcontext oracle(*models.v, backends, {MTMD_FLASH_ATTN_TYPE_DISABLED, false});
        const mtmd_image_preprocessor_qwen3vl reference_preprocess(models.v->hparams);
        constexpr std::array cases{Case{{96, 96}, {96, 96}}, Case{{80, 112}, {64, 128}},
                                   Case{{452, 137}, {448, 128}}, Case{{32, 1024}, {32, 1024}},
                                   Case{{768, 768}, {768, 768}}};
        bool matched = true;
        std::cout << std::scientific << std::setprecision(6);
        for (const auto& test : cases) {
            matched = check(patch, preprocess, reference_preprocess, oracle, capture, test.source, test.target) &&
                      matched;
        }
        constexpr auto oversized_edge = std::numeric_limits<std::size_t>::max() - 31;
        const bool rejected = rejects([&] { patch.project({31, 32, {}}); }) &&
                              rejects([&] { patch.project({32, 32, {}}); }) &&
                              rejects([&] { patch.project({32, oversized_edge, {}}); }) &&
                              rejects([&] { patch.add_positions({}, 2, 2); });
        if (!rejected) {
            std::cerr << "accepted invalid patch input\n";
        }
        return matched && rejected ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
