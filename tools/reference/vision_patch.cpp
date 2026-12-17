#include "mtmd-image.h"
#include "mtmd-subcontext.h"
#include "vision_block.hpp"
#include "vision_encoder.hpp"
#include "vision_patch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t embedding_width = 1152;
constexpr std::size_t projection_width = 2048;
constexpr std::size_t patch_size = 16;
constexpr int threads = 1;

enum class Check { patches, block, tower };

struct Capture {
    Check mode = Check::patches;
    std::int64_t patches = 0;
    std::vector<float> biased;
    std::vector<float> positioned;
    gfx900::VisionBlockTrace trace;
    std::vector<float> layer_out;
    std::vector<float> normalized;
    std::vector<float> projected;
};

struct BlockCheckpoint {
    std::string_view name;
    std::vector<float> gfx900::VisionBlockTrace::* values;
    std::int64_t heads = 1;
};

constexpr std::array block_checkpoints{
    BlockCheckpoint{"ln1-0", &gfx900::VisionBlockTrace::ln1},
    BlockCheckpoint{"Qcur_rope-0", &gfx900::VisionBlockTrace::q_rope, 16},
    BlockCheckpoint{"Kcur_rope-0", &gfx900::VisionBlockTrace::k_rope, 16},
    BlockCheckpoint{"attn_out-0", &gfx900::VisionBlockTrace::attention},
    BlockCheckpoint{"ffn_out-0", &gfx900::VisionBlockTrace::ffn},
};

struct Case {
    mtmd_image_size source;
    mtmd_image_size target;
};

template<typename T>
void copy_tensor(const ggml_tensor* tensor, ggml_type type, const std::array<std::int64_t, 4>& shape,
                 std::vector<T>& out) {
    if (tensor && tensor->type == type && ggml_is_contiguous(tensor) &&
        std::ranges::equal(tensor->ne, shape)) {
        out.resize(static_cast<std::size_t>(ggml_nelements(tensor)));
        ggml_backend_tensor_get(tensor, out.data(), 0, out.size() * sizeof(T));
    }
}

bool capture_vision(ggml_tensor* tensor, bool ask, void* user) {
    auto& capture = *static_cast<Capture*>(user);
    const std::string_view name = ggml_get_name(tensor);
    const bool block = capture.mode == Check::block;
    const bool tower = capture.mode == Check::tower;
    const auto layer_name = block ? "layer_out-0" : "layer_out-26";
    auto* out = name == "patch_bias" ? &capture.biased :
                name == "inp_pos_emb" ? &capture.positioned :
                (block || tower) && name == layer_name ? &capture.layer_out :
                tower && name == "norm_b-27" ? &capture.normalized : nullptr;
    if (out) {
        if (ask) {
            return true;
        }
        copy_tensor(tensor, GGML_TYPE_F32, {embedding_width, capture.patches, 1, 1}, *out);
        // The pinned CPU scheduler can stop its single split after this checkpoint.
        const auto* stop = block ? &capture.layer_out : &capture.positioned;
        return tower || out != stop;
    }
    if (block) {
        for (const auto& point : block_checkpoints) {
            if (point.name != name) {
                continue;
            }
            if (!ask) {
                const std::array<std::int64_t, 4> shape = point.heads == 1
                    ? std::array<std::int64_t, 4>{embedding_width, capture.patches, 1, 1}
                    : std::array<std::int64_t, 4>{72, point.heads, capture.patches, 1};
                copy_tensor(tensor, GGML_TYPE_F32, shape, capture.trace.*point.values);
                if (name == "Qcur_rope-0") {
                    // The position input is a graph leaf, so read it from the RoPE op.
                    copy_tensor(tensor->src[1], GGML_TYPE_I32, {4 * capture.patches, 1, 1, 1},
                                capture.trace.positions);
                }
            }
            return true;
        }
    }
    return !ask;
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

bool check_block(const gfx900::VisionBlock& block, std::span<const float> rows, const Capture& capture,
                 std::size_t patches_x, std::size_t patches_y) {
    gfx900::VisionBlockTrace trace;
    const auto isolated = block.forward(capture.positioned, patches_x, patches_y, &trace);
    const bool positions_ok = capture.trace.positions.size() == 4 * patches_x * patches_y &&
                              trace.positions == capture.trace.positions;
    std::cout << "  vision positions: " << capture.trace.positions.size()
              << (positions_ok ? " exact IDs\n" : " IDs, mismatch\n");
    bool matched = positions_ok;
    for (const auto& point : block_checkpoints) {
        matched = compare(point.name, trace.*point.values, capture.trace.*point.values) && matched;
    }
    matched = compare("layer_out-0 (oracle patches)", isolated, capture.layer_out) && matched;
    const auto chained = block.forward(rows, patches_x, patches_y);
    return compare("layer_out-0 (engine patches)", chained, capture.layer_out) && matched;
}

bool check_tower(const gfx900::VisionEncoder& encoder, std::span<const float> rows, const Capture& capture,
                 std::size_t patches_x, std::size_t patches_y) {
    if (capture.layer_out.size() != capture.positioned.size()) {
        throw std::runtime_error("mtmd did not capture the last vision block output");
    }
    const auto encoded = encoder.encode(capture.positioned, patches_x, patches_y);
    const bool blocks_ok = compare("layer_out-26 (oracle patches)", encoded, capture.layer_out);
    std::vector<float> normalized;
    const auto isolated = encoder.project(capture.layer_out, &normalized);
    const bool norm_ok = compare("norm_b-27 (oracle residual)", normalized, capture.normalized);
    const bool project_ok = compare("projected (oracle residual)", isolated, capture.projected);
    const auto chained = encoder.project(encoder.encode(rows, patches_x, patches_y));
    const bool chain_ok = compare("projected (engine patches)", chained, capture.projected);
    return blocks_ok && norm_ok && project_ok && chain_ok;
}

bool check(const gfx900::VisionPatch& patch, const gfx900::VisionBlock* block, const gfx900::VisionEncoder* encoder,
           const gfx900::VisionPreprocessor& preprocess,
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
    capture = {};
    capture.mode = encoder ? Check::tower : block ? Check::block : Check::patches;
    capture.patches = static_cast<std::int64_t>(patches_x * patches_y);
    const mtmd_image_f32_batch batch{{image}};
    mtmd_subctx_encode_params parameters;
    parameters.n_threads = threads;
    parameters.imgs = &batch;
    if (encoder) {
        capture.projected.resize(patches_x * patches_y / 4 * projection_width,
                                 std::numeric_limits<float>::quiet_NaN());
        parameters.out_embd = &capture.projected;
    }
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
    const bool block_ok = !block || check_block(*block, rows, capture, patches_x, patches_y);
    const bool tower_ok = !encoder || check_tower(*encoder, rows, capture, patches_x, patches_y);
    return biased_ok && positions_ok && chain_ok && block_ok && tower_ok;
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
    const bool use_hip = argc == 4 && std::string_view(argv[3]) == "--hip";
    const std::string_view mode = argc == 3 || use_hip ? argv[2] : "";
    if (argc != 2 && !(argc == 3 && mode == "--block") && mode != "--tower") {
        std::cerr << "Usage: " << argv[0] << " MMPROJ.gguf [--block|--tower [--hip]]\n";
        return EXIT_FAILURE;
    }
    try {
        const gfx900::GgufFile weights(argv[1]);
        const gfx900::VisionPreprocessor preprocess(weights);
        const gfx900::VisionPatch patch(weights);
        std::optional<gfx900::VisionBlock> block;
        std::optional<gfx900::VisionEncoder> encoder;
        if (mode == "--block") {
            block.emplace(weights, 0);
        } else if (mode == "--tower") {
            encoder.emplace(weights, use_hip);
        }
        auto* cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu) {
            throw std::runtime_error("pinned ggml build has no CPU backend");
        }
        const auto models = mtmd_model_load(argv[1], {}, ggml_backend_dev_buffer_type(cpu));
        if (!models.v) {
            throw std::runtime_error("mtmd found no vision model");
        }
        Capture capture;
        mtmd_backends backends(nullptr, threads, models.v->max_nodes, capture_vision, &capture);
        mtmd_subcontext oracle(*models.v, backends, {MTMD_FLASH_ATTN_TYPE_DISABLED, false});
        const mtmd_image_preprocessor_qwen3vl reference_preprocess(models.v->hparams);
        constexpr std::array cases{Case{{96, 96}, {96, 96}}, Case{{80, 112}, {64, 128}},
                                   Case{{452, 137}, {448, 128}}, Case{{32, 1024}, {32, 1024}},
                                   Case{{768, 768}, {768, 768}}};
        bool matched = true;
        std::cout << std::scientific << std::setprecision(6);
        const auto case_count = (block || encoder) ? 3 : cases.size();
        for (const auto& test : std::span(cases).first(case_count)) {
            matched = check(patch, block ? &*block : nullptr, encoder ? &*encoder : nullptr,
                            preprocess, reference_preprocess, oracle, capture, test.source, test.target) && matched;
        }
        constexpr auto oversized_edge = std::numeric_limits<std::size_t>::max() - 31;
        const bool rejected = rejects([&] { patch.project({31, 32, {}}); }) &&
                              rejects([&] { patch.project({32, 32, {}}); }) &&
                              rejects([&] { patch.project({32, oversized_edge, {}}); }) &&
                              rejects([&] { patch.add_positions({}, 2, 2); });
        if (!rejected) {
            std::cerr << "accepted invalid patch input\n";
        }
        const bool block_rejected = !block || (rejects([&] { block->forward({}, 6, 6); }) &&
                                               rejects([&] { block->forward({}, 3, 2); }) &&
                                               rejects([&] { block->forward({}, oversized_edge, 2); }) &&
                                               rejects([&] { gfx900::VisionBlock invalid(weights, 27); }));
        if (!block_rejected) {
            std::cerr << "accepted invalid vision block input\n";
        }
        const std::vector<float> partial_group(embedding_width);
        const bool tower_rejected = !encoder || (rejects([&] { encoder->encode({}, 6, 6); }) &&
                                                 rejects([&] { encoder->project({}); }) &&
                                                 rejects([&] { encoder->project(partial_group); }));
        if (!tower_rejected) {
            std::cerr << "accepted invalid vision tower input\n";
        }
        return matched && rejected && block_rejected && tower_rejected ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
