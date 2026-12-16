#include "model_tensor.hpp"
#include "text_rope.hpp"

#include "ggml-cpu.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace {

using gfx900::RopePosition;

template<std::size_t Width>
void check(const gfx900::GgufFile& weights, std::string_view norm_name,
           std::span<const RopePosition> positions, std::size_t scalar_count) {
    constexpr int heads = 2;
    constexpr int rotary_width = 64;
    constexpr float base = 10000000.0f;
    const float epsilon = weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value();
    const gfx900::TextRope engine(weights);
    std::array<float, Width> norm;
    gfx900::read_float_tensor(weights, norm_name, {Width}, norm);

    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({1024 * 1024, nullptr, false}), ggml_free);
    if (!ctx) {
        throw std::runtime_error("cannot allocate ggml graph context");
    }
    auto* input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, Width, heads, positions.size());
    auto* gains = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, Width);
    auto* packed = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4 * positions.size());
    std::memcpy(gains->data, norm.data(), sizeof(norm));
    for (std::size_t i = 0; i < positions.size(); ++i) {
        for (std::size_t plane = 0; plane < positions[i].size(); ++plane) {
            static_cast<std::int32_t*>(packed->data)[plane * positions.size() + i] = positions[i][plane];
        }
    }
    const auto count = static_cast<std::size_t>(ggml_nelements(input));
    auto values = std::span(ggml_get_data_f32(input), count);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(static_cast<int>(i * 73 % 257) - 128) / 113.0f;
    }

    int sections[] = {11, 11, 10, 0};
    auto* normalized = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), input, epsilon), gains);
    auto* rotated = ggml_rope_multi(ctx.get(), normalized, packed, nullptr, rotary_width, sections,
                                    GGML_ROPE_TYPE_IMROPE, 131072, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, rotated);
    if (ggml_graph_compute_with_ctx(ctx.get(), graph, 1) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml IM-RoPE graph failed");
    }

    std::vector<float> actual(values.begin(), values.end());
    const auto expected = std::span(ggml_get_data_f32(rotated), count);
    double max_error = 0.0, sum_squared = 0.0;
    std::size_t outside = 0;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        auto rows = std::span(actual).subspan(i * heads * Width, heads * Width);
        engine.normalize(rows, norm, epsilon, positions[i]);
        if (i < scalar_count) {
            const auto original = values.subspan(i * heads * Width, heads * Width);
            std::vector<float> scalar(original.begin(), original.end());
            engine.normalize(scalar, norm, epsilon, static_cast<std::size_t>(positions[i][0]));
            if (std::memcmp(scalar.data(), rows.data(), rows.size_bytes()) != 0) {
                throw std::runtime_error("scalar and four-plane text RoPE differ");
            }
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        if (!std::isfinite(error)) {
            throw std::runtime_error("non-finite IM-RoPE result");
        }
        max_error = std::max(max_error, error);
        sum_squared += error * error;
        outside += error > 5e-6 + 2e-6 * std::abs(expected[i]);
    }
    std::cout << norm_name << ": " << count << " values, max=" << max_error
              << ", RMS=" << std::sqrt(sum_squared / count) << ", outside tolerance=" << outside
              << "; " << scalar_count << " exact scalar positions\n";
    if (outside != 0) {
        throw std::runtime_error("IM-RoPE error exceeds tolerance");
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) {
        std::cerr << "usage: gfx900-check-text-rope FIRST_SHARD.gguf\n";
        return 2;
    }
    const gfx900::GgufFile weights(argv[1]);
    std::vector<RopePosition> positions{{0, 0, 0, 0}, {1, 1, 1, 0}, {131071, 131071, 131071, 0}};
    constexpr std::int32_t base = 17, nx = 2, ny = 4;
    const auto resume = base + std::max(nx, ny);
    positions.push_back({resume, resume, resume, 0});
    const auto scalar_count = positions.size();
    for (std::int32_t i = 0; i < nx * ny; ++i) {
        positions.push_back({base, base + i / nx, base + i % nx, 0});
    }
    check<128>(weights, "blk.3.indexer.q_norm.weight", positions, scalar_count);
    check<256>(weights, "blk.3.attn_q_norm.weight", positions, scalar_count);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
