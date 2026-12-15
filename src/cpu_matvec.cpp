#include "cpu_matvec.hpp"

#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

// The pinned ggml CPU build exports the vector SiLU used before quantized projections.
extern "C" void ggml_vec_silu_f32(int n, float* output, const float* input);

namespace gfx900 {

float cpu_dot(std::span<const float> a, std::span<const float> b) {
    assert(a.size() == b.size());
    static const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    float result;
    dot(static_cast<int>(a.size()), &result, 0, a.data(), 0, b.data(), 0, 1);
    return result;
}

void cpu_silu(std::span<float> input) {
    ggml_vec_silu_f32(static_cast<int>(input.size()), input.data(), input.data());
}

void cpu_matvec(const GgufTensor& weights, std::span<const float> input, std::span<float> output,
                std::size_t matrix) {
    const auto& shape = weights.shape;
    if (shape.empty() || shape.size() > 3 || input.size() != shape[0] ||
        input.size() > std::numeric_limits<int>::max() || output.size() != (shape.size() > 1 ? shape[1] : 1)
        || matrix >= (shape.size() == 3 ? shape[2] : 1) || weights.type >= GGML_TYPE_COUNT) {
        throw std::runtime_error("invalid CPU matrix-vector dimensions: " + weights.name);
    }
    if (!std::ranges::all_of(input, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("non-finite CPU matrix-vector input: " + weights.name);
    }

    ggml_cpu_init();
    const auto type = static_cast<ggml_type>(weights.type);
    const auto& traits = *ggml_get_type_traits_cpu(type);
    if (traits.vec_dot == nullptr) {
        throw std::runtime_error("unsupported CPU matrix-vector type: " + weights.name);
    }
    const auto width = static_cast<int>(input.size());
    const auto row_bytes = ggml_row_size(type, width);
    const std::byte* row = weights.bytes.data() + matrix * output.size() * row_bytes;

    const void* activation = input.data();
    alignas(32) std::array<std::byte, 8704> scratch; // 8192 Q8_0 activations
    if (traits.vec_dot_type != GGML_TYPE_F32) {
        const auto quantize = ggml_get_type_traits_cpu(traits.vec_dot_type)->from_float;
        if (!quantize || ggml_row_size(traits.vec_dot_type, width) > scratch.size()) {
            throw std::runtime_error("unsupported CPU activation format or width: " + weights.name);
        }
        quantize(input.data(), scratch.data(), width);
        activation = scratch.data();
    }

    // shortcut: serial CPU rows for layer validation, parallelize when measuring engine throughput.
    for (float& value : output) {
        traits.vec_dot(width, &value, 0, row, 0, activation, 0, 1);
        row += row_bytes;
    }
}

} // namespace gfx900
