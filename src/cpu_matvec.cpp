#include "cpu_matvec.hpp"

#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

// The pinned ggml CPU build exports the vector SiLU used before quantized projections.
extern "C" void ggml_vec_silu_f32(int n, float* output, const float* input);
// The pinned ggml CPU build exports the softmax used for attention probabilities and MoE routing.
extern "C" double ggml_vec_soft_max_f32(int n, float* output, const float* input, float max);

namespace gfx900 {
namespace {

void ensure_ggml_cpu() {
    static const bool init = [] {
        ggml_cpu_init();
        return true;
    }();
    (void)init;
}

} // namespace

float cpu_dot(std::span<const float> a, std::span<const float> b) {
    assert(a.size() == b.size());
    ensure_ggml_cpu();
    static const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    float result;
    dot(static_cast<int>(a.size()), &result, 0, a.data(), 0, b.data(), 0, 1);
    return result;
}

void cpu_silu(std::span<float> input) {
    ggml_vec_silu_f32(static_cast<int>(input.size()), input.data(), input.data());
}

void cpu_softmax(std::span<float> values) {
    assert(!values.empty());
    const float max = *std::ranges::max_element(values);
    const double total = ggml_vec_soft_max_f32(static_cast<int>(values.size()), values.data(), values.data(), max);
    const float inverse_total = static_cast<float>(1.0 / total);
    for (float& value : values) {
        value *= inverse_total;
    }
}

void cpu_quantize_input(std::uint32_t ggml_type_id, std::span<const float> input, std::span<std::byte> out_buf) {
    if (ggml_type_id >= GGML_TYPE_COUNT || input.size() > std::numeric_limits<int>::max()) {
        throw std::runtime_error("invalid CPU activation quantization args");
    }
    ensure_ggml_cpu();
    const auto type = static_cast<ggml_type>(ggml_type_id);
    const auto& traits = *ggml_get_type_traits_cpu(type);
    const int width = static_cast<int>(input.size());
    if (traits.vec_dot_type == GGML_TYPE_F32) {
        const std::size_t bytes = input.size() * sizeof(float);
        if (out_buf.size() < bytes) throw std::runtime_error("CPU activation buffer too small");
        std::memcpy(out_buf.data(), input.data(), bytes);
        return;
    }
    const auto quantize = ggml_get_type_traits_cpu(traits.vec_dot_type)->from_float;
    const std::size_t needed = ggml_row_size(traits.vec_dot_type, width);
    if (!quantize || needed > out_buf.size()) {
        throw std::runtime_error("unsupported CPU activation format or width");
    }
    quantize(input.data(), out_buf.data(), width);
}

void cpu_matvec_raw_preq(std::uint32_t ggml_type_id, const void* weights, std::size_t width, std::size_t rows,
                         const void* quantized_input, float* output) {
    if (ggml_type_id >= GGML_TYPE_COUNT || width > std::numeric_limits<int>::max()) {
        throw std::runtime_error("invalid raw CPU matrix-vector args");
    }
    ensure_ggml_cpu();
    const auto type = static_cast<ggml_type>(ggml_type_id);
    const auto& traits = *ggml_get_type_traits_cpu(type);
    if (traits.vec_dot == nullptr) {
        throw std::runtime_error("unsupported raw CPU matrix-vector type");
    }
    const int w = static_cast<int>(width);
    const std::size_t row_bytes = ggml_row_size(type, w);
    const auto* row = static_cast<const std::byte*>(weights);
    for (std::size_t i = 0; i < rows; ++i) {
        traits.vec_dot(w, &output[i], 0, row, 0, quantized_input, 0, 1);
        row += row_bytes;
    }
}

void cpu_matvec_raw(std::uint32_t ggml_type_id, const void* weights, std::size_t width, std::size_t rows,
                    std::span<const float> input, std::span<float> output) {
    if (input.size() != width || output.size() != rows) {
        throw std::runtime_error("invalid raw CPU matrix-vector dimensions");
    }
    alignas(32) std::array<std::byte, 16384> scratch;
    cpu_quantize_input(ggml_type_id, input, scratch);
    cpu_matvec_raw_preq(ggml_type_id, weights, width, rows, scratch.data(), output.data());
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

    ensure_ggml_cpu();
    const auto type = static_cast<ggml_type>(weights.type);
    const auto& traits = *ggml_get_type_traits_cpu(type);
    if (traits.vec_dot == nullptr) {
        throw std::runtime_error("unsupported CPU matrix-vector type: " + weights.name);
    }
    const auto width = static_cast<int>(input.size());
    const auto row_bytes = ggml_row_size(type, width);
    const std::byte* row = weights.bytes.data() + matrix * output.size() * row_bytes;

    const void* activation = input.data();
    alignas(32) std::array<std::byte, 16384> scratch; // 8192 BF16 activations
    if (traits.vec_dot_type != GGML_TYPE_F32) {
        const auto quantize = ggml_get_type_traits_cpu(traits.vec_dot_type)->from_float;
        if (!quantize || ggml_row_size(traits.vec_dot_type, width) > scratch.size()) {
            throw std::runtime_error("unsupported CPU activation format or width: " + weights.name);
        }
        quantize(input.data(), scratch.data(), width);
        activation = scratch.data();
    }

#ifdef _OPENMP
    // Keep routed experts on the outer MoE team; small matrices don't amortize a row team.
    constexpr std::size_t parallel_bytes = 512 * 1024;
    if (shape.size() == 2 && weights.bytes.size() >= parallel_bytes && !omp_in_parallel()) {
        const int threads = std::min(omp_get_max_threads(), 6);
        if (threads > 1) {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (std::size_t i = 0; i < output.size(); ++i) {
                traits.vec_dot(width, &output[i], 0, row + i * row_bytes, 0, activation, 0, 1);
            }
            return;
        }
    }
#endif
    for (float& value : output) {
        traits.vec_dot(width, &value, 0, row, 0, activation, 0, 1);
        row += row_bytes;
    }
}

} // namespace gfx900
