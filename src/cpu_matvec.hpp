#pragma once

#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace gfx900 {

// Input and output must not overlap. For rank-3 weights, matrix selects the expert.
void cpu_matvec(const GgufTensor& weights, std::span<const float> input, std::span<float> output,
                std::size_t matrix = 0);

// Raw-pointer helpers for contiguous expert arenas (avoids GgufTensor overhead and redundant
// activation quantization across experts sharing the same input and vec_dot_type).
void cpu_quantize_input(std::uint32_t ggml_type_id, std::span<const float> input, std::span<std::byte> out_buf);
void cpu_matvec_raw_preq(std::uint32_t ggml_type_id, const void* weights, std::size_t width, std::size_t rows,
                         const void* quantized_input, float* output);
void cpu_matvec_raw(std::uint32_t ggml_type_id, const void* weights, std::size_t width, std::size_t rows,
                    std::span<const float> input, std::span<float> output);

float cpu_dot(std::span<const float> a, std::span<const float> b);
void cpu_silu(std::span<float> input);
// In-place softmax in ggml's order: exp(x - max), then multiply by float(1.0 / double_sum).
void cpu_softmax(std::span<float> values);

} // namespace gfx900
