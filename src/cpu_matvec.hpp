#pragma once

#include "gguf.hpp"

namespace gfx900 {

// Input and output must not overlap. For rank-3 weights, matrix selects the expert.
void cpu_matvec(const GgufTensor& weights, std::span<const float> input, std::span<float> output,
                std::size_t matrix = 0);

float cpu_dot(std::span<const float> a, std::span<const float> b);
void cpu_silu(std::span<float> input);
// In-place softmax in ggml's order: exp(x - max), then multiply by float(1.0 / double_sum).
void cpu_softmax(std::span<float> values);

} // namespace gfx900
