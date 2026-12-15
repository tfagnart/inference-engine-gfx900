#pragma once

#include "gguf.hpp"

namespace gfx900 {

// Input and output must not overlap. For rank-3 weights, matrix selects the expert.
void cpu_matvec(const GgufTensor& weights, std::span<const float> input, std::span<float> output,
                std::size_t matrix = 0);

float cpu_dot(std::span<const float> a, std::span<const float> b);
void cpu_silu(std::span<float> input);

} // namespace gfx900
