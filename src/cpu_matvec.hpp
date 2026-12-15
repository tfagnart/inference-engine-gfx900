#pragma once

#include "gguf.hpp"

namespace gfx900 {

// Input and output must not overlap. For rank-3 weights, matrix selects the expert.
void cpu_matvec(const GgufTensor& weights, std::span<const float> input, std::span<float> output,
                std::size_t matrix = 0);

} // namespace gfx900
