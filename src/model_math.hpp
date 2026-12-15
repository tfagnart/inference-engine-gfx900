#pragma once

#include <cmath>
#include <span>

namespace gfx900 {

inline float sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

inline float silu(float value) {
    return value * sigmoid(value);
}

inline float rms_scale(std::span<const float> input, float epsilon) {
    double sum_squares = 0;
    for (const float value : input) {
        sum_squares += value * value;
    }
    return 1.0f / std::sqrt(static_cast<float>(sum_squares / input.size()) + epsilon);
}

} // namespace gfx900
