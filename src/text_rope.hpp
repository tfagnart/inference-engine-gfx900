#pragma once

#include "gguf.hpp"
#include "model_math.hpp"

#include <array>
#include <stdexcept>

namespace gfx900 {

class TextRope {
public:
    explicit TextRope(const GgufFile& weights) {
        const float base = weights.metadata_float32("qwen4exp.rope.freq_base").value_or(0.0f);
        if (weights.metadata_unsigned("qwen4exp.rope.dimension_count") != dimensions ||
            !std::isfinite(base) || base <= 0.0f) {
            throw std::runtime_error("unsupported Qwen4 rotary parameters");
        }
        theta_scale_ = std::pow(base, -2.0f / dimensions);
    }

    void normalize(std::span<float> rows, std::span<const float> norm, float epsilon,
                   std::size_t position) const {
        // Text uses the same position in every IM-RoPE plane.
        std::array<float, dimensions / 2> cosines, sines;
        float theta = static_cast<float>(position);
        for (std::size_t i = 0; i < cosines.size(); ++i) {
            cosines[i] = std::cos(theta);
            sines[i] = std::sin(theta);
            theta *= theta_scale_;
        }
        for (std::size_t offset = 0; offset < rows.size(); offset += norm.size()) {
            auto row = rows.subspan(offset, norm.size());
            const float scale = rms_scale(row, epsilon);
            for (std::size_t i = 0; i < row.size(); ++i) {
                row[i] = row[i] * scale * norm[i];
            }
            for (std::size_t i = 0; i < cosines.size(); ++i) {
                const float first = row[i], second = row[i + cosines.size()];
                row[i] = first * cosines[i] - second * sines[i];
                row[i + cosines.size()] = first * sines[i] + second * cosines[i];
            }
        }
    }

private:
    static constexpr int dimensions = 64;
    float theta_scale_;
};

} // namespace gfx900
