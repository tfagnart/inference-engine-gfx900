#pragma once

#include "gguf.hpp"
#include "model_math.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace gfx900 {

// Qwen4 IM-RoPE decoder positions, plane order [t, y, x, z].
using RopePosition = std::array<std::int32_t, 4>;

class TextRope {
public:
    explicit TextRope(const GgufFile& weights) {
        const float base = weights.metadata_float32("qwen4exp.rope.freq_base").value_or(0.0f);
        if (weights.metadata_unsigned("qwen4exp.rope.dimension_count") != dimensions ||
            !std::isfinite(base) || base <= 0.0f) {
            throw std::runtime_error("unsupported Qwen4 rotary parameters");
        }
        // Sections [11, 11, 10, 0] match the interleaving pinned below; z stays empty.
        constexpr std::array<std::int32_t, 4> sections = {11, 11, 10, 0};
        const auto found = weights.metadata_int32_array("qwen4exp.rope.dimension_sections");
        if (!found || !std::ranges::equal(*found, sections)) {
            throw std::runtime_error("unsupported Qwen4 rotary parameters");
        }
        theta_scale_ = std::pow(base, -2.0f / dimensions);
    }

    // Text uses the same position in every IM-RoPE plane.
    void normalize(std::span<float> rows, std::span<const float> norm, float epsilon,
                   std::size_t position) const {
        std::array<float, dimensions / 2> cosines, sines;
        float theta = static_cast<float>(position);
        for (std::size_t i = 0; i < cosines.size(); ++i) {
            cosines[i] = std::cos(theta);
            sines[i] = std::sin(theta);
            theta *= theta_scale_;
        }
        apply(rows, norm, epsilon, cosines, sines);
    }

    void normalize(std::span<float> rows, std::span<const float> norm, float epsilon,
                   RopePosition position) const {
        // The validated sections interleave t, y, x for 32 pairs; z has no pair.
        // All planes advance at every pair, without resetting to their initial position.
        std::array<float, dimensions / 2> cosines, sines;
        std::array<float, 4> theta = {static_cast<float>(position[0]), static_cast<float>(position[1]),
                                     static_cast<float>(position[2]), static_cast<float>(position[3])};
        for (std::size_t i = 0; i < cosines.size(); ++i) {
            const auto plane = i % 3;
            cosines[i] = std::cos(theta[plane]);
            sines[i] = std::sin(theta[plane]);
            for (float& value : theta) {
                value *= theta_scale_;
            }
        }
        apply(rows, norm, epsilon, cosines, sines);
    }

private:
    static constexpr int dimensions = 64;

    void apply(std::span<float> rows, std::span<const float> norm, float epsilon,
               std::span<const float> cosines, std::span<const float> sines) const {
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

    float theta_scale_;
};

} // namespace gfx900
