#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string_view>

#include "gguf.hpp"

namespace gfx900 {

inline constexpr std::size_t model_width = 2048;
inline constexpr std::size_t residual_count = 4;
using ResidualStreams = std::array<float, model_width * residual_count>;

ResidualStreams initial_residual(std::span<const float, model_width> embedding);

struct HyperConnectionMix {
    std::array<float, model_width> input;
    std::array<float, residual_count> inject_logits;
};

// Layer mixers have a merged Q8_0 down/inject projection. The output mixer uses BF16 with no injection.
// The GgufFile must outlive the mixer.
class HyperConnection {
public:
    HyperConnection(const GgufFile& weights, std::string_view prefix);
    explicit HyperConnection(const GgufFile& weights);

    HyperConnectionMix mix(const ResidualStreams& residual) const;
    static void combine(ResidualStreams& residual, std::span<const float, model_width> output,
                        std::span<const float, residual_count> inject_logits);

private:
    HyperConnection(const GgufFile& weights, std::string_view prefix, std::uint32_t type, bool inject);

    ResidualStreams norm_;
    const GgufTensor& down_;
    const GgufTensor& up_;
    float epsilon_;
};

} // namespace gfx900
