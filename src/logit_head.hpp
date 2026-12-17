#pragma once

#include <array>
#include <cstddef>
#include <span>

#include "gguf.hpp"
#include "hyper_connection.hpp"

namespace gfx900 {

class HipExperts;

// Column count of output.weight and token_embd.weight in the ISTA GGUF; the output
// projection shape is validated against it when the head loads.
inline constexpr std::size_t vocab = 248320;

// Final logits head: the output_hc_* hyper-connection mix without injection
// columns (always CPU), then the Q6_K output projection. With hip, the projection
// runs the validated gfx900 Q6_K x Q8_K kernel on the resident output.weight;
// hip may be null (CPU) or outlive the head, as documented in HipExperts.
// The GgufFile must outlive the head.
class LogitHead {
public:
    explicit LogitHead(const GgufFile& weights, HipExperts* hip = nullptr);

    std::array<float, model_width> mix(const ResidualStreams& residual) const;
    void project(std::span<const float, model_width> input, std::span<float> output) const;

private:
    HyperConnection mixer_;
    const GgufTensor& projection_;
    HipExperts* hip_;
};

} // namespace gfx900
