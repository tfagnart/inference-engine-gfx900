#pragma once

#include <array>
#include <cstddef>
#include <span>

#include "gguf.hpp"
#include "hyper_connection.hpp"

namespace gfx900 {

// Column count of output.weight and token_embd.weight in the ISTA GGUF; the output
// projection shape is validated against it when the head loads.
inline constexpr std::size_t vocab = 248320;

// Final CPU logits head: the output_hc_* hyper-connection mix without injection
// columns, then the Q6_K output projection. The GgufFile must outlive the head.
class LogitHead {
public:
    explicit LogitHead(const GgufFile& weights);

    std::array<float, model_width> mix(const ResidualStreams& residual) const;
    void project(std::span<const float, model_width> input, std::span<float> output) const;

private:
    HyperConnection mixer_;
    const GgufTensor& projection_;
};

} // namespace gfx900
