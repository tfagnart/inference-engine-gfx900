#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "gguf.hpp"
#include "hyper_connection.hpp"

namespace gfx900 {

// PLE injection for block 1 and one contiguous text sequence. The GGUF must outlive it.
class Ple {
public:
    explicit Ple(const GgufFile& weights);

    // ngram is the gathered 2048-wide PLE embedding of the current token.
    void step(std::span<const float, model_width> ngram, ResidualStreams& residual);

private:
    static constexpr std::size_t taps = 4;
    static constexpr std::size_t dilation = 3;
    static constexpr std::size_t history_length = (taps - 1) * dilation;
    static constexpr std::size_t width = model_width * residual_count;

    const GgufTensor& key_;
    const GgufTensor& value_;
    ResidualStreams norm_key_;
    ResidualStreams norm_query_;
    ResidualStreams norm_conv_;
    std::array<float, taps * width> conv_;
    float epsilon_;
    std::vector<ResidualStreams> history_;
    std::size_t oldest_ = 0;
};

} // namespace gfx900
