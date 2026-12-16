#pragma once

#include "hyper_connection.hpp"

namespace gfx900 {

// One contiguous text sequence for the ISTA model's DeltaNet; layer must be 0–39 with index % 4 != 3.
class DeltaNet {
public:
    explicit DeltaNet(const GgufFile& weights, std::size_t layer = 0);
    void step(std::span<const float, model_width> input, std::span<float, model_width> output);

private:
    static constexpr std::size_t head_width = 128;
    static constexpr std::size_t qk_heads = 16;
    static constexpr std::size_t value_heads = 32;
    static constexpr std::size_t qk_width = qk_heads * head_width;
    static constexpr std::size_t value_width = value_heads * head_width;
    static constexpr std::size_t channels = 2 * qk_width + value_width;
    static constexpr std::size_t taps = 4;

    const GgufTensor& qkv_gate_;
    const GgufTensor& beta_alpha_;
    const GgufTensor& output_;
    std::array<float, channels * taps> conv_;
    std::array<float, value_heads> decay_;
    std::array<float, value_heads> bias_;
    std::array<float, head_width> norm_;
    float epsilon_;

    std::array<std::array<float, channels>, taps - 1> history_{};
    std::size_t oldest_ = 0;
    std::vector<float> state_;
};

} // namespace gfx900
