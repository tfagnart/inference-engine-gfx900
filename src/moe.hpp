#pragma once

#include "hyper_connection.hpp"

namespace gfx900 {

using ExpertIds = std::array<std::size_t, 8>;

// Eight routed experts plus one sigmoid-gated shared expert; layer must be 0 or 1.
class Moe {
public:
    explicit Moe(const GgufFile& weights, std::size_t layer = 0);
    ExpertIds step(std::span<const float, model_width> input, std::span<float, model_width> output) const;

private:
    const GgufTensor& router_;
    const GgufTensor& expert_gate_;
    const GgufTensor& expert_up_;
    const GgufTensor& expert_down_;
    const GgufTensor& shared_router_;
    const GgufTensor& shared_gate_;
    const GgufTensor& shared_up_;
    const GgufTensor& shared_down_;
};

} // namespace gfx900
