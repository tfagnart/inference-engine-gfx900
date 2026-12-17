#pragma once

#include "hyper_connection.hpp"

namespace gfx900 {

class HipExperts;

using ExpertIds = std::array<std::size_t, 8>;

// Eight routed experts plus one sigmoid-gated shared expert; layer must be 0–39.
// experts may be null for the CPU path, or point to a HipExperts that outlives this
// layer; its IQ3_XXS expert matrices are registered at construction and projected
// on every step, everything else stays on the CPU.
class Moe {
public:
    explicit Moe(const GgufFile& weights, std::size_t layer = 0, HipExperts* experts = nullptr);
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
    HipExperts* experts_;
};

} // namespace gfx900
