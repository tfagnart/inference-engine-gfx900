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
    // Batch CPU-routed cells in place: empty is a no-op, a lone row runs step, and blocks
    // with uploaded experts stay on the sequential step path. Rows are rewritten only once
    // every projection that reads them has finished.
    void prefill(std::span<std::array<float, model_width>> rows) const;
    bool groups_prefill() const noexcept { return experts_ == nullptr; }
    void prefill(const HyperConnection& mix, std::span<ResidualStreams> rows) const;

private:
    void add_shared(std::span<const float, model_width> input, std::span<float, model_width> mixed) const;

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
