#pragma once

#include "delta_net.hpp"
#include "moe.hpp"

namespace gfx900 {

// One instance per layer and contiguous sequence. The GGUF must outlive the layer.
// experts may be null (CPU) or outlive the layer, as documented in HipExperts.
class LinearLayer {
public:
    LinearLayer(const GgufFile& weights, std::size_t layer, HipExperts* experts = nullptr);

    void step(ResidualStreams& residual);
    void attend(ResidualStreams& residual);
    bool groups_prefill() const noexcept { return moe_.groups_prefill(); }
    void prefill_ffn(std::span<ResidualStreams> rows) const { moe_.prefill(ffn_, rows); }

private:
    HyperConnection attn_, ffn_;
    DeltaNet delta_;
    Moe moe_;
};

} // namespace gfx900
