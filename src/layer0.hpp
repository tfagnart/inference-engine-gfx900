#pragma once

#include "delta_net.hpp"
#include "moe.hpp"

namespace gfx900 {

// One instance per contiguous sequence. The GGUF must outlive the layer.
class Layer0 {
public:
    explicit Layer0(const GgufFile& weights)
        : attn_(weights, "blk.0.hc_attn"), ffn_(weights, "blk.0.hc_ffn"), delta_(weights), moe_(weights) {}

    ResidualStreams step(std::span<const float, model_width> embedding);

private:
    HyperConnection attn_, ffn_;
    DeltaNet delta_;
    Moe moe_;
};

} // namespace gfx900
