#pragma once

#include "delta_net.hpp"
#include "moe.hpp"

namespace gfx900 {

// One instance per layer and contiguous sequence. The GGUF must outlive the layer.
class LinearLayer {
public:
    LinearLayer(const GgufFile& weights, std::size_t layer);

    void step(ResidualStreams& residual);

private:
    HyperConnection attn_, ffn_;
    DeltaNet delta_;
    Moe moe_;
};

} // namespace gfx900
