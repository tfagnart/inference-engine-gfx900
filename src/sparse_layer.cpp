#include "sparse_layer.hpp"

namespace gfx900 {

SparseLayer::SparseLayer(const GgufFile& weights, std::size_t top_k_override)
    : attn_(weights, "blk.3.hc_attn"), ffn_(weights, "blk.3.hc_ffn"), indexer_(weights, top_k_override),
      attention_(weights), moe_(weights, 3) {}

void SparseLayer::step(ResidualStreams& residual) {
    std::array<float, model_width> output;

    const auto attn = attn_.mix(residual);
    const auto selected = indexer_.step(attn.input);
    attention_.step(attn.input, selected, output);
    HyperConnection::combine(residual, output, attn.inject_logits);

    const auto ffn = ffn_.mix(residual);
    moe_.step(ffn.input, output);
    HyperConnection::combine(residual, output, ffn.inject_logits);
}

} // namespace gfx900
