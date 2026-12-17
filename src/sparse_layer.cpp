#include "sparse_layer.hpp"

#include "model_tensor.hpp"

namespace gfx900 {

SparseLayer::SparseLayer(const GgufFile& weights, std::size_t top_k_override)
    : SparseLayer(weights, 3, top_k_override) {}

SparseLayer::SparseLayer(const GgufFile& weights, std::size_t layer, std::size_t top_k_override,
                         HipExperts* experts)
    : attn_(weights, sparse_block(layer) + "hc_attn"), ffn_(weights, sparse_block(layer) + "hc_ffn"),
      indexer_(weights, layer, top_k_override), attention_(weights, layer), moe_(weights, layer, experts) {}

void SparseLayer::attend(ResidualStreams& residual, const RopePosition* rope_position) {
    std::array<float, model_width> output;

    const auto attn = attn_.mix(residual);
    const auto selected = indexer_.step(attn.input, rope_position);
    attention_.step(attn.input, selected, output, nullptr, rope_position);
    HyperConnection::combine(residual, output, attn.inject_logits);
}

void SparseLayer::step(ResidualStreams& residual, const RopePosition* rope_position) {
    attend(residual, rope_position);
    std::array<float, model_width> output;
    const auto ffn = ffn_.mix(residual);
    moe_.step(ffn.input, output);
    HyperConnection::combine(residual, output, ffn.inject_logits);
}

} // namespace gfx900
