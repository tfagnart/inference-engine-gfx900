#include "linear_layer.hpp"

#include "model_tensor.hpp"

namespace gfx900 {

LinearLayer::LinearLayer(const GgufFile& weights, std::size_t layer, HipExperts* experts)
    : attn_(weights, recurrent_block(layer) + "hc_attn"),
      ffn_(weights, recurrent_block(layer) + "hc_ffn"),
      delta_(weights, layer), moe_(weights, layer, experts) {}

void LinearLayer::attend(ResidualStreams& residual) {
    std::array<float, model_width> output;

    const auto attn = attn_.mix(residual);
    delta_.step(attn.input, output);
    HyperConnection::combine(residual, output, attn.inject_logits);
}

void LinearLayer::step(ResidualStreams& residual) {
    attend(residual);
    std::array<float, model_width> output;
    const auto ffn = ffn_.mix(residual);
    moe_.step(ffn.input, output);
    HyperConnection::combine(residual, output, ffn.inject_logits);
}

} // namespace gfx900
