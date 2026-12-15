#include "layer0.hpp"

namespace gfx900 {

ResidualStreams Layer0::step(std::span<const float, model_width> embedding) {
    auto residual = initial_residual(embedding);
    std::array<float, model_width> output;

    const auto attn = attn_.mix(residual);
    delta_.step(attn.input, output);
    attn_.combine(residual, output, attn.inject_logits);

    const auto ffn = ffn_.mix(residual);
    moe_.step(ffn.input, output);
    ffn_.combine(residual, output, ffn.inject_logits);
    return residual;
}

} // namespace gfx900
