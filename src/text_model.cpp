#include "text_model.hpp"

#include <stdexcept>

namespace gfx900 {

TextModel::TextModel(const GgufFile& weights, const GgufFile& ngram_shard, HipExperts* hip)
    : layers_(weights, ngram_shard, 0, 40, hip), head_(weights) {
    if (weights.tensor("token_embd.weight").shape[1] != vocab) {
        throw std::runtime_error("token embedding and logit vocabularies differ");
    }
}

void TextModel::step(std::uint32_t token, std::span<float> logits) {
    if (!logits.empty() && logits.size() != vocab) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    const auto residual = layers_.step(token);
    if (!logits.empty()) {
        head_.project(head_.mix(residual), logits);
    }
}

void TextModel::step_image(std::span<const float> projected, std::size_t nx, std::size_t ny,
                           std::span<float> logits) {
    if (!logits.empty() && logits.size() != vocab) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    const auto residual = layers_.step_image(projected, nx, ny);
    if (!logits.empty()) {
        head_.project(head_.mix(residual), logits);
    }
}

} // namespace gfx900
