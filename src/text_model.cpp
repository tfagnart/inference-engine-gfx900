#include "text_model.hpp"

#include "hip_fast.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace gfx900 {

TextModel::TextModel(const GgufFile& weights, const GgufFile& ngram_shard, HipExperts* hip)
    : layers_(std::in_place, weights, ngram_shard, 0, 40, hip), head_(std::in_place, weights, hip) {
    if (weights.tensor("token_embd.weight").shape[1] != vocab) {
        throw std::runtime_error("token embedding and logit vocabularies differ");
    }
}

TextModel::TextModel(const GgufFile& weights, const GgufFile& ngram_shard, HipFastContext* fast) {
    if (!fast) {
        throw std::invalid_argument("HipFastContext must not be null");
    }
    if (weights.tensor("token_embd.weight").shape[1] != vocab) {
        throw std::runtime_error("token embedding and logit vocabularies differ");
    }
    fast_ = std::make_unique<HipFastState>(*fast, weights, ngram_shard);
}

TextModel::~TextModel() = default;

void TextModel::step(std::uint32_t token, std::span<float> logits) {
    if (fast_) {
        fast_->step(token, logits);
        return;
    }
    if (!logits.empty() && logits.size() != vocab) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    const auto residual = layers_->step(token);
    if (!logits.empty()) {
        head_->project(head_->mix(residual), logits);
    }
}

void TextModel::prefill(std::span<const std::uint32_t> tokens, std::span<float> logits,
                        const std::function<bool()>& alive) {
    if (fast_) {
        fast_->prefill(tokens, logits, alive);
        return;
    }
    if (!logits.empty() && logits.size() != vocab) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    if (tokens.empty()) {
        return;
    }
    constexpr std::size_t chunk_size = 32;
    std::vector<ResidualStreams> scratch(std::min(tokens.size(), chunk_size));
    std::span<ResidualStreams> rows;
    do {
        const auto count = std::min(tokens.size(), scratch.size());
        rows = std::span(scratch).first(count);
        layers_->prefill(tokens.first(count), rows, alive);
        tokens = tokens.subspan(count);
    } while (!tokens.empty());
    if (!logits.empty()) {
        if (alive && !alive()) throw std::runtime_error("prefill cancelled");
        head_->project(head_->mix(rows.back()), logits);
    }
}

void TextModel::step_image(std::span<const float> projected, std::size_t nx, std::size_t ny,
                           std::span<float> logits, const std::function<bool()>& alive) {
    if (fast_) {
        fast_->step_image(projected, nx, ny, logits, alive);
        return;
    }
    if (!logits.empty() && logits.size() != vocab) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    const auto residual = layers_->step_image(projected, nx, ny, alive);
    if (!logits.empty()) {
        head_->project(head_->mix(residual), logits);
    }
}

} // namespace gfx900
