#include "text_layers.hpp"

#include <algorithm>

namespace gfx900 {

TextLayers::TextLayers(const GgufFile& weights, const GgufFile& ngram_shard)
    : embedding_(weights), ngram_(weights, ngram_shard), first_(weights, 0), ple_(weights),
      second_(weights, 1), third_(weights, 2) {}

TextLayers::TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override)
    : TextLayers(weights, ngram_shard) {
    fourth_.emplace(weights, top_k_override);
}

ResidualStreams TextLayers::step(std::uint32_t token, ResidualStreams* layer1_out) {
    std::array<float, model_width> values;
    embedding_.read(token, values);
    auto residual = initial_residual(values);
    ngram_.gather(ngram_.rows(token, std::span(previous_).last(previous_count_)), values);

    first_.step(residual);
    ple_.step(values, residual);
    second_.step(residual);
    if (layer1_out) {
        *layer1_out = residual;
    }
    third_.step(residual);
    if (fourth_) {
        fourth_->step(residual);
    }

    previous_[0] = previous_[1];
    previous_[1] = token;
    previous_count_ = std::min(previous_count_ + 1, previous_.size());
    return residual;
}

} // namespace gfx900
