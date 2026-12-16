#include "text_layers.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <utility>

namespace gfx900 {
namespace {

// Trunk layout metadata; block 40 is the excluded MTP layer, so the arrays span 41 entries.
void require_trunk_layout(const GgufFile& weights) {
    if (weights.metadata_string("general.architecture") != "qwen4exp" ||
        weights.metadata_unsigned("qwen4exp.block_count") != 41 ||
        weights.metadata_unsigned("qwen4exp.nextn_predict_layers") != 1 ||
        weights.metadata_unsigned("qwen4exp.full_attention_interval") != 4) {
        throw std::runtime_error("unexpected Qwen4 trunk layout metadata");
    }
    const auto ple_layers = weights.metadata_int32_array("qwen4exp.ple.layers");
    if (!ple_layers || ple_layers->size() != 1 || (*ple_layers)[0] != 1) {
        throw std::runtime_error("unexpected Qwen4 PLE layers metadata");
    }
    const auto ratios = weights.metadata_int32_array("qwen4exp.attention.compress_ratios");
    if (!ratios || ratios->size() != 41) {
        throw std::runtime_error("unexpected Qwen4 compress_ratios metadata");
    }
    for (std::size_t i = 0; i <= 40; ++i) {
        const std::int32_t expected = i % 4 == 3 || i == 40 ? 4 : 0;
        if ((*ratios)[i] != expected) {
            throw std::runtime_error("unexpected Qwen4 compress_ratios metadata");
        }
    }
    const auto recurrent = weights.metadata_bool_array("qwen4exp.attention.recurrent_layers");
    if (!recurrent || recurrent->size() != 41) {
        throw std::runtime_error("unexpected Qwen4 recurrent_layers metadata");
    }
    for (std::size_t i = 0; i <= 40; ++i) {
        const std::uint8_t expected = i % 4 != 3 && i != 40 ? 1 : 0;
        if ((*recurrent)[i] != expected) {
            throw std::runtime_error("unexpected Qwen4 recurrent_layers metadata");
        }
    }
}

std::vector<std::variant<LinearLayer, SparseLayer>> build_layers(const GgufFile& weights,
                                                                 std::size_t top_k_override,
                                                                 std::size_t layer_count) {
    if (layer_count < 3 || layer_count > 40) {
        throw std::runtime_error("unsupported Qwen4 layer count");
    }
    require_trunk_layout(weights);
    std::vector<std::variant<LinearLayer, SparseLayer>> layers;
    layers.reserve(layer_count);
    for (std::size_t i = 0; i < layer_count; ++i) {
        if (i % 4 == 3) {
            layers.emplace_back(std::in_place_type<SparseLayer>, weights, i, top_k_override);
        } else {
            layers.emplace_back(std::in_place_type<LinearLayer>, weights, i);
        }
    }
    return layers;
}

} // namespace

TextLayers::TextLayers(const GgufFile& weights, const GgufFile& ngram_shard)
    : TextLayers(weights, ngram_shard, 0, 3) {}

TextLayers::TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override)
    : TextLayers(weights, ngram_shard, top_k_override, 4) {}

TextLayers::TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override,
                       std::size_t layer_count)
    : embedding_(weights), ngram_(weights, ngram_shard), layers_(build_layers(weights, top_k_override, layer_count)),
      ple_(weights) {}

ResidualStreams TextLayers::step(std::uint32_t token, ResidualStreams* layer1_out) {
    std::array<float, model_width> values;
    embedding_.read(token, values);
    auto residual = initial_residual(values);
    ngram_.gather(ngram_.rows(token, std::span(previous_).last(previous_count_)), values);

    for (std::size_t i = 0; i < layers_.size(); ++i) {
        if (i == 1) {
            ple_.step(values, residual);
        }
        std::visit([&residual](auto& layer) { layer.step(residual); }, layers_[i]);
        if (i == 1 && layer1_out) {
            *layer1_out = residual;
        }
    }

    previous_[0] = previous_[1];
    previous_[1] = token;
    previous_count_ = std::min(previous_count_ + 1, previous_.size());
    return residual;
}

} // namespace gfx900
