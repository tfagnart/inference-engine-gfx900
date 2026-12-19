#include "text_layers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace gfx900 {
namespace {

// The merged-image token hashed for every image row; validated against weights metadata.
constexpr std::uint32_t image_token = 248056;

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
                                                                 std::size_t layer_count,
                                                                 HipExperts* experts) {
    if (layer_count < 3 || layer_count > 40) {
        throw std::runtime_error("unsupported Qwen4 layer count");
    }
    require_trunk_layout(weights);
    std::vector<std::variant<LinearLayer, SparseLayer>> layers;
    layers.reserve(layer_count);
    for (std::size_t i = 0; i < layer_count; ++i) {
        if (i % 4 == 3) {
            layers.emplace_back(std::in_place_type<SparseLayer>, weights, i, top_k_override, experts);
        } else {
            layers.emplace_back(std::in_place_type<LinearLayer>, weights, i, experts);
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
                       std::size_t layer_count, HipExperts* experts)
    : embedding_(weights), ngram_(weights, ngram_shard),
      layers_(build_layers(weights, top_k_override, layer_count, experts)), ple_(weights),
      image_token_id_(weights.metadata_unsigned("qwen4exp.ple.image_token_id").value_or(0)) {}

void TextLayers::run_layer(std::size_t index, ResidualStreams& residual, const RopePosition* rope_position) {
    std::visit([&residual, rope_position](auto& layer) {
        if constexpr (std::is_same_v<std::decay_t<decltype(layer)>, SparseLayer>) {
            layer.step(residual, rope_position);
        } else {
            layer.step(residual);
        }
    }, layers_[index]);
}

std::optional<RopePosition> TextLayers::compact_rope(std::size_t position) const {
    if (!multimodal_) {
        return std::nullopt;
    }
    if (!std::in_range<std::int32_t>(position)) {
        throw std::out_of_range("compact text position exceeds int32");
    }
    const auto p = static_cast<std::int32_t>(position);
    return RopePosition{p, p, p, 0};
}

void TextLayers::remember(std::uint32_t token) {
    previous_[0] = previous_[1];
    previous_[1] = token;
    previous_count_ = std::min(previous_count_ + 1, previous_.size());
}

ResidualStreams TextLayers::advance(std::span<const float, model_width> input, std::uint32_t token,
                                   const RopePosition* rope_position, ResidualStreams* layer1_out) {
    std::array<float, model_width> values;
    ngram_.gather(ngram_.rows(token, std::span(previous_).last(previous_count_)), values);
    auto residual = initial_residual(input);

    for (std::size_t i = 0; i < layers_.size(); ++i) {
        if (i == 1) {
            ple_.step(values, residual);
        }
        run_layer(i, residual, rope_position);
        if (i == 1 && layer1_out) {
            *layer1_out = residual;
        }
    }

    remember(token);
    return residual;
}

ResidualStreams TextLayers::step(std::uint32_t token, ResidualStreams* layer1_out) {
    const auto rope = compact_rope(position_);
    std::array<float, model_width> values;
    embedding_.read(token, values);
    const auto residual = advance(values, token, rope ? &*rope : nullptr, layer1_out);
    ++position_;
    return residual;
}

void TextLayers::prefill(std::span<const std::uint32_t> tokens, std::span<ResidualStreams> rows,
                         const std::function<bool()>& alive) {
    if (tokens.size() != rows.size()) {
        throw std::invalid_argument("prefill token and row counts must match");
    }
    if (tokens.empty()) {
        return;
    }
    const std::size_t count = tokens.size();
    constexpr std::size_t int32_max = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (multimodal_ && (position_ > int32_max || count - 1 > int32_max - position_)) {
        throw std::out_of_range("compact text position exceeds int32");
    }

    const auto cancelled = [&]() {
        if (alive && !alive()) throw std::runtime_error("prefill cancelled");
    };

    // Validate text IDs before advancing the sequence; the output rows double as embedding scratch.
    for (std::size_t i = 0; i < count; ++i) {
        cancelled();
        embedding_.read(tokens[i], std::span<float, model_width>(rows[i].data(), model_width));
        rows[i] = initial_residual(std::span<const float, model_width>(rows[i].data(), model_width));
    }

    std::array<float, model_width> ngram_values;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        std::visit([&](auto& layer) {
            const bool grouped = count > 1 && layer.groups_prefill();
            for (std::size_t i = 0; i < count; ++i) {
                cancelled();
                if (index == 1) {
                    ngram_.gather(ngram_.rows(tokens[i], std::span(previous_).last(previous_count_)), ngram_values);
                    ple_.step(ngram_values, rows[i]);
                    remember(tokens[i]);
                }
                if constexpr (std::is_same_v<std::decay_t<decltype(layer)>, SparseLayer>) {
                    const auto rope = compact_rope(position_ + i);
                    if (grouped) layer.attend(rows[i], rope ? &*rope : nullptr);
                    else layer.step(rows[i], rope ? &*rope : nullptr);
                } else {
                    if (grouped) layer.attend(rows[i]);
                    else layer.step(rows[i]);
                }
            }
            if (grouped) {
                cancelled();
                layer.prefill_ffn(rows);
            }
        }, layers_[index]);
    }
    position_ += count;
}

ResidualStreams TextLayers::step_image(std::span<const float> projected, std::size_t nx, std::size_t ny,
                                       const std::function<bool()>& alive) {
    if (image_token_id_ != image_token) {
        throw std::runtime_error("unexpected Qwen4 PLE image token metadata");
    }
    if (nx == 0 || ny == 0) {
        throw std::invalid_argument("image grid must be positive");
    }
    if (projected.size() % model_width != 0) {
        throw std::invalid_argument("projected rows must be model_width wide");
    }
    const std::size_t rows = projected.size() / model_width;
    if (nx > rows / ny || nx * ny != rows) {
        throw std::invalid_argument("projected row count must equal nx * ny");
    }
    if (std::ranges::any_of(projected, [](float value) { return !std::isfinite(value); })) {
        throw std::invalid_argument("projected image rows must be finite");
    }
    constexpr std::size_t int32_max = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t base = position_;
    const std::size_t span = std::max(nx, ny);
    if (base > int32_max || span > int32_max - base) {
        throw std::invalid_argument("compact image positions exceed int32");
    }

    ResidualStreams residual{};
    for (std::size_t i = 0; i < rows; ++i) {
        if (alive && !alive()) throw std::runtime_error("prefill cancelled");
        const RopePosition rope{static_cast<std::int32_t>(base), static_cast<std::int32_t>(base + i / nx),
                                static_cast<std::int32_t>(base + i % nx), 0};
        residual = advance(std::span<const float, model_width>(projected.data() + i * model_width, model_width),
                           image_token, &rope, nullptr);
    }
    position_ = base + span;
    multimodal_ = true;
    return residual;
}

} // namespace gfx900
