#include "sparse_indexer.hpp"

#include "cpu_matvec.hpp"
#include "model_tensor.hpp"

#include "ggml.h"

#include <numeric>

namespace gfx900 {

SparseIndexer::SparseIndexer(const GgufFile& weights, std::size_t top_k_override)
    : SparseIndexer(weights, 3, top_k_override) {}

SparseIndexer::SparseIndexer(const GgufFile& weights, std::size_t layer, std::size_t top_k_override)
    : key_(require_tensor(weights, sparse_block(layer) + "indexer.k_proj.weight", 30, {model_width, width})),
      query_(require_tensor(weights, sparse_block(layer) + "indexer.q_proj.weight", 30, {model_width, heads * width})),
      rope_(weights),
      epsilon_(weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f)) {
    const auto model_budget = weights.metadata_unsigned("qwen4exp.attention.indexer.top_k");
    const auto budget = top_k_override == 0 ? model_budget.value_or(0) : top_k_override;
    if (weights.metadata_unsigned("qwen4exp.attention.indexer.head_count") != heads ||
        weights.metadata_unsigned("qwen4exp.attention.indexer.key_length") != width ||
        !std::isfinite(epsilon_) || epsilon_ <= 0.0f ||
        model_budget != 2048 || budget == 0 || budget > *model_budget || budget % pool_size != 0) {
        throw std::runtime_error("unsupported Qwen4 sparse indexer parameters");
    }
    pool_budget_ = budget / pool_size;
    selected_.reserve(budget + pool_size - 1);
    const auto prefix = sparse_block(layer);
    read_float_tensor(weights, prefix + "indexer.k_norm.weight", {width}, key_norm_);
    read_float_tensor(weights, prefix + "indexer.q_norm.weight", {width}, query_norm_);
}

std::span<const std::size_t> SparseIndexer::step(std::span<const float, model_width> input,
                                                const RopePosition* rope_position) {
    std::array<float, width> raw;
    cpu_matvec(key_, input, raw);
    std::array<std::uint16_t, width> current;
    ggml_fp32_to_fp16_row(raw.data(), current.data(), width);

    const std::size_t tail_size = (position_ + 1) % pool_size;
    const bool completes_pool = tail_size == 0;
    std::array<std::uint16_t, width> new_pool;
    if (completes_pool) {
        ggml_fp16_to_fp32_row(tail_[0].data(), raw.data(), width);
        for (std::size_t i = 0; i < width; ++i) {
            raw[i] = (raw[i] + ggml_fp16_to_fp32(tail_[1][i]) +
                      ggml_fp16_to_fp32(tail_[2][i]) + ggml_fp16_to_fp32(current[i])) / pool_size;
        }
        // Pool member coords may differ from this token's; the pool key uses the first member's,
        // falling back to its text position when it was given without coords.
        if (first_pool_position_) {
            rope_.normalize(raw, key_norm_, epsilon_, *first_pool_position_);
        } else {
            rope_.normalize(raw, key_norm_, epsilon_, position_ + 1 - pool_size);
        }
        ggml_fp32_to_fp16_row(raw.data(), new_pool.data(), width);
    }

    const std::size_t pools = pooled_.size() + completes_pool;
    if (pools <= pool_budget_) {
        selected_.resize(position_ + 1);
        std::iota(selected_.begin(), selected_.end(), std::size_t{0});
    } else {
        std::array<float, heads * width> query;
        cpu_matvec(query_, input, query);
        if (rope_position) {
            rope_.normalize(query, query_norm_, epsilon_, *rope_position);
        } else {
            rope_.normalize(query, query_norm_, epsilon_, position_);
        }
        const float weight = 1.0f / std::sqrt(static_cast<float>(width));
        scores_.resize(pools);
        std::array<float, width> key;
        for (std::size_t pool = 0; pool < pools; ++pool) {
            const auto& row = pool < pooled_.size() ? pooled_[pool] : new_pool;
            ggml_fp16_to_fp32_row(row.data(), key.data(), width);
            float score = 0.0f;
            for (std::size_t offset = 0; offset < query.size(); offset += width) {
                score = std::fma(std::max(cpu_dot(std::span(query).subspan(offset, width), key), 0.0f),
                                 weight, score);
            }
            if (!std::isfinite(score)) {
                throw std::runtime_error("non-finite Qwen4 indexer score");
            }
            scores_[pool] = {score, pool};
        }
        const auto middle = scores_.begin() + pool_budget_;
        std::partial_sort(scores_.begin(), middle, scores_.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(scores_.begin(), middle, [](const auto& a, const auto& b) { return a.second < b.second; });
        selected_.clear();
        for (auto item = scores_.begin(); item != middle; ++item) {
            for (std::size_t offset = 0; offset < pool_size; ++offset) {
                selected_.push_back(item->second * pool_size + offset);
            }
        }
        for (std::size_t i = pools * pool_size; i <= position_; ++i) {
            selected_.push_back(i);
        }
    }
    if (completes_pool) {
        pooled_.push_back(new_pool);
    } else {
        tail_[tail_size - 1] = current;
    }
    if (tail_size == 1) {
        first_pool_position_ = rope_position ? std::optional<RopePosition>{*rope_position} : std::nullopt;
    }
    ++position_;
    return selected_;
}

} // namespace gfx900
