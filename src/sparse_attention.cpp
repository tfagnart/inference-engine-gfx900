#include "sparse_attention.hpp"

#include "cpu_matvec.hpp"
#include "model_tensor.hpp"

#include "ggml-cpu.h"

namespace gfx900 {

SparseAttention::SparseAttention(const GgufFile& weights)
    : query_(require_tensor(weights, "blk.3.attn_q.weight", 23, {model_width, 2 * query_width})),
      key_(require_tensor(weights, "blk.3.attn_k.weight", 30, {model_width, kv_width})),
      value_(require_tensor(weights, "blk.3.attn_v.weight", 30, {model_width, kv_width})),
      output_(require_tensor(weights, "blk.3.attn_output.weight", 13, {query_width, model_width})),
      rope_(weights),
      epsilon_(weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f)) {
    const auto& half = *ggml_get_type_traits_cpu(GGML_TYPE_F16);
    if (weights.metadata_unsigned("qwen4exp.attention.head_count") != query_width / head_width ||
        weights.metadata_unsigned("qwen4exp.attention.head_count_kv") != kv_width / head_width ||
        !std::isfinite(epsilon_) || epsilon_ <= 0.0f ||
        half.vec_dot_type != GGML_TYPE_F32 || !half.vec_dot) {
        throw std::runtime_error("unsupported Qwen4 attention parameters");
    }
    read_float_tensor(weights, "blk.3.attn_q_norm.weight", {head_width}, query_norm_);
    read_float_tensor(weights, "blk.3.attn_k_norm.weight", {head_width}, key_norm_);
}

void SparseAttention::step(std::span<const float, model_width> input, std::span<const std::size_t> selected,
                           std::span<float, model_width> output, std::array<float, query_width>* pre_gate) {
    const auto position = cache_.size();
    if (selected.empty() || !std::ranges::is_sorted(selected) ||
        std::ranges::adjacent_find(selected) != selected.end() || selected.back() > position) {
        throw std::runtime_error("invalid Qwen4 attention selection");
    }
    std::array<float, 2 * query_width> query_gate;
    std::array<float, query_width> query, context{};
    std::array<float, kv_width> key, value;
    cpu_matvec(query_, input, query_gate);
    cpu_matvec(key_, input, key);
    cpu_matvec(value_, input, value);

    for (std::size_t offset = 0; offset < query_width; offset += head_width) {
        std::copy_n(query_gate.begin() + 2 * offset, head_width, query.begin() + offset);
    }
    rope_.normalize(query, query_norm_, epsilon_, position);
    rope_.normalize(key, key_norm_, epsilon_, position);
    Kv current;
    ggml_fp32_to_fp16_row(key.data(), current.key.data(), kv_width);
    ggml_fp32_to_fp16_row(value.data(), current.value.data(), kv_width);

    const auto half_dot = ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    constexpr std::size_t query_group_width = query_width / kv_width * head_width;
    logits_.resize(selected.size());
    for (std::size_t offset = 0; offset < query_width; offset += head_width) {
        const std::size_t kv_offset = (offset / query_group_width) * head_width;
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto& kv = selected[i] == position ? current : cache_[selected[i]];
            half_dot(head_width, &logits_[i], 0, kv.key.data() + kv_offset, 0, query.data() + offset, 0, 1);
            logits_[i] *= scale;
        }
        const float max_logit = *std::ranges::max_element(logits_);
        double total = 0.0;
        for (float& logit : logits_) {
            logit = std::exp(logit - max_logit);
            total += logit;
        }
        const float inverse_total = 1.0f / static_cast<float>(total);
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto& kv = selected[i] == position ? current : cache_[selected[i]];
            const float probability = logits_[i] * inverse_total;
            for (std::size_t channel = 0; channel < head_width; ++channel) {
                context[offset + channel] = std::fma(probability, ggml_fp16_to_fp32(kv.value[kv_offset + channel]),
                                                     context[offset + channel]);
            }
        }
    }
    if (pre_gate) {
        *pre_gate = context;
    }
    for (std::size_t offset = 0; offset < query_width; offset += head_width) {
        for (std::size_t channel = 0; channel < head_width; ++channel) {
            context[offset + channel] *= sigmoid(query_gate[2 * offset + head_width + channel]);
        }
    }
    cpu_matvec(output_, context, output);
    cache_.push_back(current);
}

} // namespace gfx900
