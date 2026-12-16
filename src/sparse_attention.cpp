#include "sparse_attention.hpp"

#include "cpu_matvec.hpp"
#include "model_tensor.hpp"

#include "ggml-cpu.h"

#include <limits>

// The pinned ggml CPU build exports the softmax used for attention probabilities.
extern "C" double ggml_vec_soft_max_f32(int n, float* output, const float* input, float max);

namespace gfx900 {
namespace {

// Types vary per layer across the trunk; each role accepts any of them.
constexpr std::array<std::uint32_t, 3> query_types{12, 13, 23};
constexpr std::array<std::uint32_t, 3> output_types{12, 13, 14};

} // namespace

SparseAttention::SparseAttention(const GgufFile& weights) : SparseAttention(weights, 3) {}

SparseAttention::SparseAttention(const GgufFile& weights, std::size_t layer)
    : query_(require_tensor(weights, sparse_block(layer) + "attn_q.weight", query_types,
                            {model_width, 2 * query_width})),
      key_(require_tensor(weights, sparse_block(layer) + "attn_k.weight", 30, {model_width, kv_width})),
      value_(require_tensor(weights, sparse_block(layer) + "attn_v.weight", 30, {model_width, kv_width})),
      output_(require_tensor(weights, sparse_block(layer) + "attn_output.weight", output_types,
                             {query_width, model_width})),
      rope_(weights),
      epsilon_(weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f)) {
    const auto& half = *ggml_get_type_traits_cpu(GGML_TYPE_F16);
    if (weights.metadata_unsigned("qwen4exp.attention.head_count") != query_width / head_width ||
        weights.metadata_unsigned("qwen4exp.attention.head_count_kv") != kv_width / head_width ||
        !std::isfinite(epsilon_) || epsilon_ <= 0.0f ||
        half.vec_dot_type != GGML_TYPE_F32 || !half.vec_dot) {
        throw std::runtime_error("unsupported Qwen4 attention parameters");
    }
    const auto prefix = sparse_block(layer);
    read_float_tensor(weights, prefix + "attn_q_norm.weight", {head_width}, query_norm_);
    read_float_tensor(weights, prefix + "attn_k_norm.weight", {head_width}, key_norm_);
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
    constexpr std::size_t reduction_group = 32;
    // Mirror the reference's masked row: pack occupied 32-position groups at lane pos % 32, so the
    // reused softmax and F16 dot kernels reduce over identical groups; empty groups are bit-neutral.
    packed_lane_.resize(selected.size());
    std::size_t packed_len = 0;
    for (std::size_t i = 0; i < selected.size(); ++i) {
        if (i == 0 || selected[i] / reduction_group != selected[i - 1] / reduction_group) {
            packed_len += reduction_group;
        }
        packed_lane_[i] = packed_len - reduction_group + selected[i] % reduction_group;
    }
    if (packed_len > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Qwen4 attention selection exceeds the CPU kernel limit");
    }
    const auto packed_width = static_cast<int>(packed_len);
    packed_probs_.resize(packed_len);
    packed_v_.resize(packed_len);

    for (std::size_t offset = 0; offset < query_width; offset += head_width) {
        const std::size_t kv_offset = (offset / query_group_width) * head_width;
        std::fill(packed_probs_.begin(), packed_probs_.end(), -std::numeric_limits<float>::infinity());
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto& kv = selected[i] == position ? current : cache_[selected[i]];
            auto& logit = packed_probs_[packed_lane_[i]];
            half_dot(head_width, &logit, 0, kv.key.data() + kv_offset, 0, query.data() + offset, 0, 1);
            logit *= scale;
        }
        const float max_logit = *std::ranges::max_element(packed_probs_);
        const double total = ggml_vec_soft_max_f32(packed_width, packed_probs_.data(), packed_probs_.data(),
                                                  max_logit);
        const float inverse_total = static_cast<float>(1.0 / total);
        for (float& probability : packed_probs_) {
            probability *= inverse_total;
        }
        std::fill(packed_v_.begin(), packed_v_.end(), std::uint16_t{0});
        for (std::size_t channel = 0; channel < head_width; ++channel) {
            for (std::size_t i = 0; i < selected.size(); ++i) {
                const auto& kv = selected[i] == position ? current : cache_[selected[i]];
                packed_v_[packed_lane_[i]] = kv.value[kv_offset + channel];
            }
            half_dot(packed_width, &context[offset + channel], 0, packed_v_.data(), 0, packed_probs_.data(), 0, 1);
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
