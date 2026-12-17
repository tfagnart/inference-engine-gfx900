#include "delta_net.hpp"

#include "cpu_matvec.hpp"
#include "model_math.hpp"
#include "model_tensor.hpp"

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gfx900 {
namespace {

// Types vary per layer across the trunk; the role accepts any of them.
constexpr std::array<std::uint32_t, 3> qkv_gate_types{12, 13, 23};
constexpr std::array<std::uint32_t, 4> output_types{12, 13, 14, 23};

} // namespace

DeltaNet::DeltaNet(const GgufFile& weights, std::size_t layer)
    : qkv_gate_(require_tensor(weights, recurrent_block(layer) + "attn_qkv_gate.weight", qkv_gate_types,
                               {model_width, channels + value_width})),
      beta_alpha_(require_tensor(weights, recurrent_block(layer) + "ssm_beta_alpha.weight", 30,
                                 {model_width, value_heads * 2})),
      output_(require_tensor(weights, recurrent_block(layer) + "ssm_out.weight", output_types,
                             {value_width, model_width})),
      epsilon_(weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f)),
      state_(value_heads * head_width * head_width) {
    if (!std::isfinite(epsilon_) || epsilon_ <= 0.0f) {
        throw std::runtime_error("invalid Qwen4 RMSNorm epsilon");
    }
    const auto prefix = recurrent_block(layer);
    read_float_tensor(weights, prefix + "ssm_conv1d.weight", {taps, channels}, conv_);
    read_float_tensor(weights, prefix + "ssm_a", {value_heads}, decay_);
    read_float_tensor(weights, prefix + "ssm_dt.bias", {value_heads}, bias_);
    read_float_tensor(weights, prefix + "ssm_norm.weight", {head_width}, norm_);
}

void DeltaNet::step(std::span<const float, model_width> input, std::span<float, model_width> output) {
    std::array<float, channels + value_width> qkv_gate;
    std::array<float, value_heads * 2> beta_alpha;
    cpu_matvec(qkv_gate_, input, qkv_gate);
    cpu_matvec(beta_alpha_, input, beta_alpha);

    std::array<float, channels> qkv;
    // The pinned Zen 3 four-tap kernel rounds each product before summing.
    for (std::size_t i = 0; i < channels; ++i) {
        const float* kernel = conv_.data() + i * taps;
        float value = 0;
        for (std::size_t tap = 0; tap < history_.size(); ++tap) {
            value += history_[(oldest_ + tap) % history_.size()][i] * kernel[tap];
        }
        qkv[i] = qkv_gate[i] * kernel[taps - 1] + value;
    }
    cpu_silu(qkv);
    std::copy_n(qkv_gate.begin(), channels, history_[oldest_].begin());
    oldest_ = (oldest_ + 1) % history_.size();

    const float head_scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    for (std::size_t offset = 0; offset < 2 * qk_width; offset += head_width) {
        const auto head = std::span(qkv).subspan(offset, head_width);
        const float scale = rms_scale(head, epsilon_ / head_width);
        for (float& value : head) {
            value = (value * scale) * head_scale;
        }
    }

    std::array<float, value_width> hidden;
#ifdef _OPENMP
    // Each head owns its state rows and hidden slice.
    const int threads = omp_in_parallel() ? 1 : std::min(omp_get_max_threads(), 6);
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
#endif
    for (std::size_t head = 0; head < value_heads; ++head) {
        const std::size_t qk_offset = (head % qk_heads) * head_width;
        const auto query = std::span(qkv).subspan(qk_offset, head_width);
        const auto key = std::span(qkv).subspan(qk_width + qk_offset, head_width);
        const float* value = qkv.data() + 2 * qk_width + head * head_width;
        const auto result = std::span(hidden).subspan(head * head_width, head_width);
        const float beta = sigmoid(beta_alpha[head]);
        const float alpha = beta_alpha[value_heads + head] + bias_[head];
        const float softplus = alpha > 20.0f ? alpha : std::log1p(std::exp(alpha));
        const float decay = std::exp(decay_[head] * softplus);

        // State is stored by value channel, making each key dot product contiguous.
        for (std::size_t i = 0; i < head_width; ++i) {
            const auto row = std::span(state_).subspan((head * head_width + i) * head_width, head_width);
            for (float& element : row) {
                element *= decay;
            }
            const float delta = (value[i] - cpu_dot(row, key)) * beta;
            for (std::size_t j = 0; j < head_width; ++j) {
                row[j] = std::fma(delta, key[j], row[j]);
            }
            result[i] = cpu_dot(row, query) * head_scale;
        }

        const float scale = rms_scale(result, epsilon_);
        const float* gate = qkv_gate.data() + channels + head * head_width;
        for (std::size_t i = 0; i < head_width; ++i) {
            result[i] = (result[i] * scale * norm_[i]) * sigmoid(gate[i]);
        }
    }
    cpu_matvec(output_, hidden, output);
}

} // namespace gfx900
