#include "ple.hpp"

#include "cpu_matvec.hpp"
#include "model_math.hpp"
#include "model_tensor.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace gfx900 {
namespace {
constexpr std::uint32_t bf16_type = 30;
}

Ple::Ple(const GgufFile& weights)
    : key_(require_tensor(weights, "blk.1.ple_key.weight", bf16_type, {model_width, width})),
      value_(require_tensor(weights, "blk.1.ple_value.weight", bf16_type, {model_width, model_width})),
      epsilon_(weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f)),
      history_(history_length) {
    if (!std::isfinite(epsilon_) || epsilon_ <= 0.0f) {
        throw std::runtime_error("invalid Qwen4 RMSNorm epsilon");
    }
    if (weights.metadata_unsigned("qwen4exp.ple.conv_kernel") != taps ||
        weights.metadata_unsigned("qwen4exp.ple.ngram_size") != dilation) {
        throw std::runtime_error("unexpected PLE conv_kernel or ngram_size metadata");
    }
    const auto conv_bytes = require_tensor(weights, "blk.1.ple_conv1d.weight", bf16_type,
                                           {taps, width}).bytes;
    for (std::size_t i = 0; i < conv_.size(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, conv_bytes.data() + i * sizeof(bits), sizeof(bits));
        conv_[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
    read_float_tensor(weights, "blk.1.ple_norm_key.weight", {width}, norm_key_);
    read_float_tensor(weights, "blk.1.ple_norm_query.weight", {width}, norm_query_);
    read_float_tensor(weights, "blk.1.ple_norm_conv.weight", {width}, norm_conv_);
}

void Ple::step(std::span<const float, model_width> ngram, ResidualStreams& residual) {
    ResidualStreams key, gated, normalized;
    std::array<float, model_width> value;
    cpu_matvec(key_, ngram, key);
    cpu_matvec(value_, ngram, value);

    const float score_scale = 1.0f / std::sqrt(static_cast<float>(model_width));
    for (std::size_t stream = 0; stream < residual_count; ++stream) {
        const std::size_t base = stream * model_width;
        const float key_scale = rms_scale(std::span(key).subspan(base, model_width), epsilon_);
        const float query_scale = rms_scale(std::span(residual).subspan(base, model_width), epsilon_);
        double sum = 0;
        for (std::size_t i = 0; i < model_width; ++i) {
            const float normalized_key = key[base + i] * key_scale * norm_key_[base + i];
            sum += normalized_key * (residual[base + i] * query_scale * norm_query_[base + i]);
        }
        const float score = static_cast<float>(sum) * score_scale;
        const float sign = score > 0.0f ? 1.0f : (score < 0.0f ? -1.0f : 0.0f);
        const float gate = sigmoid(sign * std::sqrt(std::max(std::abs(score), 1e-6f)));
        for (std::size_t i = 0; i < model_width; ++i) {
            gated[base + i] = value[i] * gate;
        }
        const float conv_scale = rms_scale(std::span(gated).subspan(base, model_width), epsilon_);
        for (std::size_t i = base; i < base + model_width; ++i) {
            normalized[i] = gated[i] * conv_scale * norm_conv_[i];
        }
    }

    // The GGUF stores all four coefficients for one channel contiguously, oldest first.
    ResidualStreams convolved;
    for (std::size_t channel = 0; channel < width; ++channel) {
        const float* kernel = conv_.data() + channel * taps;
        float acc = 0;
        for (std::size_t k = 0; k < taps - 1; ++k) {
            acc = std::fma(kernel[k], history_[(oldest_ + k * dilation) % history_length][channel], acc);
        }
        convolved[channel] = std::fma(kernel[taps - 1], normalized[channel], acc);
    }
    cpu_silu(convolved);
    for (std::size_t channel = 0; channel < width; ++channel) {
        residual[channel] += gated[channel] + convolved[channel];
    }
    history_[oldest_] = normalized;
    oldest_ = (oldest_ + 1) % history_length;
}

} // namespace gfx900
