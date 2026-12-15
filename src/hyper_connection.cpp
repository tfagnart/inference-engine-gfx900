#include "hyper_connection.hpp"

#include "q8_0.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gfx900 {
namespace {

constexpr std::size_t low_rank = 256;
constexpr std::size_t total_width = residual_count * model_width;
constexpr float stream_mean = 1.0f / residual_count;

float sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

std::span<const std::byte> require_tensor(const GgufFile& weights, const std::string& name, std::uint32_t type,
                                          const std::vector<std::uint64_t>& shape) {
    const auto& tensor = weights.tensor(name);
    if (tensor.type != type || tensor.shape != shape) {
        throw std::runtime_error("unexpected hyper-connection tensor type or shape: " + name);
    }
    return tensor.bytes;
}

struct ActivationBlock {
    float scale;
    std::array<std::int8_t, q8_0::elements> values;
};

// Keep the Q8_0 activation rounding and FP16 scales used by the x86 ggml matmul.
template<std::size_t Width>
void project(std::span<const std::byte> weights, const std::array<float, Width>& input,
             std::span<float> output) {
    static_assert(Width % q8_0::elements == 0);
    std::array<ActivationBlock, Width / q8_0::elements> blocks{};
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        auto& quant = blocks[block];
        const auto values = std::span(input).subspan(block * q8_0::elements, q8_0::elements);
        float max_abs = 0;
        for (const float value : values) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("non-finite hyper-connection activation");
            }
            max_abs = std::max(max_abs, std::abs(value));
        }
        quant.scale = static_cast<float>(static_cast<_Float16>(max_abs / 127.0f));
        if (!std::isfinite(quant.scale)) {
            throw std::runtime_error("hyper-connection activation exceeds Q8_0 scale range");
        }
        if (quant.scale == 0.0f) {
            continue;
        }
        const float multiplier = 127.0f / max_abs;
        for (std::size_t i = 0; i < values.size(); ++i) {
            quant.values[i] = static_cast<std::int8_t>(std::nearbyint(values[i] * multiplier));
        }
    }
    const std::byte* weight = weights.data();
    for (float& value : output) {
        float sum = 0;
        for (const auto& quant : blocks) {
            int dot = 0;
            for (std::size_t i = 0; i < q8_0::elements; ++i) {
                dot += q8_0::value(weight, i) * quant.values[i];
            }
            sum += dot * (q8_0::scale(weight) * quant.scale);
            weight += q8_0::block_bytes;
        }
        value = sum;
    }
}

} // namespace

ResidualStreams initial_residual(std::span<const float, model_width> embedding) {
    ResidualStreams result;
    for (std::size_t stream = 0; stream < residual_count; ++stream) {
        std::ranges::copy(embedding, result.begin() + stream * model_width);
    }
    return result;
}

HyperConnection::HyperConnection(const GgufFile& weights, std::string_view prefix) {
    const std::string name(prefix);
    const auto norm = require_tensor(weights, name + "_norm.weight", 0, {total_width});
    down_inject_ = require_tensor(weights, name + "_down_inject.weight", q8_0::type,
                                  {total_width, low_rank + residual_count});
    up_ = require_tensor(weights, name + "_up.weight", q8_0::type, {low_rank, total_width});
    epsilon_ = weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f);
    if (!std::isfinite(epsilon_) || epsilon_ <= 0.0f) {
        throw std::runtime_error("invalid Qwen4 RMSNorm epsilon");
    }
    std::memcpy(norm_.data(), norm.data(), norm.size());
}

HyperConnectionMix HyperConnection::mix(const ResidualStreams& residual) const {
    ResidualStreams normalized;
    for (std::size_t start = 0; start < total_width; start += model_width) {
        double sum_squares = 0;
        for (std::size_t i = start; i < start + model_width; ++i) {
            sum_squares += residual[i] * residual[i];
        }
        const float mean = static_cast<float>(sum_squares / model_width);
        const float scale = 1.0f / std::sqrt(mean + epsilon_);
        for (std::size_t i = start; i < start + model_width; ++i) {
            normalized[i] = residual[i] * scale * norm_[i];
        }
    }

    std::array<float, low_rank + residual_count> projected;
    project(down_inject_, normalized, projected);
    std::array<float, low_rank> low;
    for (std::size_t i = 0; i < low.size(); ++i) {
        const float x = projected[i] * stream_mean;
        low[i] = x * sigmoid(x);
    }
    ResidualStreams gate;
    project(up_, low, gate);

    HyperConnectionMix result{};
    for (std::size_t i = 0; i < total_width; ++i) {
        result.input[i % model_width] += normalized[i] * sigmoid(gate[i]);
    }
    for (float& value : result.input) {
        value *= stream_mean;
    }
    for (std::size_t stream = 0; stream < residual_count; ++stream) {
        result.inject_logits[stream] = projected[low_rank + stream] * stream_mean;
    }
    return result;
}

void HyperConnection::combine(ResidualStreams& residual, std::span<const float, model_width> output,
                              std::span<const float, residual_count> inject_logits) {
    for (std::size_t stream = 0; stream < residual_count; ++stream) {
        const float scale = 2.0f * sigmoid(inject_logits[stream]);
        for (std::size_t i = 0; i < model_width; ++i) {
            residual[stream * model_width + i] += output[i] * scale;
        }
    }
}

} // namespace gfx900
