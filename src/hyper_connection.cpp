#include "hyper_connection.hpp"

#include "cpu_matvec.hpp"
#include "model_math.hpp"
#include "model_tensor.hpp"
#include "q8_0.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gfx900 {
namespace {

constexpr std::size_t low_rank = 256;
constexpr std::size_t total_width = residual_count * model_width;
constexpr float stream_mean = 1.0f / residual_count;

} // namespace

ResidualStreams initial_residual(std::span<const float, model_width> embedding) {
    ResidualStreams result;
    for (std::size_t stream = 0; stream < residual_count; ++stream) {
        std::ranges::copy(embedding, result.begin() + stream * model_width);
    }
    return result;
}

HyperConnection::HyperConnection(const GgufFile& weights, std::string_view prefix)
    : down_inject_(require_tensor(weights, std::string(prefix) + "_down_inject.weight", q8_0::type,
                                  {total_width, low_rank + residual_count})),
      up_(require_tensor(weights, std::string(prefix) + "_up.weight", q8_0::type, {low_rank, total_width})) {
    read_float_tensor(weights, std::string(prefix) + "_norm.weight", {total_width}, norm_);
    epsilon_ = weights.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f);
    if (!std::isfinite(epsilon_) || epsilon_ <= 0.0f) {
        throw std::runtime_error("invalid Qwen4 RMSNorm epsilon");
    }
}

HyperConnectionMix HyperConnection::mix(const ResidualStreams& residual) const {
    ResidualStreams normalized;
    for (std::size_t start = 0; start < total_width; start += model_width) {
        const float scale = rms_scale(std::span(residual).subspan(start, model_width), epsilon_);
        for (std::size_t i = start; i < start + model_width; ++i) {
            normalized[i] = residual[i] * scale * norm_[i];
        }
    }

    std::array<float, low_rank + residual_count> projected;
    cpu_matvec(down_inject_, normalized, projected);
    std::array<float, low_rank> low;
    for (std::size_t i = 0; i < low.size(); ++i) {
        low[i] = projected[i] * stream_mean;
    }
    cpu_silu(low);
    ResidualStreams gate;
    cpu_matvec(up_, low, gate);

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
