#include "moe.hpp"

#include "cpu_matvec.hpp"
#include "model_math.hpp"
#include "model_tensor.hpp"

#ifdef GFX900_HIP
#include "hip_experts.hpp"
#endif

#include <algorithm>
#include <exception>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gfx900 {
namespace {

constexpr std::size_t expert_count = 256;
constexpr std::size_t expert_width = 512;
// Types vary per layer across the trunk; each role accepts any of them.
constexpr std::array<std::uint32_t, 6> expert_gate_up_types{16, 17, 18, 21, 22, 29};
constexpr std::array<std::uint32_t, 5> expert_down_types{16, 17, 18, 21, 22};

// Registered IQ3_XXS projections may run on the GPU; every other format stays CPU.
void project(const GgufTensor& weights, std::size_t id, std::span<const float> input,
             std::span<float> output, [[maybe_unused]] HipExperts* experts) {
#ifdef GFX900_HIP
    if (experts != nullptr && HipExperts::supports(weights)) {
        experts->matvec(weights, input, output, id);
        return;
    }
#endif
    cpu_matvec(weights, input, output, id);
}

void expert(const GgufTensor& gate, const GgufTensor& up, const GgufTensor& down, std::size_t id,
            std::span<const float, model_width> input, std::span<float, model_width> output,
            HipExperts* experts) {
    std::array<float, expert_width> gated, lifted;
    project(gate, id, input, gated, experts);
    project(up, id, input, lifted, experts);
    cpu_silu(gated);
    for (std::size_t i = 0; i < expert_width; ++i) {
        gated[i] *= lifted[i];
    }
    project(down, id, gated, output, experts);
}

} // namespace

Moe::Moe(const GgufFile& weights, std::size_t layer, [[maybe_unused]] HipExperts* experts)
    : router_(require_tensor(weights, block_prefix(layer) + "ffn_gate_inp.weight", 0, {model_width, expert_count})),
      expert_gate_(require_tensor(weights, block_prefix(layer) + "ffn_gate_exps.weight", expert_gate_up_types,
                                  {model_width, expert_width, expert_count})),
      expert_up_(require_tensor(weights, block_prefix(layer) + "ffn_up_exps.weight", expert_gate_up_types,
                                {model_width, expert_width, expert_count})),
      expert_down_(require_tensor(weights, block_prefix(layer) + "ffn_down_exps.weight", expert_down_types,
                                  {expert_width, model_width, expert_count})),
      shared_router_(require_tensor(weights, block_prefix(layer) + "ffn_gate_inp_shexp.weight", 0, {model_width})),
      shared_gate_(require_tensor(weights, block_prefix(layer) + "ffn_gate_shexp.weight", 8,
                                  {model_width, expert_width})),
      shared_up_(require_tensor(weights, block_prefix(layer) + "ffn_up_shexp.weight", 8, {model_width, expert_width})),
      shared_down_(require_tensor(weights, block_prefix(layer) + "ffn_down_shexp.weight", 8,
                                  {expert_width, model_width})),
      experts_(nullptr) {
    const float scale = weights.metadata_float32("qwen4exp.expert_weights_scale").value_or(1.0f);
    // ggml treats expert_weights_scale 0 as 1, so accept both.
    if (weights.metadata_unsigned("qwen4exp.expert_used_count") != std::tuple_size_v<ExpertIds> ||
        (scale != 0.0f && scale != 1.0f)) {
        throw std::runtime_error("unsupported Qwen4 expert routing parameters");
    }
#ifdef GFX900_HIP
    // Load-time registration only; the step loop never copies weights.
    if (experts != nullptr) {
        for (const auto* tensor : {&expert_gate_, &expert_up_, &expert_down_}) {
            if (HipExperts::supports(*tensor)) {
                experts->register_weights(*tensor);
                experts_ = experts;
            }
        }
    }
#endif
}

ExpertIds Moe::step(std::span<const float, model_width> input, std::span<float, model_width> output) const {
    std::array<float, expert_count> probabilities;
    cpu_matvec(router_, input, probabilities);
    if (!std::ranges::all_of(probabilities, [](float logit) { return std::isfinite(logit); })) {
        throw std::runtime_error("non-finite expert routing logit");
    }
    // Round all router probabilities before selecting and renormalizing the top eight.
    cpu_softmax(probabilities);
    std::array<std::size_t, expert_count> order;
    std::iota(order.begin(), order.end(), 0);
    ExpertIds chosen;
    std::partial_sort_copy(order.begin(), order.end(), chosen.begin(), chosen.end(),
                           [&probabilities](std::size_t a, std::size_t b) {
                               return probabilities[a] == probabilities[b]
                                   ? a < b : probabilities[a] > probabilities[b];
                           });

    // Match ggml_sum_rows and the graph's clamp before F32 division.
    double sum = 0;
    for (const auto id : chosen) {
        sum += probabilities[id];
    }
    const float denominator = std::max(static_cast<float>(sum), 0x1p-14f);

    // input may alias output, so accumulate locally and copy once at the end.
    std::array<float, model_width> result, mixed{};
    const auto accumulate = [&](std::size_t id, const std::array<float, model_width>& values) {
        const float weight = probabilities[id] / denominator;
        for (std::size_t j = 0; j < model_width; ++j) {
            mixed[j] += weight * values[j];
        }
    };
#ifdef _OPENMP
    // Blocks with an uploaded tensor share HIP scratch; only CPU blocks fan out.
    const int threads = std::min(omp_get_max_threads(), 6);
    if (experts_ == nullptr && threads > 1) {
        constexpr std::size_t routed = std::tuple_size_v<ExpertIds>;
        std::array<std::array<float, model_width>, routed> expert_out;
        std::array<std::exception_ptr, routed> failures{};
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (std::size_t k = 0; k < routed; ++k) {
            try {
                expert(expert_gate_, expert_up_, expert_down_, chosen[k], input, expert_out[k], nullptr);
            } catch (...) {
                failures[k] = std::current_exception();
            }
        }
        // Keep the original accumulation order and propagate errors on the caller thread.
        for (std::size_t k = 0; k < routed; ++k) {
            if (failures[k]) std::rethrow_exception(failures[k]);
            accumulate(chosen[k], expert_out[k]);
        }
    } else
#endif
    {
        for (const auto id : chosen) {
            expert(expert_gate_, expert_up_, expert_down_, id, input, result, experts_);
            accumulate(id, result);
        }
    }
    // The shared expert is not IQ3_XXS and never leaves the CPU.
    expert(shared_gate_, shared_up_, shared_down_, 0, input, result, nullptr);
    std::array<float, 1> shared_gate;
    cpu_matvec(shared_router_, input, shared_gate);
    const float weight = sigmoid(shared_gate[0]);
    for (std::size_t i = 0; i < model_width; ++i) {
        mixed[i] += weight * result[i];
    }
    std::ranges::copy(mixed, output.begin());
    return chosen;
}

} // namespace gfx900
