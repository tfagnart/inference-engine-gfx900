#include "moe.hpp"

#include "cpu_matvec.hpp"
#include "model_math.hpp"
#include "model_tensor.hpp"
// The grouped projections call HipExperts methods, so the class must be complete here. The
// header is HIP-free; without GFX900_HIP its methods are throwing stubs and experts_ stays
// null, so this path is dead code that still has to compile and link.
#include "hip_experts.hpp"

#include <algorithm>
#include <exception>
#include <numeric>
#include <utility>
#include <vector>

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

#ifdef GFX900_HIP
[[maybe_unused]] bool runs_on_hip(const GgufTensor& weights, HipExperts* experts) {
    return experts != nullptr && HipExperts::supports(weights);
}
#else
[[maybe_unused]] bool runs_on_hip(const GgufTensor&, HipExperts*) {
    return false;
}
#endif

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

// Top-8 routing shared by step and prefill so both keep identical ids, ties and weights.
struct Route {
    ExpertIds chosen{};
    std::array<float, std::tuple_size_v<ExpertIds>> weights{};
};

Route route(const GgufTensor& router, std::span<const float, model_width> input) {
    std::array<float, expert_count> probabilities;
    cpu_matvec(router, input, probabilities);
    if (!std::ranges::all_of(probabilities, [](float logit) { return std::isfinite(logit); })) {
        throw std::runtime_error("non-finite expert routing logit");
    }
    // Round all router probabilities before selecting and renormalizing the top eight.
    cpu_softmax(probabilities);
    std::array<std::size_t, expert_count> order;
    std::iota(order.begin(), order.end(), 0);
    Route out;
    std::partial_sort_copy(order.begin(), order.end(), out.chosen.begin(), out.chosen.end(),
                           [&probabilities](std::size_t a, std::size_t b) {
                               return probabilities[a] == probabilities[b]
                                   ? a < b : probabilities[a] > probabilities[b];
                           });

    // Match ggml_sum_rows and the graph's clamp before F32 division.
    double sum = 0;
    for (const auto id : out.chosen) {
        sum += probabilities[id];
    }
    const float denominator = std::max(static_cast<float>(sum), 0x1p-14f);
    for (std::size_t k = 0; k < out.chosen.size(); ++k) {
        out.weights[k] = probabilities[out.chosen[k]] / denominator;
    }
    return out;
}

void add_scaled(std::span<float, model_width> mixed, std::span<const float, model_width> values, float weight) {
    for (std::size_t i = 0; i < model_width; ++i) {
        mixed[i] += weight * values[i];
    }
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
    const Route routing = route(router_, input);

    // input may alias output, so accumulate locally and copy once at the end.
    std::array<float, model_width> mixed{};
#ifdef _OPENMP
    // Blocks with an uploaded tensor share HIP scratch; only CPU projections fan out.
    const int threads = std::min(omp_get_max_threads(), 6);
    if (experts_ == nullptr && threads > 1) {
        constexpr std::size_t routed = std::tuple_size_v<ExpertIds>;
        std::array<std::array<float, model_width>, routed> expert_out;
        std::array<std::exception_ptr, routed> failures{};
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (std::size_t k = 0; k < routed; ++k) {
            try {
                expert(expert_gate_, expert_up_, expert_down_, routing.chosen[k], input, expert_out[k], nullptr);
            } catch (...) {
                failures[k] = std::current_exception();
            }
        }
        // Keep the original accumulation order and propagate errors on the caller thread.
        for (std::size_t k = 0; k < routed; ++k) {
            if (failures[k]) std::rethrow_exception(failures[k]);
            add_scaled(mixed, expert_out[k], routing.weights[k]);
        }
    } else if (experts_ != nullptr && threads > 1) {
        // Mixed blocks: HIP calls stay on the caller thread (shared scratch), but CPU
        // projections fan out; split into a gate/up phase and a down phase to allow it.
        constexpr std::size_t routed = std::tuple_size_v<ExpertIds>;
        const bool gate_hip = runs_on_hip(expert_gate_, experts_);
        const bool up_hip = runs_on_hip(expert_up_, experts_);
        const bool down_hip = runs_on_hip(expert_down_, experts_);

        std::array<float, routed * expert_width> gated{};
        if (gate_hip && up_hip) {
            // Both IQ3_XXS: one grouped launch each for gate and up over the 8 routed experts,
            // sharing the single input; the silu+multiply arithmetic is unchanged.
            std::array<float, routed * expert_width> gate_buf{}, up_buf{};
            experts_->matvec_shared(expert_gate_, input, gate_buf, routing.chosen);
            experts_->matvec_shared(expert_up_, input, up_buf, routing.chosen);
            for (std::size_t k = 0; k < routed; ++k) {
                cpu_silu(std::span<float>(gate_buf).subspan(k * expert_width, expert_width));
                for (std::size_t i = 0; i < expert_width; ++i) {
                    gated[k * expert_width + i] = gate_buf[k * expert_width + i] * up_buf[k * expert_width + i];
                }
            }
        } else if (gate_hip || up_hip) {
            // Only one of gate/up is on the GPU: keep the correct sequential projection path.
            std::array<float, expert_width> lifted;
            for (std::size_t k = 0; k < routed; ++k) {
                const auto gated_k = std::span<float>(gated).subspan(k * expert_width, expert_width);
                project(expert_gate_, routing.chosen[k], input, gated_k, experts_);
                project(expert_up_, routing.chosen[k], input, lifted, experts_);
                cpu_silu(gated_k);
                for (std::size_t i = 0; i < expert_width; ++i) {
                    gated_k[i] *= lifted[i];
                }
            }
        } else {
            std::array<std::exception_ptr, routed> failures{};
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (std::size_t k = 0; k < routed; ++k) {
                try {
                    std::array<float, expert_width> lifted;
                    const auto gated_k = std::span<float>(gated).subspan(k * expert_width, expert_width);
                    project(expert_gate_, routing.chosen[k], input, gated_k, nullptr);
                    project(expert_up_, routing.chosen[k], input, lifted, nullptr);
                    cpu_silu(gated_k);
                    for (std::size_t i = 0; i < expert_width; ++i) {
                        gated_k[i] *= lifted[i];
                    }
                } catch (...) {
                    failures[k] = std::current_exception();
                }
            }
            // Propagate on the caller thread, in expert order.
            for (std::size_t k = 0; k < routed; ++k) {
                if (failures[k]) std::rethrow_exception(failures[k]);
            }
        }

        if (down_hip) {
            // One grouped launch over the 8 gated inputs, then accumulate in rank order.
            std::array<float, routed * model_width> down_buf{};
            experts_->matvec_batch(expert_down_, gated, down_buf, routing.chosen);
            for (std::size_t k = 0; k < routed; ++k) {
                add_scaled(mixed, std::span<const float, model_width>(
                                      down_buf.data() + k * model_width, model_width),
                           routing.weights[k]);
            }
        } else {
            std::array<float, routed * model_width> expert_out;
            std::array<std::exception_ptr, routed> failures{};
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (std::size_t k = 0; k < routed; ++k) {
                try {
                    project(expert_down_, routing.chosen[k],
                            std::span<const float>(gated).subspan(k * expert_width, expert_width),
                            std::span<float>(expert_out).subspan(k * model_width, model_width), nullptr);
                } catch (...) {
                    failures[k] = std::current_exception();
                }
            }
            // Keep the original accumulation order and propagate errors on the caller thread.
            for (std::size_t k = 0; k < routed; ++k) {
                if (failures[k]) std::rethrow_exception(failures[k]);
                add_scaled(mixed, std::span<const float, model_width>(
                                      expert_out.data() + k * model_width, model_width),
                           routing.weights[k]);
            }
        }
    } else
#endif
    {
        std::array<float, model_width> result;
        for (std::size_t k = 0; k < std::tuple_size_v<ExpertIds>; ++k) {
            expert(expert_gate_, expert_up_, expert_down_, routing.chosen[k], input, result, experts_);
            add_scaled(mixed, result, routing.weights[k]);
        }
    }
    add_shared(input, mixed);
    std::ranges::copy(mixed, output.begin());
    return routing.chosen;
}

void Moe::add_shared(std::span<const float, model_width> input, std::span<float, model_width> mixed) const {
    // The shared expert is not IQ3_XXS and never leaves the CPU.
    std::array<float, model_width> result;
    expert(shared_gate_, shared_up_, shared_down_, 0, input, result, nullptr);
    std::array<float, 1> shared_gate;
    cpu_matvec(shared_router_, input, shared_gate);
    add_scaled(mixed, result, sigmoid(shared_gate[0]));
}

void Moe::prefill(std::span<std::array<float, model_width>> rows) const {
    if (rows.empty()) {
        return;
    }
    if (rows.size() == 1 || !groups_prefill()) {
        // Lone rows and blocks sharing HIP scratch stay on the sequential step path.
        for (auto& row : rows) {
            step(row, row);
        }
        return;
    }
    constexpr std::size_t routed = std::tuple_size_v<ExpertIds>;

    // Route every row first; the router matrix is shared, so this stays sequential.
    std::vector<Route> routes(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        routes[r] = route(router_, rows[r]);
    }

    // Keep an expert's projections adjacent to reuse its weights.
    std::array<std::size_t, expert_count + 1> start{};
    for (const auto& row : routes) {
        for (const auto id : row.chosen) {
            ++start[id + 1];
        }
    }
    std::vector<std::size_t> used;
    used.reserve(expert_count);
    for (std::size_t e = 0; e < expert_count; ++e) {
        if (start[e + 1] != 0) {
            used.push_back(e);
        }
        start[e + 1] += start[e];
    }
    auto cursor = start;
    std::vector<std::pair<std::size_t, std::size_t>> entries(rows.size() * routed);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t k = 0; k < routed; ++k) {
            const std::size_t e = routes[r].chosen[k];
            entries[cursor[e]++] = {r, k};
        }
    }

    // One scratch block per (row, rank); no per-projection allocation.
    std::vector<std::array<float, model_width>> scratch(rows.size() * routed);
    const auto project_groups = [&](std::size_t g) {
        const std::size_t id = used[g];
        for (std::size_t s = start[id]; s < start[id + 1]; ++s) {
            const auto [r, k] = entries[s];
            expert(expert_gate_, expert_up_, expert_down_, id, rows[r], scratch[r * routed + k], nullptr);
        }
    };
#ifdef _OPENMP
    // Groups touch disjoint scratch slots, so a static fan-out by expert is race-free.
    const int threads = std::min(omp_get_max_threads(), 6);
    if (threads > 1 && !omp_in_parallel()) {
        std::vector<std::exception_ptr> failures(used.size());
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (std::size_t g = 0; g < used.size(); ++g) {
            try {
                project_groups(g);
            } catch (...) {
                failures[g] = std::current_exception();
            }
        }
        // Propagate on the caller thread, in expert order.
        for (const auto& failure : failures) {
            if (failure) std::rethrow_exception(failure);
        }
    } else
#endif
    {
        for (std::size_t g = 0; g < used.size(); ++g) {
            project_groups(g);
        }
    }

    // Accumulate in the original rank order so F32 results stay bit-identical to step.
    for (std::size_t r = 0; r < rows.size(); ++r) {
        std::array<float, model_width> mixed{};
        for (std::size_t k = 0; k < routed; ++k) {
            add_scaled(mixed, scratch[r * routed + k], routes[r].weights[k]);
        }
        add_shared(rows[r], mixed);
        std::ranges::copy(mixed, rows[r].begin());
    }
}

void Moe::prefill(const HyperConnection& mixer, std::span<ResidualStreams> rows) const {
    std::vector<std::array<float, model_width>> input(rows.size());
    std::vector<std::array<float, residual_count>> injection(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto mixed = mixer.mix(rows[i]);
        input[i] = mixed.input;
        injection[i] = mixed.inject_logits;
    }
    prefill(input);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        HyperConnection::combine(rows[i], input[i], injection[i]);
    }
}

} // namespace gfx900
