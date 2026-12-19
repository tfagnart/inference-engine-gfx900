#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

#include "gguf.hpp"

namespace gfx900 {

// Fast-mode GPU trunk (--hip without --exact): the whole dense trunk (hyper-connections, DeltaNet,
// sparse attention, router, shared expert, PLE, output head) runs natively on the gfx900 GPU with
// F32 activations; routed experts still run on the CPU in this step. No bit parity with the CPU
// oracle: quality is gated by gfx900-fast-verify.
//
// HipFastContext owns the resident weights and scratch (one per process); HipFastState owns one
// sequence's recurrent state and caches (one per request). Use from one thread.
class HipFastContext {
public:
    explicit HipFastContext(const GgufFile& weights);
    ~HipFastContext();
    HipFastContext(const HipFastContext&) = delete;
    HipFastContext& operator=(const HipFastContext&) = delete;

    std::size_t resident_bytes() const noexcept;
    std::size_t resident_tensors() const noexcept;

    struct Telemetry {
        std::size_t vram_alloc_bytes = 0;
        std::size_t arena_bytes = 0;
        bool zero_copy = false;
        int cache_slots = 0;
        int cache_filled = 0;
        std::size_t cache_slot_bytes = 0;
        std::uint64_t cache_promotions = 0;
        std::uint64_t decode_hits = 0;
        std::uint64_t decode_misses = 0;
        std::uint64_t prefill_hits = 0;
        std::uint64_t prefill_misses = 0;
        bool mtp_present = false;
        int mtp_cache_slots = 0;
        int mtp_cache_filled = 0;
        std::uint64_t mtp_cache_hits = 0;
        std::uint64_t mtp_cache_misses = 0;
        std::uint64_t mtp_cache_promos = 0;
    };
    Telemetry telemetry() const noexcept;

    struct Impl;
    Impl& impl() const noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

class HipFastState {
public:
    HipFastState(HipFastContext& context, const GgufFile& weights, const GgufFile& ngram_shard);
    ~HipFastState();
    HipFastState(const HipFastState&) = delete;
    HipFastState& operator=(const HipFastState&) = delete;

    // Same contracts as TextModel::{step,prefill,step_image}. An empty logits span skips the head.
    void step(std::uint32_t token, std::span<float> logits);
    void prefill(std::span<const std::uint32_t> tokens, std::span<float> logits,
                 const std::function<bool()>& alive);
    void step_image(std::span<const float> projected, std::size_t nx, std::size_t ny, std::span<float> logits,
                    const std::function<bool()>& alive = {});

    // Debug hook: called after each layer with the last cell's 4 x 2048 residual (forces a sync).
    using LayerHook = std::function<void(int layer, std::span<const float> residual)>;
    void set_layer_hook(LayerHook hook);

    // Prefill progress callback: called after each chunk with the chunk token count.
    using PrefillProgress = std::function<void(std::size_t chunk_tokens)>;
    void set_prefill_progress(PrefillProgress cb);

    // Speculative decoding (MTP blk.40).
    struct SpecStats {
        std::uint64_t cycles = 0;
        std::uint64_t drafted = 0;
        std::uint64_t accepted = 0;
        std::uint64_t emitted = 0;
    };
    bool has_mtp() const noexcept;
    void set_mtp_enabled(bool enabled) noexcept;
    SpecStats spec_stats() const noexcept;
    std::vector<std::uint32_t> step_spec(std::uint32_t token, int spec_k, float min_p = 0.0f);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
