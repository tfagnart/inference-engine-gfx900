#pragma once

#include "gguf.hpp"
#include "hip_fast_iq.hpp"
#include "hip_fast_pack.hpp"

#include <hip/hip_runtime_api.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gfx900 {

inline std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

struct ExpertLayerLayout {
    IqFmt gate_fmt = IqFmt::IQ3_S;
    IqFmt up_fmt = IqFmt::IQ3_S;
    IqFmt down_fmt = IqFmt::IQ3_S;
    std::size_t gate_bytes = 0;
    std::size_t up_bytes = 0;
    std::size_t down_bytes = 0;
    std::size_t up_off = 0;
    std::size_t down_off = 0;
    std::size_t expert_bytes = 0;
    std::size_t arena_offset = 0;
};

// Expert-major pinned RAM arena: all 40 x 256 routed experts repacked into a single
// 2 MiB-aligned hugepage-backed buffer so CPU misses read contiguously and GPU cache
// promotions are a single async hipMemcpyAsync per expert.
class ExpertArena {
public:
    static constexpr int kLayers = 40;
    static constexpr int kExperts = 256;

    ExpertArena() = default;
    ExpertArena(const ExpertArena&) = delete;
    ExpertArena& operator=(const ExpertArena&) = delete;

    ~ExpertArena() { reset(); }

    void reset() {
        if (slab_) {
            if (whole_pinned_) {
                (void)hipHostUnregister(slab_);
            } else {
                for (int L = 0; L < kLayers; ++L) {
                    if (layer_pinned_[L]) (void)hipHostUnregister(slab_ + layouts_[L].arena_offset);
                }
            }
            std::free(slab_);
            slab_ = nullptr;
        }
        dev_slab_ = nullptr;
        whole_pinned_ = false;
        layer_pinned_.fill(false);
        total_bytes_ = 0;
    }

    void init(const std::array<const GgufTensor*, kLayers>& eg, const std::array<const GgufTensor*, kLayers>& eu,
              const std::array<const GgufTensor*, kLayers>& ed, int threads) {
        reset();
        std::size_t off = 0;
        for (int L = 0; L < kLayers; ++L) {
            auto& ly = layouts_[L];
            ly.gate_fmt = iq_fmt_from_ggml(eg[L]->type);
            ly.up_fmt = iq_fmt_from_ggml(eu[L]->type);
            ly.down_fmt = iq_fmt_from_ggml(ed[L]->type);
            ly.gate_bytes = iq_matrix_bytes(ly.gate_fmt, 2048, 512);
            ly.up_bytes = iq_matrix_bytes(ly.up_fmt, 2048, 512);
            ly.down_bytes = iq_matrix_bytes(ly.down_fmt, 512, 2048);
            if (eg[L]->bytes.size() != ly.gate_bytes * kExperts || eu[L]->bytes.size() != ly.up_bytes * kExperts ||
                ed[L]->bytes.size() != ly.down_bytes * kExperts) {
                throw std::runtime_error("unexpected routed expert tensor size at layer " + std::to_string(L));
            }
            ly.up_off = align_up(ly.gate_bytes, 64);
            ly.down_off = align_up(ly.up_off + ly.up_bytes, 64);
            ly.expert_bytes = align_up(ly.down_off + ly.down_bytes, 64);
            ly.arena_offset = off;
            off += align_up(ly.expert_bytes * kExperts, 4096);
            max_expert_bytes_ = std::max(max_expert_bytes_, ly.expert_bytes);
        }
        total_bytes_ = off;

        void* raw = nullptr;
        if (posix_memalign(&raw, 2u << 20, total_bytes_) != 0 || !raw) {
            throw std::runtime_error("posix_memalign failed for expert arena (" + std::to_string(total_bytes_) + " B)");
        }
        slab_ = static_cast<std::uint8_t*>(raw);
        (void)madvise(slab_, total_bytes_, MADV_HUGEPAGE);

#ifdef _OPENMP
#pragma omp parallel for num_threads(std::max(1, threads)) schedule(dynamic, 1)
#endif
        for (int L = 0; L < kLayers; ++L) {
            const auto& ly = layouts_[L];
            const auto* sg = reinterpret_cast<const std::uint8_t*>(eg[L]->bytes.data());
            const auto* su = reinterpret_cast<const std::uint8_t*>(eu[L]->bytes.data());
            const auto* sd = reinterpret_cast<const std::uint8_t*>(ed[L]->bytes.data());
            std::uint8_t* dst_base = slab_ + ly.arena_offset;
            for (int e = 0; e < kExperts; ++e) {
                std::uint8_t* dst = dst_base + static_cast<std::size_t>(e) * ly.expert_bytes;
                std::memcpy(dst, sg + static_cast<std::size_t>(e) * ly.gate_bytes, ly.gate_bytes);
                std::memcpy(dst + ly.up_off, su + static_cast<std::size_t>(e) * ly.up_bytes, ly.up_bytes);
                std::memcpy(dst + ly.down_off, sd + static_cast<std::size_t>(e) * ly.down_bytes, ly.down_bytes);
            }
        }

        if (hipHostRegister(slab_, total_bytes_, hipHostRegisterMapped) == hipSuccess) {
            whole_pinned_ = true;
            if (hipHostGetDevicePointer(&dev_slab_, slab_, 0) != hipSuccess) {
                (void)hipGetLastError();
                dev_slab_ = nullptr;
            }
        } else {
            (void)hipGetLastError();
            int pinned_layers = 0;
            for (int L = 0; L < kLayers; ++L) {
                const std::size_t lbytes = align_up(layouts_[L].expert_bytes * kExperts, 4096);
                if (hipHostRegister(slab_ + layouts_[L].arena_offset, lbytes, hipHostRegisterMapped) == hipSuccess) {
                    layer_pinned_[L] = true;
                    ++pinned_layers;
                } else {
                    (void)hipGetLastError();
                }
            }
            std::fprintf(stderr, "hip_fast_arena_pinned=partial(%d/%d)\n", pinned_layers, kLayers);
        }
        if (whole_pinned_) {
            std::fprintf(stderr, "hip_fast_arena_bytes=%zu hip_fast_arena_pinned=1 zero_copy=%d\n",
                         total_bytes_, dev_slab_ != nullptr ? 1 : 0);
        }
    }

    const ExpertLayerLayout& layout(int L) const noexcept { return layouts_[L]; }
    const std::uint8_t* ptr(int L, int e) const noexcept {
        return slab_ + layouts_[L].arena_offset + static_cast<std::size_t>(e) * layouts_[L].expert_bytes;
    }
    const std::uint8_t* dev_ptr(int L, int e) const noexcept {
        if (!dev_slab_) return nullptr;
        return static_cast<const std::uint8_t*>(dev_slab_) + layouts_[L].arena_offset +
               static_cast<std::size_t>(e) * layouts_[L].expert_bytes;
    }
    bool zero_copy_ok() const noexcept { return whole_pinned_ && dev_slab_ != nullptr; }
    std::size_t max_expert_bytes() const noexcept { return max_expert_bytes_; }
    std::size_t total_bytes() const noexcept { return total_bytes_; }

private:
    std::array<ExpertLayerLayout, kLayers> layouts_{};
    std::array<bool, kLayers> layer_pinned_{};
    std::uint8_t* slab_ = nullptr;
    void* dev_slab_ = nullptr;
    std::size_t total_bytes_ = 0;
    std::size_t max_expert_bytes_ = 0;
    bool whole_pinned_ = false;
};

// Adaptive VRAM expert cache with randomized-sample frequency-decay eviction and
// async H2D promotions on a dedicated copy stream.
class ExpertCache {
public:
    static constexpr int kLayers = 40;
    static constexpr int kExperts = 256;
    static constexpr int kStagingSlots = 4;

    ExpertCache() = default;
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    ~ExpertCache() { reset(); }

    void reset() {
        pool_.reset();
        staging_.reset();
        d_ptrs_.reset();
        d_vram_ptrs_.reset();
        if (h_ptrs_) {
            (void)hipHostFree(h_ptrs_);
            h_ptrs_ = nullptr;
        }
        if (h_vram_ptrs_) {
            (void)hipHostFree(h_vram_ptrs_);
            h_vram_ptrs_ = nullptr;
        }
        num_slots_ = 0;
        next_free_ = 0;
        ptrs_dirty_ = false;
    }

    void init(const ExpertArena& arena, int cache_mib, int ring_slots = 4096) {
        reset();
        slot_stride_ = align_up(arena.max_expert_bytes(), 256);
        for (auto& row : slot_of_) row.fill(-1);
        for (auto& row : score_) row.fill(0.0f);

        // Allocate 4-slot VRAM staging buffer and 80 KiB expert pointer table before sizing cache pool.
        staging_ = DevBuf(static_cast<std::size_t>(kStagingSlots) * slot_stride_);
        constexpr std::size_t ptr_bytes = static_cast<std::size_t>(kLayers) * kExperts * sizeof(const std::uint8_t*);
        d_ptrs_ = DevBuf(ptr_bytes);
        d_vram_ptrs_ = DevBuf(ptr_bytes);
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&h_ptrs_), ptr_bytes, hipHostMallocDefault), "h_ptrs");
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&h_vram_ptrs_), ptr_bytes, hipHostMallocDefault),
                  "h_vram_ptrs");
        for (int L = 0; L < kLayers; ++L) {
            for (int e = 0; e < kExperts; ++e) {
                h_ptrs_[L * kExperts + e] = arena.dev_ptr(L, e);
                h_vram_ptrs_[L * kExperts + e] = nullptr;
            }
        }
        hip_check(hipMemcpy(d_ptrs_.get(), h_ptrs_, ptr_bytes, hipMemcpyHostToDevice), "init d_ptrs");
        hip_check(hipMemcpy(d_vram_ptrs_.get(), h_vram_ptrs_, ptr_bytes, hipMemcpyHostToDevice), "init d_vram_ptrs");

        std::size_t free_vram = 0, total_vram = 0;
        hip_check(hipMemGetInfo(&free_vram, &total_vram), "hipMemGetInfo");

        std::size_t budget = 0;
        if (cache_mib == 0) {
            budget = 0;
        } else if (cache_mib > 0) {
            budget = static_cast<std::size_t>(cache_mib) << 20;
        } else {
            // Headless GPU: reserve HipFastState VRAM (~128 MiB fixed + 11 * ring_slots * 1088 B) + 48 MiB HIP/rocBLAS margin.
            const char* res_env = std::getenv("GFX900_VRAM_RESERVE_MIB");
            const std::size_t ring_bytes = static_cast<std::size_t>(std::max(2560, ring_slots)) * 11ull * 1088ull;
            const std::size_t auto_reserve = (176ull << 20) + ring_bytes;
            const std::size_t reserve = res_env ? (static_cast<std::size_t>(std::max(128, std::atoi(res_env))) << 20)
                                                : auto_reserve;
            budget = free_vram > reserve ? free_vram - reserve : 0;
        }

        while (budget >= slot_stride_) {
            const int candidate = static_cast<int>(budget / slot_stride_);
            const std::size_t bytes = static_cast<std::size_t>(candidate) * slot_stride_;
            void* p = nullptr;
            if (hipMalloc(&p, bytes) == hipSuccess) {
                (void)hipFree(p); // allocate cleanly via DevBuf below
                pool_ = DevBuf(bytes);
                num_slots_ = candidate;
                break;
            }
            (void)hipGetLastError();
            if (budget <= (128ull << 20)) break;
            budget -= (128ull << 20);
        }

        owner_.assign(static_cast<std::size_t>(num_slots_), {-1, -1});
        slot_promo_tok_.assign(static_cast<std::size_t>(num_slots_), 0);

        std::fprintf(stderr, "hip_fast_expert_cache_slots=%d hip_fast_expert_cache_mib=%.1f slot_bytes=%zu\n",
                     num_slots_, static_cast<double>(num_slots_) * slot_stride_ / (1024.0 * 1024.0), slot_stride_);
    }

    int num_slots() const noexcept { return num_slots_; }
    int filled_slots() const noexcept { return next_free_; }
    std::size_t slot_bytes() const noexcept { return slot_stride_; }
    bool enabled() const noexcept { return num_slots_ > 0; }
    bool has_free_slots() const noexcept { return next_free_ < num_slots_; }

    const std::uint8_t* slot_ptr(int slot) const noexcept {
        return pool_.get<std::uint8_t>() + static_cast<std::size_t>(slot) * slot_stride_;
    }
    std::uint8_t* slot_ptr_mut(int slot) noexcept {
        return pool_.get<std::uint8_t>() + static_cast<std::size_t>(slot) * slot_stride_;
    }
    std::uint8_t* staging_ptr(int idx) noexcept {
        return staging_.get<std::uint8_t>() + static_cast<std::size_t>(idx) * slot_stride_;
    }
    const std::uint8_t* const* layer_dev_ptrs(int L) const noexcept {
        return d_ptrs_.get<const std::uint8_t*>() + static_cast<std::size_t>(L) * kExperts;
    }
    const std::uint8_t* const* layer_vram_ptrs(int L) const noexcept {
        return d_vram_ptrs_.get<const std::uint8_t*>() + static_cast<std::size_t>(L) * kExperts;
    }
    const std::array<std::array<std::int16_t, kExperts>, kLayers>& slot_table() const noexcept { return slot_of_; }

    int lookup(int L, int e) const noexcept { return slot_of_[L][e]; }

    void decay_and_touch_decode(int L, const std::int32_t* chosen8) noexcept {
        for (int e = 0; e < kExperts; ++e) score_[L][e] *= 0.992f;
        for (int k = 0; k < 8; ++k) score_[L][chosen8[k]] += 1.0f;
    }

    void decay_and_touch_prefill(int L, const std::array<int, kExperts>& counts, int n) noexcept {
        for (int e = 0; e < kExperts; ++e) score_[L][e] *= 0.90f;
        const float inv_n = 4.0f / static_cast<float>(std::max(1, n));
        for (int e = 0; e < kExperts; ++e) {
            if (counts[e] > 0) score_[L][e] += std::min(4.0f, static_cast<float>(counts[e]) * inv_n);
        }
    }

    void begin_step(hipStream_t) noexcept { ++token_epoch_; }

    const std::uint8_t* try_promote_into(const ExpertArena& arena, int L, int e,
                                         const std::array<bool, kExperts>& active_in_L, bool is_prefill,
                                         hipStream_t stream) {
        if (num_slots_ <= 0 || slot_of_[L][e] >= 0) return nullptr;
        int s = -1;
        if (next_free_ < num_slots_) {
            s = next_free_++;
        } else {
            float best_score = 1e30f;
            for (int probe = 0; probe < 32; ++probe) {
                rng_ ^= rng_ << 13;
                rng_ ^= rng_ >> 17;
                rng_ ^= rng_ << 5;
                const int idx = static_cast<int>(rng_ % static_cast<std::uint32_t>(num_slots_));
                if (slot_promo_tok_[idx] == token_epoch_) continue;
                const Owner own = owner_[idx];
                if (own.L == L && active_in_L[own.e]) continue;
                const float vs = (own.L >= 0) ? score_[own.L][own.e] : -1.0f;
                if (vs < best_score) {
                    best_score = vs;
                    s = idx;
                }
            }
            if (s < 0) return nullptr;
            if (!is_prefill && score_[L][e] < 1.5f) return nullptr;
            const float threshold = is_prefill ? best_score : best_score * 1.35f;
            if (score_[L][e] <= threshold) return nullptr;
        }
        const Owner old = owner_[s];
        if (old.L >= 0) {
            slot_of_[old.L][old.e] = -1;
            h_ptrs_[old.L * kExperts + old.e] = arena.dev_ptr(old.L, old.e);
            h_vram_ptrs_[old.L * kExperts + old.e] = nullptr;
        }
        slot_of_[L][e] = static_cast<std::int16_t>(s);
        owner_[s] = {static_cast<std::int16_t>(L), static_cast<std::int16_t>(e)};
        slot_promo_tok_[s] = token_epoch_;
        h_ptrs_[L * kExperts + e] = slot_ptr(s);
        h_vram_ptrs_[L * kExperts + e] = slot_ptr(s);
        ptrs_dirty_ = true;
        hip_check(hipMemcpyAsync(slot_ptr_mut(s), arena.ptr(L, e), arena.layout(L).expert_bytes,
                                 hipMemcpyHostToDevice, stream),
                  "promote expert H2D");
        ++promotions_;
        return slot_ptr(s);
    }

    void flush_ptrs(hipStream_t stream) {
        if (!ptrs_dirty_) return;
        constexpr std::size_t ptr_bytes = static_cast<std::size_t>(kLayers) * kExperts * sizeof(const std::uint8_t*);
        hip_check(hipMemcpyAsync(d_ptrs_.get(), h_ptrs_, ptr_bytes, hipMemcpyHostToDevice, stream), "flush d_ptrs");
        hip_check(hipMemcpyAsync(d_vram_ptrs_.get(), h_vram_ptrs_, ptr_bytes, hipMemcpyHostToDevice, stream),
                  "flush d_vram_ptrs");
        ptrs_dirty_ = false;
    }

    void post_decode_update(const ExpertArena& arena, const std::int32_t* all_chosen, hipStream_t stream) {
        const bool free_slots = has_free_slots();
        const int cap = free_slots ? 4 : 1;
        const int max_total_promos = free_slots ? (kLayers * 4) : 16;
        int total_promos = 0;
        for (int L = 0; L < kLayers; ++L) {
            const std::int32_t* chosen = all_chosen + L * 8;
            decay_and_touch_decode(L, chosen);
            std::array<bool, kExperts> active_in_L{};
            for (int k = 0; k < 8; ++k) active_in_L[chosen[k]] = true;
            int promos = 0;
            for (int k = 0; k < 8; ++k) {
                const int id = chosen[k];
                if (slot_of_[L][id] >= 0) {
                    ++decode_hits;
                } else {
                    ++decode_misses;
                    if (enabled() && promos < cap && total_promos < max_total_promos) {
                        if (try_promote_into(arena, L, id, active_in_L, false, stream)) {
                            ++promos;
                            ++total_promos;
                        }
                    }
                }
            }
        }
        flush_ptrs(stream);
    }

    void post_decode_update_batch(const ExpertArena& arena, const std::int32_t* all_chosen, int n_stride, int n_accept,
                                  hipStream_t stream) {
        const bool free_slots = has_free_slots();
        const int cap = free_slots ? 4 : 1;
        const int max_total_promos = free_slots ? (kLayers * 4) : (16 * n_accept);
        int total_promos = 0;
        for (int L = 0; L < kLayers; ++L) {
            std::array<bool, kExperts> active_in_L{};
            for (int t = 0; t < n_accept; ++t) {
                const std::int32_t* chosen = all_chosen + (static_cast<std::size_t>(L) * n_stride + t) * 8;
                decay_and_touch_decode(L, chosen);
                for (int k = 0; k < 8; ++k) active_in_L[chosen[k]] = true;
            }
            int promos = 0;
            for (int t = 0; t < n_accept; ++t) {
                const std::int32_t* chosen = all_chosen + (static_cast<std::size_t>(L) * n_stride + t) * 8;
                for (int k = 0; k < 8; ++k) {
                    const int id = chosen[k];
                    if (slot_of_[L][id] >= 0) {
                        ++decode_hits;
                    } else {
                        ++decode_misses;
                        if (enabled() && promos < cap && total_promos < max_total_promos) {
                            if (try_promote_into(arena, L, id, active_in_L, false, stream)) {
                                ++promos;
                                ++total_promos;
                            }
                        }
                    }
                }
            }
        }
        flush_ptrs(stream);
    }

    std::uint64_t decode_hits = 0;
    std::uint64_t decode_misses = 0;
    std::uint64_t prefill_hits = 0;
    std::uint64_t prefill_misses = 0;
    std::uint64_t promotions() const noexcept { return promotions_; }

    void print_stats() const {
        const double d_tot = static_cast<double>(decode_hits + decode_misses);
        const double p_tot = static_cast<double>(prefill_hits + prefill_misses);
        std::fprintf(stderr,
                     "hip_fast_cache_stats: slots=%d filled=%d promos=%llu "
                     "decode_hit=%.2f%% (%llu/%llu) prefill_hit=%.2f%% (%llu/%llu)\n",
                     num_slots_, next_free_, static_cast<unsigned long long>(promotions_),
                     d_tot > 0 ? 100.0 * decode_hits / d_tot : 0.0, static_cast<unsigned long long>(decode_hits),
                     static_cast<unsigned long long>(decode_hits + decode_misses),
                     p_tot > 0 ? 100.0 * prefill_hits / p_tot : 0.0, static_cast<unsigned long long>(prefill_hits),
                     static_cast<unsigned long long>(prefill_hits + prefill_misses));
    }

private:
    struct Owner {
        std::int16_t L = -1;
        std::int16_t e = -1;
    };
    DevBuf pool_, staging_, d_ptrs_, d_vram_ptrs_;
    const std::uint8_t** h_ptrs_ = nullptr;
    const std::uint8_t** h_vram_ptrs_ = nullptr;
    bool ptrs_dirty_ = false;
    std::size_t slot_stride_ = 0;
    int num_slots_ = 0;
    int next_free_ = 0;
    std::array<std::array<std::int16_t, kExperts>, kLayers> slot_of_{};
    std::array<std::array<float, kExperts>, kLayers> score_{};
    std::vector<Owner> owner_;
    std::vector<std::uint64_t> slot_promo_tok_;
    std::uint64_t token_epoch_ = 0;
    std::uint64_t promotions_ = 0;
    std::uint32_t rng_ = 0x12345678u;
};

} // namespace gfx900
