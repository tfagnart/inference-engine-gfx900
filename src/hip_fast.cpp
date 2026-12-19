#include "hip_fast.hpp"

#ifdef GFX900_HIP

#include <rocblas/rocblas.h>

#include "hip_fast_cache.hpp"
#include "hip_fast_hybrid.hpp"
#include "hip_fast_iq.hpp"
#include "hip_fast_kernels.hpp"
#include "hip_fast_pack.hpp"
#include "hyper_connection.hpp"
#include "model_tensor.hpp"
#include "ngram.hpp"
#include "text_rope.hpp"
#include "token_embedding.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gfx900 {
namespace {

constexpr int kLayers = 40;
constexpr int kMaxCells = 131072;
constexpr int kChunk = 4096;         // cells processed together in prefill (MoE)
constexpr int kDenseSub = 1024;      // sub-chunk for dense/attention/GEMM scratch
constexpr int kMaxGemmSlices = 512;  // max expert GEMM slices (<= 512 pairs each)
constexpr int kW = 2048;
constexpr int kTotal = 8192;
constexpr int kVocab = 248320;
constexpr int kPoolSize = 4;
constexpr int kPoolBudget = 2048 / kPoolSize;  // pools selected by the indexer (512)
constexpr int kMaxSel = 2048 + kPoolSize - 1;
constexpr int kStoreChunk = 4096;              // positions per host spill chunk
constexpr std::size_t kScoresCap = 2097152;    // 8 MiB batched indexer scores
constexpr std::size_t kSpillCap = 4 * kMaxSel; // ~8.5 MiB batched QSA spill slots
constexpr std::uint64_t kImageToken = 248056;

#define K(call) hip_check((call), #call)

class HostBuf {
public:
    HostBuf() = default;
    explicit HostBuf(std::size_t bytes) { hip_check(hipHostMalloc(&ptr_, bytes ? bytes : 1, hipHostMallocDefault), "hipHostMalloc"); }
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    HostBuf(HostBuf&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)) {}
    HostBuf& operator=(HostBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = std::exchange(o.ptr_, nullptr);
        }
        return *this;
    }
    ~HostBuf() { reset(); }
    void reset() {
        if (ptr_) (void)hipHostFree(ptr_);
        ptr_ = nullptr;
    }
    template <class T = void>
    T* get() const {
        return static_cast<T*>(ptr_);
    }

private:
    void* ptr_ = nullptr;
};

DevBuf upload_f32(const GgufTensor& t, std::size_t n) {
    if (t.type != 0 || t.bytes.size() != n * 4) throw std::runtime_error("expected F32 tensor of " + std::to_string(n) + ": " + t.name);
    DevBuf b(n * 4);
    K(hipMemcpy(b.get(), t.bytes.data(), n * 4, hipMemcpyHostToDevice));
    return b;
}

DevBuf upload_host_f32(const std::vector<float>& v) {
    DevBuf b(v.size() * 4);
    K(hipMemcpy(b.get(), v.data(), v.size() * 4, hipMemcpyHostToDevice));
    return b;
}

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    return std::atoi(v);
}

RopeTable make_rope(float theta_scale, const RopePosition* rp, std::size_t index) {
    RopeTable t{};
    if (rp) {
        std::array<float, 4> th = {static_cast<float>((*rp)[0]), static_cast<float>((*rp)[1]),
                                   static_cast<float>((*rp)[2]), static_cast<float>((*rp)[3])};
        for (int i = 0; i < rope_pairs; ++i) {
            const int plane = i % 3;
            t.c[i] = std::cos(th[plane]);
            t.s[i] = std::sin(th[plane]);
            for (float& v : th) v *= theta_scale;
        }
    } else {
        float th = static_cast<float>(index);
        for (int i = 0; i < rope_pairs; ++i) {
            t.c[i] = std::cos(th);
            t.s[i] = std::sin(th);
            th *= theta_scale;
        }
    }
    return t;
}

} // namespace

// ------------------------------------------------------------------------------------------
// Context: resident weights + scratch
// ------------------------------------------------------------------------------------------
struct HipFastContext::Impl {
    struct HC {
        DevWeight down, up;
        DevBuf norm;
    };
    struct Layer {
        bool sparse = false;
        HC attn, ffn;
        DevWeight qkv_gate, beta_alpha, ssm_out;
        DevBuf conv, decay, bias, dnorm;
        DevWeight attn_q, kvi, idx_qk, attn_out;
        DevBuf q_norm, k_norm, iq_norm, ik_norm;
        DevWeight router, sh_gu, sh_down;
        const GgufTensor *eg = nullptr, *eu = nullptr, *ed = nullptr;
    };

    struct AliasedBuf {
        void* ptr = nullptr;
        template <class T = void>
        T* get() const noexcept {
            return static_cast<T*>(ptr);
        }
    };

    struct MtpLayer {
        bool present = false;
        DevWeight eh_proj;
        DevBuf enorm, hnorm;
        HC hc_head, attn_hc, ffn_hc;
        DevWeight attn_q, kvi, idx_qk, attn_out;
        DevBuf q_norm, k_norm, iq_norm, ik_norm;
        DevWeight router, sh_gu, sh_down;
        void* exps_pinned = nullptr;
        const std::uint8_t* exps_dev = nullptr;
        std::size_t exp_stride = 0, up_off = 0, down_off = 0;

        // 128-slot (216 MiB) VRAM cache for blk.40 Q4_K experts + 256-entry device pointer table.
        int cache_slots = 0;
        int cache_next_free = 0;
        DevBuf cache_pool;
        DevBuf d_ptrs;
        const std::uint8_t** h_ptrs = nullptr;
        std::array<int, 256> slot_of{};
        std::vector<int> owner;
        std::array<float, 256> score{};
        std::uint64_t cache_hits = 0, cache_misses = 0, cache_promos = 0;
    };

    struct Scratch {
        DevBuf emb, ngram, res, nrm, proj, low, inject, gate, in, ba, out;
        DevBuf scores, slot_map, n_sels, spill;
        DevBuf logits, chosen, wts, gu, sh, shout, routed_gpu, head_logits;
        DevBuf phase_buf, gemm_w_fp16, gemm_x_fp16, gemm_y_fp16;
        AliasedBuf qg, qkv, hidden, aq, kvi, qvec, ctx, exp_hid, exp_gate_tmp, exp_out, plekey, pleval;
        DevBuf iq_tiles, iq_pair_tok, iq_pair_wts, iq_tok_pairs, iq_tok_wts, iq_tok_cnt, iq_num_tiles, iq_gmeta,
            iq_batch_ptrs, meta, mtp_meta, all_chosen;
        DevBuf spec_logits, spec_toks, spec_prob, mtp_eh_in, mtp_h_chunk;
        DevBuf dn_state_snap, dn_hist_snap, ple_hist_snap, qsa_tail_snap, mtp_tail_snap;
        HostBuf h_emb, h_ngram, h_chosen, h_wts, h_scores, h_map, h_n_sels, h_spill;
        HostBuf h_tiles, h_pair_tok, h_pair_wts, h_tok_pairs, h_tok_wts, h_tok_cnt, h_gmeta, h_batch_ptrs, h_meta,
            h_mtp_meta, h_logits, h_all_chosen;
        HostBuf h_spec_toks, h_spec_prob;
    };

    explicit Impl(const GgufFile& w);
    ~Impl() {
        if (env_int("GFX900_FAST_STATS", 0) != 0) {
            cache.print_stats();
            if (mtp.present) {
                const std::uint64_t tot = mtp.cache_hits + mtp.cache_misses;
                const double hr = tot ? (100.0 * static_cast<double>(mtp.cache_hits) / tot) : 0.0;
                std::fprintf(stderr, "hip_fast_mtp_cache: slots=%d hits=%llu misses=%llu hit_rate=%.2f%% promos=%llu\n",
                             mtp.cache_slots, static_cast<unsigned long long>(mtp.cache_hits),
                             static_cast<unsigned long long>(mtp.cache_misses), hr,
                             static_cast<unsigned long long>(mtp.cache_promos));
            }
        }
        if (mtp.h_ptrs) (void)hipHostFree(mtp.h_ptrs);
        if (mtp.exps_pinned) (void)hipHostFree(mtp.exps_pinned);
        if (blas) (void)rocblas_destroy_handle(blas);
        if (ev) (void)hipEventDestroy(ev);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void mtp_cache_touch_and_promote(const std::int32_t* chosen, int n_toks, bool is_prefill, hipStream_t st) {
        if (!mtp.present || n_toks <= 0) return;
        const float decay = is_prefill ? 0.90f : 0.96f;
        for (int e = 0; e < 256; ++e) mtp.score[e] *= decay;
        std::array<int, 256> cnt{};
        std::array<bool, 256> active{};
        for (int i = 0; i < n_toks * 8; ++i) {
            const int id = chosen[i];
            if (id >= 0 && id < 256) {
                ++cnt[id];
                active[id] = true;
                mtp.score[id] += 1.0f;
            }
        }
        std::vector<int> misses;
        for (int e = 0; e < 256; ++e) {
            if (cnt[e] == 0) continue;
            if (mtp.slot_of[e] >= 0) {
                mtp.cache_hits += static_cast<std::uint64_t>(cnt[e]);
            } else {
                mtp.cache_misses += static_cast<std::uint64_t>(cnt[e]);
                misses.push_back(e);
            }
        }
        if (mtp.cache_slots <= 0 || misses.empty()) return;
        std::sort(misses.begin(), misses.end(), [&](int a, int b) {
            if (cnt[a] != cnt[b]) return cnt[a] > cnt[b];
            return mtp.score[a] > mtp.score[b];
        });
        const int cap = is_prefill ? 32 : (mtp.cache_next_free < mtp.cache_slots ? 8 : 2);
        int promos = 0;
        bool dirty = false;
        for (int id : misses) {
            if (promos >= cap) break;
            int s = -1;
            if (mtp.cache_next_free < mtp.cache_slots) {
                s = mtp.cache_next_free++;
            } else {
                float best_sc = 1e30f;
                for (int idx = 0; idx < mtp.cache_slots; ++idx) {
                    const int own = mtp.owner[idx];
                    if (own >= 0 && active[own]) continue;
                    const float vs = own >= 0 ? mtp.score[own] : -1.0f;
                    if (vs < best_sc) {
                        best_sc = vs;
                        s = idx;
                    }
                }
                if (s < 0) break;
                if (!is_prefill && mtp.score[id] <= best_sc * 1.25f) continue;
            }
            const int old = mtp.owner[s];
            if (old >= 0) {
                mtp.slot_of[old] = -1;
                mtp.h_ptrs[old] = mtp.exps_dev + static_cast<std::size_t>(old) * mtp.exp_stride;
            }
            mtp.slot_of[id] = s;
            mtp.owner[s] = id;
            std::uint8_t* dst = mtp.cache_pool.get<std::uint8_t>() + static_cast<std::size_t>(s) * mtp.exp_stride;
            const std::uint8_t* src = static_cast<const std::uint8_t*>(mtp.exps_pinned) +
                                      static_cast<std::size_t>(id) * mtp.exp_stride;
            K(hipMemcpyAsync(dst, src, mtp.exp_stride, hipMemcpyHostToDevice, st));
            mtp.h_ptrs[id] = dst;
            dirty = true;
            ++promos;
            ++mtp.cache_promos;
        }
        if (dirty) {
            K(hipMemcpyAsync(mtp.d_ptrs.get(), mtp.h_ptrs, 256 * sizeof(const std::uint8_t*),
                             hipMemcpyHostToDevice, st));
        }
    }

    HC load_hc(const GgufFile& w, const std::string& prefix, bool inject) {
        HC h;
        h.down = upload_weight(w.tensor(prefix + (inject ? "_down_inject.weight" : "_down.weight")));
        h.up = upload_weight(w.tensor(prefix + "_up.weight"));
        h.norm = upload_f32(w.tensor(prefix + "_norm.weight"), kTotal);
        bytes += h.down.bytes + h.up.bytes + kTotal * 4;
        tensors += 3;
        return h;
    }
    void take(const DevWeight& d) {
        bytes += d.bytes;
        ++tensors;
    }

    std::vector<Layer> layers;
    DevWeight ple_key, ple_value;
    DevBuf ple_nk, ple_nq, ple_nc, ple_conv;
    HC head_hc;
    DevWeight head_out;
    MtpLayer mtp;
    int max_spec = 0;
    int mtp_draft_vocab = 65536;
    int fp16_gemm_mode = 1;
    bool use_hybrid = true;
    std::uint64_t hybrid_epoch = 0;
    std::unique_ptr<HybridCpuPool> hybrid;
    DevBuf rope_inv_freq;
    IqTableBuf iq_tables;
    ExpertArena arena;
    ExpertCache cache;
    Scratch s;
    DevBuf blas_ws;
    rocblas_handle blas = nullptr;
    hipStream_t stream = nullptr;
    hipEvent_t ev = nullptr;
    float eps = 0.0f;
    float theta_scale = 0.0f;
    std::size_t bytes = 0, vram_total_used = 0, tensors = 0;
    int threads = 6;
    int ring_slots = 4096;
    mutable std::mutex telemetry_mu;
    HipFastContext::Telemetry cached_telemetry{};

    void publish_telemetry() noexcept {
        HipFastContext::Telemetry t;
        t.vram_alloc_bytes = vram_total_used;
        t.arena_bytes = arena.total_bytes();
        t.zero_copy = arena.zero_copy_ok();
        t.cache_slots = cache.num_slots();
        t.cache_filled = cache.filled_slots();
        t.cache_slot_bytes = cache.slot_bytes();
        t.cache_promotions = cache.promotions();
        t.decode_hits = cache.decode_hits;
        t.decode_misses = cache.decode_misses;
        t.prefill_hits = cache.prefill_hits;
        t.prefill_misses = cache.prefill_misses;
        t.mtp_present = mtp.present;
        t.mtp_cache_slots = mtp.cache_slots;
        t.mtp_cache_filled = mtp.cache_next_free;
        t.mtp_cache_hits = mtp.cache_hits;
        t.mtp_cache_misses = mtp.cache_misses;
        t.mtp_cache_promos = mtp.cache_promos;
        std::lock_guard<std::mutex> lock(telemetry_mu);
        cached_telemetry = t;
    }
};

HipFastContext::Impl::Impl(const GgufFile& w) {
    if (w.metadata_string("general.architecture") != "qwen4exp") throw std::runtime_error("fast mode: unexpected architecture");
    eps = w.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(0.0f);
    if (!std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error("invalid Qwen4 RMSNorm epsilon");
    const float base = w.metadata_float32("qwen4exp.rope.freq_base").value_or(0.0f);
    if (!std::isfinite(base) || base <= 0.0f) throw std::runtime_error("unsupported Qwen4 rotary parameters");
    theta_scale = std::pow(base, -2.0f / 64);
#ifdef _OPENMP
    threads = std::min(omp_get_max_threads(), 6);
#endif
    threads = env_int("GFX900_FAST_THREADS", threads);
    ring_slots = std::max(2560, env_int("GFX900_FAST_RING", 4096));

    std::size_t free0 = 0, total0 = 0;
    K(hipMemGetInfo(&free0, &total0));
    K(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    K(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    blas_ws = DevBuf(16ull * 1024 * 1024);
    if (rocblas_create_handle(&blas) != rocblas_status_success ||
        rocblas_set_stream(blas, stream) != rocblas_status_success ||
        rocblas_set_pointer_mode(blas, rocblas_pointer_mode_host) != rocblas_status_success ||
        rocblas_set_atomics_mode(blas, rocblas_atomics_not_allowed) != rocblas_status_success ||
        rocblas_set_workspace(blas, blas_ws.get(), blas_ws.size()) != rocblas_status_success) {
        throw std::runtime_error("rocBLAS init failed");
    }

    layers.resize(kLayers);
    for (int L = 0; L < kLayers; ++L) {
        Layer& ly = layers[L];
        const std::string p = block_prefix(L);
        ly.sparse = L % 4 == 3;
        ly.attn = load_hc(w, p + "hc_attn", true);
        ly.ffn = load_hc(w, p + "hc_ffn", true);
        if (!ly.sparse) {
            ly.qkv_gate = upload_weight(w.tensor(p + "attn_qkv_gate.weight"));
            ly.beta_alpha = upload_weight(w.tensor(p + "ssm_beta_alpha.weight"));
            ly.ssm_out = upload_weight(w.tensor(p + "ssm_out.weight"));
            take(ly.qkv_gate);
            take(ly.beta_alpha);
            take(ly.ssm_out);
            ly.conv = upload_f32(w.tensor(p + "ssm_conv1d.weight"), 8192 * 4);
            ly.decay = upload_f32(w.tensor(p + "ssm_a"), 32);
            ly.bias = upload_f32(w.tensor(p + "ssm_dt.bias"), 32);
            ly.dnorm = upload_f32(w.tensor(p + "ssm_norm.weight"), 128);
        } else {
            ly.attn_q = upload_weight(w.tensor(p + "attn_q.weight"));
            const GgufTensor* kvi[4] = {&w.tensor(p + "attn_k.weight"), &w.tensor(p + "attn_v.weight"),
                                        &w.tensor(p + "indexer.q_proj.weight"), &w.tensor(p + "indexer.k_proj.weight")};
            ly.kvi = upload_weight(std::span<const GgufTensor* const>(kvi, 4));
            ly.attn_out = upload_weight(w.tensor(p + "attn_output.weight"));
            take(ly.attn_q);
            take(ly.kvi);
            take(ly.attn_out);
            ly.q_norm = upload_f32(w.tensor(p + "attn_q_norm.weight"), 256);
            ly.k_norm = upload_f32(w.tensor(p + "attn_k_norm.weight"), 256);
            ly.iq_norm = upload_f32(w.tensor(p + "indexer.q_norm.weight"), 128);
            ly.ik_norm = upload_f32(w.tensor(p + "indexer.k_norm.weight"), 128);
        }
        const GgufTensor* router[2] = {&w.tensor(p + "ffn_gate_inp.weight"), &w.tensor(p + "ffn_gate_inp_shexp.weight")};
        ly.router = upload_weight(std::span<const GgufTensor* const>(router, 2));
        const GgufTensor* gu[2] = {&w.tensor(p + "ffn_gate_shexp.weight"), &w.tensor(p + "ffn_up_shexp.weight")};
        ly.sh_gu = upload_weight(std::span<const GgufTensor* const>(gu, 2));
        ly.sh_down = upload_weight(w.tensor(p + "ffn_down_shexp.weight"));
        take(ly.router);
        take(ly.sh_gu);
        take(ly.sh_down);
        ly.eg = &w.tensor(p + "ffn_gate_exps.weight");
        ly.eu = &w.tensor(p + "ffn_up_exps.weight");
        ly.ed = &w.tensor(p + "ffn_down_exps.weight");
    }

    ple_key = upload_weight(w.tensor("blk.1.ple_key.weight"));
    ple_value = upload_weight(w.tensor("blk.1.ple_value.weight"));
    take(ple_key);
    take(ple_value);
    ple_nk = upload_f32(w.tensor("blk.1.ple_norm_key.weight"), kTotal);
    ple_nq = upload_f32(w.tensor("blk.1.ple_norm_query.weight"), kTotal);
    ple_nc = upload_f32(w.tensor("blk.1.ple_norm_conv.weight"), kTotal);
    {
        const auto& ct = w.tensor("blk.1.ple_conv1d.weight");
        if (ct.type != 30 || ct.bytes.size() != 4u * kTotal * 2) throw std::runtime_error("unexpected ple_conv1d layout");
        std::vector<float> conv(4 * kTotal);
        for (std::size_t i = 0; i < conv.size(); ++i) {
            std::uint16_t bits;
            std::memcpy(&bits, ct.bytes.data() + i * 2, 2);
            conv[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
        }
        ple_conv = upload_host_f32(conv);
    }
    head_hc = load_hc(w, "output_hc", false);
    head_out = upload_weight(w.tensor("output.weight"));
    take(head_out);
    bytes += 4u * kTotal * 4;
    max_spec = std::clamp(env_int("GFX900_MAX_SPEC", 3), 0, 4);
    {
        const int dv_env = env_int("GFX900_MTP_DRAFT_VOCAB", 65536);
        mtp_draft_vocab = (dv_env <= 0 || dv_env >= kVocab) ? kVocab : std::max(1024, dv_env);
    }
    fp16_gemm_mode = std::clamp(env_int("GFX900_FP16_GEMM", 1), 0, 2);
    use_hybrid = (env_int("GFX900_NO_HYBRID", 0) == 0);
    if (w.metadata_unsigned("qwen4exp.nextn_predict_layers").value_or(0) == 1 && env_int("GFX900_NO_MTP", 0) == 0) {
        mtp.present = true;
        const std::string mp = "blk.40.";
        mtp.eh_proj = upload_weight(w.tensor(mp + "nextn.eh_proj.weight"));
        mtp.enorm = upload_f32(w.tensor(mp + "nextn.enorm.weight"), kW);
        mtp.hnorm = upload_f32(w.tensor(mp + "nextn.hnorm.weight"), kTotal);
        mtp.hc_head = load_hc(w, mp + "nextn.hc_head", false);
        mtp.attn_hc = load_hc(w, mp + "hc_attn", true);
        mtp.ffn_hc = load_hc(w, mp + "hc_ffn", true);
        mtp.attn_q = upload_weight(w.tensor(mp + "attn_q.weight"));
        const GgufTensor* mkv[2] = {&w.tensor(mp + "attn_k.weight"), &w.tensor(mp + "attn_v.weight")};
        mtp.kvi = upload_weight(std::span<const GgufTensor* const>(mkv, 2));
        const GgufTensor* midx[2] = {&w.tensor(mp + "indexer.q_proj.weight"), &w.tensor(mp + "indexer.k_proj.weight")};
        mtp.idx_qk = upload_weight(std::span<const GgufTensor* const>(midx, 2));
        mtp.attn_out = upload_weight(w.tensor(mp + "attn_output.weight"));
        mtp.q_norm = upload_f32(w.tensor(mp + "attn_q_norm.weight"), 256);
        mtp.k_norm = upload_f32(w.tensor(mp + "attn_k_norm.weight"), 256);
        mtp.iq_norm = upload_f32(w.tensor(mp + "indexer.q_norm.weight"), 128);
        mtp.ik_norm = upload_f32(w.tensor(mp + "indexer.k_norm.weight"), 128);
        const GgufTensor* mr[2] = {&w.tensor(mp + "ffn_gate_inp.weight"), &w.tensor(mp + "ffn_gate_inp_shexp.weight")};
        mtp.router = upload_weight(std::span<const GgufTensor* const>(mr, 2));
        const GgufTensor* mgu[2] = {&w.tensor(mp + "ffn_gate_shexp.weight"), &w.tensor(mp + "ffn_up_shexp.weight")};
        mtp.sh_gu = upload_weight(std::span<const GgufTensor* const>(mgu, 2));
        mtp.sh_down = upload_weight(w.tensor(mp + "ffn_down_shexp.weight"));
        take(mtp.eh_proj); take(mtp.attn_q); take(mtp.kvi); take(mtp.idx_qk); take(mtp.attn_out);
        take(mtp.router); take(mtp.sh_gu); take(mtp.sh_down);
        bytes += (kW + kTotal + 256 + 256 + 128 + 128) * 4;
        tensors += 6;

        const auto& eg = w.tensor(mp + "ffn_gate_exps.weight");
        const auto& eu = w.tensor(mp + "ffn_up_exps.weight");
        const auto& ed = w.tensor(mp + "ffn_down_exps.weight");
        if (eg.type != 12 || eu.type != 12 || ed.type != 12) {
            throw std::runtime_error("unexpected blk.40 expert format (expected Q4_K)");
        }
        const std::size_t g_bytes = 512ull * 8 * 144;
        const std::size_t u_bytes = 512ull * 8 * 144;
        const std::size_t d_bytes = 2048ull * 2 * 144;
        mtp.up_off = g_bytes;
        mtp.down_off = g_bytes + u_bytes;
        mtp.exp_stride = g_bytes + u_bytes + d_bytes;
        const std::size_t total_exp_bytes = 256ull * mtp.exp_stride;
        K(hipHostMalloc(&mtp.exps_pinned, total_exp_bytes, hipHostMallocMapped));
        auto* dst = static_cast<std::uint8_t*>(mtp.exps_pinned);
        for (std::size_t e = 0; e < 256; ++e) {
            std::memcpy(dst + e * mtp.exp_stride, eg.bytes.data() + e * g_bytes, g_bytes);
            std::memcpy(dst + e * mtp.exp_stride + mtp.up_off, eu.bytes.data() + e * u_bytes, u_bytes);
            std::memcpy(dst + e * mtp.exp_stride + mtp.down_off, ed.bytes.data() + e * d_bytes, d_bytes);
        }
        void* dptr = nullptr;
        K(hipHostGetDevicePointer(&dptr, dst, 0));
        mtp.exps_dev = static_cast<const std::uint8_t*>(dptr);
        mtp.slot_of.fill(-1);
        mtp.score.fill(0.0f);
        mtp.cache_slots = std::clamp(env_int("GFX900_MTP_CACHE_SLOTS", 64), 0, 256);
        if (mtp.cache_slots > 0) {
            mtp.cache_pool = DevBuf(static_cast<std::size_t>(mtp.cache_slots) * mtp.exp_stride);
            mtp.owner.assign(static_cast<std::size_t>(mtp.cache_slots), -1);
        }
        constexpr std::size_t mptr_bytes = 256 * sizeof(const std::uint8_t*);
        mtp.d_ptrs = DevBuf(mptr_bytes);
        K(hipHostMalloc(reinterpret_cast<void**>(&mtp.h_ptrs), mptr_bytes, hipHostMallocDefault));
        for (std::size_t e = 0; e < 256; ++e) {
            mtp.h_ptrs[e] = mtp.exps_dev + e * mtp.exp_stride;
        }
        K(hipMemcpy(mtp.d_ptrs.get(), mtp.h_ptrs, mptr_bytes, hipMemcpyHostToDevice));
        std::fprintf(stderr, "hip_fast_mtp_cache_slots=%d hip_fast_mtp_cache_mib=%.1f\n", mtp.cache_slots,
                     static_cast<double>(mtp.cache_slots) * mtp.exp_stride / (1024.0 * 1024.0));
    }
    {
        std::vector<float> inv(rope_pairs);
        float f = 1.0f;
        for (int i = 0; i < rope_pairs; ++i) {
            inv[i] = f;
            f *= theta_scale;
        }
        rope_inv_freq = upload_host_f32(inv);
    }

    // Scratch for kChunk cells.
    const std::size_t T = kChunk;
    auto f = [](std::size_t n) { return DevBuf(n * 4); };
    constexpr std::size_t Td = kDenseSub;
    s.emb = f(T * kW);
    s.ngram = f(T * kW);
    s.res = f(T * kTotal);
    s.nrm = f(Td * kTotal);
    s.proj = f(Td * 260);
    s.low = f(Td * 256);
    s.inject = f(T * 4);
    s.gate = f(Td * kTotal);
    s.in = f(T * kW);
    s.ba = f(Td * 64);
    s.out = f(Td * kW);
    s.scores = f(kScoresCap);
    s.slot_map = DevBuf(Td * kMaxSel * 4);
    s.n_sels = DevBuf(Td * 4);
    s.spill = DevBuf(kSpillCap * qsa_slot_bytes);
    s.logits = f(T * 257);
    s.chosen = DevBuf(T * 8 * 4);
    s.wts = f(T * 8);
    s.gu = f(Td * 1024);
    s.sh = f(Td * 512);
    s.shout = f(T * kW);
    s.routed_gpu = f(T * kW);
    s.gemm_w_fp16 = DevBuf(12288ull * 2048 * 2);
    s.gemm_x_fp16 = DevBuf(Td * kTotal * 2);
    s.gemm_y_fp16 = DevBuf(Td * 12288 * 2);
    s.phase_buf = DevBuf(145ull * 1024 * 1024);
    {
        auto* base = s.phase_buf.get<std::uint8_t>();
        auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255); };
        std::size_t off = 0;
        s.qg = {base + off};
        off += align256((Td + 3) * 12288 * 4);
        s.qkv = {base + off};
        off += align256(Td * 8192 * 4);
        s.hidden = {base + off};
        off += align256(Td * 4096 * 4);
        if (off > s.phase_buf.size()) throw std::runtime_error("phase_buf overflow (DeltaNet)");

        off = 0;
        s.aq = {base + off};
        off += align256(Td * 8192 * 4);
        s.kvi = {base + off};
        off += align256(Td * 1664 * 4);
        s.qvec = {base + off};
        off += align256(Td * 4096 * 4);
        s.ctx = {base + off};
        off += align256(Td * 4096 * 4);
        if (off > s.phase_buf.size()) throw std::runtime_error("phase_buf overflow (QSA)");

        off = 0;
        s.plekey = {base + off};
        off += align256(Td * kTotal * 4);
        s.pleval = {base + off};
        off += align256(Td * kW * 4);
        if (off > s.phase_buf.size()) throw std::runtime_error("phase_buf overflow (PLE)");

        const std::size_t hid_sz = align256(T * 8 * 512 * 4);
        const std::size_t gate_full_sz = align256(T * 8 * 512 * 4);
        const std::size_t gate_sub_sz = align256(Td * 8 * 512 * 4);
        const std::size_t out_sub_sz = align256(Td * 8 * kW * 4);
        s.exp_hid = {base};
        s.exp_gate_tmp = {base + hid_sz};
        s.exp_out = {base + hid_sz + gate_sub_sz};
        if (hid_sz + gate_full_sz > s.phase_buf.size() || hid_sz + gate_sub_sz + out_sub_sz > s.phase_buf.size()) {
            throw std::runtime_error("phase_buf overflow (MoE)");
        }
    }
    s.iq_tiles = DevBuf(T * 8 * sizeof(IqPrefillTile));
    s.iq_pair_tok = DevBuf(T * 8 * sizeof(std::int32_t));
    s.iq_pair_wts = f(T * 8);
    s.iq_tok_pairs = DevBuf(Td * 8 * sizeof(std::int32_t));
    s.iq_tok_wts = f(Td * 8);
    s.iq_tok_cnt = DevBuf(Td * sizeof(std::int32_t));
    s.iq_num_tiles = DevBuf(sizeof(std::int32_t));
    s.iq_gmeta = DevBuf(static_cast<std::size_t>(kMaxGemmSlices) * 2 * sizeof(std::int32_t));
    s.iq_batch_ptrs = DevBuf(static_cast<std::size_t>(kMaxGemmSlices) * sizeof(const std::uint8_t*));
    s.meta = DevBuf(sizeof(DecodeMeta));
    s.mtp_meta = DevBuf(sizeof(DecodeMeta));
    s.all_chosen = DevBuf(static_cast<std::size_t>(kLayers) * 5 * 8 * sizeof(std::int32_t));
    s.head_logits = f(kVocab);
    if (mtp.present && max_spec > 0) {
        s.spec_logits = f(static_cast<std::size_t>(max_spec + 1) * kVocab);
        s.spec_toks = DevBuf(static_cast<std::size_t>(max_spec + 1) * sizeof(std::uint32_t));
        s.spec_prob = DevBuf(sizeof(float));
        s.mtp_eh_in = f(4ull * 128 * 4096);
        s.mtp_h_chunk = f(128ull * kTotal);
        s.dn_state_snap = DevBuf(static_cast<std::size_t>(max_spec) * 30 * 32 * 128 * 128 * 2);
        s.dn_hist_snap = DevBuf(static_cast<std::size_t>(max_spec) * 30 * 3 * 8192 * 4);
        s.ple_hist_snap = DevBuf(static_cast<std::size_t>(max_spec) * 9 * kTotal * 4);
        s.qsa_tail_snap = DevBuf(static_cast<std::size_t>(max_spec) * 10 * 3 * 128 * 2);
        s.mtp_tail_snap = DevBuf(3 * 128 * 2);
        s.h_spec_toks = HostBuf(static_cast<std::size_t>(max_spec + 1) * sizeof(std::uint32_t));
        s.h_spec_prob = HostBuf(sizeof(float));
    }
    s.h_emb = HostBuf(T * kW * 4);
    s.h_ngram = HostBuf(T * kW * 4);
    s.h_chosen = HostBuf(T * 8 * 4);
    s.h_wts = HostBuf(T * 8 * 4);
    s.h_scores = HostBuf(kScoresCap * 4);
    s.h_map = HostBuf(Td * kMaxSel * 4);
    s.h_n_sels = HostBuf(Td * 4);
    s.h_spill = HostBuf(kSpillCap * qsa_slot_bytes);
    s.h_tiles = HostBuf(T * 8 * sizeof(IqPrefillTile));
    s.h_pair_tok = HostBuf(T * 8 * sizeof(std::int32_t));
    s.h_pair_wts = HostBuf(T * 8 * sizeof(float));
    s.h_tok_pairs = HostBuf(Td * 8 * sizeof(std::int32_t));
    s.h_tok_wts = HostBuf(Td * 8 * sizeof(float));
    s.h_tok_cnt = HostBuf(Td * sizeof(std::int32_t));
    s.h_gmeta = HostBuf(static_cast<std::size_t>(kMaxGemmSlices) * 2 * sizeof(std::int32_t));
    s.h_batch_ptrs = HostBuf(static_cast<std::size_t>(kMaxGemmSlices) * sizeof(const std::uint8_t*));
    s.h_meta = HostBuf(sizeof(DecodeMeta));
    s.h_mtp_meta = HostBuf(sizeof(DecodeMeta));
    s.h_logits = HostBuf(static_cast<std::size_t>(kVocab) * 4);
    s.h_all_chosen = HostBuf(static_cast<std::size_t>(kLayers) * 5 * 8 * sizeof(std::int32_t));
    iq_tables = upload_iq_tables();
    std::array<const GgufTensor*, kLayers> eg_ptrs{}, eu_ptrs{}, ed_ptrs{};
    for (int L = 0; L < kLayers; ++L) {
        eg_ptrs[L] = layers[L].eg;
        eu_ptrs[L] = layers[L].eu;
        ed_ptrs[L] = layers[L].ed;
    }
    arena.init(eg_ptrs, eu_ptrs, ed_ptrs, threads);
    cache.init(arena, env_int("GFX900_EXPERT_CACHE_MIB", -1), ring_slots);
    if (use_hybrid && cache.enabled()) {
        hybrid = std::make_unique<HybridCpuPool>(env_int("GFX900_HYBRID_THREADS", 6));
    }
    std::size_t free1 = 0, total1 = 0;
    K(hipMemGetInfo(&free1, &total1));
    vram_total_used = free0 > free1 ? (free0 - free1) : 0;
    std::fprintf(stderr, "hip_fast_vram_bytes=%zu hip_fast_vram_alloc=%zu hip_fast_tensors=%zu\n",
                 bytes, vram_total_used, tensors);
    publish_telemetry();
}

HipFastContext::HipFastContext(const GgufFile& weights) : impl_(std::make_unique<Impl>(weights)) {}
HipFastContext::~HipFastContext() = default;
std::size_t HipFastContext::resident_bytes() const noexcept { return impl_->bytes; }
std::size_t HipFastContext::resident_tensors() const noexcept { return impl_->tensors; }
HipFastContext::Telemetry HipFastContext::telemetry() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->telemetry_mu);
    return impl_->cached_telemetry;
}

// ------------------------------------------------------------------------------------------
// State: one sequence
// ------------------------------------------------------------------------------------------
struct HipFastState::Impl {
    using Ctx = HipFastContext::Impl;

    struct Qsa {
        DevBuf tail, pooled, ring;
        std::vector<HostBuf> store; // evicted slots, kStoreChunk positions per chunk
    };

    Impl(HipFastContext& ctx, const GgufFile& weights, const GgufFile& ngram_shard)
        : c(ctx.impl()), emb(weights), ngram(weights, ngram_shard) {
        ring = c.ring_slots;
        dn_state.resize(kLayers);
        dn_hist.resize(kLayers);
        qsa.resize(kLayers);
        for (int L = 0; L < kLayers; ++L) {
            if (L % 4 != 3) {
                dn_state[L] = DevBuf(32ull * 128 * 128 * 2);
                dn_hist[L] = DevBuf(3ull * 8192 * 4);
                K(hipMemset(dn_state[L].get(), 0, dn_state[L].size()));
                K(hipMemset(dn_hist[L].get(), 0, dn_hist[L].size()));
            } else {
                qsa[L].tail = DevBuf(3 * 128 * 2);
                qsa[L].pooled = DevBuf(static_cast<std::size_t>(kMaxCells / kPoolSize) * 128 * 2);
                qsa[L].ring = DevBuf(static_cast<std::size_t>(ring) * qsa_slot_bytes);
            }
        }
        if (c.mtp.present && c.max_spec > 0) {
            mtp_qsa.tail = DevBuf(3 * 128 * 2);
            mtp_qsa.pooled = DevBuf(static_cast<std::size_t>(kMaxCells / kPoolSize) * 128 * 2);
            mtp_qsa.ring = DevBuf(static_cast<std::size_t>(ring) * qsa_slot_bytes);
            mtp_h_last = DevBuf(kTotal * 4);
            mtp_h_draft = DevBuf(kTotal * 4);
            mtp_h_verify = DevBuf(
                std::max<std::size_t>(static_cast<std::size_t>(c.max_spec + 1), static_cast<std::size_t>(kChunk / 128)) *
                kTotal * 4);
        }
        gemm_experts.reserve(256);
        gemm_slices.reserve(kMaxGemmSlices);
        resident_batch.reserve(256);
        miss_experts.reserve(256);
        entries.reserve(static_cast<std::size_t>(kChunk) * 8);
        staged_misses.reserve(256);
        stage_batch.reserve(ExpertCache::kStagingSlots);
        ple_hist = DevBuf(9ull * kTotal * 4);
        K(hipMemset(ple_hist.get(), 0, ple_hist.size()));
        if (weights.metadata_unsigned("qwen4exp.ple.image_token_id").value_or(0) != kImageToken) image_ok = false;
        use_graph = (env_int("GFX900_NO_GRAPH", 0) == 0);
    }

    ~Impl() {
        if (decode_graph) {
            (void)hipGraphExecDestroy(decode_graph);
            decode_graph = nullptr;
        }
        for (auto& g : verify_graphs) {
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
        for (auto& g : mtp_draft_graphs) {
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
        for (auto& g : mtp_refresh_graphs) {
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }

    void sync() { K(hipStreamSynchronize(c.stream)); }

    void mat_mul(const WeightView& w, const float* x, std::size_t x_stride, float* y, std::size_t y_stride, int nb,
                 std::size_t width, std::size_t rows) {
        auto& S = c.s;
        const auto st = c.stream;
        if (nb < 16 || rows * width > 12288ull * 2048) {
            K(launch_gemv(w, x, x_stride, y, y_stride, nb, width, rows, st));
            return;
        }
        if (c.fp16_gemm_mode == 1 && width <= 2048 &&
            rows * static_cast<std::size_t>(nb) <= static_cast<std::size_t>(kDenseSub) * 12288) {
            K(launch_f32_to_fp16_nt(x, x_stride, S.gemm_x_fp16.get<std::uint16_t>(), width, nb, st));
            K(launch_dequant_to_fp16_nt(w, S.gemm_w_fp16.get<std::uint16_t>(), width, rows, st));
            const std::uint16_t alpha_h = 0x3c00u; // 1.0 in IEEE FP16
            const std::uint16_t beta_h = 0x0000u;  // 0.0 in IEEE FP16
            const rocblas_status st_blas = rocblas_gemm_ex(
                c.blas, rocblas_operation_none, rocblas_operation_transpose,
                static_cast<rocblas_int>(rows), static_cast<rocblas_int>(nb), static_cast<rocblas_int>(width),
                &alpha_h,
                S.gemm_w_fp16.get(), rocblas_datatype_f16_r, static_cast<rocblas_int>(rows),
                S.gemm_x_fp16.get(), rocblas_datatype_f16_r, static_cast<rocblas_int>(nb),
                &beta_h,
                S.gemm_y_fp16.get(), rocblas_datatype_f16_r, static_cast<rocblas_int>(rows),
                S.gemm_y_fp16.get(), rocblas_datatype_f16_r, static_cast<rocblas_int>(rows),
                rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
            if (st_blas != rocblas_status_success) {
                throw std::runtime_error("rocblas_gemm_ex (HH_FP16 NT) failed: " + std::to_string(static_cast<int>(st_blas)));
            }
            K(launch_fp16_to_f32(S.gemm_y_fp16.get<std::uint16_t>(), y, y_stride, rows, nb, st));
            return;
        }
        K(launch_f32_to_fp16(x, x_stride, S.gemm_x_fp16.get<std::uint16_t>(), width, nb, st));
        K(launch_dequant_to_fp16(w, S.gemm_w_fp16.get<std::uint16_t>(), width, rows, st));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const rocblas_status st_blas = rocblas_gemm_ex(
            c.blas, rocblas_operation_transpose, rocblas_operation_none,
            static_cast<rocblas_int>(rows), static_cast<rocblas_int>(nb), static_cast<rocblas_int>(width),
            &alpha,
            S.gemm_w_fp16.get(), rocblas_datatype_f16_r, static_cast<rocblas_int>(width),
            S.gemm_x_fp16.get(), rocblas_datatype_f16_r, static_cast<rocblas_int>(width),
            &beta,
            y, rocblas_datatype_f32_r, static_cast<rocblas_int>(y_stride),
            y, rocblas_datatype_f32_r, static_cast<rocblas_int>(y_stride),
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (st_blas != rocblas_status_success) {
            throw std::runtime_error("rocblas_gemm_ex failed: " + std::to_string(static_cast<int>(st_blas)));
        }
    }

    // ---- hyper-connection mix: S.res[tok_off..] -> S.in[tok_off..] (+ S.inject[tok_off..]) ----
    void hc_mix_at(const Ctx::HC& h, int tok_off, int n) {
        auto& S = c.s;
        const auto st = c.stream;
        const float* res_ptr = S.res.get<float>() + static_cast<std::size_t>(tok_off) * kTotal;
        float* in_ptr = S.in.get<float>() + static_cast<std::size_t>(tok_off) * kW;
        float* inj_ptr = S.inject.get<float>() + static_cast<std::size_t>(tok_off) * 4;
        K(launch_hc_rmsnorm(res_ptr, h.norm.get<float>(), S.nrm.get<float>(), c.eps, n, st));
        mat_mul(h.down.view, S.nrm.get<float>(), kTotal, S.proj.get<float>(), 260, n, kTotal, 260);
        K(launch_hc_low_silu(S.proj.get<float>(), 260, S.low.get<float>(), inj_ptr, n, st));
        mat_mul(h.up.view, S.low.get<float>(), 256, S.gate.get<float>(), kTotal, n, 256, kTotal);
        K(launch_hc_mix(S.nrm.get<float>(), S.gate.get<float>(), in_ptr, n, st));
    }

    void hc_mix(const Ctx::HC& h, int n) { hc_mix_at(h, 0, n); }

    void ple_dyn() {
        auto& S = c.s;
        const auto st = c.stream;
        K(launch_gemv(c.ple_key.view, S.ngram.get<float>(), kW, S.plekey.get<float>(), kTotal, 1, kW, kTotal, st));
        K(launch_gemv(c.ple_value.view, S.ngram.get<float>(), kW, S.pleval.get<float>(), kW, 1, kW, kW, st));
        K(launch_ple_step_dyn(S.plekey.get<float>(), S.pleval.get<float>(), c.ple_nk.get<float>(),
                              c.ple_nq.get<float>(), c.ple_nc.get<float>(), c.ple_conv.get<float>(),
                              ple_hist.get<float>(), S.meta.get<DecodeMeta>(), S.res.get<float>(), c.eps, st));
    }

    void ple(int n) {
        auto& S = c.s;
        const auto st = c.stream;
        for (int off = 0; off < n; off += kDenseSub) {
            const int sn = std::min(kDenseSub, n - off);
            const float* ng_ptr = S.ngram.get<float>() + static_cast<std::size_t>(off) * kW;
            mat_mul(c.ple_key.view, ng_ptr, kW, S.plekey.get<float>(), kTotal, sn, kW, kTotal);
            mat_mul(c.ple_value.view, ng_ptr, kW, S.pleval.get<float>(), kW, sn, kW, kW);
            for (int t = 0; t < sn; ++t) {
                K(launch_ple_step(S.plekey.get<float>() + static_cast<std::size_t>(t) * kTotal,
                                  S.pleval.get<float>() + static_cast<std::size_t>(t) * kW, c.ple_nk.get<float>(),
                                  c.ple_nq.get<float>(), c.ple_nc.get<float>(), c.ple_conv.get<float>(),
                                  ple_hist.get<float>(), ple_oldest,
                                  S.res.get<float>() + static_cast<std::size_t>(off + t) * kTotal, c.eps, st));
                ple_oldest = (ple_oldest + 1) % 9;
            }
        }
    }

    void delta_layer(int L, int n) {
        auto& S = c.s;
        auto& lw = c.layers[L];
        const auto st = c.stream;
        float* qg = S.qg.get<float>() + 3 * 12288; // three leading rows stay free for symmetry with the CPU ring
        for (int off = 0; off < n; off += kDenseSub) {
            const int sn = std::min(kDenseSub, n - off);
            hc_mix_at(lw.attn, off, sn);
            const float* in_ptr = S.in.get<float>() + static_cast<std::size_t>(off) * kW;
            float* res_ptr = S.res.get<float>() + static_cast<std::size_t>(off) * kTotal;
            const float* inj_ptr = S.inject.get<float>() + static_cast<std::size_t>(off) * 4;
            mat_mul(lw.qkv_gate.view, in_ptr, kW, qg, 12288, sn, kW, 12288);
            mat_mul(lw.beta_alpha.view, in_ptr, kW, S.ba.get<float>(), 64, sn, kW, 64);
            K(launch_dn_conv_norm(qg, 12288, dn_hist[L].get<float>(), lw.conv.get<float>(), S.qkv.get<float>(), c.eps,
                                  sn, st));
            K(launch_dn_recurrence(S.qkv.get<float>(), qg, 12288, S.ba.get<float>(), lw.decay.get<float>(),
                                   lw.bias.get<float>(), lw.dnorm.get<float>(), dn_state[L].get<std::uint16_t>(),
                                   S.hidden.get<float>(), c.eps, sn, st));
            K(launch_dn_hist_update(qg, 12288, dn_hist[L].get<float>(), sn, st));
            mat_mul(lw.ssm_out.view, S.hidden.get<float>(), 4096, S.out.get<float>(), kW, sn, 4096, kW);
            K(launch_hc_combine(res_ptr, S.out.get<float>(), inj_ptr, sn, st));
        }
    }

    std::uint8_t* store_slot(int L, std::size_t pos) {
        auto& store = (L == kLayers) ? mtp_qsa.store : qsa[L].store;
        const std::size_t chunk = pos / kStoreChunk;
        while (store.size() <= chunk) store.emplace_back(static_cast<std::size_t>(kStoreChunk) * qsa_slot_bytes);
        return store[chunk].get<std::uint8_t>() + (pos % kStoreChunk) * qsa_slot_bytes;
    }

    void qsa_layer_dyn(int L) {
        auto& S = c.s;
        auto& lw = c.layers[L];
        auto& q = qsa[L];
        const auto st = c.stream;
        const auto* meta = S.meta.get<DecodeMeta>();
        const auto* inv_freq = c.rope_inv_freq.get<float>();
        hc_mix(lw.attn, 1);
        K(launch_gemv(lw.attn_q.view, S.in.get<float>(), kW, S.aq.get<float>(), 8192, 1, kW, 8192, st));
        K(launch_gemv(lw.kvi.view, S.in.get<float>(), kW, S.kvi.get<float>(), 1664, 1, kW, 1664, st));
        float* kvi_t = S.kvi.get<float>();
        float* aq_t = S.aq.get<float>();
        K(launch_qsa_pool_store_dyn(kvi_t + 1536, q.tail.get<std::uint16_t>(), q.pooled.get<std::uint16_t>(),
                                    lw.ik_norm.get<float>(), c.eps, inv_freq, meta, st));
        K(launch_qsa_qkv_prep_dyn(aq_t, kvi_t, kvi_t + 512, lw.q_norm.get<float>(), lw.k_norm.get<float>(), c.eps,
                                  inv_freq, meta, S.qvec.get<float>(), q.ring.get<std::uint8_t>(), st));
        K(launch_qsa_attend_dyn(S.qvec.get<float>(), aq_t, q.ring.get<std::uint8_t>(), meta, S.ctx.get<float>(), st));
        K(launch_gemv(lw.attn_out.view, S.ctx.get<float>(), 4096, S.out.get<float>(), kW, 1, 4096, kW, st));
        K(launch_hc_combine(S.res.get<float>(), S.out.get<float>(), S.inject.get<float>(), 1, st));
    }

    void qsa_body(Qsa& q, const Ctx::HC& attn_hc, const DevWeight& attn_q, const DevWeight& kvi,
                  const DevWeight* idx_qk, const DevWeight& attn_out, const DevBuf& q_norm, const DevBuf& k_norm,
                  const DevBuf& iq_norm, const DevBuf& ik_norm, int n, std::size_t base, const RopePosition* ropes,
                  bool save_tail_snaps, int qsa_idx, bool kv_only = false) {
        auto& S = c.s;
        const auto st = c.stream;
        for (int off = 0; off < n; off += kDenseSub) {
            const int sn = std::min(kDenseSub, n - off);
            const std::size_t base_sub = base + static_cast<std::size_t>(off);
            const RopePosition* ropes_sub = ropes ? (ropes + off) : nullptr;
            const float* in_ptr = S.in.get<float>() + static_cast<std::size_t>(off) * kW;
            float* res_ptr = S.res.get<float>() + static_cast<std::size_t>(off) * kTotal;
            const float* inj_ptr = S.inject.get<float>() + static_cast<std::size_t>(off) * 4;
            hc_mix_at(attn_hc, off, sn);
            if (!kv_only) {
                mat_mul(attn_q.view, in_ptr, kW, S.aq.get<float>(), 8192, sn, kW, 8192);
            }
            if (idx_qk) {
                mat_mul(kvi.view, in_ptr, kW, S.kvi.get<float>(), 1664, sn, kW, 1024);
                mat_mul(idx_qk->view, in_ptr, kW, S.kvi.get<float>() + 1024, 1664, sn, kW, 640);
            } else {
                mat_mul(kvi.view, in_ptr, kW, S.kvi.get<float>(), 1664, sn, kW, 1664);
            }
            if (sn > 1 && ropes_sub == nullptr) {
                const std::size_t ring_u = static_cast<std::size_t>(ring);
                if (base_sub + static_cast<std::size_t>(sn) > ring_u) {
                    const std::size_t ev_beg = std::max(base_sub, ring_u);
                    for (std::size_t p = ev_beg; p < base_sub + static_cast<std::size_t>(sn); ++p) {
                        std::uint8_t* ring_slot = q.ring.get<std::uint8_t>() + (p % ring_u) * qsa_slot_bytes;
                        K(hipMemcpyAsync(store_slot(qsa_idx, p - ring_u), ring_slot, qsa_slot_bytes,
                                         hipMemcpyDeviceToHost, st));
                    }
                }
                const auto* inv_freq = c.rope_inv_freq.get<float>();
                if (save_tail_snaps) {
                    for (int t = 0; t < sn; ++t) {
                        K(launch_qsa_pool_store_batch(S.kvi.get<float>() + static_cast<std::size_t>(t) * 1664,
                                                      q.tail.get<std::uint16_t>(), q.pooled.get<std::uint16_t>(),
                                                      ik_norm.get<float>(), c.eps, inv_freq,
                                                      static_cast<int>(base_sub + t), 1, st));
                        if (t < sn - 1) {
                            std::uint16_t* dst = S.qsa_tail_snap.get<std::uint16_t>() +
                                                 static_cast<std::size_t>(t * 10 + (qsa_idx >> 2)) * 3 * 128;
                            K(hipMemcpyAsync(dst, q.tail.get(), 3 * 128 * 2, hipMemcpyDeviceToDevice, st));
                        }
                    }
                } else {
                    K(launch_qsa_pool_store_batch(S.kvi.get<float>(), q.tail.get<std::uint16_t>(),
                                                  q.pooled.get<std::uint16_t>(), ik_norm.get<float>(), c.eps, inv_freq,
                                                  static_cast<int>(base_sub), sn, st));
                }
                K(launch_qsa_qkv_prep_batch(S.aq.get<float>(), S.kvi.get<float>(), q_norm.get<float>(),
                                            k_norm.get<float>(), c.eps, inv_freq, static_cast<int>(base_sub), ring, sn,
                                            S.qvec.get<float>(), q.ring.get<std::uint8_t>(), st));
                if (kv_only) continue;

                int n_causal = 0;
                while (n_causal < sn) {
                    const std::size_t p = base_sub + n_causal;
                    const std::size_t pools = p / kPoolSize + (((p + 1) % kPoolSize == 0) ? 1 : 0);
                    if (pools > static_cast<std::size_t>(kPoolBudget) || p >= ring_u) break;
                    ++n_causal;
                }
                if (n_causal > 0) {
                    K(launch_qsa_attend_causal_batch(S.qvec.get<float>(), S.aq.get<float>(), q.ring.get<std::uint8_t>(),
                                                     ring, static_cast<int>(base_sub), n_causal, S.ctx.get<float>(),
                                                     st));
                }
                for (int t0 = n_causal; t0 < sn;) {
                    const std::size_t p_last = base_sub + sn - 1;
                    const std::size_t max_pools_est = std::max<std::size_t>(1, (p_last + 1) / kPoolSize);
                    const int b_len = static_cast<int>(
                        std::min<std::size_t>(sn - t0, std::max<std::size_t>(1, kScoresCap / max_pools_est)));
                    const int max_pools = static_cast<int>((base_sub + t0 + b_len) / kPoolSize);
                    K(launch_qsa_index_score_batch(S.kvi.get<float>() + static_cast<std::size_t>(t0) * 1664,
                                                   q.pooled.get<std::uint16_t>(), max_pools, iq_norm.get<float>(), c.eps,
                                                   inv_freq, static_cast<int>(base_sub + t0), b_len,
                                                   S.scores.get<float>(), st));
                    K(hipMemcpyAsync(S.h_scores.get(), S.scores.get(),
                                     static_cast<std::size_t>(b_len) * max_pools * 4, hipMemcpyDeviceToHost, st));
                    sync();

                    int sub_start = 0;
                    int sub_cnt = 0;
                    int spilled = 0;
                    auto flush_mapped = [&](bool need_sync) {
                        if (sub_cnt <= 0) return;
                        const int tok_off = t0 + sub_start;
                        K(hipMemcpyAsync(S.slot_map.get(), S.h_map.get(),
                                         static_cast<std::size_t>(sub_cnt) * kMaxSel * 4, hipMemcpyHostToDevice, st));
                        K(hipMemcpyAsync(S.n_sels.get(), S.h_n_sels.get(), static_cast<std::size_t>(sub_cnt) * 4,
                                         hipMemcpyHostToDevice, st));
                        if (spilled > 0) {
                            K(hipMemcpyAsync(S.spill.get(), S.h_spill.get(),
                                             static_cast<std::size_t>(spilled) * qsa_slot_bytes, hipMemcpyHostToDevice,
                                             st));
                        }
                        K(launch_qsa_attend_mapped_batch(S.qvec.get<float>() + static_cast<std::size_t>(tok_off) * 4096,
                                                         S.aq.get<float>() + static_cast<std::size_t>(tok_off) * 8192,
                                                         q.ring.get<std::uint8_t>(), ring, S.spill.get<std::uint8_t>(),
                                                         S.slot_map.get<std::int32_t>(), S.n_sels.get<std::int32_t>(),
                                                         kMaxSel, sub_cnt,
                                                         S.ctx.get<float>() + static_cast<std::size_t>(tok_off) * 4096,
                                                         st));
                        if (need_sync) sync();
                        spilled = 0;
                        sub_cnt = 0;
                    };

                    if (base_sub + static_cast<std::size_t>(t0 + b_len) <= ring_u && b_len >= 16) {
                        std::atomic<bool> bad_score{false};
                        std::int32_t* h_map_base = S.h_map.get<std::int32_t>();
                        std::int32_t* h_nsel_base = S.h_n_sels.get<std::int32_t>();
                        const float* scores_base = S.h_scores.get<float>();
#pragma omp parallel num_threads(c.threads)
                        {
                            std::vector<std::pair<float, std::size_t>> lsc;
#pragma omp for schedule(static)
                            for (int t = 0; t < b_len; ++t) {
                                const std::size_t p = base_sub + t0 + t;
                                const std::size_t pools = p / kPoolSize + (((p + 1) % kPoolSize == 0) ? 1 : 0);
                                const float* sc = scores_base + static_cast<std::size_t>(t) * max_pools;
                                lsc.resize(pools);
                                for (std::size_t i = 0; i < pools; ++i) {
                                    if (!std::isfinite(sc[i])) bad_score.store(true, std::memory_order_relaxed);
                                    lsc[i] = {sc[i], i};
                                }
                                const auto middle = lsc.begin() + kPoolBudget;
                                std::nth_element(lsc.begin(), middle, lsc.end(), [](const auto& a, const auto& b) {
                                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                                });
                                std::sort(lsc.begin(), middle,
                                          [](const auto& a, const auto& b) { return a.second < b.second; });
                                std::int32_t* hm = h_map_base + static_cast<std::size_t>(t) * kMaxSel;
                                int j = 0;
                                for (auto it = lsc.begin(); it != middle; ++it) {
                                    const std::size_t base_idx = it->second * kPoolSize;
                                    for (int o = 0; o < kPoolSize; ++o) hm[j++] = static_cast<std::int32_t>(base_idx + o);
                                }
                                for (std::size_t i = pools * kPoolSize; i <= p; ++i) hm[j++] = static_cast<std::int32_t>(i);
                                h_nsel_base[t] = j;
                            }
                        }
                        if (bad_score.load(std::memory_order_relaxed)) {
                            throw std::runtime_error("non-finite Qwen4 indexer score");
                        }
                        sub_cnt = b_len;
                    } else {
                        for (int t = 0; t < b_len; ++t) {
                            if (sub_cnt > 0 && spilled + kMaxSel > static_cast<int>(kSpillCap)) {
                                flush_mapped(true);
                                sub_start = t;
                            }
                            const std::size_t p = base_sub + t0 + t;
                            const std::size_t pools = p / kPoolSize + (((p + 1) % kPoolSize == 0) ? 1 : 0);
                            const float* sc = S.h_scores.get<float>() + static_cast<std::size_t>(t) * max_pools;
                            scored.resize(pools);
                            for (std::size_t i = 0; i < pools; ++i) {
                                if (!std::isfinite(sc[i])) throw std::runtime_error("non-finite Qwen4 indexer score");
                                scored[i] = {sc[i], i};
                            }
                            const auto middle = scored.begin() + kPoolBudget;
                            std::nth_element(scored.begin(), middle, scored.end(), [](const auto& a, const auto& b) {
                                return a.first != b.first ? a.first > b.first : a.second < b.second;
                            });
                            std::sort(scored.begin(), middle,
                                      [](const auto& a, const auto& b) { return a.second < b.second; });
                            std::int32_t* hm = S.h_map.get<std::int32_t>() + static_cast<std::size_t>(sub_cnt) * kMaxSel;
                            std::uint8_t* hs = S.h_spill.get<std::uint8_t>();
                            int j = 0;
                            auto add = [&](std::size_t idx) {
                                if (p - idx < ring_u) {
                                    hm[j++] = static_cast<std::int32_t>(idx % ring_u);
                                } else {
                                    std::memcpy(hs + static_cast<std::size_t>(spilled) * qsa_slot_bytes,
                                                store_slot(qsa_idx, idx), qsa_slot_bytes);
                                    hm[j++] = -(spilled + 1);
                                    ++spilled;
                                }
                            };
                            for (auto it = scored.begin(); it != middle; ++it) {
                                for (int o = 0; o < kPoolSize; ++o) add(it->second * kPoolSize + o);
                            }
                            for (std::size_t i = pools * kPoolSize; i <= p; ++i) add(i);
                            S.h_n_sels.get<std::int32_t>()[sub_cnt] = j;
                            ++sub_cnt;
                        }
                    }
                    flush_mapped(t0 + b_len < sn);
                    t0 += b_len;
                }
                mat_mul(attn_out.view, S.ctx.get<float>(), 4096, S.out.get<float>(), kW, sn, 4096, kW);
                K(launch_hc_combine(res_ptr, S.out.get<float>(), inj_ptr, sn, st));
                continue;
            }
            for (int t = 0; t < sn; ++t) {
                const std::size_t p = base_sub + t;
                const RopePosition* rp = ropes_sub ? &ropes_sub[t] : nullptr;
                const RopeTable tab = make_rope(c.theta_scale, rp, p);
                const std::size_t tail_size = (p + 1) % kPoolSize;
                const bool completes = tail_size == 0;
                RopeTable tab_pool = tab;
                if (completes) {
                    const std::size_t pidx = p / kPoolSize;
                    const bool has_fp = (ropes_sub != nullptr) && (pidx < pool_first.size()) && pool_first[pidx].has_value();
                    tab_pool = has_fp ? make_rope(c.theta_scale, &*pool_first[pidx], 0)
                                      : make_rope(c.theta_scale, nullptr, p + 1 - kPoolSize);
                }
                float* kvi_t = S.kvi.get<float>() + static_cast<std::size_t>(t) * 1664;
                float* aq_t = S.aq.get<float>() + static_cast<std::size_t>(t) * 8192;
                K(launch_qsa_pool_store(kvi_t + 1536, q.tail.get<std::uint16_t>(),
                                        completes ? 0 : static_cast<int>(tail_size) - 1, completes,
                                        q.pooled.get<std::uint16_t>() + (p / kPoolSize) * 128, ik_norm.get<float>(),
                                        c.eps, tab_pool, st));
                const std::size_t pools = p / kPoolSize + (completes ? 1 : 0);

                std::uint8_t* ring_slot = q.ring.get<std::uint8_t>() + (p % ring) * qsa_slot_bytes;
                if (p >= static_cast<std::size_t>(ring)) {
                    K(hipMemcpyAsync(store_slot(qsa_idx, p - ring), ring_slot, qsa_slot_bytes, hipMemcpyDeviceToHost,
                                     st));
                }
                if (kv_only) {
                    K(launch_qsa_qkv_prep(aq_t, kvi_t, kvi_t + 512, q_norm.get<float>(), k_norm.get<float>(), c.eps,
                                          tab, S.qvec.get<float>(), ring_slot, st));
                    continue;
                }

                int n_sel;
                const std::int32_t* map = nullptr;
                if (pools <= static_cast<std::size_t>(kPoolBudget)) {
                    n_sel = static_cast<int>(p + 1);
                } else {
                    K(launch_qsa_index_score(kvi_t + 1024, q.pooled.get<std::uint16_t>(), static_cast<int>(pools),
                                             iq_norm.get<float>(), c.eps, tab, S.scores.get<float>(), st));
                    K(hipMemcpyAsync(S.h_scores.get(), S.scores.get(), pools * 4, hipMemcpyDeviceToHost, st));
                    sync();
                    const float* sc = S.h_scores.get<float>();
                    scored.resize(pools);
                    for (std::size_t i = 0; i < pools; ++i) {
                        if (!std::isfinite(sc[i])) throw std::runtime_error("non-finite Qwen4 indexer score");
                        scored[i] = {sc[i], i};
                    }
                    const auto middle = scored.begin() + kPoolBudget;
                    std::partial_sort(scored.begin(), middle, scored.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    std::sort(scored.begin(), middle,
                              [](const auto& a, const auto& b) { return a.second < b.second; });
                    std::int32_t* hm = S.h_map.get<std::int32_t>();
                    std::uint8_t* hs = S.h_spill.get<std::uint8_t>();
                    int spilled = 0;
                    int j = 0;
                    auto add = [&](std::size_t idx) {
                        if (p - idx < static_cast<std::size_t>(ring)) {
                            hm[j++] = static_cast<std::int32_t>(idx % ring);
                        } else {
                            std::memcpy(hs + static_cast<std::size_t>(spilled) * qsa_slot_bytes,
                                        store_slot(qsa_idx, idx), qsa_slot_bytes);
                            hm[j++] = -(spilled + 1);
                            ++spilled;
                        }
                    };
                    for (auto it = scored.begin(); it != middle; ++it) {
                        for (int o = 0; o < kPoolSize; ++o) add(it->second * kPoolSize + o);
                    }
                    for (std::size_t i = pools * kPoolSize; i <= p; ++i) add(i);
                    n_sel = j;
                    K(hipMemcpyAsync(S.slot_map.get(), hm, static_cast<std::size_t>(n_sel) * 4, hipMemcpyHostToDevice,
                                     st));
                    if (spilled > 0) {
                        K(hipMemcpyAsync(S.spill.get(), hs, static_cast<std::size_t>(spilled) * qsa_slot_bytes,
                                         hipMemcpyHostToDevice, st));
                    }
                    map = S.slot_map.get<std::int32_t>();
                }
                K(launch_qsa_qkv_prep(aq_t, kvi_t, kvi_t + 512, q_norm.get<float>(), k_norm.get<float>(), c.eps, tab,
                                      S.qvec.get<float>(), ring_slot, st));
                K(launch_qsa_attend(S.qvec.get<float>(), aq_t, q.ring.get<std::uint8_t>(), ring,
                                    S.spill.get<std::uint8_t>(), map, n_sel,
                                    S.ctx.get<float>() + static_cast<std::size_t>(t) * 4096, st));
            }
            if (!kv_only) {
                mat_mul(attn_out.view, S.ctx.get<float>(), 4096, S.out.get<float>(), kW, sn, 4096, kW);
                K(launch_hc_combine(res_ptr, S.out.get<float>(), inj_ptr, sn, st));
            }
        }
    }

    void qsa_layer(int L, int n, std::size_t base, const RopePosition* ropes, bool save_tail_snaps = false) {
        auto& lw = c.layers[L];
        qsa_body(qsa[L], lw.attn, lw.attn_q, lw.kvi, nullptr, lw.attn_out, lw.q_norm, lw.k_norm, lw.iq_norm,
                 lw.ik_norm, n, base, ropes, save_tail_snaps, L);
    }

    void moe_layer(int L, int n, bool hybrid_on = false) {
        auto& S = c.s;
        auto& lw = c.layers[L];
        const auto& ly = c.arena.layout(L);
        const auto st = c.stream;
        if (n == 1) {
            hc_mix(lw.ffn, 1);
            mat_mul(lw.router.view, S.in.get<float>(), kW, S.logits.get<float>(), 257, 1, kW, 257);
            std::int32_t* chosen_d = S.all_chosen.get<std::int32_t>() + L * 8;
            K(launch_moe_route_top8(S.logits.get<float>(), 257, chosen_d, S.wts.get<float>(), 1, st));
            if (hybrid_on && c.hybrid) {
                K(launch_hybrid_dispatch(c.hybrid->dev_mailbox(), c.cache.layer_vram_ptrs(L), chosen_d,
                                         S.wts.get<float>(), S.in.get<float>(), L, 1, st));
            }
            // Shared expert + all 8 routed experts run on GPU with zero host syncs.
            K(launch_gemv(lw.sh_gu.view, S.in.get<float>(), kW, S.gu.get<float>(), 1024, 1, kW, 1024, st));
            K(launch_silu_mul(S.gu.get<float>(), 1024, S.sh.get<float>(), 512, 1, st));
            K(launch_gemv(lw.sh_down.view, S.sh.get<float>(), 512, S.shout.get<float>(), kW, 1, 512, kW, st));
            const auto* ptrs = (hybrid_on && c.hybrid) ? c.cache.layer_vram_ptrs(L) : c.cache.layer_dev_ptrs(L);
            K(launch_iq_gate_up_silu_gpu(c.iq_tables.view, ly.gate_fmt, ly.up_fmt, ly.up_off, ptrs, chosen_d,
                                         S.in.get<float>(), S.exp_hid.get<float>(), S.exp_gate_tmp.get<float>(), st));
            K(launch_iq_down_accum_gpu(c.iq_tables.view, ly.down_fmt, ly.down_off, ptrs, chosen_d,
                                       S.wts.get<float>(), S.exp_hid.get<float>(), S.routed_gpu.get<float>(), st));
            if (hybrid_on && c.hybrid) {
                K(launch_hybrid_wait(c.hybrid->dev_mailbox(), L, st));
                K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(), c.hybrid->dev_mailbox()->cpu_out,
                                      S.shout.get<float>(), S.logits.get<float>(), 257, S.inject.get<float>(), 1, st,
                                      &c.hybrid->dev_mailbox()->has_miss[L]));
            } else {
                K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(), nullptr, S.shout.get<float>(),
                                      S.logits.get<float>(), 257, S.inject.get<float>(), 1, st));
            }
            return;
        }

        // Prefill (n > 1): sub-chunk dense ops to kDenseSub (1024), process MoE experts across full n (<= 4096).
        for (int off = 0; off < n; off += kDenseSub) {
            const int sn = std::min(kDenseSub, n - off);
            hc_mix_at(lw.ffn, off, sn);
            mat_mul(lw.router.view, S.in.get<float>() + static_cast<std::size_t>(off) * kW, kW,
                    S.logits.get<float>() + static_cast<std::size_t>(off) * 257, 257, sn, kW, 257);
            K(launch_moe_route_top8(S.logits.get<float>() + static_cast<std::size_t>(off) * 257, 257,
                                    S.chosen.get<std::int32_t>() + static_cast<std::size_t>(off) * 8,
                                    S.wts.get<float>() + static_cast<std::size_t>(off) * 8, sn, st));
        }
        K(hipMemcpyAsync(S.h_chosen.get(), S.chosen.get(), static_cast<std::size_t>(n) * 8 * 4, hipMemcpyDeviceToHost, st));
        K(hipMemcpyAsync(S.h_wts.get(), S.wts.get(), static_cast<std::size_t>(n) * 8 * 4, hipMemcpyDeviceToHost, st));
        K(hipEventRecord(c.ev, st));
        for (int off = 0; off < n; off += kDenseSub) {
            const int sn = std::min(kDenseSub, n - off);
            mat_mul(lw.sh_gu.view, S.in.get<float>() + static_cast<std::size_t>(off) * kW, kW, S.gu.get<float>(), 1024,
                    sn, kW, 1024);
            K(launch_silu_mul(S.gu.get<float>(), 1024, S.sh.get<float>(), 512, sn, st));
            mat_mul(lw.sh_down.view, S.sh.get<float>(), 512,
                    S.shout.get<float>() + static_cast<std::size_t>(off) * kW, kW, sn, 512, kW);
        }
        K(hipEventSynchronize(c.ev));
        const bool use_atomic = (n > kDenseSub);
        if (use_atomic) {
            K(hipMemsetAsync(S.routed_gpu.get(), 0, static_cast<std::size_t>(n) * kW * sizeof(float), st));
        }

        const std::int32_t* chosen = S.h_chosen.get<std::int32_t>();
        const float* wts = S.h_wts.get<float>();
        std::array<int, 256> cnt{};
        std::array<std::size_t, 257> start{};
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < 8; ++k) {
                const int id = chosen[r * 8 + k];
                ++cnt[id];
                ++start[id + 1];
            }
        }
        c.cache.decay_and_touch_prefill(L, cnt, n);
        std::array<bool, 256> active_in_L{};
        gemm_experts.clear();
        resident_batch.clear();
        miss_experts.clear();
        const int iq_gemm_min = std::max(1, env_int("GFX900_IQ_GEMM_MIN", 8));
        const bool zc = c.arena.zero_copy_ok();
        for (int e = 0; e < 256; ++e) {
            if (cnt[e] > 0) {
                active_in_L[e] = true;
                const int slot = c.cache.lookup(L, e);
                if (slot >= 0) {
                    if (cnt[e] >= iq_gemm_min) gemm_experts.push_back({e, c.cache.slot_ptr(slot), 0, cnt[e]});
                    else resident_batch.emplace_back(e, c.cache.slot_ptr(slot));
                    c.cache.prefill_hits += static_cast<std::uint64_t>(cnt[e]);
                } else {
                    miss_experts.push_back(e);
                    c.cache.prefill_misses += static_cast<std::uint64_t>(cnt[e]);
                }
            }
            start[e + 1] += start[e];
        }
        auto cursor = start;
        entries.resize(static_cast<std::size_t>(n) * 8);
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < 8; ++k) entries[cursor[chosen[r * 8 + k]]++] = {r, k};
        }

        std::sort(miss_experts.begin(), miss_experts.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        std::size_t miss_cursor = 0;
        if (c.cache.enabled()) {
            const int cap = c.cache.has_free_slots() ? 32 : 8;
            int promos = 0;
            while (miss_cursor < miss_experts.size() && promos < cap) {
                const int id = miss_experts[miss_cursor];
                const std::uint8_t* p = c.cache.try_promote_into(c.arena, L, id, active_in_L, true, st);
                if (!p) break;
                if (cnt[id] >= iq_gemm_min) gemm_experts.push_back({id, p, 0, cnt[id]});
                else resident_batch.emplace_back(id, p);
                ++promos;
                ++miss_cursor;
            }
            c.cache.flush_ptrs(st);
        }

        staged_misses.clear();
        for (std::size_t i = miss_cursor; i < miss_experts.size(); ++i) {
            const int id = miss_experts[i];
            if (zc && cnt[id] >= iq_gemm_min) {
                gemm_experts.push_back({id, c.arena.dev_ptr(L, id), 0, cnt[id]});
            } else if (zc && cnt[id] <= kMaxIqTileNb) {
                resident_batch.emplace_back(id, c.arena.dev_ptr(L, id));
            } else {
                staged_misses.push_back(id);
            }
        }

        auto* htiles = S.h_tiles.get<IqPrefillTile>();
        auto* hpair_tok = S.h_pair_tok.get<std::int32_t>();
        auto* hpair_wts = S.h_pair_wts.get<float>();
        auto* htok_pairs = S.h_tok_pairs.get<std::int32_t>();
        auto* htok_wts = S.h_tok_wts.get<float>();
        auto* htok_cnt = S.h_tok_cnt.get<std::int32_t>();
        if (!use_atomic) {
            for (int r = 0; r < n; ++r) htok_cnt[r] = 8;
        }
        int next_tile = 0;
        int next_pair = 0;

        if (!gemm_experts.empty()) {
            gemm_slices.clear();
            for (const auto& g : gemm_experts) {
                const std::size_t sb = start[g.id], se = start[g.id + 1];
                for (std::size_t p0 = sb; p0 < se; p0 += 512) {
                    const int scnt = static_cast<int>(std::min<std::size_t>(512, se - p0));
                    const int pbase = next_pair;
                    for (std::size_t p = p0; p < p0 + scnt; ++p) {
                        const auto [r, k] = entries[p];
                        const int pidx = next_pair++;
                        hpair_tok[pidx] = r;
                        if (use_atomic) {
                            hpair_wts[pidx] = wts[r * 8 + k];
                        } else {
                            htok_pairs[r * 8 + k] = pidx;
                            htok_wts[r * 8 + k] = wts[r * 8 + k];
                        }
                    }
                    gemm_slices.push_back({g.id, g.dptr, pbase, scnt});
                }
            }
            if (gemm_slices.size() > static_cast<std::size_t>(kMaxGemmSlices)) {
                throw std::runtime_error("gemm_slices exceeds kMaxGemmSlices");
            }
            std::sort(gemm_slices.begin(), gemm_slices.end(),
                      [](const GemmExpert& a, const GemmExpert& b) { return a.cnt < b.cnt; });
            auto* h_pb = S.h_gmeta.get<std::int32_t>();
            auto* h_cnt = h_pb + kMaxGemmSlices;
            auto* h_bptrs = S.h_batch_ptrs.get<const std::uint8_t*>();
            for (std::size_t i = 0; i < gemm_slices.size(); ++i) {
                h_pb[i] = gemm_slices[i].pair_base;
                h_cnt[i] = gemm_slices[i].cnt;
                h_bptrs[i] = gemm_slices[i].dptr;
            }
            K(hipMemcpyAsync(S.iq_batch_ptrs.get(), h_bptrs, gemm_slices.size() * sizeof(const std::uint8_t*),
                             hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.iq_pair_tok.get<std::int32_t>(), hpair_tok,
                             static_cast<std::size_t>(next_pair) * sizeof(std::int32_t), hipMemcpyHostToDevice, st));
            if (use_atomic) {
                K(hipMemcpyAsync(S.iq_pair_wts.get<float>(), hpair_wts,
                                 static_cast<std::size_t>(next_pair) * sizeof(float), hipMemcpyHostToDevice, st));
            }
            K(hipMemcpyAsync(S.iq_gmeta.get<std::int32_t>(), S.h_gmeta.get(),
                             static_cast<std::size_t>(kMaxGemmSlices) * 2 * sizeof(std::int32_t), hipMemcpyHostToDevice,
                             st));
            const auto* d_pb = S.iq_gmeta.get<std::int32_t>();
            const auto* d_cnt = d_pb + kMaxGemmSlices;
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const std::uint16_t alpha_h = 0x3c00u;
            const std::uint16_t beta_h = 0x0000u;
            const bool use_hh = (c.fp16_gemm_mode >= 1);

            auto run_bucket = [&](std::size_t beg, std::size_t end, int n_pad) {
                const int max_b = std::min(12, 4096 / n_pad);
                for (std::size_t i0 = beg; i0 < end; i0 += max_b) {
                    const int B = static_cast<int>(std::min<std::size_t>(max_b, end - i0));
                    const auto* d_bptrs = S.iq_batch_ptrs.get<const std::uint8_t*>() + i0;
                    if (use_hh) {
                        K(launch_gather_f32_to_fp16_padded_nt(S.in.get<float>(), S.iq_pair_tok.get<std::int32_t>(),
                                                              S.gemm_x_fp16.get<std::uint16_t>(), d_pb + i0, d_cnt + i0,
                                                              B, n_pad, kW, st));
                        K(launch_dequant_iq_to_fp16_batch_nt(c.iq_tables.view, ly.gate_fmt, d_bptrs, 0,
                                                             S.gemm_w_fp16.get<std::uint16_t>(), 1024ull * kW, 512, kW,
                                                             1024, 0, B, st));
                        K(launch_dequant_iq_to_fp16_batch_nt(c.iq_tables.view, ly.up_fmt, d_bptrs, ly.up_off,
                                                             S.gemm_w_fp16.get<std::uint16_t>(), 1024ull * kW, 512, kW,
                                                             1024, 512, B, st));
                        if (rocblas_gemm_strided_batched_ex(
                                c.blas, rocblas_operation_none, rocblas_operation_transpose, 1024, n_pad, kW, &alpha_h,
                                S.gemm_w_fp16.get(), rocblas_datatype_f16_r, 1024, static_cast<rocblas_stride>(1024) * kW,
                                S.gemm_x_fp16.get(), rocblas_datatype_f16_r, n_pad, static_cast<rocblas_stride>(n_pad) * kW,
                                &beta_h, S.exp_gate_tmp.get(), rocblas_datatype_f16_r, 1024,
                                static_cast<rocblas_stride>(n_pad) * 1024, S.exp_gate_tmp.get(), rocblas_datatype_f16_r,
                                1024, static_cast<rocblas_stride>(n_pad) * 1024, B, rocblas_datatype_f16_r,
                                rocblas_gemm_algo_standard, 0, 0) != rocblas_status_success) {
                            throw std::runtime_error("rocblas_gemm_strided_batched_ex (HH NT) failed in moe gate/up");
                        }
                        K(launch_silu_mul_fp16_to_fp16_nt(S.exp_gate_tmp.get<std::uint16_t>(),
                                                          S.gemm_x_fp16.get<std::uint16_t>(), B, n_pad, 512, st));
                        K(launch_dequant_iq_to_fp16_batch_nt(c.iq_tables.view, ly.down_fmt, d_bptrs, ly.down_off,
                                                             S.gemm_w_fp16.get<std::uint16_t>(),
                                                             static_cast<std::size_t>(kW) * 512, kW, 512, kW, 0, B,
                                                             st));
                        if (rocblas_gemm_strided_batched_ex(
                                c.blas, rocblas_operation_none, rocblas_operation_transpose, kW, n_pad, 512, &alpha_h,
                                S.gemm_w_fp16.get(), rocblas_datatype_f16_r, kW, static_cast<rocblas_stride>(kW) * 512,
                                S.gemm_x_fp16.get(), rocblas_datatype_f16_r, n_pad, static_cast<rocblas_stride>(n_pad) * 512,
                                &beta_h, S.exp_hid.get(), rocblas_datatype_f16_r, kW,
                                static_cast<rocblas_stride>(n_pad) * kW, S.exp_hid.get(), rocblas_datatype_f16_r, kW,
                                static_cast<rocblas_stride>(n_pad) * kW, B, rocblas_datatype_f16_r,
                                rocblas_gemm_algo_standard, 0, 0) != rocblas_status_success) {
                            throw std::runtime_error("rocblas_gemm_strided_batched_ex (HH NT) failed in moe down");
                        }
                        if (use_atomic) {
                            K(launch_scatter_add_exp_out_fp16(S.exp_hid.get<std::uint16_t>(), S.routed_gpu.get<float>(),
                                                              S.iq_pair_tok.get<std::int32_t>(),
                                                              S.iq_pair_wts.get<float>(), d_pb + i0, d_cnt + i0, B, n_pad,
                                                              kW, st));
                        } else {
                            K(launch_copy_strided_exp_out_fp16(S.exp_hid.get<std::uint16_t>(), S.exp_out.get<float>(),
                                                               d_pb + i0, d_cnt + i0, B, n_pad, kW, st));
                        }
                    } else {
                        K(launch_gather_f32_to_fp16_padded(S.in.get<float>(), S.iq_pair_tok.get<std::int32_t>(),
                                                           S.gemm_x_fp16.get<std::uint16_t>(), d_pb + i0, d_cnt + i0, B,
                                                           n_pad, kW, st));
                        K(launch_dequant_iq_to_fp16_batch(c.iq_tables.view, ly.gate_fmt, d_bptrs, 0,
                                                          S.gemm_w_fp16.get<std::uint16_t>(), 1024ull * kW, 512, kW, B,
                                                          st));
                        K(launch_dequant_iq_to_fp16_batch(c.iq_tables.view, ly.up_fmt, d_bptrs, ly.up_off,
                                                          S.gemm_w_fp16.get<std::uint16_t>() + 512ull * kW, 1024ull * kW,
                                                          512, kW, B, st));
                        if (rocblas_gemm_strided_batched_ex(
                                c.blas, rocblas_operation_transpose, rocblas_operation_none, 1024, n_pad, kW, &alpha,
                                S.gemm_w_fp16.get(), rocblas_datatype_f16_r, kW, static_cast<rocblas_stride>(1024) * kW,
                                S.gemm_x_fp16.get(), rocblas_datatype_f16_r, kW, static_cast<rocblas_stride>(n_pad) * kW,
                                &beta, S.exp_gate_tmp.get(), rocblas_datatype_f32_r, 1024,
                                static_cast<rocblas_stride>(n_pad) * 1024, S.exp_gate_tmp.get(), rocblas_datatype_f32_r,
                                1024, static_cast<rocblas_stride>(n_pad) * 1024, B, rocblas_datatype_f32_r,
                                rocblas_gemm_algo_standard, 0, 0) != rocblas_status_success) {
                            throw std::runtime_error("rocblas_gemm_strided_batched_ex failed in moe gate/up");
                        }
                        K(launch_silu_mul_to_fp16(S.exp_gate_tmp.get<float>(), S.gemm_x_fp16.get<std::uint16_t>(),
                                                  B * n_pad, 512, st));
                        K(launch_dequant_iq_to_fp16_batch(c.iq_tables.view, ly.down_fmt, d_bptrs, ly.down_off,
                                                          S.gemm_w_fp16.get<std::uint16_t>(), static_cast<std::size_t>(kW) * 512,
                                                          kW, 512, B, st));
                        if (rocblas_gemm_strided_batched_ex(
                                c.blas, rocblas_operation_transpose, rocblas_operation_none, kW, n_pad, 512, &alpha,
                                S.gemm_w_fp16.get(), rocblas_datatype_f16_r, 512, static_cast<rocblas_stride>(kW) * 512,
                                S.gemm_x_fp16.get(), rocblas_datatype_f16_r, 512, static_cast<rocblas_stride>(n_pad) * 512,
                                &beta, S.exp_hid.get(), rocblas_datatype_f32_r, kW,
                                static_cast<rocblas_stride>(n_pad) * kW, S.exp_hid.get(), rocblas_datatype_f32_r, kW,
                                static_cast<rocblas_stride>(n_pad) * kW, B, rocblas_datatype_f32_r,
                                rocblas_gemm_algo_standard, 0, 0) != rocblas_status_success) {
                            throw std::runtime_error("rocblas_gemm_strided_batched_ex failed in moe down");
                        }
                        if (use_atomic) {
                            K(launch_scatter_add_exp_out(S.exp_hid.get<float>(), S.routed_gpu.get<float>(),
                                                         S.iq_pair_tok.get<std::int32_t>(), S.iq_pair_wts.get<float>(),
                                                         d_pb + i0, d_cnt + i0, B, n_pad, kW, st));
                        } else {
                            K(launch_copy_strided_exp_out(S.exp_hid.get<float>(), S.exp_out.get<float>(), d_pb + i0,
                                                          d_cnt + i0, B, n_pad, kW, st));
                        }
                    }
                }
            };

            std::size_t idx16 = 0;
            while (idx16 < gemm_slices.size() && gemm_slices[idx16].cnt <= 16) ++idx16;
            std::size_t idx32 = idx16;
            while (idx32 < gemm_slices.size() && gemm_slices[idx32].cnt <= 32) ++idx32;
            std::size_t idx64 = idx32;
            while (idx64 < gemm_slices.size() && gemm_slices[idx64].cnt <= 64) ++idx64;
            std::size_t idx128 = idx64;
            while (idx128 < gemm_slices.size() && gemm_slices[idx128].cnt <= 128) ++idx128;
            std::size_t idx256 = idx128;
            while (idx256 < gemm_slices.size() && gemm_slices[idx256].cnt <= 256) ++idx256;
            const std::size_t idx512 = gemm_slices.size();
            if (idx16 > 0) run_bucket(0, idx16, 16);
            if (idx32 > idx16) run_bucket(idx16, idx32, 32);
            if (idx64 > idx32) run_bucket(idx32, idx64, 64);
            if (idx128 > idx64) run_bucket(idx64, idx128, 128);
            if (idx256 > idx128) run_bucket(idx128, idx256, 256);
            if (idx512 > idx256) run_bucket(idx256, idx512, 512);
        }

        auto run_expert_batch = [&](const std::vector<std::pair<int, const std::uint8_t*>>& batch) {
            if (batch.empty()) return;
            const int tile_base = next_tile;
            const int pair_base = next_pair;
            for (const auto& [id, dptr] : batch) {
                const std::size_t sb = start[id], se = start[id + 1];
                for (std::size_t p = sb; p < se; p += kMaxIqTileNb) {
                    const int nb = static_cast<int>(std::min<std::size_t>(kMaxIqTileNb, se - p));
                    htiles[next_tile++] = {dptr, next_pair, nb};
                    for (int b = 0; b < nb; ++b) {
                        const auto [r, k] = entries[p + b];
                        const int pidx = next_pair++;
                        hpair_tok[pidx] = r;
                        if (use_atomic) {
                            hpair_wts[pidx] = wts[r * 8 + k];
                        } else {
                            htok_pairs[r * 8 + k] = pidx;
                            htok_wts[r * 8 + k] = wts[r * 8 + k];
                        }
                    }
                }
            }
            const int batch_tiles = next_tile - tile_base;
            const int batch_pairs = next_pair - pair_base;
            K(hipMemcpyAsync(S.iq_tiles.get<IqPrefillTile>() + tile_base, htiles + tile_base,
                             static_cast<std::size_t>(batch_tiles) * sizeof(IqPrefillTile), hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.iq_pair_tok.get<std::int32_t>() + pair_base, hpair_tok + pair_base,
                             static_cast<std::size_t>(batch_pairs) * sizeof(std::int32_t), hipMemcpyHostToDevice, st));
            K(launch_iq_gate_up_tiles(c.iq_tables.view, ly.gate_fmt, ly.up_fmt, ly.up_off,
                                       S.iq_tiles.get<IqPrefillTile>() + tile_base, batch_tiles,
                                       S.iq_pair_tok.get<std::int32_t>(), S.in.get<float>(), S.exp_hid.get<float>(),
                                       S.exp_gate_tmp.get<float>(), st));
            if (use_atomic) {
                K(hipMemcpyAsync(S.iq_pair_wts.get<float>() + pair_base, hpair_wts + pair_base,
                                 static_cast<std::size_t>(batch_pairs) * sizeof(float), hipMemcpyHostToDevice, st));
                K(launch_iq_down_tiles_accum(c.iq_tables.view, ly.down_fmt, ly.down_off,
                                              S.iq_tiles.get<IqPrefillTile>() + tile_base, batch_tiles,
                                              S.iq_pair_tok.get<std::int32_t>(), S.iq_pair_wts.get<float>(),
                                              S.exp_hid.get<float>(), S.routed_gpu.get<float>(), st));
            } else {
                K(launch_iq_down_tiles(c.iq_tables.view, ly.down_fmt, ly.down_off,
                                       S.iq_tiles.get<IqPrefillTile>() + tile_base, batch_tiles, S.exp_hid.get<float>(),
                                       S.exp_out.get<float>(), st));
            }
        };

        run_expert_batch(resident_batch);

        stage_batch.clear();
        std::size_t st_cursor = 0;
        while (st_cursor < staged_misses.size()) {
            stage_batch.clear();
            for (int j = 0; j < ExpertCache::kStagingSlots && st_cursor < staged_misses.size(); ++j, ++st_cursor) {
                const int id = staged_misses[st_cursor];
                std::uint8_t* sp = c.cache.staging_ptr(j);
                K(hipMemcpyAsync(sp, c.arena.ptr(L, id), ly.expert_bytes, hipMemcpyHostToDevice, st));
                stage_batch.emplace_back(id, sp);
            }
            run_expert_batch(stage_batch);
        }

        if (!use_atomic) {
            K(hipMemcpyAsync(S.iq_tok_pairs.get(), htok_pairs, static_cast<std::size_t>(n) * 8 * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.iq_tok_wts.get(), htok_wts, static_cast<std::size_t>(n) * 8 * sizeof(float),
                             hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.iq_tok_cnt.get(), htok_cnt, static_cast<std::size_t>(n) * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, st));
            K(launch_moe_reduce_pairs(S.exp_out.get<float>(), S.iq_tok_pairs.get<std::int32_t>(),
                                      S.iq_tok_wts.get<float>(), S.iq_tok_cnt.get<std::int32_t>(),
                                      S.routed_gpu.get<float>(), n, st));
        }
        K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(), nullptr, S.shout.get<float>(),
                              S.logits.get<float>(), 257, S.inject.get<float>(), n, st));
    }

    void head_enqueue(int n, float* dst_logits_host) {
        auto& S = c.s;
        const auto st = c.stream;
        float* last = S.res.get<float>() + static_cast<std::size_t>(n - 1) * kTotal;
        K(launch_hc_rmsnorm(last, c.head_hc.norm.get<float>(), S.nrm.get<float>(), c.eps, 1, st));
        K(launch_gemv(c.head_hc.down.view, S.nrm.get<float>(), kTotal, S.proj.get<float>(), 256, 1, kTotal, 256, st));
        K(launch_hc_low_silu(S.proj.get<float>(), 256, S.low.get<float>(), nullptr, 1, st));
        K(launch_gemv(c.head_hc.up.view, S.low.get<float>(), 256, S.gate.get<float>(), kTotal, 1, 256, kTotal, st));
        K(launch_hc_mix(S.nrm.get<float>(), S.gate.get<float>(), S.in.get<float>(), 1, st));
        K(launch_gemv(c.head_out.view, S.in.get<float>(), kW, S.head_logits.get<float>(), kVocab, 1, kW, kVocab, st));
        K(hipMemcpyAsync(dst_logits_host, S.head_logits.get(), static_cast<std::size_t>(kVocab) * 4,
                         hipMemcpyDeviceToHost, st));
    }

    void head(int n, std::span<float> logits) {
        head_enqueue(n, logits.data());
        sync();
    }

    void encode_decode_graph_body() {
        auto& S = c.s;
        const auto st = c.stream;
        const bool hybrid_on = (c.hybrid != nullptr);
        K(launch_init_residual(S.emb.get<float>(), S.res.get<float>(), 1, st));
        for (int L = 0; L < kLayers; ++L) {
            if (L == 1) ple_dyn();
            if (c.layers[L].sparse) qsa_layer_dyn(L);
            else delta_layer(L, 1);
            moe_layer(L, 1, hybrid_on);
        }
    }

    void encode_mtp_draft_graph_body(const float* h_in, bool save_tail_snap) {
        auto& S = c.s;
        const auto st = c.stream;
        const auto* meta = S.mtp_meta.get<DecodeMeta>();
        const auto* inv_freq = c.rope_inv_freq.get<float>();
        K(hipMemcpyAsync(S.emb.get(), S.h_emb.get(), kW * 4, hipMemcpyHostToDevice, st));
        K(hipMemcpyAsync(S.mtp_meta.get(), S.h_mtp_meta.get(), sizeof(DecodeMeta), hipMemcpyHostToDevice, st));
        K(launch_mtp_eh_prep(S.emb.get<float>(), h_in, c.mtp.enorm.get<float>(), c.mtp.hnorm.get<float>(), c.eps,
                             S.mtp_eh_in.get<float>(), 1, st));
        K(launch_gemv(c.mtp.eh_proj.view, S.mtp_eh_in.get<float>(), 4096, S.res.get<float>(), 2048, 4, 4096, 2048,
                      st));
        hc_mix(c.mtp.attn_hc, 1);
        K(launch_gemv(c.mtp.attn_q.view, S.in.get<float>(), kW, S.aq.get<float>(), 8192, 1, kW, 8192, st));
        K(launch_gemv(c.mtp.kvi.view, S.in.get<float>(), kW, S.kvi.get<float>(), 1664, 1, kW, 1024, st));
        K(launch_gemv(c.mtp.idx_qk.view, S.in.get<float>(), kW, S.kvi.get<float>() + 1024, 1664, 1, kW, 640, st));
        float* kvi_t = S.kvi.get<float>();
        float* aq_t = S.aq.get<float>();
        K(launch_qsa_pool_store_dyn(kvi_t + 1536, mtp_qsa.tail.get<std::uint16_t>(),
                                    mtp_qsa.pooled.get<std::uint16_t>(), c.mtp.ik_norm.get<float>(), c.eps, inv_freq,
                                    meta, st));
        K(launch_qsa_qkv_prep_dyn(aq_t, kvi_t, kvi_t + 512, c.mtp.q_norm.get<float>(), c.mtp.k_norm.get<float>(), c.eps,
                                  inv_freq, meta, S.qvec.get<float>(), mtp_qsa.ring.get<std::uint8_t>(), st));
        K(launch_qsa_attend_dyn(S.qvec.get<float>(), aq_t, mtp_qsa.ring.get<std::uint8_t>(), meta, S.ctx.get<float>(),
                                st));
        K(launch_gemv(c.mtp.attn_out.view, S.ctx.get<float>(), 4096, S.out.get<float>(), kW, 1, 4096, kW, st));
        K(launch_hc_combine(S.res.get<float>(), S.out.get<float>(), S.inject.get<float>(), 1, st));

        hc_mix(c.mtp.ffn_hc, 1);
        K(launch_gemv(c.mtp.router.view, S.in.get<float>(), kW, S.logits.get<float>(), 257, 1, kW, 257, st));
        K(launch_moe_route_top8(S.logits.get<float>(), 257, S.chosen.get<std::int32_t>(), S.wts.get<float>(), 1, st));
        K(launch_gemv(c.mtp.sh_gu.view, S.in.get<float>(), kW, S.gu.get<float>(), 1024, 1, kW, 1024, st));
        K(launch_silu_mul(S.gu.get<float>(), 1024, S.sh.get<float>(), 512, 1, st));
        K(launch_gemv(c.mtp.sh_down.view, S.sh.get<float>(), 512, S.shout.get<float>(), kW, 1, 512, kW, st));
        K(launch_q4k_moe_gate_up_silu(c.mtp.d_ptrs.get<const std::uint8_t*>(), c.mtp.up_off,
                                      S.chosen.get<std::int32_t>(), S.in.get<float>(), S.exp_hid.get<float>(), 1, st));
        K(launch_q4k_moe_down_accum(c.mtp.d_ptrs.get<const std::uint8_t*>(), c.mtp.down_off,
                                    S.chosen.get<std::int32_t>(), S.wts.get<float>(), S.exp_hid.get<float>(),
                                    S.routed_gpu.get<float>(), 1, st));
        K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(), nullptr, S.shout.get<float>(),
                              S.logits.get<float>(), 257, S.inject.get<float>(), 1, st));

        K(hipMemcpyAsync(mtp_h_draft.get(), S.res.get(), kTotal * 4, hipMemcpyDeviceToDevice, st));
        K(launch_hc_rmsnorm(S.res.get<float>(), c.mtp.hc_head.norm.get<float>(), S.nrm.get<float>(), c.eps, 1, st));
        K(launch_gemv(c.mtp.hc_head.down.view, S.nrm.get<float>(), kTotal, S.proj.get<float>(), 256, 1, kTotal, 256,
                      st));
        K(launch_hc_low_silu(S.proj.get<float>(), 256, S.low.get<float>(), nullptr, 1, st));
        K(launch_gemv(c.mtp.hc_head.up.view, S.low.get<float>(), 256, S.gate.get<float>(), kTotal, 1, 256, kTotal,
                      st));
        K(launch_hc_mix(S.nrm.get<float>(), S.gate.get<float>(), S.in.get<float>(), 1, st));
        const std::size_t dv = static_cast<std::size_t>(c.mtp_draft_vocab);
        K(launch_gemv(c.head_out.view, S.in.get<float>(), kW, S.head_logits.get<float>(), dv, 1, kW, dv, st));
        K(launch_argmax_prob(S.head_logits.get<float>(), dv, S.spec_toks.get<std::uint32_t>(),
                             S.spec_prob.get<float>(), st));
        K(hipMemcpyAsync(S.h_spec_toks.get(), S.spec_toks.get(), sizeof(std::uint32_t), hipMemcpyDeviceToHost, st));
        K(hipMemcpyAsync(S.h_spec_prob.get(), S.spec_prob.get(), sizeof(float), hipMemcpyDeviceToHost, st));
        K(hipMemcpyAsync(S.h_chosen.get(), S.chosen.get(), 8 * sizeof(std::int32_t), hipMemcpyDeviceToHost, st));
        if (save_tail_snap) {
            K(hipMemcpyAsync(S.mtp_tail_snap.get(), mtp_qsa.tail.get(), 3 * 128 * 2, hipMemcpyDeviceToDevice, st));
        }
    }

    void encode_mtp_refresh_graph_body(int acc) {
        auto& S = c.s;
        const auto st = c.stream;
        const auto* meta = S.mtp_meta.get<DecodeMeta>();
        const auto* inv_freq = c.rope_inv_freq.get<float>();
        K(hipMemcpyAsync(S.emb.get(), S.h_emb.get<float>() + 8 * kW, static_cast<std::size_t>(acc) * kW * 4,
                         hipMemcpyHostToDevice, st));
        K(hipMemcpyAsync(S.mtp_meta.get(), S.h_mtp_meta.get(), sizeof(DecodeMeta), hipMemcpyHostToDevice, st));
        K(launch_mtp_eh_prep(S.emb.get<float>(), mtp_h_verify.get<float>(), c.mtp.enorm.get<float>(),
                             c.mtp.hnorm.get<float>(), c.eps, S.mtp_eh_in.get<float>(), acc, st));
        K(launch_gemv(c.mtp.eh_proj.view, S.mtp_eh_in.get<float>(), 4096, S.res.get<float>(), 2048, 4 * acc, 4096, 2048,
                      st));
        hc_mix(c.mtp.attn_hc, acc);
        K(launch_gemv(c.mtp.kvi.view, S.in.get<float>(), kW, S.kvi.get<float>(), 1664, acc, kW, 1024, st));
        K(launch_gemv(c.mtp.idx_qk.view, S.in.get<float>(), kW, S.kvi.get<float>() + 1024, 1664, acc, kW, 640, st));
        K(launch_qsa_pool_store_batch_dyn(S.kvi.get<float>(), mtp_qsa.tail.get<std::uint16_t>(),
                                          mtp_qsa.pooled.get<std::uint16_t>(), c.mtp.ik_norm.get<float>(), c.eps,
                                          inv_freq, meta, acc, st));
        K(launch_qsa_kv_prep_batch_dyn(S.kvi.get<float>(), c.mtp.k_norm.get<float>(), c.eps, inv_freq, meta, acc,
                                       mtp_qsa.ring.get<std::uint8_t>(), st));
    }

    void mtp_forward(int n, const float* emb_d, const float* h_d, std::size_t pos0, bool run_head,
                     std::uint32_t* out_tok_h) {
        auto& S = c.s;
        const auto st = c.stream;
        K(launch_mtp_eh_prep(emb_d, h_d, c.mtp.enorm.get<float>(), c.mtp.hnorm.get<float>(), c.eps,
                             S.mtp_eh_in.get<float>(), n, st));
        mat_mul(c.mtp.eh_proj.view, S.mtp_eh_in.get<float>(), 4096, S.res.get<float>(), 2048, 4 * n, 4096, 2048);
        qsa_body(mtp_qsa, c.mtp.attn_hc, c.mtp.attn_q, c.mtp.kvi, &c.mtp.idx_qk, c.mtp.attn_out, c.mtp.q_norm,
                 c.mtp.k_norm, c.mtp.iq_norm, c.mtp.ik_norm, n, pos0, nullptr, false, kLayers, !run_head);
        if (!run_head) {
            mtp_count += static_cast<std::size_t>(n);
            return;
        }
        hc_mix(c.mtp.ffn_hc, n);
        mat_mul(c.mtp.router.view, S.in.get<float>(), kW, S.logits.get<float>(), 257, n, kW, 257);
        K(launch_moe_route_top8(S.logits.get<float>(), 257, S.chosen.get<std::int32_t>(), S.wts.get<float>(), n, st));
        if (n < 8) {
            mat_mul(c.mtp.sh_gu.view, S.in.get<float>(), kW, S.gu.get<float>(), 1024, n, kW, 1024);
            K(launch_silu_mul(S.gu.get<float>(), 1024, S.sh.get<float>(), 512, n, st));
            mat_mul(c.mtp.sh_down.view, S.sh.get<float>(), 512, S.shout.get<float>(), kW, n, 512, kW);
            K(launch_q4k_moe_gate_up_silu(c.mtp.d_ptrs.get<const std::uint8_t*>(), c.mtp.up_off,
                                          S.chosen.get<std::int32_t>(), S.in.get<float>(), S.exp_hid.get<float>(), n,
                                          st));
            K(launch_q4k_moe_down_accum(c.mtp.d_ptrs.get<const std::uint8_t*>(), c.mtp.down_off,
                                        S.chosen.get<std::int32_t>(), S.wts.get<float>(), S.exp_hid.get<float>(),
                                        S.routed_gpu.get<float>(), n, st));
        } else {
            K(hipMemcpyAsync(S.h_chosen.get(), S.chosen.get(), static_cast<std::size_t>(n) * 8 * 4,
                             hipMemcpyDeviceToHost, st));
            K(hipMemcpyAsync(S.h_wts.get(), S.wts.get(), static_cast<std::size_t>(n) * 8 * 4,
                             hipMemcpyDeviceToHost, st));
            K(hipEventRecord(c.ev, st));
            mat_mul(c.mtp.sh_gu.view, S.in.get<float>(), kW, S.gu.get<float>(), 1024, n, kW, 1024);
            K(launch_silu_mul(S.gu.get<float>(), 1024, S.sh.get<float>(), 512, n, st));
            mat_mul(c.mtp.sh_down.view, S.sh.get<float>(), 512, S.shout.get<float>(), kW, n, 512, kW);
            K(hipEventSynchronize(c.ev));

            const std::int32_t* chosen = S.h_chosen.get<std::int32_t>();
            const float* wts = S.h_wts.get<float>();
            c.mtp_cache_touch_and_promote(chosen, n, true, st);

            std::array<int, 256> cnt{};
            std::array<std::size_t, 257> start{};
            for (int r = 0; r < n; ++r) {
                for (int k = 0; k < 8; ++k) {
                    const int id = chosen[r * 8 + k];
                    ++cnt[id];
                    ++start[id + 1];
                }
            }
            for (int e = 0; e < 256; ++e) start[e + 1] += start[e];
            auto cursor = start;
            std::vector<std::pair<int, int>> entries(static_cast<std::size_t>(n) * 8);
            for (int r = 0; r < n; ++r) {
                for (int k = 0; k < 8; ++k) entries[cursor[chosen[r * 8 + k]]++] = {r, k};
            }

            static_assert(sizeof(Q4kTile) <= sizeof(IqPrefillTile));
            auto* htiles = S.h_tiles.get<Q4kTile>();
            auto* hpair_tok = S.h_pair_tok.get<std::int32_t>();
            auto* htok_pairs = S.h_tok_pairs.get<std::int32_t>();
            auto* htok_wts = S.h_tok_wts.get<float>();
            auto* htok_cnt = S.h_tok_cnt.get<std::int32_t>();
            for (int r = 0; r < n; ++r) htok_cnt[r] = 8;
            int next_tile = 0;
            int next_pair = 0;

            const float alpha = 1.0f;
            const float beta = 0.0f;
            for (int e = 0; e < 256; ++e) {
                if (cnt[e] < 8) continue;
                const int pair_base = next_pair;
                const std::size_t sb = start[e], se = start[e + 1];
                for (std::size_t p = sb; p < se; ++p) {
                    const auto [r, k] = entries[p];
                    const int pidx = next_pair++;
                    hpair_tok[pidx] = r;
                    htok_pairs[r * 8 + k] = pidx;
                    htok_wts[r * 8 + k] = wts[r * 8 + k];
                }
                const std::uint8_t* eptr = c.mtp.h_ptrs[e];
                K(hipMemcpyAsync(S.iq_pair_tok.get<std::int32_t>() + pair_base, hpair_tok + pair_base,
                                 static_cast<std::size_t>(cnt[e]) * sizeof(std::int32_t), hipMemcpyHostToDevice, st));
                K(launch_gather_f32_to_fp16(S.in.get<float>(), S.iq_pair_tok.get<std::int32_t>() + pair_base,
                                            S.gemm_x_fp16.get<std::uint16_t>(), cnt[e], kW, st));
                K(launch_dequant_q4k_raw_to_fp16(eptr, S.gemm_w_fp16.get<std::uint16_t>(), kW, 512, st));
                K(launch_dequant_q4k_raw_to_fp16(eptr + c.mtp.up_off,
                                                 S.gemm_w_fp16.get<std::uint16_t>() + 512ull * kW, kW, 512, st));
                if (rocblas_gemm_ex(c.blas, rocblas_operation_transpose, rocblas_operation_none, 1024, cnt[e], kW,
                                    &alpha, S.gemm_w_fp16.get(), rocblas_datatype_f16_r, kW, S.gemm_x_fp16.get(),
                                    rocblas_datatype_f16_r, kW, &beta, S.exp_gate_tmp.get(), rocblas_datatype_f32_r,
                                    1024, S.exp_gate_tmp.get(), rocblas_datatype_f32_r, 1024, rocblas_datatype_f32_r,
                                    rocblas_gemm_algo_standard, 0, 0) != rocblas_status_success) {
                    throw std::runtime_error("rocblas_gemm_ex failed in blk.40 gate/up");
                }
                K(launch_silu_mul_to_fp16(S.exp_gate_tmp.get<float>(), S.gemm_x_fp16.get<std::uint16_t>(), cnt[e],
                                          512, st));
                K(launch_dequant_q4k_raw_to_fp16(eptr + c.mtp.down_off, S.gemm_w_fp16.get<std::uint16_t>(), 512, kW,
                                                 st));
                float* exp_dst = S.exp_out.get<float>() + static_cast<std::size_t>(pair_base) * kW;
                if (rocblas_gemm_ex(c.blas, rocblas_operation_transpose, rocblas_operation_none, kW, cnt[e], 512,
                                    &alpha, S.gemm_w_fp16.get(), rocblas_datatype_f16_r, 512, S.gemm_x_fp16.get(),
                                    rocblas_datatype_f16_r, 512, &beta, exp_dst, rocblas_datatype_f32_r, kW, exp_dst,
                                    rocblas_datatype_f32_r, kW, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0,
                                    0) != rocblas_status_success) {
                    throw std::runtime_error("rocblas_gemm_ex failed in blk.40 down");
                }
            }

            const int tile_pair_base = next_pair;
            for (int e = 0; e < 256; ++e) {
                if (cnt[e] == 0 || cnt[e] >= 8) continue;
                const std::uint8_t* eptr = c.mtp.h_ptrs[e];
                const std::size_t sb = start[e], se = start[e + 1];
                for (std::size_t p = sb; p < se; p += 4) {
                    const int nb = static_cast<int>(std::min<std::size_t>(4, se - p));
                    htiles[next_tile++] = {eptr, next_pair, nb};
                    for (int b = 0; b < nb; ++b) {
                        const auto [r, k] = entries[p + b];
                        const int pidx = next_pair++;
                        hpair_tok[pidx] = r;
                        htok_pairs[r * 8 + k] = pidx;
                        htok_wts[r * 8 + k] = wts[r * 8 + k];
                    }
                }
            }
            if (next_tile > 0) {
                const int tile_pairs = next_pair - tile_pair_base;
                K(hipMemcpyAsync(S.iq_tiles.get<Q4kTile>(), htiles,
                                 static_cast<std::size_t>(next_tile) * sizeof(Q4kTile), hipMemcpyHostToDevice, st));
                K(hipMemcpyAsync(S.iq_pair_tok.get<std::int32_t>() + tile_pair_base, hpair_tok + tile_pair_base,
                                 static_cast<std::size_t>(tile_pairs) * sizeof(std::int32_t), hipMemcpyHostToDevice,
                                 st));
                K(launch_q4k_moe_gate_up_tiles(c.mtp.up_off, S.iq_tiles.get<Q4kTile>(), next_tile,
                                               S.iq_pair_tok.get<std::int32_t>(), S.in.get<float>(),
                                               S.exp_hid.get<float>(), st));
                K(launch_q4k_moe_down_tiles(c.mtp.down_off, S.iq_tiles.get<Q4kTile>(), next_tile,
                                            S.exp_hid.get<float>(), S.exp_out.get<float>(), st));
            }
            K(hipMemcpyAsync(S.iq_tok_pairs.get(), htok_pairs, static_cast<std::size_t>(n) * 8 * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.iq_tok_wts.get(), htok_wts, static_cast<std::size_t>(n) * 8 * sizeof(float),
                             hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.iq_tok_cnt.get(), htok_cnt, static_cast<std::size_t>(n) * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, st));
            K(launch_moe_reduce_pairs(S.exp_out.get<float>(), S.iq_tok_pairs.get<std::int32_t>(),
                                      S.iq_tok_wts.get<float>(), S.iq_tok_cnt.get<std::int32_t>(),
                                      S.routed_gpu.get<float>(), n, st));
        }
        K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(), nullptr, S.shout.get<float>(),
                              S.logits.get<float>(), 257, S.inject.get<float>(), n, st));
        if (run_head) {
            K(hipMemcpyAsync(mtp_h_draft.get(), S.res.get(), static_cast<std::size_t>(n) * kTotal * 4,
                             hipMemcpyDeviceToDevice, st));
            K(launch_hc_rmsnorm(S.res.get<float>(), c.mtp.hc_head.norm.get<float>(), S.nrm.get<float>(), c.eps, 1, st));
            K(launch_gemv(c.mtp.hc_head.down.view, S.nrm.get<float>(), kTotal, S.proj.get<float>(), 256, 1, kTotal, 256,
                          st));
            K(launch_hc_low_silu(S.proj.get<float>(), 256, S.low.get<float>(), nullptr, 1, st));
            K(launch_gemv(c.mtp.hc_head.up.view, S.low.get<float>(), 256, S.gate.get<float>(), kTotal, 1, 256, kTotal,
                          st));
            K(launch_hc_mix(S.nrm.get<float>(), S.gate.get<float>(), S.in.get<float>(), 1, st));
            const std::size_t dv = static_cast<std::size_t>(c.mtp_draft_vocab);
            K(launch_gemv(c.head_out.view, S.in.get<float>(), kW, S.head_logits.get<float>(), dv, 1, kW, dv, st));
            K(launch_argmax_prob(S.head_logits.get<float>(), dv, S.spec_toks.get<std::uint32_t>(),
                                 S.spec_prob.get<float>(), st));
            K(hipMemcpyAsync(out_tok_h, S.spec_toks.get(), sizeof(std::uint32_t), hipMemcpyDeviceToHost, st));
            K(hipMemcpyAsync(S.h_spec_prob.get(), S.spec_prob.get(), sizeof(float), hipMemcpyDeviceToHost, st));
            K(hipMemcpyAsync(S.h_chosen.get(), S.chosen.get(), 8 * sizeof(std::int32_t), hipMemcpyDeviceToHost, st));
            sync();
            c.mtp_cache_touch_and_promote(S.h_chosen.get<std::int32_t>(), 1, false, st);
        }
        mtp_count += static_cast<std::size_t>(n);
    }

    void encode_verify_graph_body(int n) {
        auto& S = c.s;
        const auto st = c.stream;
        const auto* meta = S.meta.get<DecodeMeta>();
        const auto* inv_freq = c.rope_inv_freq.get<float>();
        K(launch_init_residual(S.emb.get<float>(), S.res.get<float>(), n, st));
        for (int L = 0; L < kLayers; ++L) {
            if (L == 1) {
                K(launch_gemv(c.ple_key.view, S.ngram.get<float>(), kW, S.plekey.get<float>(), kTotal, n, kW, kTotal,
                              st));
                K(launch_gemv(c.ple_value.view, S.ngram.get<float>(), kW, S.pleval.get<float>(), kW, n, kW, kW, st));
                K(launch_ple_verify_snap_dyn(S.plekey.get<float>(), S.pleval.get<float>(), c.ple_nk.get<float>(),
                                             c.ple_nq.get<float>(), c.ple_nc.get<float>(), c.ple_conv.get<float>(),
                                             ple_hist.get<float>(), S.ple_hist_snap.get<float>(), meta,
                                             S.res.get<float>(), c.eps, n, st));
            }
            if (c.layers[L].sparse) {
                auto& lw = c.layers[L];
                auto& q = qsa[L];
                hc_mix(lw.attn, n);
                K(launch_gemv(lw.attn_q.view, S.in.get<float>(), kW, S.aq.get<float>(), 8192, n, kW, 8192, st));
                K(launch_gemv(lw.kvi.view, S.in.get<float>(), kW, S.kvi.get<float>(), 1664, n, kW, 1664, st));
                K(launch_qsa_pool_store_verify_snap_dyn(S.kvi.get<float>(), q.tail.get<std::uint16_t>(),
                                                        q.pooled.get<std::uint16_t>(),
                                                        S.qsa_tail_snap.get<std::uint16_t>(), L >> 2,
                                                        lw.ik_norm.get<float>(), c.eps, inv_freq, meta, n, st));
                K(launch_qsa_qkv_prep_batch_dyn(S.aq.get<float>(), S.kvi.get<float>(), lw.q_norm.get<float>(),
                                                lw.k_norm.get<float>(), c.eps, inv_freq, meta, n, S.qvec.get<float>(),
                                                q.ring.get<std::uint8_t>(), st));
                K(launch_qsa_attend_causal_batch_dyn(S.qvec.get<float>(), S.aq.get<float>(), q.ring.get<std::uint8_t>(),
                                                     meta, n, S.ctx.get<float>(), st));
                K(launch_gemv(lw.attn_out.view, S.ctx.get<float>(), 4096, S.out.get<float>(), kW, n, 4096, kW, st));
                K(launch_hc_combine(S.res.get<float>(), S.out.get<float>(), S.inject.get<float>(), n, st));
            } else {
                auto& lw = c.layers[L];
                const int dn_idx = L - (L / 4);
                hc_mix(lw.attn, n);
                float* qg = S.qg.get<float>() + 3 * 12288;
                K(launch_gemv(lw.qkv_gate.view, S.in.get<float>(), kW, qg, 12288, n, kW, 12288, st));
                K(launch_gemv(lw.beta_alpha.view, S.in.get<float>(), kW, S.ba.get<float>(), 64, n, kW, 64, st));
                K(launch_dn_conv_norm(qg, 12288, dn_hist[L].get<float>(), lw.conv.get<float>(), S.qkv.get<float>(),
                                      c.eps, n, st));
                K(launch_dn_recurrence_verify_snap(
                    S.qkv.get<float>(), qg, 12288, S.ba.get<float>(), lw.decay.get<float>(), lw.bias.get<float>(),
                    lw.dnorm.get<float>(), dn_state[L].get<std::uint16_t>(), S.hidden.get<float>(),
                    S.dn_state_snap.get<std::uint16_t>(), static_cast<std::size_t>(dn_idx) * 32 * 128 * 128,
                    30ull * 32 * 128 * 128, c.eps, n, st));
                K(launch_dn_hist_update_snap(qg, 12288, dn_hist[L].get<float>(), S.dn_hist_snap.get<float>(),
                                             static_cast<std::size_t>(dn_idx) * 3 * 8192, 30ull * 3 * 8192, n, st));
                K(launch_gemv(lw.ssm_out.view, S.hidden.get<float>(), 4096, S.out.get<float>(), kW, n, 4096, kW, st));
                K(launch_hc_combine(S.res.get<float>(), S.out.get<float>(), S.inject.get<float>(), n, st));
            }
            {
                auto& lw = c.layers[L];
                const auto& ly = c.arena.layout(L);
                hc_mix(lw.ffn, n);
                K(launch_gemv(lw.router.view, S.in.get<float>(), kW, S.logits.get<float>(), 257, n, kW, 257, st));
                std::int32_t* chosen_d = S.all_chosen.get<std::int32_t>() + static_cast<std::size_t>(L) * n * 8;
                K(launch_moe_route_top8(S.logits.get<float>(), 257, chosen_d, S.wts.get<float>(), n, st));
                if (c.hybrid) {
                    K(launch_hybrid_dispatch(c.hybrid->dev_mailbox(), c.cache.layer_vram_ptrs(L), chosen_d,
                                             S.wts.get<float>(), S.in.get<float>(), L, n, st));
                }
                K(launch_gemv(lw.sh_gu.view, S.in.get<float>(), kW, S.gu.get<float>(), 1024, n, kW, 1024, st));
                K(launch_silu_mul(S.gu.get<float>(), 1024, S.sh.get<float>(), 512, n, st));
                K(launch_gemv(lw.sh_down.view, S.sh.get<float>(), 512, S.shout.get<float>(), kW, n, 512, kW, st));
                const auto* ptrs = c.hybrid ? c.cache.layer_vram_ptrs(L) : c.cache.layer_dev_ptrs(L);
                K(launch_moe_group_verify(ptrs, chosen_d, S.wts.get<float>(), n,
                                          S.iq_tiles.get<IqPrefillTile>(), S.iq_num_tiles.get<std::int32_t>(),
                                          S.iq_pair_tok.get<std::int32_t>(), S.iq_pair_wts.get<float>(),
                                          S.iq_tok_pairs.get<std::int32_t>(), S.iq_tok_wts.get<float>(),
                                          S.iq_tok_cnt.get<std::int32_t>(), st));
                K(launch_iq_gate_up_tiles_dyn(c.iq_tables.view, ly.gate_fmt, ly.up_fmt, ly.up_off,
                                               S.iq_tiles.get<IqPrefillTile>(), S.iq_num_tiles.get<std::int32_t>(),
                                               n * 8, S.iq_pair_tok.get<std::int32_t>(), S.in.get<float>(),
                                               S.exp_hid.get<float>(), S.exp_gate_tmp.get<float>(), st, n));
                K(launch_iq_down_tiles_dyn(c.iq_tables.view, ly.down_fmt, ly.down_off,
                                           S.iq_tiles.get<IqPrefillTile>(), S.iq_num_tiles.get<std::int32_t>(),
                                           n * 8, S.exp_hid.get<float>(), S.exp_out.get<float>(), st));
                K(launch_moe_reduce_pairs(S.exp_out.get<float>(), S.iq_tok_pairs.get<std::int32_t>(),
                                          S.iq_tok_wts.get<float>(), S.iq_tok_cnt.get<std::int32_t>(),
                                          S.routed_gpu.get<float>(), n, st));
                if (c.hybrid) {
                    K(launch_hybrid_wait(c.hybrid->dev_mailbox(), L, st));
                    K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(),
                                          c.hybrid->dev_mailbox()->cpu_out, S.shout.get<float>(), S.logits.get<float>(),
                                          257, S.inject.get<float>(), n, st, &c.hybrid->dev_mailbox()->has_miss[L]));
                } else {
                    K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(), nullptr, S.shout.get<float>(),
                                          S.logits.get<float>(), 257, S.inject.get<float>(), n, st));
                }
            }
        }
        K(hipMemcpyAsync(mtp_h_verify.get(), S.res.get(), static_cast<std::size_t>(n) * kTotal * 4,
                         hipMemcpyDeviceToDevice, st));
        K(launch_hc_rmsnorm(S.res.get<float>(), c.head_hc.norm.get<float>(), S.nrm.get<float>(), c.eps, n, st));
        K(launch_gemv(c.head_hc.down.view, S.nrm.get<float>(), kTotal, S.proj.get<float>(), 256, n, kTotal, 256, st));
        K(launch_hc_low_silu(S.proj.get<float>(), 256, S.low.get<float>(), nullptr, n, st));
        K(launch_gemv(c.head_hc.up.view, S.low.get<float>(), 256, S.gate.get<float>(), kTotal, n, 256, kTotal, st));
        K(launch_hc_mix(S.nrm.get<float>(), S.gate.get<float>(), S.in.get<float>(), n, st));
        K(launch_gemv(c.head_out.view, S.in.get<float>(), kW, S.spec_logits.get<float>(), kVocab, n, kW, kVocab, st));
        K(launch_argmax_batch(S.spec_logits.get<float>(), kVocab, kVocab, n, S.spec_toks.get<std::uint32_t>(), st));
        K(hipMemcpyAsync(S.h_spec_toks.get(), S.spec_toks.get(), static_cast<std::size_t>(n) * sizeof(std::uint32_t),
                         hipMemcpyDeviceToHost, st));
        K(hipMemcpyAsync(S.h_all_chosen.get(), S.all_chosen.get(),
                         static_cast<std::size_t>(kLayers) * n * 8 * sizeof(std::int32_t), hipMemcpyDeviceToHost, st));
    }

    void process_verify(std::span<const std::uint32_t> toks, std::uint32_t* out_targets_h) {
        auto& S = c.s;
        const auto st = c.stream;
        const int n = static_cast<int>(toks.size());
        c.cache.begin_step(st);
        float* h_emb = S.h_emb.get<float>();
        float* h_ngram = S.h_ngram.get<float>();
        auto prev = previous;
        auto prev_count = previous_count;
        for (int i = 0; i < n; ++i) {
            emb.read(toks[i], std::span<float, 2048>(h_emb + static_cast<std::size_t>(i) * kW, kW));
            ngram.gather(ngram.rows(toks[i], std::span(prev).last(prev_count)),
                         std::span<float, 2048>(h_ngram + static_cast<std::size_t>(i) * kW, kW));
            prev[0] = prev[1];
            prev[1] = toks[i];
            prev_count = std::min<std::size_t>(prev_count + 1, prev.size());
            if ((count + i) % kPoolSize == 0) pool_first.push_back(std::nullopt);
        }
        if (use_graph && !multimodal && !hook && count + static_cast<std::size_t>(n) <= 2048 && n >= 2 && n <= 5) {
            *S.h_meta.get<DecodeMeta>() = {static_cast<int>(count), ple_oldest, ring, n};
            ple_oldest = (ple_oldest + n) % 9;
            hipGraphExec_t& vg = verify_graphs[n - 1];
            if (!vg) {
                K(hipStreamSynchronize(st));
                hipGraph_t graph = nullptr;
                K(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
                K(hipMemcpyAsync(S.emb.get(), h_emb, static_cast<std::size_t>(n) * kW * 4, hipMemcpyHostToDevice, st));
                K(hipMemcpyAsync(S.ngram.get(), h_ngram, static_cast<std::size_t>(n) * kW * 4, hipMemcpyHostToDevice,
                                 st));
                K(hipMemcpyAsync(S.meta.get(), S.h_meta.get(), sizeof(DecodeMeta), hipMemcpyHostToDevice, st));
                encode_verify_graph_body(n);
                K(hipStreamEndCapture(st, &graph));
                K(hipGraphInstantiate(&vg, graph, nullptr, nullptr, 0));
                K(hipGraphDestroy(graph));
            }
            if (c.hybrid) c.hybrid->begin_graph(++c.hybrid_epoch, n, &c.arena, &c.cache.slot_table());
            K(hipGraphLaunch(vg, st));
            sync();
            if (c.hybrid) c.hybrid->end_graph();
            std::memcpy(out_targets_h, S.h_spec_toks.get(), static_cast<std::size_t>(n) * sizeof(std::uint32_t));
            return;
        }
        if (c.hybrid) c.hybrid->begin_graph(++c.hybrid_epoch, n, &c.arena, &c.cache.slot_table());
        K(hipMemcpyAsync(S.emb.get(), h_emb, static_cast<std::size_t>(n) * kW * 4, hipMemcpyHostToDevice, st));
        K(hipMemcpyAsync(S.ngram.get(), h_ngram, static_cast<std::size_t>(n) * kW * 4, hipMemcpyHostToDevice, st));
        K(launch_init_residual(S.emb.get<float>(), S.res.get<float>(), n, st));

        for (int L = 0; L < kLayers; ++L) {
            if (L == 1) {
                K(launch_gemv(c.ple_key.view, S.ngram.get<float>(), kW, S.plekey.get<float>(), kTotal, n, kW, kTotal,
                              st));
                K(launch_gemv(c.ple_value.view, S.ngram.get<float>(), kW, S.pleval.get<float>(), kW, n, kW, kW, st));
                for (int t = 0; t < n; ++t) {
                    K(launch_ple_step(S.plekey.get<float>() + static_cast<std::size_t>(t) * kTotal,
                                      S.pleval.get<float>() + static_cast<std::size_t>(t) * kW, c.ple_nk.get<float>(),
                                      c.ple_nq.get<float>(), c.ple_nc.get<float>(), c.ple_conv.get<float>(),
                                      ple_hist.get<float>(), ple_oldest,
                                      S.res.get<float>() + static_cast<std::size_t>(t) * kTotal, c.eps, st));
                    ple_oldest = (ple_oldest + 1) % 9;
                    if (t < n - 1) {
                        K(hipMemcpyAsync(S.ple_hist_snap.get<float>() + static_cast<std::size_t>(t) * 9 * kTotal,
                                         ple_hist.get(), 9ull * kTotal * 4, hipMemcpyDeviceToDevice, st));
                    }
                }
            }
            if (c.layers[L].sparse) {
                qsa_layer(L, n, count, nullptr, true);
            } else {
                auto& lw = c.layers[L];
                const int dn_idx = L - (L / 4);
                hc_mix(lw.attn, n);
                float* qg = S.qg.get<float>() + 3 * 12288;
                K(launch_gemv(lw.qkv_gate.view, S.in.get<float>(), kW, qg, 12288, n, kW, 12288, st));
                K(launch_gemv(lw.beta_alpha.view, S.in.get<float>(), kW, S.ba.get<float>(), 64, n, kW, 64, st));
                K(launch_dn_conv_norm(qg, 12288, dn_hist[L].get<float>(), lw.conv.get<float>(), S.qkv.get<float>(),
                                      c.eps, n, st));
                K(launch_dn_recurrence_verify_snap(
                    S.qkv.get<float>(), qg, 12288, S.ba.get<float>(), lw.decay.get<float>(), lw.bias.get<float>(),
                    lw.dnorm.get<float>(), dn_state[L].get<std::uint16_t>(), S.hidden.get<float>(),
                    S.dn_state_snap.get<std::uint16_t>(), static_cast<std::size_t>(dn_idx) * 32 * 128 * 128,
                    30ull * 32 * 128 * 128, c.eps, n, st));
                K(launch_dn_hist_update_snap(qg, 12288, dn_hist[L].get<float>(), S.dn_hist_snap.get<float>(),
                                             static_cast<std::size_t>(dn_idx) * 3 * 8192, 30ull * 3 * 8192, n, st));
                K(launch_gemv(lw.ssm_out.view, S.hidden.get<float>(), 4096, S.out.get<float>(), kW, n, 4096, kW, st));
                K(launch_hc_combine(S.res.get<float>(), S.out.get<float>(), S.inject.get<float>(), n, st));
            }
            // Zero-sync GPU-deduped MoE verify.
            {
                auto& lw = c.layers[L];
                const auto& ly = c.arena.layout(L);
                hc_mix(lw.ffn, n);
                K(launch_gemv(lw.router.view, S.in.get<float>(), kW, S.logits.get<float>(), 257, n, kW, 257, st));
                std::int32_t* chosen_d = S.all_chosen.get<std::int32_t>() + static_cast<std::size_t>(L) * n * 8;
                K(launch_moe_route_top8(S.logits.get<float>(), 257, chosen_d, S.wts.get<float>(), n, st));
                if (c.hybrid) {
                    K(launch_hybrid_dispatch(c.hybrid->dev_mailbox(), c.cache.layer_vram_ptrs(L), chosen_d,
                                             S.wts.get<float>(), S.in.get<float>(), L, n, st));
                }
                K(launch_gemv(lw.sh_gu.view, S.in.get<float>(), kW, S.gu.get<float>(), 1024, n, kW, 1024, st));
                K(launch_silu_mul(S.gu.get<float>(), 1024, S.sh.get<float>(), 512, n, st));
                K(launch_gemv(lw.sh_down.view, S.sh.get<float>(), 512, S.shout.get<float>(), kW, n, 512, kW, st));
                const auto* ptrs = c.hybrid ? c.cache.layer_vram_ptrs(L) : c.cache.layer_dev_ptrs(L);
                K(launch_moe_group_verify(ptrs, chosen_d, S.wts.get<float>(), n,
                                          S.iq_tiles.get<IqPrefillTile>(), S.iq_num_tiles.get<std::int32_t>(),
                                          S.iq_pair_tok.get<std::int32_t>(), S.iq_pair_wts.get<float>(),
                                          S.iq_tok_pairs.get<std::int32_t>(), S.iq_tok_wts.get<float>(),
                                          S.iq_tok_cnt.get<std::int32_t>(), st));
                K(launch_iq_gate_up_tiles_dyn(c.iq_tables.view, ly.gate_fmt, ly.up_fmt, ly.up_off,
                                               S.iq_tiles.get<IqPrefillTile>(), S.iq_num_tiles.get<std::int32_t>(),
                                               n * 8, S.iq_pair_tok.get<std::int32_t>(), S.in.get<float>(),
                                               S.exp_hid.get<float>(), S.exp_gate_tmp.get<float>(), st, n));
                K(launch_iq_down_tiles_dyn(c.iq_tables.view, ly.down_fmt, ly.down_off,
                                           S.iq_tiles.get<IqPrefillTile>(), S.iq_num_tiles.get<std::int32_t>(),
                                           n * 8, S.exp_hid.get<float>(), S.exp_out.get<float>(), st));
                K(launch_moe_reduce_pairs(S.exp_out.get<float>(), S.iq_tok_pairs.get<std::int32_t>(),
                                          S.iq_tok_wts.get<float>(), S.iq_tok_cnt.get<std::int32_t>(),
                                          S.routed_gpu.get<float>(), n, st));
                if (c.hybrid) {
                    K(launch_hybrid_wait(c.hybrid->dev_mailbox(), L, st));
                    K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(),
                                          c.hybrid->dev_mailbox()->cpu_out, S.shout.get<float>(), S.logits.get<float>(),
                                          257, S.inject.get<float>(), n, st, &c.hybrid->dev_mailbox()->has_miss[L]));
                } else {
                    K(launch_moe_finalize(S.res.get<float>(), S.routed_gpu.get<float>(), nullptr, S.shout.get<float>(),
                                          S.logits.get<float>(), 257, S.inject.get<float>(), n, st));
                }
            }
        }
        K(hipMemcpyAsync(mtp_h_verify.get(), S.res.get(), static_cast<std::size_t>(n) * kTotal * 4,
                         hipMemcpyDeviceToDevice, st));
        K(launch_hc_rmsnorm(S.res.get<float>(), c.head_hc.norm.get<float>(), S.nrm.get<float>(), c.eps, n, st));
        K(launch_gemv(c.head_hc.down.view, S.nrm.get<float>(), kTotal, S.proj.get<float>(), 256, n, kTotal, 256, st));
        K(launch_hc_low_silu(S.proj.get<float>(), 256, S.low.get<float>(), nullptr, n, st));
        K(launch_gemv(c.head_hc.up.view, S.low.get<float>(), 256, S.gate.get<float>(), kTotal, n, 256, kTotal, st));
        K(launch_hc_mix(S.nrm.get<float>(), S.gate.get<float>(), S.in.get<float>(), n, st));
        K(launch_gemv(c.head_out.view, S.in.get<float>(), kW, S.spec_logits.get<float>(), kVocab, n, kW, kVocab, st));
        K(launch_argmax_batch(S.spec_logits.get<float>(), kVocab, kVocab, n, S.spec_toks.get<std::uint32_t>(), st));
        K(hipMemcpyAsync(out_targets_h, S.spec_toks.get(), static_cast<std::size_t>(n) * sizeof(std::uint32_t),
                         hipMemcpyDeviceToHost, st));
        K(hipMemcpyAsync(S.h_all_chosen.get(), S.all_chosen.get(),
                         static_cast<std::size_t>(kLayers) * n * 8 * sizeof(std::int32_t), hipMemcpyDeviceToHost, st));
        sync();
        if (c.hybrid) c.hybrid->end_graph();
    }

    // Processes n cells through all layers. emb_rows (n x 2048) overrides token embeddings (image rows).
    void process(std::span<const std::uint32_t> toks, const float* emb_rows, const RopePosition* ropes,
                 const std::function<bool()>& alive) {
        auto& S = c.s;
        const auto st = c.stream;
        const int n = static_cast<int>(toks.size());
        if (n <= 0 || n > kChunk) throw std::invalid_argument("fast chunk size");
        if (count + static_cast<std::size_t>(n) > static_cast<std::size_t>(kMaxCells)) {
            throw std::runtime_error("fast mode: context limit reached");
        }
        c.cache.begin_step(st);
        float* h_emb = S.h_emb.get<float>();
        float* h_ngram = S.h_ngram.get<float>();
        auto prev = previous;
        auto prev_count = previous_count;
        for (int i = 0; i < n; ++i) {
            if (emb_rows) {
                std::memcpy(h_emb + static_cast<std::size_t>(i) * kW, emb_rows + static_cast<std::size_t>(i) * kW, kW * 4);
            } else {
                emb.read(toks[i], std::span<float, 2048>(h_emb + static_cast<std::size_t>(i) * kW, kW));
            }
            ngram.gather(ngram.rows(toks[i], std::span(prev).last(prev_count)),
                         std::span<float, 2048>(h_ngram + static_cast<std::size_t>(i) * kW, kW));
            prev[0] = prev[1];
            prev[1] = toks[i];
            prev_count = std::min<std::size_t>(prev_count + 1, prev.size());
            if ((count + i) % kPoolSize == 0) {
                pool_first.push_back(ropes ? std::optional<RopePosition>(ropes[i]) : std::nullopt);
            }
        }
        K(hipMemcpyAsync(S.emb.get(), h_emb, static_cast<std::size_t>(n) * kW * 4, hipMemcpyHostToDevice, st));
        K(hipMemcpyAsync(S.ngram.get(), h_ngram, static_cast<std::size_t>(n) * kW * 4, hipMemcpyHostToDevice, st));
        K(launch_init_residual(S.emb.get<float>(), S.res.get<float>(), n, st));
        for (int L = 0; L < kLayers; ++L) {
            if (alive && !alive()) throw std::runtime_error("prefill cancelled");
            if (L == 1) ple(n);
            if (c.layers[L].sparse) qsa_layer(L, n, count, ropes);
            else delta_layer(L, n);
            moe_layer(L, n);
            if (hook) {
                sync();
                std::vector<float> last(kTotal);
                K(hipMemcpy(last.data(), S.res.get<float>() + static_cast<std::size_t>(n - 1) * kTotal, kTotal * 4, hipMemcpyDeviceToHost));
                hook(L, last);
            }
        }
        previous = prev;
        previous_count = prev_count;
        count += static_cast<std::size_t>(n);
    }

    HipFastContext::Impl& c;
    TokenEmbedding emb;
    Ngram ngram;
    struct GemmExpert {
        int id;
        const std::uint8_t* dptr;
        int pair_base;
        int cnt;
    };
    std::vector<GemmExpert> gemm_experts, gemm_slices;
    std::vector<std::pair<int, const std::uint8_t*>> resident_batch, stage_batch;
    std::vector<int> miss_experts, staged_misses;
    std::vector<std::pair<int, int>> entries;
    int ring = 4096;
    bool image_ok = true;
    std::size_t position = 0; // rope text position
    std::size_t count = 0;    // cells processed (cache index)
    std::array<std::uint32_t, 2> previous{};
    std::size_t previous_count = 0;
    bool multimodal = false;
    int ple_oldest = 0;
    std::vector<std::optional<RopePosition>> pool_first;
    std::vector<DevBuf> dn_state, dn_hist;
    std::vector<Qsa> qsa;
    Qsa mtp_qsa;
    DevBuf ple_hist, mtp_h_last, mtp_h_draft, mtp_h_verify;
    std::size_t mtp_count = 0;
    bool mtp_enabled = false;
    HipFastState::SpecStats spec_stats_{};
    std::vector<std::pair<float, std::size_t>> scored;
    LayerHook hook;
    PrefillProgress prefill_progress;
    hipGraphExec_t decode_graph = nullptr;
    std::array<hipGraphExec_t, 5> verify_graphs{};
    std::array<hipGraphExec_t, 2> mtp_draft_graphs{};
    std::array<hipGraphExec_t, 4> mtp_refresh_graphs{};
    bool use_graph = true;
};

HipFastState::HipFastState(HipFastContext& context, const GgufFile& weights, const GgufFile& ngram_shard)
    : impl_(std::make_unique<Impl>(context, weights, ngram_shard)) {}
HipFastState::~HipFastState() = default;
void HipFastState::set_layer_hook(LayerHook hook) { impl_->hook = std::move(hook); }
void HipFastState::set_prefill_progress(PrefillProgress cb) { impl_->prefill_progress = std::move(cb); }
bool HipFastState::has_mtp() const noexcept { return impl_->c.mtp.present && impl_->c.max_spec > 0; }
void HipFastState::set_mtp_enabled(bool enabled) noexcept { impl_->mtp_enabled = enabled; }
HipFastState::SpecStats HipFastState::spec_stats() const noexcept { return impl_->spec_stats_; }

void HipFastState::step(std::uint32_t token, std::span<float> logits) {
    auto& m = *impl_;
    if (!logits.empty() && logits.size() != static_cast<std::size_t>(kVocab)) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    auto& S = m.c.s;
    const auto st = m.c.stream;
    if (m.use_graph && !logits.empty() && !m.multimodal && !m.hook && m.count < 2048) {
        if (m.count + 1 > static_cast<std::size_t>(kMaxCells)) {
            throw std::runtime_error("fast mode: context limit reached");
        }
        m.c.cache.begin_step(st);
        float* h_emb = S.h_emb.get<float>();
        float* h_ngram = S.h_ngram.get<float>();
        m.emb.read(token, std::span<float, 2048>(h_emb, kW));
        m.ngram.gather(m.ngram.rows(token, std::span(m.previous).last(m.previous_count)),
                       std::span<float, 2048>(h_ngram, kW));
        m.previous[0] = m.previous[1];
        m.previous[1] = token;
        m.previous_count = std::min<std::size_t>(m.previous_count + 1, m.previous.size());
        if (m.count % kPoolSize == 0) m.pool_first.push_back(std::nullopt);
        *S.h_meta.get<DecodeMeta>() = {static_cast<int>(m.count), m.ple_oldest, m.ring, 0};
        m.ple_oldest = (m.ple_oldest + 1) % 9;
        ++m.count;
        ++m.position;

        if (!m.decode_graph) {
            K(hipStreamSynchronize(st));
            hipGraph_t graph = nullptr;
            K(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
            K(hipMemcpyAsync(S.emb.get(), h_emb, kW * 4, hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.ngram.get(), h_ngram, kW * 4, hipMemcpyHostToDevice, st));
            K(hipMemcpyAsync(S.meta.get(), S.h_meta.get(), sizeof(DecodeMeta), hipMemcpyHostToDevice, st));
            m.encode_decode_graph_body();
            m.head_enqueue(1, S.h_logits.get<float>());
            K(hipMemcpyAsync(S.h_all_chosen.get(), S.all_chosen.get(), static_cast<std::size_t>(kLayers) * 8 * 4,
                             hipMemcpyDeviceToHost, st));
            K(hipStreamEndCapture(st, &graph));
            K(hipGraphInstantiate(&m.decode_graph, graph, nullptr, nullptr, 0));
            K(hipGraphDestroy(graph));
        }
        if (m.c.hybrid) m.c.hybrid->begin_graph(++m.c.hybrid_epoch, 1, &m.c.arena, &m.c.cache.slot_table());
        K(hipGraphLaunch(m.decode_graph, st));
        m.sync();
        if (m.c.hybrid) m.c.hybrid->end_graph();
        std::memcpy(logits.data(), S.h_logits.get(), static_cast<std::size_t>(kVocab) * 4);
        m.c.cache.post_decode_update(m.c.arena, S.h_all_chosen.get<std::int32_t>(), st);
        m.c.publish_telemetry();
        return;
    }

    RopePosition rp{};
    if (m.multimodal) {
        if (m.position > 0x7fffffffu) throw std::out_of_range("compact text position exceeds int32");
        const auto v = static_cast<std::int32_t>(m.position);
        rp = {v, v, v, 0};
    }
    const std::uint32_t t[1] = {token};
    m.process(std::span<const std::uint32_t>(t, 1), nullptr, m.multimodal ? &rp : nullptr, {});
    ++m.position;
    if (!logits.empty()) {
        m.head_enqueue(1, S.h_logits.get<float>());
    }
    K(hipMemcpyAsync(S.h_all_chosen.get(), S.all_chosen.get(), static_cast<std::size_t>(kLayers) * 8 * 4,
                     hipMemcpyDeviceToHost, st));
    m.sync();
    if (!logits.empty()) {
        std::memcpy(logits.data(), S.h_logits.get(), static_cast<std::size_t>(kVocab) * 4);
    }
    m.c.cache.post_decode_update(m.c.arena, S.h_all_chosen.get<std::int32_t>(), st);
    m.c.publish_telemetry();
}

void HipFastState::prefill(std::span<const std::uint32_t> tokens, std::span<float> logits,
                           const std::function<bool()>& alive) {
    auto& m = *impl_;
    if (!logits.empty() && logits.size() != static_cast<std::size_t>(kVocab)) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    if (tokens.empty()) return;
    int last_n = 0;
    while (!tokens.empty()) {
        const int n = static_cast<int>(std::min<std::size_t>(tokens.size(), kChunk));
        const std::size_t chunk_base = m.count;
        std::vector<RopePosition> ropes;
        if (m.multimodal) {
            if (m.position > 0x7fffffffu || static_cast<std::size_t>(n) > 0x7fffffffu - m.position) {
                throw std::out_of_range("compact text position exceeds int32");
            }
            ropes.resize(n);
            for (int i = 0; i < n; ++i) {
                const auto v = static_cast<std::int32_t>(m.position + i);
                ropes[i] = {v, v, v, 0};
            }
        }
        m.process(tokens.first(n), nullptr, m.multimodal ? ropes.data() : nullptr, alive);
        if (m.mtp_enabled && m.c.mtp.present && m.c.max_spec > 0 && !m.multimodal) {
            auto& S = m.c.s;
            const auto st = m.c.stream;
            const int num_subs = (n + 127) / 128;
            const int final_slot = kChunk / 128 - 1;
            for (int sb = 1; sb < num_subs; ++sb) {
                K(hipMemcpyAsync(m.mtp_h_verify.get<float>() + static_cast<std::size_t>(sb - 1) * kTotal,
                                 S.res.get<float>() + static_cast<std::size_t>(sb * 128 - 1) * kTotal, kTotal * 4,
                                 hipMemcpyDeviceToDevice, st));
            }
            K(hipMemcpyAsync(m.mtp_h_verify.get<float>() + static_cast<std::size_t>(final_slot) * kTotal,
                             S.res.get<float>() + static_cast<std::size_t>(n - 1) * kTotal, kTotal * 4,
                             hipMemcpyDeviceToDevice, st));
            for (int sub = 0; sub < n; sub += 128) {
                const int start_t = (chunk_base + sub == 0) ? 1 : sub;
                const int end_t = std::min(sub + 128, n);
                const int sub_n = end_t - start_t;
                if (sub_n <= 0) continue;
                if (start_t == 1) {
                    K(hipMemcpyAsync(S.mtp_h_chunk.get(), S.res.get(), static_cast<std::size_t>(sub_n) * kTotal * 4, hipMemcpyDeviceToDevice, st));
                } else if (sub == 0) {
                    K(hipMemcpyAsync(S.mtp_h_chunk.get(), m.mtp_h_last.get(), kTotal * 4, hipMemcpyDeviceToDevice, st));
                    if (sub_n > 1) {
                        K(hipMemcpyAsync(S.mtp_h_chunk.get<float>() + kTotal, S.res.get(), static_cast<std::size_t>(sub_n - 1) * kTotal * 4, hipMemcpyDeviceToDevice, st));
                    }
                } else {
                    K(hipMemcpyAsync(S.mtp_h_chunk.get(), m.mtp_h_verify.get<float>() + (sub / 128 - 1) * kTotal, kTotal * 4, hipMemcpyDeviceToDevice, st));
                    if (sub_n > 1) {
                        K(hipMemcpyAsync(S.mtp_h_chunk.get<float>() + kTotal, S.res.get<float>() + static_cast<std::size_t>(sub) * kTotal, static_cast<std::size_t>(sub_n - 1) * kTotal * 4, hipMemcpyDeviceToDevice, st));
                    }
                }
                m.mtp_forward(sub_n, S.emb.get<float>() + static_cast<std::size_t>(start_t) * kW,
                              S.mtp_h_chunk.get<float>(), chunk_base + start_t - 1, false, nullptr);
            }
            K(hipMemcpyAsync(m.mtp_h_last.get(), m.mtp_h_verify.get<float>() + static_cast<std::size_t>(final_slot) * kTotal, kTotal * 4, hipMemcpyDeviceToDevice, st));
        }
        m.position += static_cast<std::size_t>(n);
        tokens = tokens.subspan(n);
        last_n = n;
        m.c.publish_telemetry();
        if (m.prefill_progress) m.prefill_progress(static_cast<std::size_t>(n));
    }
    if (!logits.empty()) {
        if (alive && !alive()) throw std::runtime_error("prefill cancelled");
        if (m.mtp_enabled && m.c.mtp.present && m.c.max_spec > 0 && !m.multimodal) {
            K(hipMemcpyAsync(m.c.s.res.get(), m.mtp_h_last.get(), kTotal * 4, hipMemcpyDeviceToDevice, m.c.stream));
            m.head(1, logits);
        } else {
            m.head(last_n, logits);
        }
    }
}

void HipFastState::step_image(std::span<const float> projected, std::size_t nx, std::size_t ny,
                              std::span<float> logits, const std::function<bool()>& alive) {
    auto& m = *impl_;
    if (!logits.empty() && logits.size() != static_cast<std::size_t>(kVocab)) {
        throw std::invalid_argument("logit span must hold the full vocabulary");
    }
    if (!m.image_ok) throw std::runtime_error("unexpected Qwen4 PLE image token metadata");
    if (nx == 0 || ny == 0) throw std::invalid_argument("image grid must be positive");
    if (projected.size() % kW != 0) throw std::invalid_argument("projected rows must be model_width wide");
    const std::size_t rows = projected.size() / kW;
    if (nx > rows / ny || nx * ny != rows) throw std::invalid_argument("projected row count must equal nx * ny");
    if (std::ranges::any_of(projected, [](float v) { return !std::isfinite(v); })) {
        throw std::invalid_argument("projected image rows must be finite");
    }
    const std::size_t base = m.position, span = std::max(nx, ny);
    if (base > 0x7fffffffu || span > 0x7fffffffu - base) throw std::invalid_argument("compact image positions exceed int32");
    std::vector<RopePosition> ropes(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        ropes[i] = {static_cast<std::int32_t>(base), static_cast<std::int32_t>(base + i / nx),
                    static_cast<std::int32_t>(base + i % nx), 0};
    }
    int last_n = 0;
    for (std::size_t offset = 0; offset < rows; offset += static_cast<std::size_t>(kChunk)) {
        const int n = static_cast<int>(std::min<std::size_t>(rows - offset, static_cast<std::size_t>(kChunk)));
        if (alive && !alive()) throw std::runtime_error("prefill cancelled");
        const std::vector<std::uint32_t> toks(static_cast<std::size_t>(n), static_cast<std::uint32_t>(kImageToken));
        m.process(std::span<const std::uint32_t>(toks.data(), toks.size()), projected.data() + offset * kW,
                  ropes.data() + offset, alive);
        if (m.prefill_progress) m.prefill_progress(static_cast<std::size_t>(n));
        last_n = n;
    }
    m.position = base + span;
    m.multimodal = true;
    if (!logits.empty()) m.head(last_n, logits);
}

std::vector<std::uint32_t> HipFastState::step_spec(std::uint32_t first_token, int spec_k, float min_p) {
    auto& m = *impl_;
    spec_k = std::min(spec_k, m.c.max_spec);
    if (spec_k <= 0 || !m.c.mtp.present || m.multimodal || m.hook || m.count == 0 ||
        m.count + static_cast<std::size_t>(spec_k) + 1 >= static_cast<std::size_t>(kMaxCells)) {
        std::vector<float> logits(kVocab);
        step(first_token, logits);
        std::uint32_t best_i = 0;
        float best_v = logits[0];
        for (std::uint32_t i = 1; i < static_cast<std::uint32_t>(kVocab); ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_i = i;
            }
        }
        return {best_i};
    }

    auto& S = m.c.s;
    const auto st = m.c.stream;
    const std::size_t base = m.count;
    const int ple_oldest_base = m.ple_oldest;
    const auto prev_base = m.previous;
    const auto prev_cnt_base = m.previous_count;

    // 1. Draft up to spec_k tokens using blk.40, stopping early on low confidence.
    std::array<std::uint32_t, 4> draft{};
    int actual_k = 0;
    int draft_iters = 0;
    for (int d = 0; d < spec_k; ++d) {
        const std::uint32_t tok_in = (d == 0) ? first_token : draft[d - 1];
        m.emb.read(tok_in, std::span<float, 2048>(S.h_emb.get<float>(), kW));
        if (m.use_graph && !m.multimodal && !m.hook && m.mtp_count < 2048) {
            const int gidx = (d == 0) ? 0 : 1;
            *S.h_mtp_meta.get<DecodeMeta>() = {static_cast<int>(m.mtp_count), 0, m.ring, 1};
            hipGraphExec_t& dg = m.mtp_draft_graphs[gidx];
            if (!dg) {
                K(hipStreamSynchronize(st));
                hipGraph_t graph = nullptr;
                K(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
                m.encode_mtp_draft_graph_body(
                    (d == 0) ? m.mtp_h_last.get<float>() : m.mtp_h_draft.get<float>(), d == 0);
                K(hipStreamEndCapture(st, &graph));
                K(hipGraphInstantiate(&dg, graph, nullptr, nullptr, 0));
                K(hipGraphDestroy(graph));
            }
            K(hipGraphLaunch(dg, st));
            m.sync();
            draft[d] = *S.h_spec_toks.get<std::uint32_t>();
            m.c.mtp_cache_touch_and_promote(S.h_chosen.get<std::int32_t>(), 1, false, st);
            ++m.mtp_count;
        } else {
            K(hipMemcpyAsync(S.emb.get(), S.h_emb.get(), kW * 4, hipMemcpyHostToDevice, st));
            const float* h_in = (d == 0) ? m.mtp_h_last.get<float>() : m.mtp_h_draft.get<float>();
            m.mtp_forward(1, S.emb.get<float>(), h_in, m.mtp_count, true, &draft[d]);
            if (d == 0) {
                K(hipMemcpyAsync(S.mtp_tail_snap.get(), m.mtp_qsa.tail.get(), 3 * 128 * 2, hipMemcpyDeviceToDevice,
                                 st));
            }
        }
        ++draft_iters;
        const float prob = *S.h_spec_prob.get<float>();
        if (d == 0) {
            actual_k = 1;
            if (min_p > 0.0f && prob < min_p) break;
        } else if (min_p > 0.0f && prob < min_p) {
            if (prob >= min_p * 0.6f) actual_k = d + 1;
            else actual_k = d;
            break;
        } else {
            actual_k = d + 1;
        }
    }

    // 2. Verify n = actual_k + 1 tokens in one zero-sync GPU trunk pass.
    const int n = actual_k + 1;
    std::array<std::uint32_t, 5> vtoks{};
    vtoks[0] = first_token;
    for (int d = 0; d < actual_k; ++d) vtoks[d + 1] = draft[d];
    std::array<std::uint32_t, 5> targets{};
    m.process_verify(std::span<const std::uint32_t>(vtoks.data(), n), targets.data());

    // 3. Accept / reject + exact state rollback.
    int acc = 0;
    while (acc < actual_k && targets[acc] == draft[acc]) ++acc;
    std::vector<std::uint32_t> out;
    out.reserve(static_cast<std::size_t>(acc + 1));
    for (int j = 0; j < acc; ++j) out.push_back(draft[j]);
    out.push_back(targets[acc]);

    m.count = base + static_cast<std::size_t>(acc + 1);
    m.position += static_cast<std::size_t>(acc + 1);
    m.previous = prev_base;
    m.previous_count = prev_cnt_base;
    for (int t = 0; t <= acc; ++t) {
        m.previous[0] = m.previous[1];
        m.previous[1] = vtoks[t];
        m.previous_count = std::min<std::size_t>(m.previous_count + 1, m.previous.size());
    }
    m.pool_first.resize((m.count + kPoolSize - 1) / kPoolSize);

    if (acc < actual_k) {
        m.ple_oldest = (ple_oldest_base + acc + 1) % 9;
        K(hipMemcpyAsync(m.ple_hist.get(), S.ple_hist_snap.get<float>() + static_cast<std::size_t>(acc) * 9 * kTotal,
                         9ull * kTotal * 4, hipMemcpyDeviceToDevice, st));
        for (int L = 0; L < kLayers; ++L) {
            if (m.c.layers[L].sparse) {
                const int qi = L >> 2;
                K(hipMemcpyAsync(m.qsa[L].tail.get(),
                                 S.qsa_tail_snap.get<std::uint16_t>() + static_cast<std::size_t>(acc * 10 + qi) * 3 * 128,
                                 3 * 128 * 2, hipMemcpyDeviceToDevice, st));
            } else {
                const int dn_idx = L - (L / 4);
                const std::size_t slot = static_cast<std::size_t>(acc) * 30 + dn_idx;
                K(hipMemcpyAsync(m.dn_state[L].get(), S.dn_state_snap.get<std::uint16_t>() + slot * 32 * 128 * 128,
                                 32ull * 128 * 128 * 2, hipMemcpyDeviceToDevice, st));
                K(hipMemcpyAsync(m.dn_hist[L].get(), S.dn_hist_snap.get<float>() + slot * 3 * 8192, 3ull * 8192 * 4,
                                 hipMemcpyDeviceToDevice, st));
            }
        }
    }
    K(hipMemcpyAsync(m.mtp_h_last.get(), m.mtp_h_verify.get<float>() + static_cast<std::size_t>(acc) * kTotal,
                     kTotal * 4, hipMemcpyDeviceToDevice, st));

    m.c.cache.post_decode_update_batch(m.c.arena, S.h_all_chosen.get<std::int32_t>(), n, acc + 1, st);

    // 4. Refresh blk.40 KV cache for accepted pairs.
    if (draft_iters > 1) {
        K(hipMemcpyAsync(m.mtp_qsa.tail.get(), S.mtp_tail_snap.get(), 3 * 128 * 2, hipMemcpyDeviceToDevice, st));
    }
    m.mtp_count = base;
    if (acc > 0) {
        float* h_emb = S.h_emb.get<float>() + 8 * kW;
        for (int j = 0; j < acc; ++j) {
            m.emb.read(draft[j], std::span<float, 2048>(h_emb + static_cast<std::size_t>(j) * kW, kW));
        }
        if (m.use_graph && !m.multimodal && !m.hook &&
            base + static_cast<std::size_t>(acc) <= static_cast<std::size_t>(m.ring) && acc <= 4) {
            *S.h_mtp_meta.get<DecodeMeta>() = {static_cast<int>(base), 0, m.ring, acc};
            hipGraphExec_t& rg = m.mtp_refresh_graphs[acc - 1];
            if (!rg) {
                K(hipStreamSynchronize(st));
                hipGraph_t graph = nullptr;
                K(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
                m.encode_mtp_refresh_graph_body(acc);
                K(hipStreamEndCapture(st, &graph));
                K(hipGraphInstantiate(&rg, graph, nullptr, nullptr, 0));
                K(hipGraphDestroy(graph));
            }
            K(hipGraphLaunch(rg, st));
            m.mtp_count += static_cast<std::size_t>(acc);
        } else {
            K(hipMemcpyAsync(S.emb.get(), h_emb, static_cast<std::size_t>(acc) * kW * 4, hipMemcpyHostToDevice, st));
            m.mtp_forward(acc, S.emb.get<float>(), m.mtp_h_verify.get<float>(), base, false, nullptr);
        }
    }

    ++m.spec_stats_.cycles;
    m.spec_stats_.drafted += static_cast<std::uint64_t>(actual_k);
    m.spec_stats_.accepted += static_cast<std::uint64_t>(acc);
    m.spec_stats_.emitted += static_cast<std::uint64_t>(acc + 1);
    m.c.publish_telemetry();
    return out;
}

} // namespace gfx900

#else // !GFX900_HIP

#include <stdexcept>

namespace gfx900 {

struct HipFastContext::Impl {};
struct HipFastState::Impl {};

HipFastContext::HipFastContext(const GgufFile&) {
    throw std::runtime_error("this build has no HIP runtime; rebuild with GFX900_ROCM_SDK for --hip");
}
HipFastContext::~HipFastContext() = default;
std::size_t HipFastContext::resident_bytes() const noexcept { return 0; }
std::size_t HipFastContext::resident_tensors() const noexcept { return 0; }
HipFastContext::Telemetry HipFastContext::telemetry() const noexcept { return {}; }
HipFastState::HipFastState(HipFastContext&, const GgufFile&, const GgufFile&) {
    throw std::runtime_error("this build has no HIP runtime");
}
HipFastState::~HipFastState() = default;
void HipFastState::set_layer_hook(LayerHook) {}
void HipFastState::set_prefill_progress(PrefillProgress) {}
bool HipFastState::has_mtp() const noexcept { return false; }
void HipFastState::set_mtp_enabled(bool) noexcept {}
HipFastState::SpecStats HipFastState::spec_stats() const noexcept { return {}; }
std::vector<std::uint32_t> HipFastState::step_spec(std::uint32_t, int, float) {
    throw std::runtime_error("this build has no HIP runtime");
}
void HipFastState::step(std::uint32_t, std::span<float>) { throw std::runtime_error("this build has no HIP runtime"); }
void HipFastState::prefill(std::span<const std::uint32_t>, std::span<float>, const std::function<bool()>&) {
    throw std::runtime_error("this build has no HIP runtime");
}
void HipFastState::step_image(std::span<const float>, std::size_t, std::size_t, std::span<float>,
                              const std::function<bool()>&) {
    throw std::runtime_error("this build has no HIP runtime");
}

} // namespace gfx900

#endif
