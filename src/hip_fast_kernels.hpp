#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime_api.h>

// Fast-mode GPU kernels for the gfx900 trunk. Activations and outputs are F32 and live in VRAM;
// weights keep their GGUF quantization (Q8_0 and Q6_K are repacked to aligned SoA at upload).
// Fast mode makes no attempt at bit parity with the CPU oracle: quality is gated by
// tools/fast_verify.cpp (relative RMS, cosine, KL and perplexity).
namespace gfx900 {

enum class WFmt : std::uint32_t { F32, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS };

// Q8_0:  data = int8 qs[rows * width],                aux = half scales[rows * width / 32]
// Q6_K:  data = 208-byte payload per 256 values,      aux = half d[rows * width / 256]
// others: data = native GGUF rows, aux unused.
struct WeightView {
    WFmt fmt = WFmt::F32;
    const void* data = nullptr;
    const void* aux = nullptr;
};

constexpr int rope_pairs = 32;
// IM-RoPE cos/sin table for one position (the host reproduces TextRope's float recurrence).
struct RopeTable {
    float c[rope_pairs];
    float s[rope_pairs];
};

// y[b * y_stride + r] = sum_k W[r][k] * x[b * x_stride + k], for b < nb.
hipError_t launch_gemv(const WeightView& w, const float* x, std::size_t x_stride, float* y,
                       std::size_t y_stride, int nb, std::size_t width, std::size_t rows, hipStream_t s);

// FP16 conversion & dequantization helpers for rocBLAS prefill GEMM.
hipError_t launch_f32_to_fp16(const float* x, std::size_t x_stride, std::uint16_t* dst, std::size_t width,
                              int nb, hipStream_t s);
hipError_t launch_f32_to_fp16_nt(const float* x, std::size_t x_stride, std::uint16_t* dst, std::size_t width,
                                 int nb, hipStream_t s);
hipError_t launch_fp16_to_f32(const std::uint16_t* src, float* dst, std::size_t dst_stride, std::size_t rows, int nb,
                              hipStream_t s);
hipError_t launch_dequant_to_fp16(const WeightView& w, std::uint16_t* dst, std::size_t width, std::size_t rows,
                                  hipStream_t s);
hipError_t launch_dequant_to_fp16_nt(const WeightView& w, std::uint16_t* dst, std::size_t width, std::size_t rows,
                                     hipStream_t s);

// ---- hyper-connections (4 residual streams of 2048) ----
hipError_t launch_init_residual(const float* embedding, float* residual, int tokens, hipStream_t s);
// normalized[t][s*2048+i] = residual * rsqrt(mean(residual_s^2) + eps) * norm[s*2048+i]
hipError_t launch_hc_rmsnorm(const float* residual, const float* norm, float* normalized, float eps,
                             int tokens, hipStream_t s);
// proj: [t][proj_width]; low[t][256] = silu(0.25 * proj[0..255]); inject[t][4] = 0.25 * proj[256..259]
hipError_t launch_hc_low_silu(const float* proj, std::size_t proj_width, float* low, float* inject,
                              int tokens, hipStream_t s);
// out[t][i] = 0.25 * sum_s normalized[s,i] * sigmoid(gate[s,i])
hipError_t launch_hc_mix(const float* normalized, const float* gate, float* out, int tokens, hipStream_t s);
// residual[s,i] += out[i] * 2 * sigmoid(inject[s])
hipError_t launch_hc_combine(float* residual, const float* out, const float* inject, int tokens,
                             hipStream_t s);

// ---- PLE (blk.1) : one token at a time ----
hipError_t launch_ple_step(const float* key, const float* value, const float* norm_key,
                           const float* norm_query, const float* norm_conv, const float* conv_w,
                           float* history, int oldest, float* residual, float eps, hipStream_t s);

// ---- DeltaNet ----
// qg: rows of stride qg_stride (12288): [8192 qkv | 4096 gate]; hist: [3][8192] oldest first.
hipError_t launch_dn_conv_norm(const float* qg, std::size_t qg_stride, const float* hist, const float* conv_w,
                               float* qkv, float eps, int tokens, hipStream_t s);
hipError_t launch_dn_hist_update(const float* qg, std::size_t qg_stride, float* hist, int tokens,
                                 hipStream_t s);
// state: [32 heads][128 j][128 i] F16; hidden: [t][4096]
hipError_t launch_dn_recurrence(const float* qkv, const float* qg, std::size_t qg_stride, const float* beta_alpha,
                                const float* decay_w, const float* bias_w, const float* norm_w, std::uint16_t* state,
                                float* hidden, float eps, int tokens, hipStream_t s);
hipError_t launch_dn_recurrence_verify_snap(const float* qkv, const float* qg, std::size_t qg_stride,
                                            const float* beta_alpha, const float* decay_w, const float* bias_w,
                                            const float* norm_w, std::uint16_t* state, float* hidden,
                                            std::uint16_t* state_snap_base, std::size_t snap_layer_off,
                                            std::size_t snap_step_stride, float eps, int tokens, hipStream_t s);
hipError_t launch_dn_hist_update_snap(const float* qg, std::size_t qg_stride, float* hist, float* hist_snap_base,
                                      std::size_t snap_layer_off, std::size_t snap_step_stride, int tokens,
                                      hipStream_t s);

// ---- QSA (sparse attention) ----
// raw_k: indexer key rows [t][128]; the host decides pooling.
hipError_t launch_qsa_pool_store(const float* raw_k, std::uint16_t* tail, int tail_slot, bool complete,
                                 std::uint16_t* pooled_out, const float* k_norm, float eps, RopeTable rope,
                                 hipStream_t s);
// scores[p] = sum_h relu(q_h . pool_p) / sqrt(128), q_h normalized + roped in-kernel.
hipError_t launch_qsa_index_score(const float* raw_q, const std::uint16_t* pooled, int pools, const float* q_norm,
                                  float eps, RopeTable rope, float* scores, hipStream_t s);
// Builds q (rope'd, [16][256]) and writes the token's Q8_0 K/V slot.
hipError_t launch_qsa_qkv_prep(const float* q_gate, const float* k_in, const float* v_in, const float* q_norm,
                               const float* k_norm, float eps, RopeTable rope, float* q_out,
                               std::uint8_t* kv_slot, hipStream_t s);
constexpr std::size_t qsa_slot_bytes = 1088; // K: 16 Q8_0 blocks (544 B), V: 16 Q8_0 blocks (544 B)
// slot_map == nullptr: positions 0..n_sel-1 are contiguous ring slots (pos % ring).
// otherwise entry >= 0 is a ring slot, entry < 0 selects spill slot -(entry+1).
hipError_t launch_qsa_attend(const float* q, const float* q_gate, const std::uint8_t* ring, int ring_slots,
                             const std::uint8_t* spill, const std::int32_t* slot_map, int n_sel,
                             float* context, hipStream_t s);

// ---- MoE ----
// logits: [t][stride] (first 256 = router logits, element 256 = shared-expert gate logit)
hipError_t launch_moe_route_top8(const float* logits, std::size_t stride, std::int32_t* chosen, float* weights,
                                 int tokens, hipStream_t s);
hipError_t launch_silu_mul(const float* gate_up, std::size_t stride, float* out, std::size_t n, int tokens,
                           hipStream_t s);
// residual += hc_combine( routed_gpu + routed_cpu + sigmoid(shared_logit) * shared_out )
hipError_t launch_moe_finalize(float* residual, const float* routed_gpu, const float* routed_cpu,
                               const float* shared_out, const float* logits, std::size_t logits_stride,
                               const float* inject, int tokens, hipStream_t s,
                               const std::int32_t* has_cpu = nullptr);

// ---- Hybrid CPU+GPU coherent mailbox for RAM expert misses ----
struct alignas(64) HybridMailbox {
    volatile std::uint64_t req_tag;
    volatile std::uint64_t ack_tag;
    std::uint64_t cur_epoch;
    std::int32_t req_n;
    std::int32_t has_miss[40];
    alignas(64) float x_in[5 * 2048];
    alignas(64) std::int32_t chosen[5 * 8];
    alignas(64) float wts[5 * 8];
    alignas(64) float cpu_out[5 * 2048];
};

hipError_t launch_hybrid_dispatch(HybridMailbox* d_mbox, const std::uint8_t* const* layer_vram_ptrs,
                                  const std::int32_t* chosen, const float* wts, const float* x_in, int layer,
                                  int tokens, hipStream_t s);
hipError_t launch_hybrid_wait(HybridMailbox* d_mbox, int layer, hipStream_t s);

// ---- head ----
hipError_t launch_argmax(const float* logits, std::size_t n, std::uint32_t* out, hipStream_t s);
hipError_t launch_argmax_prob(const float* logits, std::size_t n, std::uint32_t* out_idx, float* out_prob,
                              hipStream_t s);
hipError_t launch_argmax_batch(const float* logits, std::size_t stride, std::size_t n, int tokens, std::uint32_t* out,
                               hipStream_t s, void* tmp = nullptr);

// ---- MTP (blk.40) ----
struct Q4kTile {
    const std::uint8_t* slot_ptr;
    int pair_start;
    int nb;
};

hipError_t launch_mtp_eh_prep(const float* emb, const float* h_res, const float* enorm_w, const float* hnorm_w,
                              float eps, float* eh_in, int tokens, hipStream_t s);
hipError_t launch_q4k_moe_gate_up_silu(const std::uint8_t* const* exp_ptrs, std::size_t up_off,
                                       const std::int32_t* chosen, const float* x, float* exp_hid, int tokens,
                                       hipStream_t s);
hipError_t launch_q4k_moe_down_accum(const std::uint8_t* const* exp_ptrs, std::size_t down_off,
                                     const std::int32_t* chosen, const float* wts, const float* exp_hid,
                                     float* routed_out, int tokens, hipStream_t s);
hipError_t launch_dequant_q4k_raw_to_fp16(const std::uint8_t* w, std::uint16_t* dst, std::size_t width,
                                          std::size_t rows, hipStream_t s);
hipError_t launch_q4k_moe_gate_up_tiles(std::size_t up_off, const Q4kTile* tiles, int num_tiles,
                                        const std::int32_t* pair_tok, const float* x, float* exp_hid, hipStream_t s);
hipError_t launch_q4k_moe_down_tiles(std::size_t down_off, const Q4kTile* tiles, int num_tiles, const float* exp_hid,
                                     float* exp_out, hipStream_t s);

// ---- Graph-capturable dynamic-meta decode kernels (pos < ring_slots, no host spill) ----
struct DecodeMeta {
    int pos = 0;
    int ple_oldest = 0;
    int ring_slots = 0;
    int pad = 0;
};

hipError_t launch_ple_step_dyn(const float* key, const float* value, const float* norm_key,
                               const float* norm_query, const float* norm_conv, const float* conv_w,
                               float* history, const DecodeMeta* meta, float* residual, float eps, hipStream_t s);

hipError_t launch_qsa_pool_store_dyn(const float* raw_k, std::uint16_t* tail, std::uint16_t* pooled_base,
                                     const float* k_norm, float eps, const float* inv_freq,
                                     const DecodeMeta* meta, hipStream_t s);

hipError_t launch_qsa_qkv_prep_dyn(const float* q_gate, const float* k_in, const float* v_in, const float* q_norm,
                                   const float* k_norm, float eps, const float* inv_freq, const DecodeMeta* meta,
                                   float* q_out, std::uint8_t* ring, hipStream_t s);

hipError_t launch_qsa_attend_dyn(const float* q, const float* q_gate, const std::uint8_t* ring,
                                 const DecodeMeta* meta, float* context, hipStream_t s);

// ---- Batched QSA prefill kernels (text, pos0..pos0+n-1) ----
hipError_t launch_qsa_pool_store_batch(const float* kvi_all, std::uint16_t* tail, std::uint16_t* pooled_base,
                                       const float* k_norm, float eps, const float* inv_freq, int pos0, int n,
                                       hipStream_t s);
hipError_t launch_qsa_qkv_prep_batch(const float* aq_all, const float* kvi_all, const float* q_norm,
                                     const float* k_norm, float eps, const float* inv_freq, int pos0, int ring_slots,
                                     int n, float* q_all, std::uint8_t* ring, hipStream_t s);
hipError_t launch_qsa_index_score_batch(const float* kvi_all, const std::uint16_t* pooled, int max_pools,
                                        const float* q_norm, float eps, const float* inv_freq, int pos0, int n,
                                        float* scores_all, hipStream_t s);
hipError_t launch_qsa_attend_causal_batch(const float* q_all, const float* aq_all, const std::uint8_t* ring,
                                          int ring_slots, int pos0, int n, float* ctx_all, hipStream_t s);
hipError_t launch_qsa_attend_mapped_batch(const float* q_all, const float* aq_all, const std::uint8_t* ring,
                                          int ring_slots, const std::uint8_t* spill, const std::int32_t* slot_maps,
                                          const std::int32_t* n_sels, int map_stride, int n, float* ctx_all,
                                          hipStream_t s);

// ---- Graph-capturable verify kernels (count + n <= 2048, pos < ring_slots) ----
hipError_t launch_ple_verify_snap_dyn(const float* key_all, const float* val_all, const float* norm_key,
                                      const float* norm_query, const float* norm_conv, const float* conv_w,
                                      float* history, float* hist_snap_base, const DecodeMeta* meta, float* res_all,
                                      float eps, int n, hipStream_t s);
hipError_t launch_qsa_pool_store_verify_snap_dyn(const float* kvi_all, std::uint16_t* tail, std::uint16_t* pooled_base,
                                                 std::uint16_t* tail_snap_base, int qsa_layer_idx, const float* k_norm,
                                                 float eps, const float* inv_freq, const DecodeMeta* meta, int n,
                                                 hipStream_t s);
hipError_t launch_qsa_qkv_prep_batch_dyn(const float* aq_all, const float* kvi_all, const float* q_norm,
                                         const float* k_norm, float eps, const float* inv_freq, const DecodeMeta* meta,
                                         int n, float* q_all, std::uint8_t* ring, hipStream_t s);
hipError_t launch_qsa_attend_causal_batch_dyn(const float* q_all, const float* aq_all, const std::uint8_t* ring,
                                              const DecodeMeta* meta, int n, float* ctx_all, hipStream_t s);
hipError_t launch_qsa_pool_store_batch_dyn(const float* kvi_all, std::uint16_t* tail, std::uint16_t* pooled_base,
                                           const float* k_norm, float eps, const float* inv_freq,
                                           const DecodeMeta* meta, int n, hipStream_t s);
hipError_t launch_qsa_kv_prep_batch_dyn(const float* kvi_all, const float* k_norm, float eps, const float* inv_freq,
                                        const DecodeMeta* meta, int n, std::uint8_t* ring, hipStream_t s);

} // namespace gfx900
