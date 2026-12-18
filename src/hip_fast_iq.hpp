#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime_api.h>

#include "hip_fast_pack.hpp"

// Native Wave64 gfx900 kernels for all 6 IQ routed expert formats (IQ3_S, IQ2_S, IQ3_XXS,
// IQ2_XXS, IQ2_XS, IQ1_M). Grid tables live in global VRAM (never __constant__, to avoid
// GCN5 waterfall serialization) and are cached in LDS per threadblock for the 2-8 KiB tables.
namespace gfx900 {

enum class IqFmt : std::uint32_t {
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ1_M = 29,
};

inline bool is_iq_fmt(std::uint32_t ggml_type) noexcept {
    switch (ggml_type) {
    case 16:
    case 17:
    case 18:
    case 21:
    case 22:
    case 29: return true;
    default: return false;
    }
}

inline IqFmt iq_fmt_from_ggml(std::uint32_t ggml_type) {
    if (!is_iq_fmt(ggml_type)) {
        throw std::runtime_error("fast mode: unsupported routed expert type " + std::to_string(ggml_type));
    }
    return static_cast<IqFmt>(ggml_type);
}

inline const char* iq_fmt_name(IqFmt fmt) noexcept {
    switch (fmt) {
    case IqFmt::IQ2_XXS: return "IQ2_XXS";
    case IqFmt::IQ2_XS: return "IQ2_XS";
    case IqFmt::IQ3_XXS: return "IQ3_XXS";
    case IqFmt::IQ3_S: return "IQ3_S";
    case IqFmt::IQ2_S: return "IQ2_S";
    case IqFmt::IQ1_M: return "IQ1_M";
    }
    return "?";
}

inline std::size_t iq_block_bytes(IqFmt fmt) noexcept {
    switch (fmt) {
    case IqFmt::IQ3_S: return 110;
    case IqFmt::IQ2_S: return 82;
    case IqFmt::IQ3_XXS: return 98;
    case IqFmt::IQ2_XXS: return 66;
    case IqFmt::IQ2_XS: return 74;
    case IqFmt::IQ1_M: return 56;
    }
    return 0;
}

inline std::size_t iq_matrix_bytes(IqFmt fmt, std::size_t width, std::size_t rows) noexcept {
    return (width / 256) * iq_block_bytes(fmt) * rows;
}

struct IqTables {
    const std::uint32_t* iq3s = nullptr;   // 512 x u32 (2048 B)
    const std::uint32_t* iq3xxs = nullptr; // 256 x u32 (1024 B)
    const std::uint64_t* iq2xxs = nullptr; // 256 x u64 (2048 B)
    const std::uint64_t* iq2xs = nullptr;  // 512 x u64 (4096 B)
    const std::uint64_t* iq2s = nullptr;   // 1024 x u64 (8192 B)
    const std::uint64_t* iq1s = nullptr;   // 2048 x u64 (16384 B)
};

struct IqTableBuf {
    DevBuf mem;
    IqTables view;
};

IqTableBuf upload_iq_tables();

// Decode batch descriptor (passed by value as kernel argument).
struct IqHitBatch {
    const std::uint8_t* ptr[8] = {};
    float weight[8] = {};
    int count = 0; // 1..8
};

// Prefill tile descriptor (in device memory).
constexpr int kMaxIqTileNb = 4;

struct IqPrefillTile {
    const std::uint8_t* slot_ptr = nullptr;
    int pair_start = 0;
    int nb = 0; // 1..kMaxIqTileNb
};

// Decode (n == 1):
// Computes exp_hid[e][0..511] = silu(gate_e * x) * (up_e * x) for e < hits.count.
hipError_t launch_iq_gate_up_silu(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                  const IqHitBatch& hits, const float* x, float* exp_hid, float* exp_gate_tmp,
                                  hipStream_t s);

// Computes routed_gpu[r] = sum_{e=0..hits.count-1} hits.weight[e] * (down_e[r] . exp_hid[e]) for r in 0..2047.
hipError_t launch_iq_down_accum(const IqTables& tab, IqFmt down_fmt, std::size_t down_off, const IqHitBatch& hits,
                                const float* exp_hid, float* routed_gpu, hipStream_t s);

// Zero-sync GPU pointer-table decode (n == 1, always 8 experts):
// Resolves layer_ptrs[chosen[e]] directly on the GPU (supports VRAM cache + zero-copy pinned RAM).
hipError_t launch_iq_gate_up_silu_gpu(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                      const std::uint8_t* const* layer_ptrs, const std::int32_t* chosen,
                                      const float* x, float* exp_hid, float* exp_gate_tmp, hipStream_t s);

hipError_t launch_iq_down_accum_gpu(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                    const std::uint8_t* const* layer_ptrs, const std::int32_t* chosen,
                                    const float* wts, const float* exp_hid, float* routed_gpu, hipStream_t s);

// Prefill (n > 1):
// Computes exp_hid[(pair_start + b) * 512 + r] for each tile (nb <= kMaxIqTileNb).
hipError_t launch_iq_gate_up_tiles(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                   const IqPrefillTile* tiles, int num_tiles, const std::int32_t* pair_tok,
                                   const float* x, float* exp_hid, float* exp_gate_tmp, hipStream_t s);

// Computes exp_out[(pair_start + b) * 2048 + r] for each tile.
hipError_t launch_iq_down_tiles(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                const IqPrefillTile* tiles, int num_tiles, const float* exp_hid, float* exp_out,
                                hipStream_t s);
// Weighted atomicAdd directly into routed_gpu[pair_tok[p] * 2048 + r].
hipError_t launch_iq_down_tiles_accum(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                      const IqPrefillTile* tiles, int num_tiles, const std::int32_t* pair_tok,
                                      const float* pair_wts, const float* exp_hid, float* routed_gpu, hipStream_t s);

// Reduces hit pairs into routed_gpu[t * 2048 + i] without atomics.
hipError_t launch_moe_reduce_pairs(const float* exp_out, const std::int32_t* tok_pairs, const float* tok_wts,
                                   const std::int32_t* tok_cnt, float* routed_gpu, int tokens, hipStream_t s);

// Prefill FP16 GEMM helpers (dequantize IQ weights once -> FP16, gather tokens, silu*mul -> FP16).
hipError_t launch_dequant_iq_to_fp16(const IqTables& tab, IqFmt fmt, const std::uint8_t* src, std::uint16_t* dst,
                                     int rows, int width, hipStream_t s);
hipError_t launch_dequant_iq_to_fp16_batch(const IqTables& tab, IqFmt fmt, const std::uint8_t* const* d_exp_ptrs,
                                           std::size_t mat_off, std::uint16_t* dst, std::size_t dst_exp_stride_elems,
                                           int rows, int width, int batch_n, hipStream_t s);
hipError_t launch_dequant_iq_to_fp16_batch_nt(const IqTables& tab, IqFmt fmt, const std::uint8_t* const* d_exp_ptrs,
                                              std::size_t mat_off, std::uint16_t* dst,
                                              std::size_t dst_exp_stride_elems, int rows, int width, int total_M,
                                              int row_offset, int batch_n, hipStream_t s);
hipError_t launch_gather_f32_to_fp16(const float* x, const std::int32_t* tok_idx, std::uint16_t* dst, int count,
                                     int width, hipStream_t s);
hipError_t launch_silu_mul_to_fp16(const float* gate_up, std::uint16_t* dst, int count, int dim, hipStream_t s);
hipError_t launch_silu_mul_fp16_to_fp16(const std::uint16_t* gate_up, std::uint16_t* dst, int count, int dim,
                                        hipStream_t s);
hipError_t launch_silu_mul_fp16_to_fp16_nt(const std::uint16_t* gate_up, std::uint16_t* dst, int batch_n, int n_pad,
                                           int dim, hipStream_t s);
hipError_t launch_gather_f32_to_fp16_padded(const float* x, const std::int32_t* tok_idx, std::uint16_t* dst,
                                            const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                            int n_pad, int width, hipStream_t s);
hipError_t launch_gather_f32_to_fp16_padded_nt(const float* x, const std::int32_t* tok_idx, std::uint16_t* dst,
                                               const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                               int n_pad, int width, hipStream_t s);
hipError_t launch_copy_strided_exp_out(const float* src_batched, float* exp_out, const std::int32_t* pair_bases,
                                       const std::int32_t* cnts, int batch_n, int n_pad, int width, hipStream_t s);
hipError_t launch_copy_strided_exp_out_fp16(const std::uint16_t* src_batched, float* exp_out,
                                            const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                            int n_pad, int width, hipStream_t s);
hipError_t launch_scatter_add_exp_out(const float* src_batched, float* routed_gpu, const std::int32_t* pair_tok,
                                      const float* pair_wts, const std::int32_t* pair_bases,
                                      const std::int32_t* cnts, int batch_n, int n_pad, int width, hipStream_t s);
hipError_t launch_scatter_add_exp_out_fp16(const std::uint16_t* src_batched, float* routed_gpu,
                                           const std::int32_t* pair_tok, const float* pair_wts,
                                           const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                           int n_pad, int width, hipStream_t s);

// Zero-sync GPU-deduped verify kernels (2 <= tokens <= 5).
hipError_t launch_moe_group_verify(const std::uint8_t* const* layer_ptrs, const std::int32_t* chosen,
                                   const float* wts, int tokens, IqPrefillTile* tiles, std::int32_t* num_tiles_out,
                                   std::int32_t* pair_tok, float* pair_wts, std::int32_t* tok_pairs,
                                   float* tok_wts, std::int32_t* tok_cnt, hipStream_t s);
hipError_t launch_iq_gate_up_tiles_dyn(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                       const IqPrefillTile* tiles, const std::int32_t* d_num_tiles, int max_tiles,
                                       const std::int32_t* pair_tok, const float* x, float* exp_hid,
                                       float* exp_gate_tmp, hipStream_t s, int max_nb = 0);
hipError_t launch_iq_down_accum_verify(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                       const IqPrefillTile* tiles, const std::int32_t* d_num_tiles,
                                       const std::int32_t* pair_tok, const float* pair_wts, const float* exp_hid,
                                       float* routed_gpu, int tokens, hipStream_t s);
hipError_t launch_iq_down_tiles_dyn(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                    const IqPrefillTile* tiles, const std::int32_t* d_num_tiles, int max_tiles,
                                    const float* exp_hid, float* exp_out, hipStream_t s);

} // namespace gfx900
