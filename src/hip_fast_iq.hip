#include "hip_fast_iq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Native Wave64 gfx900 kernels for all 6 IQ routed expert formats.
// All grid tables are passed as global VRAM pointers and cached in LDS per threadblock
// (except IQ1_M which reads its 16 KiB table through L1/L2). Zero __constant__ indexing.

namespace gfx900 {
namespace {

__device__ __forceinline__ float h2f(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float siluf_(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ std::uint16_t ld_u16(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint16_t*>(p);
}

__device__ __forceinline__ std::uint32_t ld_u32_2(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(ld_u16(p)) | (static_cast<std::uint32_t>(ld_u16(p + 2)) << 16);
}

__device__ __forceinline__ std::uint8_t ksigns_even(std::uint32_t idx7) {
    return static_cast<std::uint8_t>(idx7 | ((__popc(idx7) & 1u) << 7));
}

__device__ __forceinline__ float reduce16(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

template <IqFmt FMT>
struct IqTraits;

template <>
struct IqTraits<IqFmt::IQ3_S> {
    static constexpr std::size_t kBlkBytes = 110;
    static constexpr int kMaxWords = 28;
    static constexpr bool kUseLds = true;
    using LutElem = std::uint32_t;
    struct LdsStorage { std::uint32_t lut[512]; };
    __device__ static void load_lds(LdsStorage& sm, const IqTables& tab) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) sm.lut[i] = tab.iq3s[i];
    }
    __device__ static const LutElem* ptr(const LdsStorage& sm, const IqTables&) { return sm.lut; }
};

template <>
struct IqTraits<IqFmt::IQ3_XXS> {
    static constexpr std::size_t kBlkBytes = 98;
    static constexpr int kMaxWords = 25;
    static constexpr bool kUseLds = true;
    using LutElem = std::uint32_t;
    struct LdsStorage { std::uint32_t lut[256]; };
    __device__ static void load_lds(LdsStorage& sm, const IqTables& tab) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) sm.lut[i] = tab.iq3xxs[i];
    }
    __device__ static const LutElem* ptr(const LdsStorage& sm, const IqTables&) { return sm.lut; }
};

template <>
struct IqTraits<IqFmt::IQ2_XXS> {
    static constexpr std::size_t kBlkBytes = 66;
    static constexpr int kMaxWords = 17;
    static constexpr bool kUseLds = true;
    using LutElem = std::uint64_t;
    struct LdsStorage { std::uint64_t lut[256]; };
    __device__ static void load_lds(LdsStorage& sm, const IqTables& tab) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) sm.lut[i] = tab.iq2xxs[i];
    }
    __device__ static const LutElem* ptr(const LdsStorage& sm, const IqTables&) { return sm.lut; }
};

template <>
struct IqTraits<IqFmt::IQ2_XS> {
    static constexpr std::size_t kBlkBytes = 74;
    static constexpr int kMaxWords = 19;
    static constexpr bool kUseLds = true;
    using LutElem = std::uint64_t;
    struct LdsStorage { std::uint64_t lut[512]; };
    __device__ static void load_lds(LdsStorage& sm, const IqTables& tab) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) sm.lut[i] = tab.iq2xs[i];
    }
    __device__ static const LutElem* ptr(const LdsStorage& sm, const IqTables&) { return sm.lut; }
};

template <>
struct IqTraits<IqFmt::IQ2_S> {
    static constexpr std::size_t kBlkBytes = 82;
    static constexpr int kMaxWords = 21;
    static constexpr bool kUseLds = true;
    using LutElem = std::uint64_t;
    struct LdsStorage { std::uint64_t lut[1024]; };
    __device__ static void load_lds(LdsStorage& sm, const IqTables& tab) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) sm.lut[i] = tab.iq2s[i];
    }
    __device__ static const LutElem* ptr(const LdsStorage& sm, const IqTables&) { return sm.lut; }
};

template <>
struct IqTraits<IqFmt::IQ1_M> {
    static constexpr std::size_t kBlkBytes = 56;
    static constexpr int kMaxWords = 14;
    static constexpr bool kUseLds = false;
    using LutElem = std::uint64_t;
    struct LdsStorage { int dummy; };
    __device__ static void load_lds(LdsStorage&, const IqTables&) {}
    __device__ static const LutElem* ptr(const LdsStorage&, const IqTables& tab) { return tab.iq1s; }
};

// Coalesced 32-bit superblock loader into per-8-lane LDS buffer (all 8 lanes in same Wave64)
template <IqFmt FMT>
__device__ __forceinline__ const std::uint8_t* load_sb_lds(
    const std::uint8_t* blk, std::uint32_t* sm_grp, int lane8) {
    using Tr = IqTraits<FMT>;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(blk);
    const std::uint32_t mis = static_cast<std::uint32_t>(addr & 3u);
    const auto* p32 = reinterpret_cast<const std::uint32_t*>(addr - mis);
    const int nwords = static_cast<int>((mis + Tr::kBlkBytes + 3u) >> 2);
    const int w0 = lane8;
    const int w1 = lane8 + 8;
    const int w2 = lane8 + 16;
    const int w3 = lane8 + 24;
    std::uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    if (w0 < nwords) v0 = p32[w0];
    if constexpr (Tr::kMaxWords > 8)  { if (w1 < nwords) v1 = p32[w1]; }
    if constexpr (Tr::kMaxWords > 16) { if (w2 < nwords) v2 = p32[w2]; }
    if constexpr (Tr::kMaxWords > 24) { if (w3 < nwords) v3 = p32[w3]; }
    if (w0 < nwords) sm_grp[w0] = v0;
    if constexpr (Tr::kMaxWords > 8)  { if (w1 < nwords) sm_grp[w1] = v1; }
    if constexpr (Tr::kMaxWords > 16) { if (w2 < nwords) sm_grp[w2] = v2; }
    if constexpr (Tr::kMaxWords > 24) { if (w3 < nwords) sm_grp[w3] = v3; }
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    return reinterpret_cast<const std::uint8_t*>(sm_grp) + mis;
}

// ---- Single-token sub32 dot product (32 weights x 32 activations) ----
template <IqFmt FMT>
__device__ __forceinline__ float sub32_dot_1(const std::uint8_t* blk, int ib32,
                                             const typename IqTraits<FMT>::LutElem* lut, const float* xp);

template <>
__device__ __forceinline__ float sub32_dot_1<IqFmt::IQ3_S>(const std::uint8_t* blk, int ib32,
                                                           const std::uint32_t* lut, const float* xp) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t scb = blk[106 + (ib32 >> 1)];
    const std::uint32_t nib = (ib32 & 1) ? (scb >> 4) : (scb & 0xfu);
    const float db = d * static_cast<float>(1u + 2u * nib);
    const std::uint8_t qh_b = blk[66 + ib32];
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
    const std::uint8_t* sg = blk + 74 + ib32 * 4;
    float acc = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t g1 = lut[qs[2 * l + 0] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 1u) << 8)];
        const std::uint32_t g2 = lut[qs[2 * l + 1] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l + 1)) & 1u) << 8)];
        const std::uint8_t sgn = sg[l];
        const float4 x0 = *reinterpret_cast<const float4*>(xp + l * 8);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + l * 8 + 4);
        const float xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const float xv1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v0 = -v0;
            float v4 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
            if (sgn & (1u << (j + 4))) v4 = -v4;
            acc = fmaf(v0, xv0[j], acc);
            acc = fmaf(v4, xv1[j], acc);
        }
    }
    return acc * db;
}

__device__ __forceinline__ float dot8_u64(std::uint64_t g, std::uint8_t sgn, const float* xp) {
    const std::uint32_t g0 = static_cast<std::uint32_t>(g);
    const std::uint32_t g1 = static_cast<std::uint32_t>(g >> 32);
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    const float xv0[4] = {x0.x, x0.y, x0.z, x0.w};
    const float xv1[4] = {x1.x, x1.y, x1.z, x1.w};
    float la = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v0 = static_cast<float>((g0 >> (8 * j)) & 0xffu);
        if (sgn & (1u << j)) v0 = -v0;
        float v1 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
        if (sgn & (1u << (j + 4))) v1 = -v1;
        la = fmaf(v0, xv0[j], la);
        la = fmaf(v1, xv1[j], la);
    }
    return la;
}

template <>
__device__ __forceinline__ float sub32_dot_1<IqFmt::IQ2_S>(const std::uint8_t* blk, int ib32,
                                                           const std::uint64_t* lut, const float* xp) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[74 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    const std::uint8_t* qs = blk + 2 + ib32 * 4;
    const std::uint8_t* sg = blk + 34 + ib32 * 4;
    const std::uint8_t qh_b = blk[66 + ib32];
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[qs[l] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 3u) << 8)];
        const float la = dot8_u64(g, sg[l], xp + l * 8);
        if (l < 2) a0 += la;
        else a1 += la;
    }
    return fmaf(a0, db0, a1 * db1);
}

template <>
__device__ __forceinline__ float sub32_dot_1<IqFmt::IQ3_XXS>(const std::uint8_t* blk, int ib32,
                                                             const std::uint32_t* lut, const float* xp) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux32 = ld_u32_2(blk + 66 + ib32 * 4);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
    float acc = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t sgn = ksigns_even((aux32 >> (7 * l)) & 127u);
        const std::uint32_t g1 = lut[qs[2 * l + 0]];
        const std::uint32_t g2 = lut[qs[2 * l + 1]];
        const float4 x0 = *reinterpret_cast<const float4*>(xp + l * 8);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + l * 8 + 4);
        const float xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const float xv1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v0 = -v0;
            float v4 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
            if (sgn & (1u << (j + 4))) v4 = -v4;
            acc = fmaf(v0, xv0[j], acc);
            acc = fmaf(v4, xv1[j], acc);
        }
    }
    return acc * db;
}

template <>
__device__ __forceinline__ float sub32_dot_1<IqFmt::IQ2_XXS>(const std::uint8_t* blk, int ib32,
                                                             const std::uint64_t* lut, const float* xp) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux0 = ld_u32_2(blk + 2 + ib32 * 8);
    const std::uint32_t aux1 = ld_u32_2(blk + 6 + ib32 * 8);
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    float acc = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[(aux0 >> (8 * l)) & 0xffu];
        const std::uint8_t sgn = ksigns_even((aux1 >> (7 * l)) & 127u);
        acc += dot8_u64(g, sgn, xp + l * 8);
    }
    return acc * db;
}

template <>
__device__ __forceinline__ float sub32_dot_1<IqFmt::IQ2_XS>(const std::uint8_t* blk, int ib32,
                                                            const std::uint64_t* lut, const float* xp) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[66 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint16_t q = ld_u16(blk + 2 + ib32 * 8 + l * 2);
        const std::uint64_t g = lut[q & 511u];
        const std::uint8_t sgn = ksigns_even(q >> 9);
        const float la = dot8_u64(g, sgn, xp + l * 8);
        if (l < 2) a0 += la;
        else a1 += la;
    }
    return fmaf(a0, db0, a1 * db1);
}

template <>
__device__ __forceinline__ float sub32_dot_1<IqFmt::IQ1_M>(const std::uint8_t* blk, int ib32,
                                                           const std::uint64_t* lut, const float* xp) {
    const std::uint16_t sc0 = ld_u16(blk + 48);
    const std::uint16_t sc1 = ld_u16(blk + 50);
    const std::uint16_t sc2 = ld_u16(blk + 52);
    const std::uint16_t sc3 = ld_u16(blk + 54);
    const std::uint16_t df16 = static_cast<std::uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) |
                                                          ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
    const float d = h2f(df16);
    const std::uint16_t scw = ld_u16(blk + 48 + (ib32 >> 1) * 2);
    const int sh = 6 * (ib32 & 1);
    const float dl1 = d * static_cast<float>(2u * ((scw >> sh) & 7u) + 1u);
    const float dl2 = d * static_cast<float>(2u * ((scw >> (sh + 3)) & 7u) + 1u);
    const std::uint8_t* qs = blk + ib32 * 4;
    const std::uint8_t* qh = blk + 32 + ib32 * 2;
    float a1 = 0.0f, a2 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t qhb = qh[l >> 1];
        const std::uint32_t idx = qs[l] | (((static_cast<std::uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u));
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const std::uint64_t g = lut[idx];
        const std::uint32_t g0 = static_cast<std::uint32_t>(g);
        const std::uint32_t g1 = static_cast<std::uint32_t>(g >> 32);
        const float4 x0 = *reinterpret_cast<const float4*>(xp + l * 8);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + l * 8 + 4);
        const float xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const float xv1[4] = {x1.x, x1.y, x1.z, x1.w};
        float la = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w0 = static_cast<float>(static_cast<std::int8_t>((g0 >> (8 * j)) & 0xffu)) + delta;
            const float w1 = static_cast<float>(static_cast<std::int8_t>((g1 >> (8 * j)) & 0xffu)) + delta;
            la = fmaf(w0, xv0[j], la);
            la = fmaf(w1, xv1[j], la);
        }
        if (l < 2) a1 += la;
        else a2 += la;
    }
    return fmaf(a1, dl1, a2 * dl2);
}

// ---- 2-token sub32 dot product for nb == 2 tiles ----
template <IqFmt FMT>
__device__ __forceinline__ void sub32_dot_2(const std::uint8_t* blk, int ib32,
                                            const typename IqTraits<FMT>::LutElem* lut, const float* xp0,
                                            const float* xp1, float& o0, float& o1);

template <>
__device__ __forceinline__ void sub32_dot_2<IqFmt::IQ3_S>(const std::uint8_t* blk, int ib32,
                                                          const std::uint32_t* lut, const float* xp0, const float* xp1,
                                                          float& o0, float& o1) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t scb = blk[106 + (ib32 >> 1)];
    const std::uint32_t nib = (ib32 & 1) ? (scb >> 4) : (scb & 0xfu);
    const float db = d * static_cast<float>(1u + 2u * nib);
    const std::uint8_t qh_b = blk[66 + ib32];
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
    const std::uint8_t* sg = blk + 74 + ib32 * 4;
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t g1 = lut[qs[2 * l + 0] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 1u) << 8)];
        const std::uint32_t g2 = lut[qs[2 * l + 1] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l + 1)) & 1u) << 8)];
        const std::uint8_t sgn = sg[l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v0 = -v0;
            float v4 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
            if (sgn & (1u << (j + 4))) v4 = -v4;
            const int i0 = l * 8 + j, i4 = l * 8 + j + 4;
            a0 = fmaf(v0, xp0[i0], fmaf(v4, xp0[i4], a0));
            a1 = fmaf(v0, xp1[i0], fmaf(v4, xp1[i4], a1));
        }
    }
    o0 = fmaf(a0, db, o0);
    o1 = fmaf(a1, db, o1);
}

template <>
__device__ __forceinline__ void sub32_dot_2<IqFmt::IQ2_S>(const std::uint8_t* blk, int ib32,
                                                          const std::uint64_t* lut, const float* xp0, const float* xp1,
                                                          float& o0, float& o1) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[74 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    const std::uint8_t* qs = blk + 2 + ib32 * 4;
    const std::uint8_t* sg = blk + 34 + ib32 * 4;
    const std::uint8_t qh_b = blk[66 + ib32];
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[qs[l] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 3u) << 8)];
        const std::uint8_t sgn = sg[l];
        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>((g >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v = -v;
            const int idx = l * 8 + j;
            l0 = fmaf(v, xp0[idx], l0);
            l1 = fmaf(v, xp1[idx], l1);
        }
        if (l < 2) { a0_0 += l0; a1_0 += l1; }
        else { a0_1 += l0; a1_1 += l1; }
    }
    o0 = fmaf(a0_0, db0, fmaf(a0_1, db1, o0));
    o1 = fmaf(a1_0, db0, fmaf(a1_1, db1, o1));
}

template <>
__device__ __forceinline__ void sub32_dot_2<IqFmt::IQ3_XXS>(const std::uint8_t* blk, int ib32,
                                                            const std::uint32_t* lut, const float* xp0,
                                                            const float* xp1, float& o0, float& o1) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux32 = ld_u32_2(blk + 66 + ib32 * 4);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t sgn = ksigns_even((aux32 >> (7 * l)) & 127u);
        const std::uint32_t g1 = lut[qs[2 * l + 0]];
        const std::uint32_t g2 = lut[qs[2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v0 = -v0;
            float v4 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
            if (sgn & (1u << (j + 4))) v4 = -v4;
            const int i0 = l * 8 + j, i4 = l * 8 + j + 4;
            a0 = fmaf(v0, xp0[i0], fmaf(v4, xp0[i4], a0));
            a1 = fmaf(v0, xp1[i0], fmaf(v4, xp1[i4], a1));
        }
    }
    o0 = fmaf(a0, db, o0);
    o1 = fmaf(a1, db, o1);
}

template <>
__device__ __forceinline__ void sub32_dot_2<IqFmt::IQ2_XXS>(const std::uint8_t* blk, int ib32,
                                                            const std::uint64_t* lut, const float* xp0,
                                                            const float* xp1, float& o0, float& o1) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux0 = ld_u32_2(blk + 2 + ib32 * 8);
    const std::uint32_t aux1 = ld_u32_2(blk + 6 + ib32 * 8);
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[(aux0 >> (8 * l)) & 0xffu];
        const std::uint8_t sgn = ksigns_even((aux1 >> (7 * l)) & 127u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>((g >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v = -v;
            const int idx = l * 8 + j;
            a0 = fmaf(v, xp0[idx], a0);
            a1 = fmaf(v, xp1[idx], a1);
        }
    }
    o0 = fmaf(a0, db, o0);
    o1 = fmaf(a1, db, o1);
}

template <>
__device__ __forceinline__ void sub32_dot_2<IqFmt::IQ2_XS>(const std::uint8_t* blk, int ib32,
                                                           const std::uint64_t* lut, const float* xp0,
                                                           const float* xp1, float& o0, float& o1) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[66 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint16_t q = ld_u16(blk + 2 + ib32 * 8 + l * 2);
        const std::uint64_t g = lut[q & 511u];
        const std::uint8_t sgn = ksigns_even(q >> 9);
        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>((g >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v = -v;
            const int idx = l * 8 + j;
            l0 = fmaf(v, xp0[idx], l0);
            l1 = fmaf(v, xp1[idx], l1);
        }
        if (l < 2) { a0_0 += l0; a1_0 += l1; }
        else { a0_1 += l0; a1_1 += l1; }
    }
    o0 = fmaf(a0_0, db0, fmaf(a0_1, db1, o0));
    o1 = fmaf(a1_0, db0, fmaf(a1_1, db1, o1));
}

template <>
__device__ __forceinline__ void sub32_dot_2<IqFmt::IQ1_M>(const std::uint8_t* blk, int ib32,
                                                          const std::uint64_t* lut, const float* xp0,
                                                          const float* xp1, float& o0, float& o1) {
    const std::uint16_t sc0 = ld_u16(blk + 48);
    const std::uint16_t sc1 = ld_u16(blk + 50);
    const std::uint16_t sc2 = ld_u16(blk + 52);
    const std::uint16_t sc3 = ld_u16(blk + 54);
    const std::uint16_t df16 = static_cast<std::uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) |
                                                          ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
    const float d = h2f(df16);
    const std::uint16_t scw = ld_u16(blk + 48 + (ib32 >> 1) * 2);
    const int sh = 6 * (ib32 & 1);
    const float dl1 = d * static_cast<float>(2u * ((scw >> sh) & 7u) + 1u);
    const float dl2 = d * static_cast<float>(2u * ((scw >> (sh + 3)) & 7u) + 1u);
    const std::uint8_t* qs = blk + ib32 * 4;
    const std::uint8_t* qh = blk + 32 + ib32 * 2;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t qhb = qh[l >> 1];
        const std::uint32_t idx = qs[l] | (((static_cast<std::uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u));
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const std::uint64_t g = lut[idx];
        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = static_cast<float>(static_cast<std::int8_t>((g >> (8 * j)) & 0xffu)) + delta;
            const int k = l * 8 + j;
            l0 = fmaf(w, xp0[k], l0);
            l1 = fmaf(w, xp1[k], l1);
        }
        if (l < 2) { a0_0 += l0; a1_0 += l1; }
        else { a0_1 += l0; a1_1 += l1; }
    }
    o0 = fmaf(a0_0, dl1, fmaf(a0_1, dl2, o0));
    o1 = fmaf(a1_0, dl1, fmaf(a1_1, dl2, o1));
}

// ---- 4-token sub32 dot product for prefill weight reuse ----
template <IqFmt FMT>
__device__ __forceinline__ void sub32_dot_4(const std::uint8_t* blk, int ib32,
                                            const typename IqTraits<FMT>::LutElem* lut, const float* xp0,
                                            const float* xp1, const float* xp2, const float* xp3, float& o0, float& o1,
                                            float& o2, float& o3);

template <>
__device__ __forceinline__ void sub32_dot_4<IqFmt::IQ3_S>(const std::uint8_t* blk, int ib32,
                                                          const std::uint32_t* lut, const float* xp0, const float* xp1,
                                                          const float* xp2, const float* xp3, float& o0, float& o1,
                                                          float& o2, float& o3) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t scb = blk[106 + (ib32 >> 1)];
    const std::uint32_t nib = (ib32 & 1) ? (scb >> 4) : (scb & 0xfu);
    const float db = d * static_cast<float>(1u + 2u * nib);
    const std::uint8_t qh_b = blk[66 + ib32];
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
    const std::uint8_t* sg = blk + 74 + ib32 * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t g1 = lut[qs[2 * l + 0] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 1u) << 8)];
        const std::uint32_t g2 = lut[qs[2 * l + 1] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l + 1)) & 1u) << 8)];
        const std::uint8_t sgn = sg[l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v0 = -v0;
            float v4 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
            if (sgn & (1u << (j + 4))) v4 = -v4;
            const int i0 = l * 8 + j, i4 = l * 8 + j + 4;
            a0 = fmaf(v0, xp0[i0], fmaf(v4, xp0[i4], a0));
            a1 = fmaf(v0, xp1[i0], fmaf(v4, xp1[i4], a1));
            a2 = fmaf(v0, xp2[i0], fmaf(v4, xp2[i4], a2));
            a3 = fmaf(v0, xp3[i0], fmaf(v4, xp3[i4], a3));
        }
    }
    o0 = fmaf(a0, db, o0);
    o1 = fmaf(a1, db, o1);
    o2 = fmaf(a2, db, o2);
    o3 = fmaf(a3, db, o3);
}

template <>
__device__ __forceinline__ void sub32_dot_4<IqFmt::IQ2_S>(const std::uint8_t* blk, int ib32,
                                                          const std::uint64_t* lut, const float* xp0, const float* xp1,
                                                          const float* xp2, const float* xp3, float& o0, float& o1,
                                                          float& o2, float& o3) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[74 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    const std::uint8_t* qs = blk + 2 + ib32 * 4;
    const std::uint8_t* sg = blk + 34 + ib32 * 4;
    const std::uint8_t qh_b = blk[66 + ib32];
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a3_0 = 0.0f, a3_1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[qs[l] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 3u) << 8)];
        const std::uint8_t sgn = sg[l];
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>((g >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v = -v;
            const int idx = l * 8 + j;
            l0 = fmaf(v, xp0[idx], l0);
            l1 = fmaf(v, xp1[idx], l1);
            l2 = fmaf(v, xp2[idx], l2);
            l3 = fmaf(v, xp3[idx], l3);
        }
        if (l < 2) { a0_0 += l0; a1_0 += l1; a2_0 += l2; a3_0 += l3; }
        else { a0_1 += l0; a1_1 += l1; a2_1 += l2; a3_1 += l3; }
    }
    o0 = fmaf(a0_0, db0, fmaf(a0_1, db1, o0));
    o1 = fmaf(a1_0, db0, fmaf(a1_1, db1, o1));
    o2 = fmaf(a2_0, db0, fmaf(a2_1, db1, o2));
    o3 = fmaf(a3_0, db0, fmaf(a3_1, db1, o3));
}

template <>
__device__ __forceinline__ void sub32_dot_4<IqFmt::IQ3_XXS>(const std::uint8_t* blk, int ib32,
                                                            const std::uint32_t* lut, const float* xp0,
                                                            const float* xp1, const float* xp2, const float* xp3,
                                                            float& o0, float& o1, float& o2, float& o3) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux32 = ld_u32_2(blk + 66 + ib32 * 4);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t sgn = ksigns_even((aux32 >> (7 * l)) & 127u);
        const std::uint32_t g1 = lut[qs[2 * l + 0]];
        const std::uint32_t g2 = lut[qs[2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v0 = -v0;
            float v4 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
            if (sgn & (1u << (j + 4))) v4 = -v4;
            const int i0 = l * 8 + j, i4 = l * 8 + j + 4;
            a0 = fmaf(v0, xp0[i0], fmaf(v4, xp0[i4], a0));
            a1 = fmaf(v0, xp1[i0], fmaf(v4, xp1[i4], a1));
            a2 = fmaf(v0, xp2[i0], fmaf(v4, xp2[i4], a2));
            a3 = fmaf(v0, xp3[i0], fmaf(v4, xp3[i4], a3));
        }
    }
    o0 = fmaf(a0, db, o0);
    o1 = fmaf(a1, db, o1);
    o2 = fmaf(a2, db, o2);
    o3 = fmaf(a3, db, o3);
}

template <>
__device__ __forceinline__ void sub32_dot_4<IqFmt::IQ2_XXS>(const std::uint8_t* blk, int ib32,
                                                            const std::uint64_t* lut, const float* xp0,
                                                            const float* xp1, const float* xp2, const float* xp3,
                                                            float& o0, float& o1, float& o2, float& o3) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux0 = ld_u32_2(blk + 2 + ib32 * 8);
    const std::uint32_t aux1 = ld_u32_2(blk + 6 + ib32 * 8);
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[(aux0 >> (8 * l)) & 0xffu];
        const std::uint8_t sgn = ksigns_even((aux1 >> (7 * l)) & 127u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>((g >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v = -v;
            const int idx = l * 8 + j;
            a0 = fmaf(v, xp0[idx], a0);
            a1 = fmaf(v, xp1[idx], a1);
            a2 = fmaf(v, xp2[idx], a2);
            a3 = fmaf(v, xp3[idx], a3);
        }
    }
    o0 = fmaf(a0, db, o0);
    o1 = fmaf(a1, db, o1);
    o2 = fmaf(a2, db, o2);
    o3 = fmaf(a3, db, o3);
}

template <>
__device__ __forceinline__ void sub32_dot_4<IqFmt::IQ2_XS>(const std::uint8_t* blk, int ib32,
                                                           const std::uint64_t* lut, const float* xp0, const float* xp1,
                                                           const float* xp2, const float* xp3, float& o0, float& o1,
                                                           float& o2, float& o3) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[66 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a3_0 = 0.0f, a3_1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint16_t q = ld_u16(blk + 2 + ib32 * 8 + l * 2);
        const std::uint64_t g = lut[q & 511u];
        const std::uint8_t sgn = ksigns_even(q >> 9);
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>((g >> (8 * j)) & 0xffu);
            if (sgn & (1u << j)) v = -v;
            const int idx = l * 8 + j;
            l0 = fmaf(v, xp0[idx], l0);
            l1 = fmaf(v, xp1[idx], l1);
            l2 = fmaf(v, xp2[idx], l2);
            l3 = fmaf(v, xp3[idx], l3);
        }
        if (l < 2) { a0_0 += l0; a1_0 += l1; a2_0 += l2; a3_0 += l3; }
        else { a0_1 += l0; a1_1 += l1; a2_1 += l2; a3_1 += l3; }
    }
    o0 = fmaf(a0_0, db0, fmaf(a0_1, db1, o0));
    o1 = fmaf(a1_0, db0, fmaf(a1_1, db1, o1));
    o2 = fmaf(a2_0, db0, fmaf(a2_1, db1, o2));
    o3 = fmaf(a3_0, db0, fmaf(a3_1, db1, o3));
}

template <>
__device__ __forceinline__ void sub32_dot_4<IqFmt::IQ1_M>(const std::uint8_t* blk, int ib32,
                                                          const std::uint64_t* lut, const float* xp0, const float* xp1,
                                                          const float* xp2, const float* xp3, float& o0, float& o1,
                                                          float& o2, float& o3) {
    const std::uint16_t sc0 = ld_u16(blk + 48);
    const std::uint16_t sc1 = ld_u16(blk + 50);
    const std::uint16_t sc2 = ld_u16(blk + 52);
    const std::uint16_t sc3 = ld_u16(blk + 54);
    const std::uint16_t df16 = static_cast<std::uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) |
                                                          ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
    const float d = h2f(df16);
    const std::uint16_t scw = ld_u16(blk + 48 + (ib32 >> 1) * 2);
    const int sh = 6 * (ib32 & 1);
    const float dl1 = d * static_cast<float>(2u * ((scw >> sh) & 7u) + 1u);
    const float dl2 = d * static_cast<float>(2u * ((scw >> (sh + 3)) & 7u) + 1u);
    const std::uint8_t* qs = blk + ib32 * 4;
    const std::uint8_t* qh = blk + 32 + ib32 * 2;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a3_0 = 0.0f, a3_1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t qhb = qh[l >> 1];
        const std::uint32_t idx = qs[l] | (((static_cast<std::uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u));
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const std::uint64_t g = lut[idx];
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = static_cast<float>(static_cast<std::int8_t>((g >> (8 * j)) & 0xffu)) + delta;
            const int k = l * 8 + j;
            l0 = fmaf(w, xp0[k], l0);
            l1 = fmaf(w, xp1[k], l1);
            l2 = fmaf(w, xp2[k], l2);
            l3 = fmaf(w, xp3[k], l3);
        }
        if (l < 2) { a0_0 += l0; a1_0 += l1; a2_0 += l2; a3_0 += l3; }
        else { a0_1 += l0; a1_1 += l1; a2_1 += l2; a3_1 += l3; }
    }
    o0 = fmaf(a0_0, dl1, fmaf(a0_1, dl2, o0));
    o1 = fmaf(a1_0, dl1, fmaf(a1_1, dl2, o1));
    o2 = fmaf(a2_0, dl1, fmaf(a2_1, dl2, o2));
    o3 = fmaf(a3_0, dl1, fmaf(a3_1, dl2, o3));
}

// ---- Decode kernels (n == 1) ----
template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_gate_up_silu_1(IqTables tab, std::size_t up_off, IqHitBatch hits,
                                                            const float* x, float* exp_hid) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int e = blockIdx.y;
    const std::size_t row_bytes = 8u * Tr::kBlkBytes;
    const std::uint8_t* g_row = hits.ptr[e] + static_cast<std::size_t>(row) * row_bytes;
    const std::uint8_t* u_row = hits.ptr[e] + up_off + static_cast<std::size_t>(row) * row_bytes;
    float ga = 0.0f, ua = 0.0f;
#pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int ib = iter * 16 + lane16;
        const int sb = ib >> 3;
        const int ib32 = ib & 7;
        const float* xp = x + ib * 32;
        const std::uint8_t* gb = load_sb_lds<FMT>(g_row + static_cast<std::size_t>(sb) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        ga += sub32_dot_1<FMT>(gb, ib32, lut, xp);
        const std::uint8_t* ub = load_sb_lds<FMT>(u_row + static_cast<std::size_t>(sb) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        ua += sub32_dot_1<FMT>(ub, ib32, lut, xp);
    }
    ga = reduce16(ga);
    ua = reduce16(ua);
    if (lane16 == 0) exp_hid[e * 512 + row] = siluf_(ga) * ua;
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_matvec_512_1(IqTables tab, std::size_t mat_off, IqHitBatch hits,
                                                         const float* x, const float* gate_mul, float* out) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int e = blockIdx.y;
    const std::size_t row_bytes = 8u * Tr::kBlkBytes;
    const std::uint8_t* m_row = hits.ptr[e] + mat_off + static_cast<std::size_t>(row) * row_bytes;
    float acc = 0.0f;
#pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int ib = iter * 16 + lane16;
        const int sb = ib >> 3;
        const int ib32 = ib & 7;
        const std::uint8_t* mb = load_sb_lds<FMT>(m_row + static_cast<std::size_t>(sb) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        acc += sub32_dot_1<FMT>(mb, ib32, lut, x + ib * 32);
    }
    acc = reduce16(acc);
    if (lane16 == 0) {
        const int idx = e * 512 + row;
        out[idx] = gate_mul ? (siluf_(gate_mul[idx]) * acc) : acc;
    }
}

template <IqFmt FMT>
__global__ __launch_bounds__(128) void k_iq_down_accum_1(IqTables tab, std::size_t down_off, IqHitBatch hits,
                                                         const float* exp_hid, float* routed_gpu) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[16][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int sb = lane16 >> 3;
    const int ib32 = lane16 & 7;
    const std::size_t row_bytes = 2u * Tr::kBlkBytes;
    float acc = 0.0f;
    for (int e = 0; e < hits.count; ++e) {
        const std::uint8_t* blk = load_sb_lds<FMT>(
            hits.ptr[e] + down_off + static_cast<std::size_t>(row) * row_bytes +
                static_cast<std::size_t>(sb) * Tr::kBlkBytes,
            sm_sb[grp8], lane8);
        const float* xp = exp_hid + e * 512 + lane16 * 32;
        acc = fmaf(hits.weight[e], sub32_dot_1<FMT>(blk, ib32, lut, xp), acc);
    }
    acc = reduce16(acc);
    if (lane16 == 0) routed_gpu[row] = acc;
}

// ---- GPU pointer-table decode kernels (zero host sync) ----
template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_gate_up_silu_gpu(IqTables tab, std::size_t up_off,
                                                              const std::uint8_t* const* layer_ptrs,
                                                              const std::int32_t* chosen, const float* x,
                                                              float* exp_hid) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int e = blockIdx.y;
    const std::uint8_t* eptr = layer_ptrs[chosen[e]];
    if (!eptr) return;
    const std::size_t row_bytes = 8u * Tr::kBlkBytes;
    const std::uint8_t* g_row = eptr + static_cast<std::size_t>(row) * row_bytes;
    const std::uint8_t* u_row = eptr + up_off + static_cast<std::size_t>(row) * row_bytes;
    float ga = 0.0f, ua = 0.0f;
#pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int ib = iter * 16 + lane16;
        const int sb = ib >> 3;
        const int ib32 = ib & 7;
        const float* xp = x + ib * 32;
        const std::uint8_t* gb = load_sb_lds<FMT>(g_row + static_cast<std::size_t>(sb) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        ga += sub32_dot_1<FMT>(gb, ib32, lut, xp);
        const std::uint8_t* ub = load_sb_lds<FMT>(u_row + static_cast<std::size_t>(sb) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        ua += sub32_dot_1<FMT>(ub, ib32, lut, xp);
    }
    ga = reduce16(ga);
    ua = reduce16(ua);
    if (lane16 == 0) exp_hid[e * 512 + row] = siluf_(ga) * ua;
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_matvec_512_gpu(IqTables tab, std::size_t mat_off,
                                                           const std::uint8_t* const* layer_ptrs,
                                                           const std::int32_t* chosen, const float* x,
                                                           const float* gate_mul, float* out) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int e = blockIdx.y;
    const std::uint8_t* eptr = layer_ptrs[chosen[e]];
    if (!eptr) return;
    const std::size_t row_bytes = 8u * Tr::kBlkBytes;
    const std::uint8_t* m_row = eptr + mat_off + static_cast<std::size_t>(row) * row_bytes;
    float acc = 0.0f;
#pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int ib = iter * 16 + lane16;
        const int sb = ib >> 3;
        const int ib32 = ib & 7;
        const std::uint8_t* mb = load_sb_lds<FMT>(m_row + static_cast<std::size_t>(sb) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        acc += sub32_dot_1<FMT>(mb, ib32, lut, x + ib * 32);
    }
    acc = reduce16(acc);
    if (lane16 == 0) {
        const int idx = e * 512 + row;
        out[idx] = gate_mul ? (siluf_(gate_mul[idx]) * acc) : acc;
    }
}

template <IqFmt FMT>
__global__ __launch_bounds__(128) void k_iq_down_accum_gpu(IqTables tab, std::size_t down_off,
                                                           const std::uint8_t* const* layer_ptrs,
                                                           const std::int32_t* chosen, const float* wts,
                                                           const float* exp_hid, float* routed_gpu) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[16][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int sb = lane16 >> 3;
    const int ib32 = lane16 & 7;
    const std::size_t row_bytes = 2u * Tr::kBlkBytes;
    float acc = 0.0f;
    for (int e = 0; e < 8; ++e) {
        const std::uint8_t* eptr = layer_ptrs[chosen[e]];
        if (!eptr) continue;
        const std::uint8_t* blk = load_sb_lds<FMT>(
            eptr + down_off + static_cast<std::size_t>(row) * row_bytes +
                static_cast<std::size_t>(sb) * Tr::kBlkBytes,
            sm_sb[grp8], lane8);
        const float* xp = exp_hid + e * 512 + lane16 * 32;
        acc = fmaf(wts[e], sub32_dot_1<FMT>(blk, ib32, lut, xp), acc);
    }
    acc = reduce16(acc);
    if (lane16 == 0) routed_gpu[row] = acc;
}

// ---- Prefill tiled kernels (nb <= 4) ----
template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_matvec_512_tiles(IqTables tab, std::size_t mat_off,
                                                             const IqPrefillTile* tiles, const std::int32_t* pair_tok,
                                                             const float* x, const float* gate_mul, float* out) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const IqPrefillTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t row_bytes = 8u * Tr::kBlkBytes;
    const std::uint8_t* m_row = tile.slot_ptr + mat_off + static_cast<std::size_t>(row) * row_bytes;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    if (nb == 1) {
        const float* xb = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
        float acc = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const std::uint8_t* mb = load_sb_lds<FMT>(
                m_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            acc += sub32_dot_1<FMT>(mb, ib & 7, lut, xb + ib * 32);
        }
        acc = reduce16(acc);
        if (lane16 == 0) {
            const int idx = ps * 512 + row;
            out[idx] = gate_mul ? (siluf_(gate_mul[idx]) * acc) : acc;
        }
        return;
    }
    if (nb == 2) {
        const float* x0 = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
        const float* x1 = x + static_cast<std::size_t>(pair_tok[ps + 1]) * 2048;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const int off = ib * 32;
            const std::uint8_t* mb = load_sb_lds<FMT>(
                m_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            sub32_dot_2<FMT>(mb, ib & 7, lut, x0 + off, x1 + off, a0, a1);
        }
        a0 = reduce16(a0); a1 = reduce16(a1);
        if (lane16 == 0) {
            const int i0 = (ps + 0) * 512 + row;
            const int i1 = (ps + 1) * 512 + row;
            out[i0] = gate_mul ? (siluf_(gate_mul[i0]) * a0) : a0;
            out[i1] = gate_mul ? (siluf_(gate_mul[i1]) * a1) : a1;
        }
        return;
    }
    const float* x0 = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
    const float* x1 = x + static_cast<std::size_t>(pair_tok[ps + 1]) * 2048;
    const float* x2 = nb > 2 ? x + static_cast<std::size_t>(pair_tok[ps + 2]) * 2048 : x0;
    const float* x3 = nb > 3 ? x + static_cast<std::size_t>(pair_tok[ps + 3]) * 2048 : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int ib = iter * 16 + lane16;
        const int off = ib * 32;
        const std::uint8_t* mb = load_sb_lds<FMT>(
            m_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        sub32_dot_4<FMT>(mb, ib & 7, lut, x0 + off, x1 + off, x2 + off, x3 + off, a0, a1, a2, a3);
    }
    a0 = reduce16(a0); a1 = reduce16(a1); a2 = reduce16(a2); a3 = reduce16(a3);
    if (lane16 == 0) {
        const int i0 = (ps + 0) * 512 + row;
        const int i1 = (ps + 1) * 512 + row;
        out[i0] = gate_mul ? (siluf_(gate_mul[i0]) * a0) : a0;
        out[i1] = gate_mul ? (siluf_(gate_mul[i1]) * a1) : a1;
        if (nb > 2) { const int i2 = (ps + 2) * 512 + row; out[i2] = gate_mul ? (siluf_(gate_mul[i2]) * a2) : a2; }
        if (nb > 3) { const int i3 = (ps + 3) * 512 + row; out[i3] = gate_mul ? (siluf_(gate_mul[i3]) * a3) : a3; }
    }
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_down_tiles(IqTables tab, std::size_t down_off, const IqPrefillTile* tiles,
                                                         const float* exp_hid, float* exp_out) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const IqPrefillTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t row_bytes = 2u * Tr::kBlkBytes;
    const std::uint8_t* blk = load_sb_lds<FMT>(
        tile.slot_ptr + down_off + static_cast<std::size_t>(row) * row_bytes +
            static_cast<std::size_t>(lane16 >> 3) * Tr::kBlkBytes,
        sm_sb[grp8], lane8);
    const int ib32 = lane16 & 7;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    if (nb == 1) {
        const float acc = reduce16(sub32_dot_1<FMT>(blk, ib32, lut, exp_hid + ps * 512 + lane16 * 32));
        if (lane16 == 0) exp_out[ps * 2048 + row] = acc;
        return;
    }
    if (nb == 2) {
        const int off = lane16 * 32;
        float a0 = 0.0f, a1 = 0.0f;
        sub32_dot_2<FMT>(blk, ib32, lut, exp_hid + ps * 512 + off, exp_hid + (ps + 1) * 512 + off, a0, a1);
        a0 = reduce16(a0); a1 = reduce16(a1);
        if (lane16 == 0) {
            exp_out[(ps + 0) * 2048 + row] = a0;
            exp_out[(ps + 1) * 2048 + row] = a1;
        }
        return;
    }
    const int off = lane16 * 32;
    const float* x0 = exp_hid + ps * 512 + off;
    const float* x1 = exp_hid + (ps + 1) * 512 + off;
    const float* x2 = nb > 2 ? exp_hid + (ps + 2) * 512 + off : x0;
    const float* x3 = nb > 3 ? exp_hid + (ps + 3) * 512 + off : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    sub32_dot_4<FMT>(blk, ib32, lut, x0, x1, x2, x3, a0, a1, a2, a3);
    a0 = reduce16(a0); a1 = reduce16(a1); a2 = reduce16(a2); a3 = reduce16(a3);
    if (lane16 == 0) {
        exp_out[(ps + 0) * 2048 + row] = a0;
        exp_out[(ps + 1) * 2048 + row] = a1;
        if (nb > 2) exp_out[(ps + 2) * 2048 + row] = a2;
        if (nb > 3) exp_out[(ps + 3) * 2048 + row] = a3;
    }
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_down_tiles_accum(IqTables tab, std::size_t down_off,
                                                               const IqPrefillTile* tiles,
                                                               const std::int32_t* pair_tok, const float* pair_wts,
                                                               const float* exp_hid, float* routed_gpu) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const IqPrefillTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t row_bytes = 2u * Tr::kBlkBytes;
    const std::uint8_t* blk = load_sb_lds<FMT>(
        tile.slot_ptr + down_off + static_cast<std::size_t>(row) * row_bytes +
            static_cast<std::size_t>(lane16 >> 3) * Tr::kBlkBytes,
        sm_sb[grp8], lane8);
    const int ib32 = lane16 & 7;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    if (nb == 1) {
        const float acc = reduce16(sub32_dot_1<FMT>(blk, ib32, lut, exp_hid + ps * 512 + lane16 * 32));
        if (lane16 == 0) {
            atomicAdd(&routed_gpu[static_cast<std::size_t>(pair_tok[ps]) * 2048 + row], acc * pair_wts[ps]);
        }
        return;
    }
    if (nb == 2) {
        const int off = lane16 * 32;
        float a0 = 0.0f, a1 = 0.0f;
        sub32_dot_2<FMT>(blk, ib32, lut, exp_hid + ps * 512 + off, exp_hid + (ps + 1) * 512 + off, a0, a1);
        a0 = reduce16(a0); a1 = reduce16(a1);
        if (lane16 == 0) {
            atomicAdd(&routed_gpu[static_cast<std::size_t>(pair_tok[ps + 0]) * 2048 + row], a0 * pair_wts[ps + 0]);
            atomicAdd(&routed_gpu[static_cast<std::size_t>(pair_tok[ps + 1]) * 2048 + row], a1 * pair_wts[ps + 1]);
        }
        return;
    }
    const int off = lane16 * 32;
    const float* x0 = exp_hid + ps * 512 + off;
    const float* x1 = exp_hid + (ps + 1) * 512 + off;
    const float* x2 = nb > 2 ? exp_hid + (ps + 2) * 512 + off : x0;
    const float* x3 = nb > 3 ? exp_hid + (ps + 3) * 512 + off : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    sub32_dot_4<FMT>(blk, ib32, lut, x0, x1, x2, x3, a0, a1, a2, a3);
    a0 = reduce16(a0); a1 = reduce16(a1); a2 = reduce16(a2); a3 = reduce16(a3);
    if (lane16 == 0) {
        atomicAdd(&routed_gpu[static_cast<std::size_t>(pair_tok[ps + 0]) * 2048 + row], a0 * pair_wts[ps + 0]);
        atomicAdd(&routed_gpu[static_cast<std::size_t>(pair_tok[ps + 1]) * 2048 + row], a1 * pair_wts[ps + 1]);
        if (nb > 2) atomicAdd(&routed_gpu[static_cast<std::size_t>(pair_tok[ps + 2]) * 2048 + row], a2 * pair_wts[ps + 2]);
        if (nb > 3) atomicAdd(&routed_gpu[static_cast<std::size_t>(pair_tok[ps + 3]) * 2048 + row], a3 * pair_wts[ps + 3]);
    }
}

__global__ __launch_bounds__(256) void k_moe_reduce_pairs(const float* exp_out, const std::int32_t* tok_pairs,
                                                            const float* tok_wts, const std::int32_t* tok_cnt,
                                                            float* routed_gpu) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int cnt = tok_cnt[t];
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const int p = tok_pairs[t * 8 + k];
        if (p >= 0) acc = fmaf(tok_wts[t * 8 + k], exp_out[static_cast<std::size_t>(p) * 2048 + i], acc);
    }
    routed_gpu[static_cast<std::size_t>(t) * 2048 + i] = acc;
}

template <class Fn>
hipError_t dispatch_iq(IqFmt fmt, Fn&& fn) {
    switch (fmt) {
    case IqFmt::IQ3_S: return fn(std::integral_constant<IqFmt, IqFmt::IQ3_S>{});
    case IqFmt::IQ2_S: return fn(std::integral_constant<IqFmt, IqFmt::IQ2_S>{});
    case IqFmt::IQ3_XXS: return fn(std::integral_constant<IqFmt, IqFmt::IQ3_XXS>{});
    case IqFmt::IQ2_XXS: return fn(std::integral_constant<IqFmt, IqFmt::IQ2_XXS>{});
    case IqFmt::IQ2_XS: return fn(std::integral_constant<IqFmt, IqFmt::IQ2_XS>{});
    case IqFmt::IQ1_M: return fn(std::integral_constant<IqFmt, IqFmt::IQ1_M>{});
    }
    return hipErrorInvalidValue;
}

} // namespace

hipError_t launch_iq_gate_up_silu(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                  const IqHitBatch& hits, const float* x, float* exp_hid, float* exp_gate_tmp,
                                  hipStream_t s) {
    if (hits.count <= 0) return hipSuccess;
    if (gate_fmt == up_fmt) {
        return dispatch_iq(gate_fmt, [&](auto tag) {
            constexpr IqFmt F = decltype(tag)::value;
            hipLaunchKernelGGL(k_iq_gate_up_silu_1<F>, dim3(32, hits.count), dim3(256), 0, s, tab, up_off, hits, x,
                               exp_hid);
            return hipGetLastError();
        });
    }
    const hipError_t e1 = dispatch_iq(gate_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_1<F>, dim3(32, hits.count), dim3(256), 0, s, tab, 0, hits, x, nullptr,
                           exp_gate_tmp);
        return hipGetLastError();
    });
    if (e1 != hipSuccess) return e1;
    return dispatch_iq(up_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_1<F>, dim3(32, hits.count), dim3(256), 0, s, tab, up_off, hits, x,
                           exp_gate_tmp, exp_hid);
        return hipGetLastError();
    });
}

hipError_t launch_iq_down_accum(const IqTables& tab, IqFmt down_fmt, std::size_t down_off, const IqHitBatch& hits,
                                const float* exp_hid, float* routed_gpu, hipStream_t s) {
    if (hits.count <= 0) return hipSuccess;
    return dispatch_iq(down_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_down_accum_1<F>, dim3(256, 1), dim3(128), 0, s, tab, down_off, hits, exp_hid,
                           routed_gpu);
        return hipGetLastError();
    });
}

hipError_t launch_iq_gate_up_silu_gpu(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                      const std::uint8_t* const* layer_ptrs, const std::int32_t* chosen,
                                      const float* x, float* exp_hid, float* exp_gate_tmp, hipStream_t s) {
    if (gate_fmt == up_fmt) {
        return dispatch_iq(gate_fmt, [&](auto tag) {
            constexpr IqFmt F = decltype(tag)::value;
            hipLaunchKernelGGL(k_iq_gate_up_silu_gpu<F>, dim3(32, 8), dim3(256), 0, s, tab, up_off, layer_ptrs,
                               chosen, x, exp_hid);
            return hipGetLastError();
        });
    }
    const hipError_t e1 = dispatch_iq(gate_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_gpu<F>, dim3(32, 8), dim3(256), 0, s, tab, 0, layer_ptrs, chosen, x,
                           nullptr, exp_gate_tmp);
        return hipGetLastError();
    });
    if (e1 != hipSuccess) return e1;
    return dispatch_iq(up_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_gpu<F>, dim3(32, 8), dim3(256), 0, s, tab, up_off, layer_ptrs, chosen, x,
                           exp_gate_tmp, exp_hid);
        return hipGetLastError();
    });
}

hipError_t launch_iq_down_accum_gpu(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                    const std::uint8_t* const* layer_ptrs, const std::int32_t* chosen,
                                    const float* wts, const float* exp_hid, float* routed_gpu, hipStream_t s) {
    return dispatch_iq(down_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_down_accum_gpu<F>, dim3(256, 1), dim3(128), 0, s, tab, down_off, layer_ptrs, chosen,
                           wts, exp_hid, routed_gpu);
        return hipGetLastError();
    });
}

hipError_t launch_iq_gate_up_tiles(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                   const IqPrefillTile* tiles, int num_tiles, const std::int32_t* pair_tok,
                                   const float* x, float* exp_hid, float* exp_gate_tmp, hipStream_t s) {
    if (num_tiles <= 0) return hipSuccess;
    const hipError_t e1 = dispatch_iq(gate_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_tiles<F>, dim3(32, num_tiles), dim3(256), 0, s, tab, 0, tiles, pair_tok, x,
                           nullptr, exp_gate_tmp);
        return hipGetLastError();
    });
    if (e1 != hipSuccess) return e1;
    return dispatch_iq(up_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_tiles<F>, dim3(32, num_tiles), dim3(256), 0, s, tab, up_off, tiles,
                           pair_tok, x, exp_gate_tmp, exp_hid);
        return hipGetLastError();
    });
}

hipError_t launch_iq_down_tiles(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                const IqPrefillTile* tiles, int num_tiles, const float* exp_hid, float* exp_out,
                                hipStream_t s) {
    if (num_tiles <= 0) return hipSuccess;
    return dispatch_iq(down_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_down_tiles<F>, dim3(128, num_tiles), dim3(256), 0, s, tab, down_off, tiles, exp_hid,
                           exp_out);
        return hipGetLastError();
    });
}

hipError_t launch_iq_down_tiles_accum(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                      const IqPrefillTile* tiles, int num_tiles, const std::int32_t* pair_tok,
                                      const float* pair_wts, const float* exp_hid, float* routed_gpu, hipStream_t s) {
    if (num_tiles <= 0) return hipSuccess;
    return dispatch_iq(down_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_down_tiles_accum<F>, dim3(128, num_tiles), dim3(256), 0, s, tab, down_off, tiles,
                           pair_tok, pair_wts, exp_hid, routed_gpu);
        return hipGetLastError();
    });
}

hipError_t launch_moe_reduce_pairs(const float* exp_out, const std::int32_t* tok_pairs, const float* tok_wts,
                                   const std::int32_t* tok_cnt, float* routed_gpu, int tokens, hipStream_t s) {
    if (tokens <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_moe_reduce_pairs, dim3(8, tokens), dim3(256), 0, s, exp_out, tok_pairs, tok_wts, tok_cnt,
                       routed_gpu);
    return hipGetLastError();
}

namespace {

__device__ __forceinline__ std::uint16_t f2h(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ std::uint32_t pack2h(float a, float b) {
    return static_cast<std::uint32_t>(f2h(a)) | (static_cast<std::uint32_t>(f2h(b)) << 16);
}

__device__ __forceinline__ void store8_fp16(std::uint16_t* dst, const float* v) {
    uint4 out;
    out.x = pack2h(v[0], v[1]);
    out.y = pack2h(v[2], v[3]);
    out.z = pack2h(v[4], v[5]);
    out.w = pack2h(v[6], v[7]);
    *reinterpret_cast<uint4*>(dst) = out;
}

__device__ __forceinline__ void dequant8_u64_fp16(std::uint64_t g, std::uint8_t sgn, float db, std::uint16_t* dst) {
    const std::uint32_t g0 = static_cast<std::uint32_t>(g);
    const std::uint32_t g1 = static_cast<std::uint32_t>(g >> 32);
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = static_cast<float>((g0 >> (8 * j)) & 0xffu) * db;
        if (sgn & (1u << j)) a = -a;
        float b = static_cast<float>((g1 >> (8 * j)) & 0xffu) * db;
        if (sgn & (1u << (j + 4))) b = -b;
        v[j] = a;
        v[j + 4] = b;
    }
    store8_fp16(dst, v);
}

template <IqFmt FMT>
__device__ __forceinline__ void sub32_dequant_fp16(const std::uint8_t* blk, int ib32,
                                                     const typename IqTraits<FMT>::LutElem* lut, std::uint16_t* dst);

template <>
__device__ __forceinline__ void sub32_dequant_fp16<IqFmt::IQ3_S>(const std::uint8_t* blk, int ib32,
                                                                   const std::uint32_t* lut, std::uint16_t* dst) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t scb = blk[106 + (ib32 >> 1)];
    const std::uint32_t nib = (ib32 & 1) ? (scb >> 4) : (scb & 0xfu);
    const float db = d * static_cast<float>(1u + 2u * nib);
    const std::uint8_t qh_b = blk[66 + ib32];
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
    const std::uint8_t* sg = blk + 74 + ib32 * 4;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t g1 = lut[qs[2 * l + 0] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 1u) << 8)];
        const std::uint32_t g2 = lut[qs[2 * l + 1] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l + 1)) & 1u) << 8)];
        const std::uint8_t sgn = sg[l];
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = static_cast<float>((g1 >> (8 * j)) & 0xffu) * db;
            if (sgn & (1u << j)) a = -a;
            float b = static_cast<float>((g2 >> (8 * j)) & 0xffu) * db;
            if (sgn & (1u << (j + 4))) b = -b;
            v[j] = a;
            v[j + 4] = b;
        }
        store8_fp16(dst + l * 8, v);
    }
}

template <>
__device__ __forceinline__ void sub32_dequant_fp16<IqFmt::IQ2_S>(const std::uint8_t* blk, int ib32,
                                                                   const std::uint64_t* lut, std::uint16_t* dst) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[74 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    const std::uint8_t* qs = blk + 2 + ib32 * 4;
    const std::uint8_t* sg = blk + 34 + ib32 * 4;
    const std::uint8_t qh_b = blk[66 + ib32];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[qs[l] | (((static_cast<std::uint32_t>(qh_b) >> (2 * l)) & 3u) << 8)];
        dequant8_u64_fp16(g, sg[l], (l < 2) ? db0 : db1, dst + l * 8);
    }
}

template <>
__device__ __forceinline__ void sub32_dequant_fp16<IqFmt::IQ3_XXS>(const std::uint8_t* blk, int ib32,
                                                                     const std::uint32_t* lut, std::uint16_t* dst) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux32 = ld_u32_2(blk + 66 + ib32 * 4);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const std::uint8_t* qs = blk + 2 + ib32 * 8;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t sgn = ksigns_even((aux32 >> (7 * l)) & 127u);
        const std::uint32_t g1 = lut[qs[2 * l + 0]];
        const std::uint32_t g2 = lut[qs[2 * l + 1]];
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = static_cast<float>((g1 >> (8 * j)) & 0xffu) * db;
            if (sgn & (1u << j)) a = -a;
            float b = static_cast<float>((g2 >> (8 * j)) & 0xffu) * db;
            if (sgn & (1u << (j + 4))) b = -b;
            v[j] = a;
            v[j + 4] = b;
        }
        store8_fp16(dst + l * 8, v);
    }
}

template <>
__device__ __forceinline__ void sub32_dequant_fp16<IqFmt::IQ2_XXS>(const std::uint8_t* blk, int ib32,
                                                                     const std::uint64_t* lut, std::uint16_t* dst) {
    const float d = h2f(ld_u16(blk));
    const std::uint32_t aux0 = ld_u32_2(blk + 2 + ib32 * 8);
    const std::uint32_t aux1 = ld_u32_2(blk + 6 + ib32 * 8);
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = lut[(aux0 >> (8 * l)) & 0xffu];
        const std::uint8_t sgn = ksigns_even((aux1 >> (7 * l)) & 127u);
        dequant8_u64_fp16(g, sgn, db, dst + l * 8);
    }
}

template <>
__device__ __forceinline__ void sub32_dequant_fp16<IqFmt::IQ2_XS>(const std::uint8_t* blk, int ib32,
                                                                    const std::uint64_t* lut, std::uint16_t* dst) {
    const float d = h2f(ld_u16(blk));
    const std::uint8_t sc = blk[66 + ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint16_t q = ld_u16(blk + 2 + ib32 * 8 + l * 2);
        const std::uint64_t g = lut[q & 511u];
        const std::uint8_t sgn = ksigns_even(q >> 9);
        dequant8_u64_fp16(g, sgn, (l < 2) ? db0 : db1, dst + l * 8);
    }
}

template <>
__device__ __forceinline__ void sub32_dequant_fp16<IqFmt::IQ1_M>(const std::uint8_t* blk, int ib32,
                                                                   const std::uint64_t* lut, std::uint16_t* dst) {
    const std::uint16_t sc0 = ld_u16(blk + 48);
    const std::uint16_t sc1 = ld_u16(blk + 50);
    const std::uint16_t sc2 = ld_u16(blk + 52);
    const std::uint16_t sc3 = ld_u16(blk + 54);
    const std::uint16_t df16 = static_cast<std::uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) |
                                                          ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
    const float d = h2f(df16);
    const std::uint16_t scw = ld_u16(blk + 48 + (ib32 >> 1) * 2);
    const int sh = 6 * (ib32 & 1);
    const float dl1 = d * static_cast<float>(2u * ((scw >> sh) & 7u) + 1u);
    const float dl2 = d * static_cast<float>(2u * ((scw >> (sh + 3)) & 7u) + 1u);
    const std::uint8_t* qs = blk + ib32 * 4;
    const std::uint8_t* qh = blk + 32 + ib32 * 2;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t qhb = qh[l >> 1];
        const std::uint32_t idx = qs[l] | (((static_cast<std::uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u));
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const float dl = (l < 2) ? dl1 : dl2;
        const std::uint64_t g = lut[idx];
        const std::uint32_t g0 = static_cast<std::uint32_t>(g);
        const std::uint32_t g1 = static_cast<std::uint32_t>(g >> 32);
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = (static_cast<float>(static_cast<std::int8_t>((g0 >> (8 * j)) & 0xffu)) + delta) * dl;
            v[j + 4] = (static_cast<float>(static_cast<std::int8_t>((g1 >> (8 * j)) & 0xffu)) + delta) * dl;
        }
        store8_fp16(dst + l * 8, v);
    }
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_dequant_iq_to_fp16(IqTables tab, const std::uint8_t* src,
                                                             std::uint16_t* dst, std::size_t total_sb) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t sb_idx = static_cast<std::size_t>(blockIdx.x) * 32 + grp8;
    if (sb_idx >= total_sb) return;
    const std::uint8_t* blk = load_sb_lds<FMT>(src + sb_idx * Tr::kBlkBytes, sm_sb[grp8], lane8);
    sub32_dequant_fp16<FMT>(blk, lane8, lut, dst + sb_idx * 256 + lane8 * 32);
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_dequant_iq_to_fp16_batch(IqTables tab,
                                                                   const std::uint8_t* const* d_exp_ptrs,
                                                                   std::size_t mat_off, std::uint16_t* dst,
                                                                   std::size_t dst_exp_stride_elems,
                                                                   std::size_t total_sb) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t sb_idx = static_cast<std::size_t>(blockIdx.x) * 32 + grp8;
    if (sb_idx >= total_sb) return;
    const std::uint8_t* src = d_exp_ptrs[blockIdx.y] + mat_off;
    std::uint16_t* dst_b = dst + static_cast<std::size_t>(blockIdx.y) * dst_exp_stride_elems;
    const std::uint8_t* blk = load_sb_lds<FMT>(src + sb_idx * Tr::kBlkBytes, sm_sb[grp8], lane8);
    sub32_dequant_fp16<FMT>(blk, lane8, lut, dst_b + sb_idx * 256 + lane8 * 32);
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_dequant_iq_to_fp16_batch_nt(IqTables tab,
                                                                      const std::uint8_t* const* d_exp_ptrs,
                                                                      std::size_t mat_off, std::uint16_t* dst,
                                                                      std::size_t dst_exp_stride_elems, int rows,
                                                                      int width, int total_M, int row_offset) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    __shared__ std::uint16_t sm_out[32][264];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int row = static_cast<int>(blockIdx.x) * 32 + grp8;
    const int sb_k = static_cast<int>(blockIdx.y);
    const int n_sb_row = width / 256;
    const std::uint8_t* src = d_exp_ptrs[blockIdx.z] + mat_off;
    if (row < rows) {
        const std::size_t sb_idx = static_cast<std::size_t>(row) * n_sb_row + sb_k;
        const std::uint8_t* blk = load_sb_lds<FMT>(src + sb_idx * Tr::kBlkBytes, sm_sb[grp8], lane8);
        sub32_dequant_fp16<FMT>(blk, lane8, lut, &sm_out[grp8][lane8 * 32]);
    }
    __syncthreads();
    const int r_loc = (threadIdx.x & 7) * 4;
    const int k_loc = threadIdx.x >> 3;
    const int out_row = static_cast<int>(blockIdx.x) * 32 + r_loc;
    if (out_row >= rows) return;
    std::uint16_t* dst_b = dst + static_cast<std::size_t>(blockIdx.z) * dst_exp_stride_elems;
    const std::size_t k_base = static_cast<std::size_t>(sb_k) * 256;
    const int r_global = row_offset + out_row;
    if (out_row + 3 < rows && ((total_M & 3) == 0) && ((row_offset & 3) == 0)) {
        for (int k = k_loc; k < 256; k += 32) {
            const std::uint32_t w0 = static_cast<std::uint32_t>(sm_out[r_loc + 0][k]) |
                                     (static_cast<std::uint32_t>(sm_out[r_loc + 1][k]) << 16);
            const std::uint32_t w1 = static_cast<std::uint32_t>(sm_out[r_loc + 2][k]) |
                                     (static_cast<std::uint32_t>(sm_out[r_loc + 3][k]) << 16);
            *reinterpret_cast<uint2*>(dst_b + (k_base + k) * static_cast<std::size_t>(total_M) + r_global) =
                make_uint2(w0, w1);
        }
    } else {
        for (int dr = 0; dr < 4; ++dr) {
            if (out_row + dr < rows) {
                for (int k = k_loc; k < 256; k += 32) {
                    dst_b[(k_base + k) * static_cast<std::size_t>(total_M) + r_global + dr] = sm_out[r_loc + dr][k];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_gather_f32_to_fp16(const float* __restrict__ x,
                                                            const std::int32_t* __restrict__ tok_idx,
                                                            std::uint16_t* __restrict__ dst, int count, int width) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t w4 = static_cast<std::size_t>(width) >> 2;
    const std::size_t total4 = static_cast<std::size_t>(count) * w4;
    if (idx >= total4) return;
    const std::size_t p = idx / w4;
    const std::size_t k4 = idx - p * w4;
    const int tok = tok_idx[p];
    const float4 v = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(tok) * width)[k4];
    uint2 out;
    out.x = pack2h(v.x, v.y);
    out.y = pack2h(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

__global__ __launch_bounds__(256) void k_silu_mul_to_fp16(const float* __restrict__ gate_up,
                                                          std::uint16_t* __restrict__ dst, int count, int dim) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t d2 = static_cast<std::size_t>(dim) >> 1;
    const std::size_t total2 = static_cast<std::size_t>(count) * d2;
    if (idx >= total2) return;
    const std::size_t p = idx / d2;
    const std::size_t j2 = idx - p * d2;
    const float* row = gate_up + p * static_cast<std::size_t>(dim) * 2;
    const float2 g = reinterpret_cast<const float2*>(row)[j2];
    const float2 u = reinterpret_cast<const float2*>(row + dim)[j2];
    reinterpret_cast<std::uint32_t*>(dst)[idx] = pack2h(siluf_(g.x) * u.x, siluf_(g.y) * u.y);
}

__global__ __launch_bounds__(256) void k_silu_mul_fp16_to_fp16(const std::uint16_t* __restrict__ gate_up,
                                                               std::uint16_t* __restrict__ dst, int count, int dim) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t d2 = static_cast<std::size_t>(dim) >> 1;
    const std::size_t total2 = static_cast<std::size_t>(count) * d2;
    if (idx >= total2) return;
    const std::size_t p = idx / d2;
    const std::size_t j2 = idx - p * d2;
    const std::uint16_t* row = gate_up + p * static_cast<std::size_t>(dim) * 2;
    const std::uint32_t g = reinterpret_cast<const std::uint32_t*>(row)[j2];
    const std::uint32_t u = reinterpret_cast<const std::uint32_t*>(row + dim)[j2];
    const float gx = h2f(static_cast<std::uint16_t>(g & 0xffffu));
    const float gy = h2f(static_cast<std::uint16_t>(g >> 16));
    const float ux = h2f(static_cast<std::uint16_t>(u & 0xffffu));
    const float uy = h2f(static_cast<std::uint16_t>(u >> 16));
    reinterpret_cast<std::uint32_t*>(dst)[idx] = pack2h(siluf_(gx) * ux, siluf_(gy) * uy);
}

__global__ __launch_bounds__(256) void k_silu_mul_fp16_to_fp16_nt(const std::uint16_t* __restrict__ gate_up,
                                                                  std::uint16_t* __restrict__ dst, int n_pad, int dim) {
    __shared__ std::uint16_t sm[16][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int b = blockIdx.z;
    const int j_in = static_cast<int>(blockIdx.x) * 16 + tx;
    const int p_in = static_cast<int>(blockIdx.y) * 16 + ty;
    std::uint16_t val = 0;
    if (j_in < dim && p_in < n_pad) {
        const std::size_t row_off = (static_cast<std::size_t>(b) * n_pad + p_in) * (static_cast<std::size_t>(dim) * 2);
        const float g = h2f(gate_up[row_off + j_in]);
        const float u = h2f(gate_up[row_off + dim + j_in]);
        val = f2h(siluf_(g) * u);
    }
    sm[ty][tx] = val;
    __syncthreads();
    const int p_out = static_cast<int>(blockIdx.y) * 16 + tx;
    const int j_out = static_cast<int>(blockIdx.x) * 16 + ty;
    if (p_out < n_pad && j_out < dim) {
        dst[(static_cast<std::size_t>(b) * dim + j_out) * n_pad + p_out] = sm[tx][ty];
    }
}

} // namespace

hipError_t launch_dequant_iq_to_fp16(const IqTables& tab, IqFmt fmt, const std::uint8_t* src, std::uint16_t* dst,
                                     int rows, int width, hipStream_t s) {
    if (rows <= 0 || width <= 0) return hipSuccess;
    if (width % 256) return hipErrorInvalidValue;
    const std::size_t total_sb = static_cast<std::size_t>(rows) * (static_cast<std::size_t>(width) / 256);
    const int blocks = static_cast<int>((total_sb + 31) / 32);
    return dispatch_iq(fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_dequant_iq_to_fp16<F>, dim3(blocks), dim3(256), 0, s, tab, src, dst, total_sb);
        return hipGetLastError();
    });
}

hipError_t launch_dequant_iq_to_fp16_batch(const IqTables& tab, IqFmt fmt, const std::uint8_t* const* d_exp_ptrs,
                                           std::size_t mat_off, std::uint16_t* dst, std::size_t dst_exp_stride_elems,
                                           int rows, int width, int batch_n, hipStream_t s) {
    if (batch_n <= 0 || rows <= 0 || width <= 0) return hipSuccess;
    if (width % 256) return hipErrorInvalidValue;
    const std::size_t total_sb = static_cast<std::size_t>(rows) * (static_cast<std::size_t>(width) / 256);
    const int blocks = static_cast<int>((total_sb + 31) / 32);
    return dispatch_iq(fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_dequant_iq_to_fp16_batch<F>, dim3(blocks, batch_n), dim3(256), 0, s, tab, d_exp_ptrs,
                           mat_off, dst, dst_exp_stride_elems, total_sb);
        return hipGetLastError();
    });
}

hipError_t launch_dequant_iq_to_fp16_batch_nt(const IqTables& tab, IqFmt fmt, const std::uint8_t* const* d_exp_ptrs,
                                              std::size_t mat_off, std::uint16_t* dst,
                                              std::size_t dst_exp_stride_elems, int rows, int width, int total_M,
                                              int row_offset, int batch_n, hipStream_t s) {
    if (batch_n <= 0 || rows <= 0 || width <= 0) return hipSuccess;
    if (width % 256) return hipErrorInvalidValue;
    const int row_blocks = (rows + 31) / 32;
    const int sb_k_blocks = width / 256;
    return dispatch_iq(fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_dequant_iq_to_fp16_batch_nt<F>, dim3(row_blocks, sb_k_blocks, batch_n), dim3(256), 0, s,
                           tab, d_exp_ptrs, mat_off, dst, dst_exp_stride_elems, rows, width, total_M, row_offset);
        return hipGetLastError();
    });
}

hipError_t launch_gather_f32_to_fp16(const float* x, const std::int32_t* tok_idx, std::uint16_t* dst, int count,
                                     int width, hipStream_t s) {
    if (count <= 0 || width <= 0) return hipSuccess;
    if (width % 4) return hipErrorInvalidValue;
    const std::size_t total4 = static_cast<std::size_t>(count) * (static_cast<std::size_t>(width) >> 2);
    const int blocks = static_cast<int>((total4 + 255) / 256);
    hipLaunchKernelGGL(k_gather_f32_to_fp16, dim3(blocks), dim3(256), 0, s, x, tok_idx, dst, count, width);
    return hipGetLastError();
}

hipError_t launch_silu_mul_to_fp16(const float* gate_up, std::uint16_t* dst, int count, int dim, hipStream_t s) {
    if (count <= 0 || dim <= 0) return hipSuccess;
    if (dim % 2) return hipErrorInvalidValue;
    const std::size_t total2 = static_cast<std::size_t>(count) * (static_cast<std::size_t>(dim) >> 1);
    const int blocks = static_cast<int>((total2 + 255) / 256);
    hipLaunchKernelGGL(k_silu_mul_to_fp16, dim3(blocks), dim3(256), 0, s, gate_up, dst, count, dim);
    return hipGetLastError();
}

hipError_t launch_silu_mul_fp16_to_fp16(const std::uint16_t* gate_up, std::uint16_t* dst, int count, int dim,
                                        hipStream_t s) {
    if (count <= 0 || dim <= 0) return hipSuccess;
    if (dim % 2) return hipErrorInvalidValue;
    const std::size_t total2 = static_cast<std::size_t>(count) * (static_cast<std::size_t>(dim) >> 1);
    const int blocks = static_cast<int>((total2 + 255) / 256);
    hipLaunchKernelGGL(k_silu_mul_fp16_to_fp16, dim3(blocks), dim3(256), 0, s, gate_up, dst, count, dim);
    return hipGetLastError();
}

hipError_t launch_silu_mul_fp16_to_fp16_nt(const std::uint16_t* gate_up, std::uint16_t* dst, int batch_n, int n_pad,
                                           int dim, hipStream_t s) {
    if (batch_n <= 0 || n_pad <= 0 || dim <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_silu_mul_fp16_to_fp16_nt, dim3((dim + 15) / 16, (n_pad + 15) / 16, batch_n), dim3(16, 16), 0,
                       s, gate_up, dst, n_pad, dim);
    return hipGetLastError();
}

namespace {

__global__ __launch_bounds__(256) void k_gather_f32_to_fp16_padded(const float* __restrict__ x,
                                                                   const std::int32_t* __restrict__ tok_idx,
                                                                   std::uint16_t* __restrict__ dst,
                                                                   const std::int32_t* __restrict__ pair_bases,
                                                                   const std::int32_t* __restrict__ cnts, int n_pad,
                                                                   int width) {
    const int b = blockIdx.y;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t w4 = static_cast<std::size_t>(width) >> 2;
    const std::size_t total4 = static_cast<std::size_t>(n_pad) * w4;
    if (idx >= total4) return;
    const std::size_t p = idx / w4;
    const std::size_t k4 = idx - p * w4;
    uint2 out = make_uint2(0, 0);
    if (static_cast<int>(p) < cnts[b]) {
        const int tok = tok_idx[pair_bases[b] + static_cast<int>(p)];
        const float4 v = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(tok) * width)[k4];
        out.x = pack2h(v.x, v.y);
        out.y = pack2h(v.z, v.w);
    }
    reinterpret_cast<uint2*>(dst + (static_cast<std::size_t>(b) * n_pad + p) * width)[k4] = out;
}

__global__ __launch_bounds__(256) void k_gather_f32_to_fp16_padded_nt(const float* __restrict__ x,
                                                                       const std::int32_t* __restrict__ tok_idx,
                                                                       std::uint16_t* __restrict__ dst,
                                                                       const std::int32_t* __restrict__ pair_bases,
                                                                       const std::int32_t* __restrict__ cnts, int n_pad,
                                                                       int width) {
    __shared__ std::uint16_t sm[16][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int b = blockIdx.z;
    const int k_in = static_cast<int>(blockIdx.x) * 16 + tx;
    const int p_in = static_cast<int>(blockIdx.y) * 16 + ty;
    std::uint16_t val = 0;
    if (k_in < width && p_in < cnts[b]) {
        const int tok = tok_idx[pair_bases[b] + p_in];
        val = f2h(x[static_cast<std::size_t>(tok) * width + k_in]);
    }
    sm[ty][tx] = val;
    __syncthreads();
    const int p_out = static_cast<int>(blockIdx.y) * 16 + tx;
    const int k_out = static_cast<int>(blockIdx.x) * 16 + ty;
    if (p_out < n_pad && k_out < width) {
        dst[(static_cast<std::size_t>(b) * width + k_out) * n_pad + p_out] = sm[tx][ty];
    }
}

__global__ __launch_bounds__(256) void k_copy_strided_exp_out(const float* __restrict__ src_batched,
                                                              float* __restrict__ exp_out,
                                                              const std::int32_t* __restrict__ pair_bases,
                                                              const std::int32_t* __restrict__ cnts, int n_pad,
                                                              int width) {
    const int b = blockIdx.y;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t w4 = static_cast<std::size_t>(width) >> 2;
    const std::size_t total4 = static_cast<std::size_t>(cnts[b]) * w4;
    if (idx >= total4) return;
    const std::size_t p = idx / w4;
    const std::size_t k4 = idx - p * w4;
    const float4 v =
        reinterpret_cast<const float4*>(src_batched + (static_cast<std::size_t>(b) * n_pad + p) * width)[k4];
    reinterpret_cast<float4*>(exp_out + (static_cast<std::size_t>(pair_bases[b]) + p) * width)[k4] = v;
}

__global__ __launch_bounds__(256) void k_copy_strided_exp_out_fp16(const std::uint16_t* __restrict__ src_batched,
                                                                   float* __restrict__ exp_out,
                                                                   const std::int32_t* __restrict__ pair_bases,
                                                                   const std::int32_t* __restrict__ cnts, int n_pad,
                                                                   int width) {
    const int b = blockIdx.y;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t w4 = static_cast<std::size_t>(width) >> 2;
    const std::size_t total4 = static_cast<std::size_t>(cnts[b]) * w4;
    if (idx >= total4) return;
    const std::size_t p = idx / w4;
    const std::size_t k4 = idx - p * w4;
    const uint2 v =
        reinterpret_cast<const uint2*>(src_batched + (static_cast<std::size_t>(b) * n_pad + p) * width)[k4];
    float4 out;
    out.x = h2f(static_cast<std::uint16_t>(v.x & 0xffffu));
    out.y = h2f(static_cast<std::uint16_t>(v.x >> 16));
    out.z = h2f(static_cast<std::uint16_t>(v.y & 0xffffu));
    out.w = h2f(static_cast<std::uint16_t>(v.y >> 16));
    reinterpret_cast<float4*>(exp_out + (static_cast<std::size_t>(pair_bases[b]) + p) * width)[k4] = out;
}

__global__ __launch_bounds__(256) void k_scatter_add_exp_out(const float* __restrict__ src_batched,
                                                             float* __restrict__ routed_gpu,
                                                             const std::int32_t* __restrict__ pair_tok,
                                                             const float* __restrict__ pair_wts,
                                                             const std::int32_t* __restrict__ pair_bases,
                                                             const std::int32_t* __restrict__ cnts, int n_pad,
                                                             int width) {
    const int b = blockIdx.y;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t w4 = static_cast<std::size_t>(width) >> 2;
    const std::size_t total4 = static_cast<std::size_t>(cnts[b]) * w4;
    if (idx >= total4) return;
    const std::size_t p = idx / w4;
    const std::size_t k4 = idx - p * w4;
    const std::size_t pair = static_cast<std::size_t>(pair_bases[b]) + p;
    const std::size_t tok = static_cast<std::size_t>(pair_tok[pair]);
    const float wt = pair_wts[pair];
    const float4 v =
        reinterpret_cast<const float4*>(src_batched + (static_cast<std::size_t>(b) * n_pad + p) * width)[k4];
    float* dst = routed_gpu + tok * static_cast<std::size_t>(width) + (k4 << 2);
    atomicAdd(dst + 0, v.x * wt);
    atomicAdd(dst + 1, v.y * wt);
    atomicAdd(dst + 2, v.z * wt);
    atomicAdd(dst + 3, v.w * wt);
}

__global__ __launch_bounds__(256) void k_scatter_add_exp_out_fp16(const std::uint16_t* __restrict__ src_batched,
                                                                  float* __restrict__ routed_gpu,
                                                                  const std::int32_t* __restrict__ pair_tok,
                                                                  const float* __restrict__ pair_wts,
                                                                  const std::int32_t* __restrict__ pair_bases,
                                                                  const std::int32_t* __restrict__ cnts, int n_pad,
                                                                  int width) {
    const int b = blockIdx.y;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t w4 = static_cast<std::size_t>(width) >> 2;
    const std::size_t total4 = static_cast<std::size_t>(cnts[b]) * w4;
    if (idx >= total4) return;
    const std::size_t p = idx / w4;
    const std::size_t k4 = idx - p * w4;
    const std::size_t pair = static_cast<std::size_t>(pair_bases[b]) + p;
    const std::size_t tok = static_cast<std::size_t>(pair_tok[pair]);
    const float wt = pair_wts[pair];
    const uint2 v =
        reinterpret_cast<const uint2*>(src_batched + (static_cast<std::size_t>(b) * n_pad + p) * width)[k4];
    float* dst = routed_gpu + tok * static_cast<std::size_t>(width) + (k4 << 2);
    atomicAdd(dst + 0, h2f(static_cast<std::uint16_t>(v.x & 0xffffu)) * wt);
    atomicAdd(dst + 1, h2f(static_cast<std::uint16_t>(v.x >> 16)) * wt);
    atomicAdd(dst + 2, h2f(static_cast<std::uint16_t>(v.y & 0xffffu)) * wt);
    atomicAdd(dst + 3, h2f(static_cast<std::uint16_t>(v.y >> 16)) * wt);
}

} // namespace

hipError_t launch_gather_f32_to_fp16_padded(const float* x, const std::int32_t* tok_idx, std::uint16_t* dst,
                                            const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                            int n_pad, int width, hipStream_t s) {
    if (batch_n <= 0 || n_pad <= 0 || width <= 0) return hipSuccess;
    if (width % 4) return hipErrorInvalidValue;
    const std::size_t total4 = static_cast<std::size_t>(n_pad) * (static_cast<std::size_t>(width) >> 2);
    const int blocks = static_cast<int>((total4 + 255) / 256);
    hipLaunchKernelGGL(k_gather_f32_to_fp16_padded, dim3(blocks, batch_n), dim3(256), 0, s, x, tok_idx, dst,
                       pair_bases, cnts, n_pad, width);
    return hipGetLastError();
}

hipError_t launch_gather_f32_to_fp16_padded_nt(const float* x, const std::int32_t* tok_idx, std::uint16_t* dst,
                                               const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                               int n_pad, int width, hipStream_t s) {
    if (batch_n <= 0 || n_pad <= 0 || width <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_gather_f32_to_fp16_padded_nt, dim3((width + 15) / 16, (n_pad + 15) / 16, batch_n),
                       dim3(16, 16), 0, s, x, tok_idx, dst, pair_bases, cnts, n_pad, width);
    return hipGetLastError();
}

hipError_t launch_copy_strided_exp_out(const float* src_batched, float* exp_out, const std::int32_t* pair_bases,
                                       const std::int32_t* cnts, int batch_n, int n_pad, int width, hipStream_t s) {
    if (batch_n <= 0 || n_pad <= 0 || width <= 0) return hipSuccess;
    if (width % 4) return hipErrorInvalidValue;
    const std::size_t total4 = static_cast<std::size_t>(n_pad) * (static_cast<std::size_t>(width) >> 2);
    const int blocks = static_cast<int>((total4 + 255) / 256);
    hipLaunchKernelGGL(k_copy_strided_exp_out, dim3(blocks, batch_n), dim3(256), 0, s, src_batched, exp_out,
                       pair_bases, cnts, n_pad, width);
    return hipGetLastError();
}

hipError_t launch_copy_strided_exp_out_fp16(const std::uint16_t* src_batched, float* exp_out,
                                            const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                            int n_pad, int width, hipStream_t s) {
    if (batch_n <= 0 || n_pad <= 0 || width <= 0) return hipSuccess;
    if (width % 4) return hipErrorInvalidValue;
    const std::size_t total4 = static_cast<std::size_t>(n_pad) * (static_cast<std::size_t>(width) >> 2);
    const int blocks = static_cast<int>((total4 + 255) / 256);
    hipLaunchKernelGGL(k_copy_strided_exp_out_fp16, dim3(blocks, batch_n), dim3(256), 0, s, src_batched, exp_out,
                       pair_bases, cnts, n_pad, width);
    return hipGetLastError();
}

hipError_t launch_scatter_add_exp_out(const float* src_batched, float* routed_gpu, const std::int32_t* pair_tok,
                                      const float* pair_wts, const std::int32_t* pair_bases,
                                      const std::int32_t* cnts, int batch_n, int n_pad, int width, hipStream_t s) {
    if (batch_n <= 0 || n_pad <= 0 || width <= 0) return hipSuccess;
    if (width % 4) return hipErrorInvalidValue;
    const std::size_t total4 = static_cast<std::size_t>(n_pad) * (static_cast<std::size_t>(width) >> 2);
    const int blocks = static_cast<int>((total4 + 255) / 256);
    hipLaunchKernelGGL(k_scatter_add_exp_out, dim3(blocks, batch_n), dim3(256), 0, s, src_batched, routed_gpu,
                       pair_tok, pair_wts, pair_bases, cnts, n_pad, width);
    return hipGetLastError();
}

hipError_t launch_scatter_add_exp_out_fp16(const std::uint16_t* src_batched, float* routed_gpu,
                                           const std::int32_t* pair_tok, const float* pair_wts,
                                           const std::int32_t* pair_bases, const std::int32_t* cnts, int batch_n,
                                           int n_pad, int width, hipStream_t s) {
    if (batch_n <= 0 || n_pad <= 0 || width <= 0) return hipSuccess;
    if (width % 4) return hipErrorInvalidValue;
    const std::size_t total4 = static_cast<std::size_t>(n_pad) * (static_cast<std::size_t>(width) >> 2);
    const int blocks = static_cast<int>((total4 + 255) / 256);
    hipLaunchKernelGGL(k_scatter_add_exp_out_fp16, dim3(blocks, batch_n), dim3(256), 0, s, src_batched, routed_gpu,
                       pair_tok, pair_wts, pair_bases, cnts, n_pad, width);
    return hipGetLastError();
}

namespace {

__global__ __launch_bounds__(64) void k_moe_group_verify(const std::uint8_t* const* layer_ptrs,
                                                           const std::int32_t* chosen, const float* wts, int tokens,
                                                           IqPrefillTile* tiles, std::int32_t* num_tiles_out,
                                                           std::int32_t* pair_tok, float* pair_wts,
                                                           std::int32_t* tok_pairs, float* tok_wts,
                                                           std::int32_t* tok_cnt) {
    __shared__ std::int32_t s_first[256];
    __shared__ std::int32_t s_slot[256];
    __shared__ std::int32_t s_uid[40];
    __shared__ std::int32_t s_ucnt[40];
    __shared__ std::int32_t s_upairs[40][5];
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 64) s_first[i] = 999;
    if (lane < 40) s_ucnt[lane] = 0;
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    const int total = tokens * 8;
    const int id = (lane < total) ? chosen[lane] : -1;
    const bool active = (id >= 0) && (layer_ptrs[id] != nullptr);
    if (lane < total) {
        tok_pairs[lane] = -1;
        tok_wts[lane] = 0.0f;
    }
    if (active) atomicMin(&s_first[id], lane);
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    const bool is_leader = active && (s_first[id] == lane);
    const std::uint64_t mask = __ballot(is_leader);
    const int n_uniq = __popcll(mask);
    if (is_leader) {
        const int u = __popcll(mask & ((1ULL << lane) - 1ULL));
        s_uid[u] = id;
        s_slot[id] = u;
    }
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    if (active) {
        const int u = s_slot[id];
        const int k = atomicAdd(&s_ucnt[u], 1);
        s_upairs[u][k] = lane;
    }
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    const int cnt = (lane < n_uniq) ? s_ucnt[lane] : 0;
    const int nt_u = (cnt + kMaxIqTileNb - 1) / kMaxIqTileNb;
    int tile_off = nt_u;
    int pair_off = cnt;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int up_t = __shfl_up(tile_off, d, 64);
        const int up_p = __shfl_up(pair_off, d, 64);
        if (lane >= d) {
            tile_off += up_t;
            pair_off += up_p;
        }
    }
    if (lane < n_uniq) {
        const std::uint8_t* dptr = layer_ptrs[s_uid[lane]];
        int nt = tile_off - nt_u;
        int np = pair_off - cnt;
        for (int off = 0; off < cnt; off += kMaxIqTileNb) {
            const int nb = (cnt - off < kMaxIqTileNb) ? (cnt - off) : kMaxIqTileNb;
            tiles[nt++] = {dptr, np, nb};
            for (int b = 0; b < nb; ++b) {
                const int p = s_upairs[lane][off + b];
                pair_tok[np] = p >> 3;
                pair_wts[np] = wts[p];
                tok_pairs[p] = np;
                tok_wts[p] = wts[p];
                ++np;
            }
        }
    }
    if (lane < tokens) tok_cnt[lane] = 8;
    if (lane == 63) *num_tiles_out = tile_off;
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_matvec_512_tiles_dyn(IqTables tab, std::size_t mat_off,
                                                                 const IqPrefillTile* tiles,
                                                                 const std::int32_t* d_num_tiles,
                                                                 const std::int32_t* pair_tok, const float* x,
                                                                 const float* gate_mul, float* out) {
    if (static_cast<int>(blockIdx.y) >= *d_num_tiles) return;
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const IqPrefillTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t row_bytes = 8u * Tr::kBlkBytes;
    const std::uint8_t* m_row = tile.slot_ptr + mat_off + static_cast<std::size_t>(row) * row_bytes;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    if (nb == 1) {
        const float* xb = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
        float acc = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const std::uint8_t* mb = load_sb_lds<FMT>(
                m_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            acc += sub32_dot_1<FMT>(mb, ib & 7, lut, xb + ib * 32);
        }
        acc = reduce16(acc);
        if (lane16 == 0) {
            const int idx = ps * 512 + row;
            out[idx] = gate_mul ? (siluf_(gate_mul[idx]) * acc) : acc;
        }
        return;
    }
    if (nb == 2) {
        const float* x0 = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
        const float* x1 = x + static_cast<std::size_t>(pair_tok[ps + 1]) * 2048;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const int off = ib * 32;
            const std::uint8_t* mb = load_sb_lds<FMT>(
                m_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            sub32_dot_2<FMT>(mb, ib & 7, lut, x0 + off, x1 + off, a0, a1);
        }
        a0 = reduce16(a0); a1 = reduce16(a1);
        if (lane16 == 0) {
            const int i0 = (ps + 0) * 512 + row;
            const int i1 = (ps + 1) * 512 + row;
            out[i0] = gate_mul ? (siluf_(gate_mul[i0]) * a0) : a0;
            out[i1] = gate_mul ? (siluf_(gate_mul[i1]) * a1) : a1;
        }
        return;
    }
    const float* x0 = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
    const float* x1 = x + static_cast<std::size_t>(pair_tok[ps + 1]) * 2048;
    const float* x2 = nb > 2 ? x + static_cast<std::size_t>(pair_tok[ps + 2]) * 2048 : x0;
    const float* x3 = nb > 3 ? x + static_cast<std::size_t>(pair_tok[ps + 3]) * 2048 : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int ib = iter * 16 + lane16;
        const int off = ib * 32;
        const std::uint8_t* mb =
            load_sb_lds<FMT>(m_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
        sub32_dot_4<FMT>(mb, ib & 7, lut, x0 + off, x1 + off, x2 + off, x3 + off, a0, a1, a2, a3);
    }
    a0 = reduce16(a0); a1 = reduce16(a1); a2 = reduce16(a2); a3 = reduce16(a3);
    if (lane16 == 0) {
        const int i0 = (ps + 0) * 512 + row;
        const int i1 = (ps + 1) * 512 + row;
        out[i0] = gate_mul ? (siluf_(gate_mul[i0]) * a0) : a0;
        out[i1] = gate_mul ? (siluf_(gate_mul[i1]) * a1) : a1;
        if (nb > 2) { const int i2 = (ps + 2) * 512 + row; out[i2] = gate_mul ? (siluf_(gate_mul[i2]) * a2) : a2; }
        if (nb > 3) { const int i3 = (ps + 3) * 512 + row; out[i3] = gate_mul ? (siluf_(gate_mul[i3]) * a3) : a3; }
    }
}

template <IqFmt FMT>
__global__ __launch_bounds__(256) void k_iq_down_tiles_dyn(IqTables tab, std::size_t down_off,
                                                             const IqPrefillTile* tiles,
                                                             const std::int32_t* d_num_tiles,
                                                             const float* exp_hid, float* exp_out) {
    if (static_cast<int>(blockIdx.y) >= *d_num_tiles) return;
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const IqPrefillTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t row_bytes = 2u * Tr::kBlkBytes;
    const std::uint8_t* blk = load_sb_lds<FMT>(
        tile.slot_ptr + down_off + static_cast<std::size_t>(row) * row_bytes +
            static_cast<std::size_t>(lane16 >> 3) * Tr::kBlkBytes,
        sm_sb[grp8], lane8);
    const int ib32 = lane16 & 7;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    if (nb == 1) {
        const float acc = reduce16(sub32_dot_1<FMT>(blk, ib32, lut, exp_hid + ps * 512 + lane16 * 32));
        if (lane16 == 0) exp_out[ps * 2048 + row] = acc;
        return;
    }
    if (nb == 2) {
        const int off = lane16 * 32;
        float a0 = 0.0f, a1 = 0.0f;
        sub32_dot_2<FMT>(blk, ib32, lut, exp_hid + ps * 512 + off, exp_hid + (ps + 1) * 512 + off, a0, a1);
        a0 = reduce16(a0); a1 = reduce16(a1);
        if (lane16 == 0) {
            exp_out[(ps + 0) * 2048 + row] = a0;
            exp_out[(ps + 1) * 2048 + row] = a1;
        }
        return;
    }
    const int off = lane16 * 32;
    const float* x0 = exp_hid + ps * 512 + off;
    const float* x1 = exp_hid + (ps + 1) * 512 + off;
    const float* x2 = nb > 2 ? exp_hid + (ps + 2) * 512 + off : x0;
    const float* x3 = nb > 3 ? exp_hid + (ps + 3) * 512 + off : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    sub32_dot_4<FMT>(blk, ib32, lut, x0, x1, x2, x3, a0, a1, a2, a3);
    a0 = reduce16(a0); a1 = reduce16(a1); a2 = reduce16(a2); a3 = reduce16(a3);
    if (lane16 == 0) {
        exp_out[(ps + 0) * 2048 + row] = a0;
        exp_out[(ps + 1) * 2048 + row] = a1;
        if (nb > 2) exp_out[(ps + 2) * 2048 + row] = a2;
        if (nb > 3) exp_out[(ps + 3) * 2048 + row] = a3;
    }
}

template <IqFmt FMT, int MAX_NB>
__global__ __launch_bounds__(256) void k_iq_gate_up_silu_tiles_dyn(IqTables tab, std::size_t up_off,
                                                                    const IqPrefillTile* tiles,
                                                                    const std::int32_t* d_num_tiles,
                                                                    const std::int32_t* pair_tok, const float* x,
                                                                    float* exp_hid) {
    if (static_cast<int>(blockIdx.y) >= *d_num_tiles) return;
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[32][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const IqPrefillTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const std::size_t row_bytes = 8u * Tr::kBlkBytes;
    const std::uint8_t* g_row = tile.slot_ptr + static_cast<std::size_t>(row) * row_bytes;
    const std::uint8_t* u_row = g_row + up_off;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    if (nb == 1) {
        const float* xb = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
        float ga = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const std::uint8_t* gb =
                load_sb_lds<FMT>(g_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            ga += sub32_dot_1<FMT>(gb, ib & 7, lut, xb + ib * 32);
        }
        ga = reduce16(ga);
        float ua = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const std::uint8_t* ub =
                load_sb_lds<FMT>(u_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            ua += sub32_dot_1<FMT>(ub, ib & 7, lut, xb + ib * 32);
        }
        ua = reduce16(ua);
        if (lane16 == 0) exp_hid[ps * 512 + row] = siluf_(ga) * ua;
        return;
    }
    if (MAX_NB <= 2 || nb == 2) {
        const float* x0 = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
        const float* x1 = x + static_cast<std::size_t>(pair_tok[ps + 1]) * 2048;
        float g0 = 0.0f, g1 = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const int off = ib * 32;
            const std::uint8_t* gb =
                load_sb_lds<FMT>(g_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            sub32_dot_2<FMT>(gb, ib & 7, lut, x0 + off, x1 + off, g0, g1);
        }
        g0 = reduce16(g0);
        g1 = reduce16(g1);
        float u0 = 0.0f, u1 = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const int off = ib * 32;
            const std::uint8_t* ub =
                load_sb_lds<FMT>(u_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            sub32_dot_2<FMT>(ub, ib & 7, lut, x0 + off, x1 + off, u0, u1);
        }
        u0 = reduce16(u0);
        u1 = reduce16(u1);
        if (lane16 == 0) {
            exp_hid[(ps + 0) * 512 + row] = siluf_(g0) * u0;
            exp_hid[(ps + 1) * 512 + row] = siluf_(g1) * u1;
        }
        return;
    }
    if constexpr (MAX_NB > 2) {
        const float* x0 = x + static_cast<std::size_t>(pair_tok[ps]) * 2048;
        const float* x1 = x + static_cast<std::size_t>(pair_tok[ps + 1]) * 2048;
        const float* x2 = nb > 2 ? x + static_cast<std::size_t>(pair_tok[ps + 2]) * 2048 : x0;
        const float* x3 = nb > 3 ? x + static_cast<std::size_t>(pair_tok[ps + 3]) * 2048 : x0;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const int off = ib * 32;
            const std::uint8_t* gb =
                load_sb_lds<FMT>(g_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            sub32_dot_4<FMT>(gb, ib & 7, lut, x0 + off, x1 + off, x2 + off, x3 + off, g0, g1, g2, g3);
        }
        g0 = reduce16(g0);
        g1 = reduce16(g1);
        g2 = reduce16(g2);
        g3 = reduce16(g3);
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int ib = iter * 16 + lane16;
            const int off = ib * 32;
            const std::uint8_t* ub =
                load_sb_lds<FMT>(u_row + static_cast<std::size_t>(ib >> 3) * Tr::kBlkBytes, sm_sb[grp8], lane8);
            sub32_dot_4<FMT>(ub, ib & 7, lut, x0 + off, x1 + off, x2 + off, x3 + off, u0, u1, u2, u3);
        }
        u0 = reduce16(u0);
        u1 = reduce16(u1);
        u2 = reduce16(u2);
        u3 = reduce16(u3);
        if (lane16 == 0) {
            exp_hid[(ps + 0) * 512 + row] = siluf_(g0) * u0;
            exp_hid[(ps + 1) * 512 + row] = siluf_(g1) * u1;
            if (nb > 2) exp_hid[(ps + 2) * 512 + row] = siluf_(g2) * u2;
            if (nb > 3) exp_hid[(ps + 3) * 512 + row] = siluf_(g3) * u3;
        }
    }
}

template <int N_TOK>
__device__ __forceinline__ void verify_add_tok(float (&acc)[N_TOK], int tok, float w, float v) {
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        if (tok == t) acc[t] = fmaf(w, v, acc[t]);
    }
}

template <IqFmt FMT, int N_TOK>
__global__ __launch_bounds__(128) void k_iq_down_accum_verify(IqTables tab, std::size_t down_off,
                                                               const IqPrefillTile* tiles,
                                                               const std::int32_t* d_num_tiles,
                                                               const std::int32_t* pair_tok, const float* pair_wts,
                                                               const float* exp_hid, float* routed_gpu) {
    using Tr = IqTraits<FMT>;
    __shared__ typename Tr::LdsStorage sm;
    __shared__ std::uint32_t sm_sb[16][Tr::kMaxWords];
    if constexpr (Tr::kUseLds) {
        Tr::load_lds(sm, tab);
        __syncthreads();
    }
    const auto* lut = Tr::ptr(sm, tab);
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int grp8 = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int sb = lane16 >> 3;
    const int ib32 = lane16 & 7;
    const std::size_t row_bytes = 2u * Tr::kBlkBytes;
    float acc[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) acc[t] = 0.0f;
    const int nt = *d_num_tiles;
    const int off = lane16 * 32;
    for (int ti = 0; ti < nt; ++ti) {
        const IqPrefillTile tile = tiles[ti];
        const std::uint8_t* blk = load_sb_lds<FMT>(
            tile.slot_ptr + down_off + static_cast<std::size_t>(row) * row_bytes +
                static_cast<std::size_t>(sb) * Tr::kBlkBytes,
            sm_sb[grp8], lane8);
        const int ps = tile.pair_start;
        const int nb = tile.nb;
        for (int b = 0; b < nb; ++b) {
            const float v = sub32_dot_1<FMT>(blk, ib32, lut, exp_hid + (ps + b) * 512 + off);
            verify_add_tok<N_TOK>(acc, pair_tok[ps + b], pair_wts[ps + b], v);
        }
    }
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) acc[t] = reduce16(acc[t]);
    if (lane16 == 0) {
#pragma unroll
        for (int t = 0; t < N_TOK; ++t) routed_gpu[static_cast<std::size_t>(t) * 2048 + row] = acc[t];
    }
}

} // namespace

hipError_t launch_moe_group_verify(const std::uint8_t* const* layer_ptrs, const std::int32_t* chosen,
                                   const float* wts, int tokens, IqPrefillTile* tiles, std::int32_t* num_tiles_out,
                                   std::int32_t* pair_tok, float* pair_wts, std::int32_t* tok_pairs, float* tok_wts,
                                   std::int32_t* tok_cnt, hipStream_t s) {
    if (tokens <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_moe_group_verify, dim3(1), dim3(64), 0, s, layer_ptrs, chosen, wts, tokens, tiles,
                       num_tiles_out, pair_tok, pair_wts, tok_pairs, tok_wts, tok_cnt);
    return hipGetLastError();
}

hipError_t launch_iq_gate_up_tiles_dyn(const IqTables& tab, IqFmt gate_fmt, IqFmt up_fmt, std::size_t up_off,
                                       const IqPrefillTile* tiles, const std::int32_t* d_num_tiles, int max_tiles,
                                       const std::int32_t* pair_tok, const float* x, float* exp_hid,
                                       float* exp_gate_tmp, hipStream_t s, int max_nb) {
    if (max_tiles <= 0) return hipSuccess;
    if (gate_fmt == up_fmt && max_nb > 0) {
        return dispatch_iq(gate_fmt, [&](auto tag) {
            constexpr IqFmt F = decltype(tag)::value;
            if (max_nb <= 2) {
                hipLaunchKernelGGL((k_iq_gate_up_silu_tiles_dyn<F, 2>), dim3(32, max_tiles), dim3(256), 0, s, tab,
                                   up_off, tiles, d_num_tiles, pair_tok, x, exp_hid);
            } else {
                hipLaunchKernelGGL((k_iq_gate_up_silu_tiles_dyn<F, 4>), dim3(32, max_tiles), dim3(256), 0, s, tab,
                                   up_off, tiles, d_num_tiles, pair_tok, x, exp_hid);
            }
            return hipGetLastError();
        });
    }
    const hipError_t e1 = dispatch_iq(gate_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_tiles_dyn<F>, dim3(32, max_tiles), dim3(256), 0, s, tab, 0, tiles,
                           d_num_tiles, pair_tok, x, nullptr, exp_gate_tmp);
        return hipGetLastError();
    });
    if (e1 != hipSuccess) return e1;
    return dispatch_iq(up_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_matvec_512_tiles_dyn<F>, dim3(32, max_tiles), dim3(256), 0, s, tab, up_off, tiles,
                           d_num_tiles, pair_tok, x, exp_gate_tmp, exp_hid);
        return hipGetLastError();
    });
}

hipError_t launch_iq_down_tiles_dyn(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                    const IqPrefillTile* tiles, const std::int32_t* d_num_tiles, int max_tiles,
                                    const float* exp_hid, float* exp_out, hipStream_t s) {
    if (max_tiles <= 0) return hipSuccess;
    return dispatch_iq(down_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        hipLaunchKernelGGL(k_iq_down_tiles_dyn<F>, dim3(128, max_tiles), dim3(256), 0, s, tab, down_off, tiles,
                           d_num_tiles, exp_hid, exp_out);
        return hipGetLastError();
    });
}

hipError_t launch_iq_down_accum_verify(const IqTables& tab, IqFmt down_fmt, std::size_t down_off,
                                       const IqPrefillTile* tiles, const std::int32_t* d_num_tiles,
                                       const std::int32_t* pair_tok, const float* pair_wts, const float* exp_hid,
                                       float* routed_gpu, int tokens, hipStream_t s) {
    if (tokens < 2 || tokens > 3) return hipErrorInvalidValue;
    return dispatch_iq(down_fmt, [&](auto tag) {
        constexpr IqFmt F = decltype(tag)::value;
        if (tokens == 2) {
            hipLaunchKernelGGL((k_iq_down_accum_verify<F, 2>), dim3(256, 1), dim3(128), 0, s, tab, down_off, tiles,
                               d_num_tiles, pair_tok, pair_wts, exp_hid, routed_gpu);
        } else {
            hipLaunchKernelGGL((k_iq_down_accum_verify<F, 3>), dim3(256, 1), dim3(128), 0, s, tab, down_off, tiles,
                               d_num_tiles, pair_tok, pair_wts, exp_hid, routed_gpu);
        }
        return hipGetLastError();
    });
}

} // namespace gfx900
