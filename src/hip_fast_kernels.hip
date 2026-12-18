#include "hip_fast_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Coalesced Wave64 (gfx900) GEMV kernels: 16 lanes per row iterate superblocks in lockstep so
// adjacent lanes read contiguous bytes of the same superblock with zero LDS or barriers.

namespace gfx900 {
namespace {

__constant__ std::int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float h2f(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void scale_min_k4_u32(int c, std::uint32_t sc0, std::uint32_t sc1,
                                               std::uint32_t sc2, int& s1, int& m1, int& s2, int& m2) {
    if (c < 2) {
        const int sh = c * 16;
        s1 = (sc0 >> sh) & 63;
        m1 = (sc1 >> sh) & 63;
        s2 = (sc0 >> (sh + 8)) & 63;
        m2 = (sc1 >> (sh + 8)) & 63;
    } else {
        const int sh = (c - 2) * 16;
        s1 = ((sc2 >> sh) & 0xF) | (((sc0 >> (sh + 6)) & 3) << 4);
        m1 = ((sc2 >> (sh + 4)) & 0xF) | (((sc1 >> (sh + 6)) & 3) << 4);
        s2 = ((sc2 >> (sh + 8)) & 0xF) | (((sc0 >> (sh + 14)) & 3) << 4);
        m2 = ((sc2 >> (sh + 12)) & 0xF) | (((sc1 >> (sh + 14)) & 3) << 4);
    }
}

// ---- Q6_K SoA (208-byte payload + uint16_t d): LPR=16 or 32 lanes/row ----
template <int NB, int LPR>
__global__ __launch_bounds__(256) void k_gemv_q6_k(const std::uint8_t* __restrict__ w,
                                                    const std::uint16_t* __restrict__ dh,
                                                    const float* __restrict__ x, int xs,
                                                    float* __restrict__ y, int ys, int nba, int rows, int nsb) {
    constexpr int rows_per_wave = 64 / LPR;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * 4 + wave) * rows_per_wave + lane / LPR;
    const int lane_in_row = lane & (LPR - 1);
    const int sb_start = (LPR == 32) ? (lane_in_row >> 4) : 0;
    const int sb_step = (LPR == 32) ? 2 : 1;
    const int sub = lane_in_row & 15;
    const int half_n = sub >> 3;
    const int l4 = sub & 7;
    const int is = l4 >> 2;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if constexpr (NB >= 2 && NB <= 4 && LPR == 16) {
        __shared__ float sx[NB][256];
        for (int sb = 0; sb < nsb; ++sb) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                sx[b][threadIdx.x] = x[static_cast<size_t>(b) * xs + sb * 256 + threadIdx.x];
            }
            __syncthreads();
            if (row < rows) {
                const size_t bi = static_cast<size_t>(row) * nsb + sb;
                const std::uint8_t* blk = w + bi * 208;
                const float d = h2f(dh[bi]);
                const std::uint32_t ql_lo = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + l4 * 4);
                const std::uint32_t ql_hi = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + 32 + l4 * 4);
                const std::uint32_t qh_w = *reinterpret_cast<const std::uint32_t*>(blk + 128 + 32 * half_n + l4 * 4);
                const std::uint32_t sc_lo = *reinterpret_cast<const std::uint32_t*>(blk + 192 + 8 * half_n);
                const std::uint32_t sc_hi = *reinterpret_cast<const std::uint32_t*>(blk + 196 + 8 * half_n);
                const int sh_is = is * 8;
                const float sc0 = static_cast<float>(static_cast<std::int8_t>((sc_lo >> sh_is) & 0xffu));
                const float sc2 = static_cast<float>(static_cast<std::int8_t>((sc_lo >> (sh_is + 16)) & 0xffu));
                const float sc4 = static_cast<float>(static_cast<std::int8_t>((sc_hi >> sh_is) & 0xffu));
                const float sc6 = static_cast<float>(static_cast<std::int8_t>((sc_hi >> (sh_is + 16)) & 0xffu));

                float q1[4], q2[4], q3[4], q4[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int qa = static_cast<int>((ql_lo >> (8 * e)) & 0xff);
                    const int qb = static_cast<int>((ql_hi >> (8 * e)) & 0xff);
                    const int hq = static_cast<int>((qh_w >> (8 * e)) & 0xff);
                    q1[e] = static_cast<float>(((qa & 0xF) | (((hq >> 0) & 3) << 4)) - 32);
                    q2[e] = static_cast<float>(((qb & 0xF) | (((hq >> 2) & 3) << 4)) - 32);
                    q3[e] = static_cast<float>(((qa >> 4) | (((hq >> 4) & 3) << 4)) - 32);
                    q4[e] = static_cast<float>(((qb >> 4) | (((hq >> 6) & 3) << 4)) - 32);
                }
                const int lx = half_n * 128 + l4 * 4;
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const float* xp = &sx[b][lx];
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 32);
                    const float4 x2 = *reinterpret_cast<const float4*>(xp + 64);
                    const float4 x3 = *reinterpret_cast<const float4*>(xp + 96);
                    const float s0 = q1[0] * x0.x + q1[1] * x0.y + q1[2] * x0.z + q1[3] * x0.w;
                    const float s2 = q2[0] * x1.x + q2[1] * x1.y + q2[2] * x1.z + q2[3] * x1.w;
                    const float s4 = q3[0] * x2.x + q3[1] * x2.y + q3[2] * x2.z + q3[3] * x2.w;
                    const float s6 = q4[0] * x3.x + q4[1] * x3.y + q4[2] * x3.z + q4[3] * x3.w;
                    acc[b] += d * (sc0 * s0 + sc2 * s2 + sc4 * s4 + sc6 * s6);
                }
            }
            __syncthreads();
        }
    } else if (row < rows) {
        for (int sb = sb_start; sb < nsb; sb += sb_step) {
            const size_t bi = static_cast<size_t>(row) * nsb + sb;
            const std::uint8_t* blk = w + bi * 208;
            const float d = h2f(dh[bi]);
            const std::uint32_t ql_lo = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + l4 * 4);
            const std::uint32_t ql_hi = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + 32 + l4 * 4);
            const std::uint32_t qh_w = *reinterpret_cast<const std::uint32_t*>(blk + 128 + 32 * half_n + l4 * 4);
            const std::uint32_t sc_lo = *reinterpret_cast<const std::uint32_t*>(blk + 192 + 8 * half_n);
            const std::uint32_t sc_hi = *reinterpret_cast<const std::uint32_t*>(blk + 196 + 8 * half_n);
            const int sh_is = is * 8;
            const float sc0 = static_cast<float>(static_cast<std::int8_t>((sc_lo >> sh_is) & 0xffu));
            const float sc2 = static_cast<float>(static_cast<std::int8_t>((sc_lo >> (sh_is + 16)) & 0xffu));
            const float sc4 = static_cast<float>(static_cast<std::int8_t>((sc_hi >> sh_is) & 0xffu));
            const float sc6 = static_cast<float>(static_cast<std::int8_t>((sc_hi >> (sh_is + 16)) & 0xffu));

            float q1[4], q2[4], q3[4], q4[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int qa = static_cast<int>((ql_lo >> (8 * e)) & 0xff);
                const int qb = static_cast<int>((ql_hi >> (8 * e)) & 0xff);
                const int hq = static_cast<int>((qh_w >> (8 * e)) & 0xff);
                q1[e] = static_cast<float>(((qa & 0xF) | (((hq >> 0) & 3) << 4)) - 32);
                q2[e] = static_cast<float>(((qb & 0xF) | (((hq >> 2) & 3) << 4)) - 32);
                q3[e] = static_cast<float>(((qa >> 4) | (((hq >> 4) & 3) << 4)) - 32);
                q4[e] = static_cast<float>(((qb >> 4) | (((hq >> 6) & 3) << 4)) - 32);
            }
            const int xbase = sb * 256 + half_n * 128 + l4 * 4;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB <= 4 || b < nba) {
                    const float* xp = x + static_cast<size_t>(b) * xs + xbase;
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 32);
                    const float4 x2 = *reinterpret_cast<const float4*>(xp + 64);
                    const float4 x3 = *reinterpret_cast<const float4*>(xp + 96);
                    const float s0 = q1[0] * x0.x + q1[1] * x0.y + q1[2] * x0.z + q1[3] * x0.w;
                    const float s2 = q2[0] * x1.x + q2[1] * x1.y + q2[2] * x1.z + q2[3] * x1.w;
                    const float s4 = q3[0] * x2.x + q3[1] * x2.y + q3[2] * x2.z + q3[3] * x2.w;
                    const float s6 = q4[0] * x3.x + q4[1] * x3.y + q4[2] * x3.z + q4[3] * x3.w;
                    acc[b] += d * (sc0 * s0 + sc2 * s2 + sc4 * s4 + sc6 * s6);
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, LPR);
    }
    if (lane_in_row == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB <= 4 || b < nba) y[static_cast<size_t>(b) * ys + row] = acc[b];
        }
    }
}

// ---- Q4_K (144 B/sb): LPR=16 or 32 lanes/row ----
template <int NB, int LPR>
__global__ __launch_bounds__(256) void k_gemv_q4_k(const std::uint8_t* __restrict__ w,
                                                    const float* __restrict__ x, int xs,
                                                    float* __restrict__ y, int ys, int nba, int rows, int nsb) {
    constexpr int rows_per_wave = 64 / LPR;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * 4 + wave) * rows_per_wave + lane / LPR;
    const int lane_in_row = lane & (LPR - 1);
    const int sb_start = (LPR == 32) ? (lane_in_row >> 4) : 0;
    const int sb_step = (LPR == 32) ? 2 : 1;
    const int sub = lane_in_row & 15;
    const int c = sub >> 2;
    const int q2 = sub & 3;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if constexpr (NB >= 2 && NB <= 4 && LPR == 16) {
        __shared__ float sx[NB][256];
        for (int sb = 0; sb < nsb; ++sb) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                sx[b][threadIdx.x] = x[static_cast<size_t>(b) * xs + sb * 256 + threadIdx.x];
            }
            __syncthreads();
            if (row < rows) {
                const std::uint8_t* blk = w + (static_cast<size_t>(row) * nsb + sb) * 144;
                const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
                const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
                const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
                const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
                const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
                int s1, m1, s2, m2;
                scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
                const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                const uint2 qw = *reinterpret_cast<const uint2*>(blk + 16 + c * 32 + q2 * 8);
                const std::uint32_t wv[2] = {qw.x, qw.y};
                float lo_w[8], hi_w[8];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const std::uint32_t word = wv[p];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        lo_w[p * 4 + e] = static_cast<float>((word >> (8 * e)) & 0xF);
                        hi_w[p * 4 + e] = static_cast<float>((word >> (8 * e + 4)) & 0xF);
                    }
                }
                const int lx = c * 64 + q2 * 8;
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const float* xp = &sx[b][lx];
                    const float4 xa0 = *reinterpret_cast<const float4*>(xp);
                    const float4 xa1 = *reinterpret_cast<const float4*>(xp + 4);
                    const float4 xb0 = *reinterpret_cast<const float4*>(xp + 32);
                    const float4 xb1 = *reinterpret_cast<const float4*>(xp + 36);
                    const float sl = lo_w[0] * xa0.x + lo_w[1] * xa0.y + lo_w[2] * xa0.z + lo_w[3] * xa0.w +
                                     lo_w[4] * xa1.x + lo_w[5] * xa1.y + lo_w[6] * xa1.z + lo_w[7] * xa1.w;
                    const float sh = hi_w[0] * xb0.x + hi_w[1] * xb0.y + hi_w[2] * xb0.z + hi_w[3] * xb0.w +
                                     hi_w[4] * xb1.x + hi_w[5] * xb1.y + hi_w[6] * xb1.z + hi_w[7] * xb1.w;
                    const float xl = xa0.x + xa0.y + xa0.z + xa0.w + xa1.x + xa1.y + xa1.z + xa1.w;
                    const float xh = xb0.x + xb0.y + xb0.z + xb0.w + xb1.x + xb1.y + xb1.z + xb1.w;
                    acc[b] += d1 * sl - mm1 * xl + d2 * sh - mm2 * xh;
                }
            }
            __syncthreads();
        }
    } else if (row < rows) {
        for (int sb = sb_start; sb < nsb; sb += sb_step) {
            const std::uint8_t* blk = w + (static_cast<size_t>(row) * nsb + sb) * 144;
            const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
            const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
            const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
            const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
            const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
            int s1, m1, s2, m2;
            scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
            const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
            const uint2 qw = *reinterpret_cast<const uint2*>(blk + 16 + c * 32 + q2 * 8);
            const std::uint32_t wv[2] = {qw.x, qw.y};
            const int xbase = sb * 256 + c * 64 + q2 * 8;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB <= 4 || b < nba) {
                    const float* xp = x + static_cast<size_t>(b) * xs + xbase;
                    float sl = 0.f, sh = 0.f, xl = 0.f, xh = 0.f;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const float4 xa = *reinterpret_cast<const float4*>(xp + p * 4);
                        const float4 xb = *reinterpret_cast<const float4*>(xp + 32 + p * 4);
                        const std::uint32_t word = wv[p];
                        sl += static_cast<float>((word >> 0) & 0xF) * xa.x +
                              static_cast<float>((word >> 8) & 0xF) * xa.y +
                              static_cast<float>((word >> 16) & 0xF) * xa.z +
                              static_cast<float>((word >> 24) & 0xF) * xa.w;
                        sh += static_cast<float>((word >> 4) & 0xF) * xb.x +
                              static_cast<float>((word >> 12) & 0xF) * xb.y +
                              static_cast<float>((word >> 20) & 0xF) * xb.z +
                              static_cast<float>((word >> 28) & 0xF) * xb.w;
                        xl += xa.x + xa.y + xa.z + xa.w;
                        xh += xb.x + xb.y + xb.z + xb.w;
                    }
                    acc[b] += d1 * sl - mm1 * xl + d2 * sh - mm2 * xh;
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, LPR);
    }
    if (lane_in_row == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB <= 4 || b < nba) y[static_cast<size_t>(b) * ys + row] = acc[b];
        }
    }
}

// ---- Q5_K (176 B/sb): LPR=16 or 32 lanes/row ----
template <int NB, int LPR>
__global__ __launch_bounds__(256) void k_gemv_q5_k(const std::uint8_t* __restrict__ w,
                                                    const float* __restrict__ x, int xs,
                                                    float* __restrict__ y, int ys, int nba, int rows, int nsb) {
    constexpr int rows_per_wave = 64 / LPR;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * 4 + wave) * rows_per_wave + lane / LPR;
    const int lane_in_row = lane & (LPR - 1);
    const int sb_start = (LPR == 32) ? (lane_in_row >> 4) : 0;
    const int sb_step = (LPR == 32) ? 2 : 1;
    const int sub = lane_in_row & 15;
    const int c = sub >> 2;
    const int q2 = sub & 3;
    const int sh_lo = 2 * c, sh_hi = 2 * c + 1;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if constexpr (NB >= 2 && NB <= 4 && LPR == 16) {
        __shared__ float sx[NB][256];
        for (int sb = 0; sb < nsb; ++sb) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                sx[b][threadIdx.x] = x[static_cast<size_t>(b) * xs + sb * 256 + threadIdx.x];
            }
            __syncthreads();
            if (row < rows) {
                const std::uint8_t* blk = w + (static_cast<size_t>(row) * nsb + sb) * 176;
                const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
                const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
                const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
                const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
                const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
                int s1, m1, s2, m2;
                scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
                const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                const uint2 qw = *reinterpret_cast<const uint2*>(blk + 48 + c * 32 + q2 * 8);
                const uint2 hw = *reinterpret_cast<const uint2*>(blk + 16 + q2 * 8);
                const std::uint32_t wv[2] = {qw.x, qw.y};
                const std::uint32_t hv[2] = {hw.x, hw.y};
                float lo_w[8], hi_w[8];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const std::uint32_t word = wv[p];
                    const std::uint32_t hword = hv[p];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int qbyte = static_cast<int>((word >> (8 * e)) & 0xff);
                        const int hbyte = static_cast<int>((hword >> (8 * e)) & 0xff);
                        lo_w[p * 4 + e] = static_cast<float>((qbyte & 0xF) + (((hbyte >> sh_lo) & 1) << 4));
                        hi_w[p * 4 + e] = static_cast<float>((qbyte >> 4) + (((hbyte >> sh_hi) & 1) << 4));
                    }
                }
                const int lx = c * 64 + q2 * 8;
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const float* xp = &sx[b][lx];
                    const float4 xa0 = *reinterpret_cast<const float4*>(xp);
                    const float4 xa1 = *reinterpret_cast<const float4*>(xp + 4);
                    const float4 xb0 = *reinterpret_cast<const float4*>(xp + 32);
                    const float4 xb1 = *reinterpret_cast<const float4*>(xp + 36);
                    const float sl = lo_w[0] * xa0.x + lo_w[1] * xa0.y + lo_w[2] * xa0.z + lo_w[3] * xa0.w +
                                     lo_w[4] * xa1.x + lo_w[5] * xa1.y + lo_w[6] * xa1.z + lo_w[7] * xa1.w;
                    const float sh = hi_w[0] * xb0.x + hi_w[1] * xb0.y + hi_w[2] * xb0.z + hi_w[3] * xb0.w +
                                     hi_w[4] * xb1.x + hi_w[5] * xb1.y + hi_w[6] * xb1.z + hi_w[7] * xb1.w;
                    const float xl = xa0.x + xa0.y + xa0.z + xa0.w + xa1.x + xa1.y + xa1.z + xa1.w;
                    const float xh = xb0.x + xb0.y + xb0.z + xb0.w + xb1.x + xb1.y + xb1.z + xb1.w;
                    acc[b] += d1 * sl - mm1 * xl + d2 * sh - mm2 * xh;
                }
            }
            __syncthreads();
        }
    } else if (row < rows) {
        for (int sb = sb_start; sb < nsb; sb += sb_step) {
            const std::uint8_t* blk = w + (static_cast<size_t>(row) * nsb + sb) * 176;
            const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
            const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
            const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
            const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
            const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
            int s1, m1, s2, m2;
            scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
            const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
            const uint2 qw = *reinterpret_cast<const uint2*>(blk + 48 + c * 32 + q2 * 8);
            const uint2 hw = *reinterpret_cast<const uint2*>(blk + 16 + q2 * 8);
            const std::uint32_t wv[2] = {qw.x, qw.y};
            const std::uint32_t hv[2] = {hw.x, hw.y};
            const int xbase = sb * 256 + c * 64 + q2 * 8;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB <= 4 || b < nba) {
                    const float* xp = x + static_cast<size_t>(b) * xs + xbase;
                    float sl = 0.f, sh = 0.f, xl = 0.f, xh = 0.f;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const float4 xa = *reinterpret_cast<const float4*>(xp + p * 4);
                        const float4 xb = *reinterpret_cast<const float4*>(xp + 32 + p * 4);
                        const float xav[4] = {xa.x, xa.y, xa.z, xa.w};
                        const float xbv[4] = {xb.x, xb.y, xb.z, xb.w};
                        const std::uint32_t word = wv[p];
                        const std::uint32_t hword = hv[p];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int qbyte = static_cast<int>((word >> (8 * e)) & 0xff);
                            const int hbyte = static_cast<int>((hword >> (8 * e)) & 0xff);
                            const int lo = (qbyte & 0xF) + (((hbyte >> sh_lo) & 1) << 4);
                            const int hi = (qbyte >> 4) + (((hbyte >> sh_hi) & 1) << 4);
                            sl += static_cast<float>(lo) * xav[e];
                            sh += static_cast<float>(hi) * xbv[e];
                        }
                        xl += xa.x + xa.y + xa.z + xa.w;
                        xh += xb.x + xb.y + xb.z + xb.w;
                    }
                    acc[b] += d1 * sl - mm1 * xl + d2 * sh - mm2 * xh;
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, LPR);
    }
    if (lane_in_row == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB <= 4 || b < nba) y[static_cast<size_t>(b) * ys + row] = acc[b];
        }
    }
}

// ---- IQ4_XS (136 B/sb, 8-byte aligned): LPR=16 or 32 lanes/row ----
template <int NB, int LPR>
__global__ __launch_bounds__(256) void k_gemv_iq4_xs(const std::uint8_t* __restrict__ w,
                                                      const float* __restrict__ x, int xs,
                                                      float* __restrict__ y, int ys, int nba, int rows, int nsb) {
    __shared__ std::int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = kv_iq4nl[threadIdx.x];
    __syncthreads();
    constexpr int rows_per_wave = 64 / LPR;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * 4 + wave) * rows_per_wave + lane / LPR;
    const int lane_in_row = lane & (LPR - 1);
    const int sb_start = (LPR == 32) ? (lane_in_row >> 4) : 0;
    const int sb_step = (LPR == 32) ? 2 : 1;
    const int sub = lane_in_row & 15;
    const int ib = sub >> 1;
    const int hq = sub & 1;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if constexpr (NB >= 2 && NB <= 4 && LPR == 16) {
        __shared__ float sx[NB][256];
        for (int sb = 0; sb < nsb; ++sb) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                sx[b][threadIdx.x] = x[static_cast<size_t>(b) * xs + sb * 256 + threadIdx.x];
            }
            __syncthreads();
            if (row < rows) {
                const std::uint8_t* blk = w + (static_cast<size_t>(row) * nsb + sb) * 136;
                const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
                const int scales_h = *reinterpret_cast<const std::uint16_t*>(blk + 2);
                const int sl = blk[4 + (ib >> 1)];
                const int ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const uint2 qw = *reinterpret_cast<const uint2*>(blk + 8 + ib * 16 + hq * 8);
                const std::uint32_t wv[2] = {qw.x, qw.y};
                float lo[8], hi[8];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const std::uint32_t word = wv[p];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int qb = static_cast<int>((word >> (8 * e)) & 0xff);
                        lo[p * 4 + e] = static_cast<float>(s_lut[qb & 0xf]);
                        hi[p * 4 + e] = static_cast<float>(s_lut[qb >> 4]);
                    }
                }
                const int lx = ib * 32 + hq * 8;
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const float* xp = &sx[b][lx];
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    const float4 y0 = *reinterpret_cast<const float4*>(xp + 16);
                    const float4 y1 = *reinterpret_cast<const float4*>(xp + 20);
                    float s = lo[0] * x0.x + lo[1] * x0.y + lo[2] * x0.z + lo[3] * x0.w +
                              lo[4] * x1.x + lo[5] * x1.y + lo[6] * x1.z + lo[7] * x1.w +
                              hi[0] * y0.x + hi[1] * y0.y + hi[2] * y0.z + hi[3] * y0.w +
                              hi[4] * y1.x + hi[5] * y1.y + hi[6] * y1.z + hi[7] * y1.w;
                    acc[b] += dl * s;
                }
            }
            __syncthreads();
        }
    } else if (row < rows) {
        for (int sb = sb_start; sb < nsb; sb += sb_step) {
            const std::uint8_t* blk = w + (static_cast<size_t>(row) * nsb + sb) * 136;
            const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
            const int scales_h = *reinterpret_cast<const std::uint16_t*>(blk + 2);
            const int sl = blk[4 + (ib >> 1)];
            const int ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint2 qw = *reinterpret_cast<const uint2*>(blk + 8 + ib * 16 + hq * 8);
            const std::uint32_t wv[2] = {qw.x, qw.y};
            float lo[8], hi[8];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const std::uint32_t word = wv[p];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int qb = static_cast<int>((word >> (8 * e)) & 0xff);
                    lo[p * 4 + e] = static_cast<float>(s_lut[qb & 0xf]);
                    hi[p * 4 + e] = static_cast<float>(s_lut[qb >> 4]);
                }
            }
            const int xbase = sb * 256 + ib * 32 + hq * 8;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB <= 4 || b < nba) {
                    const float* xp = x + static_cast<size_t>(b) * xs + xbase;
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    const float4 y0 = *reinterpret_cast<const float4*>(xp + 16);
                    const float4 y1 = *reinterpret_cast<const float4*>(xp + 20);
                    float s = lo[0] * x0.x + lo[1] * x0.y + lo[2] * x0.z + lo[3] * x0.w +
                              lo[4] * x1.x + lo[5] * x1.y + lo[6] * x1.z + lo[7] * x1.w +
                              hi[0] * y0.x + hi[1] * y0.y + hi[2] * y0.z + hi[3] * y0.w +
                              hi[4] * y1.x + hi[5] * y1.y + hi[6] * y1.z + hi[7] * y1.w;
                    acc[b] += dl * s;
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, LPR);
    }
    if (lane_in_row == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB <= 4 || b < nba) y[static_cast<size_t>(b) * ys + row] = acc[b];
        }
    }
}

// ---- Q8_0 SoA (qs: int8[rows*width], sc: half[rows*width/32]): LPR lanes/row, WAVES waves/block ----
template <int NB, int LPR, int WAVES = 4>
__global__ __launch_bounds__(WAVES * 64) void k_gemv_q8_0(const std::int8_t* __restrict__ qs,
                                                            const std::uint16_t* __restrict__ sc,
                                                            const float* __restrict__ x, int xs,
                                                            float* __restrict__ y, int ys, int nba, int rows,
                                                            int width) {
    constexpr int rows_per_wave = 64 / LPR;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * WAVES + wave) * rows_per_wave + lane / LPR;
    const int sub = lane % LPR;
    const int units = width >> 4;
    const int nblk = width >> 5;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if (row < rows) {
        const std::int8_t* rp = qs + static_cast<size_t>(row) * width;
        const std::uint16_t* sp = sc + static_cast<size_t>(row) * nblk;
        for (int u = sub; u < units; u += LPR) {
            const uint4 wv = *reinterpret_cast<const uint4*>(rp + u * 16);
            const float d = h2f(sp[u >> 1]);
            const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            float wf[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t word = words[i];
                wf[i * 4 + 0] = static_cast<float>(static_cast<std::int8_t>(word & 0xff));
                wf[i * 4 + 1] = static_cast<float>(static_cast<std::int8_t>((word >> 8) & 0xff));
                wf[i * 4 + 2] = static_cast<float>(static_cast<std::int8_t>((word >> 16) & 0xff));
                wf[i * 4 + 3] = static_cast<float>(static_cast<std::int8_t>(word >> 24));
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB <= 4 || b < nba) {
                    const float* xp = x + static_cast<size_t>(b) * xs + u * 16;
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 xv = *reinterpret_cast<const float4*>(xp + i * 4);
                        s += wf[i * 4 + 0] * xv.x + wf[i * 4 + 1] * xv.y + wf[i * 4 + 2] * xv.z +
                             wf[i * 4 + 3] * xv.w;
                    }
                    acc[b] += d * s;
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, LPR);
    }
    if (sub == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB <= 4 || b < nba) y[static_cast<size_t>(b) * ys + row] = acc[b];
        }
    }
}

template <int NB>
__global__ __launch_bounds__(256) void k_gemv_q8_0_lds_small(const std::int8_t* __restrict__ qs,
                                                               const std::uint16_t* __restrict__ sc,
                                                               const float* __restrict__ x, int xs,
                                                               float* __restrict__ y, int ys, int rows, int width) {
    __shared__ float sx[NB][256];
    if (static_cast<int>(threadIdx.x) < width) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            sx[b][threadIdx.x] = x[static_cast<size_t>(b) * xs + threadIdx.x];
        }
    }
    __syncthreads();
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * 4 + wave) * 8 + (lane >> 3);
    const int sub = lane & 7;
    const int units = width >> 4;
    const int nblk = width >> 5;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    if (row < rows) {
        const std::int8_t* rp = qs + static_cast<size_t>(row) * width;
        const std::uint16_t* sp = sc + static_cast<size_t>(row) * nblk;
        for (int u = sub; u < units; u += 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(rp + u * 16);
            const float d = h2f(sp[u >> 1]);
            const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            float wf[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t word = words[i];
                wf[i * 4 + 0] = static_cast<float>(static_cast<std::int8_t>(word & 0xff));
                wf[i * 4 + 1] = static_cast<float>(static_cast<std::int8_t>((word >> 8) & 0xff));
                wf[i * 4 + 2] = static_cast<float>(static_cast<std::int8_t>((word >> 16) & 0xff));
                wf[i * 4 + 3] = static_cast<float>(static_cast<std::int8_t>(word >> 24));
            }
            const int lx = u * 16;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const float* xp = &sx[b][lx];
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = *reinterpret_cast<const float4*>(xp + i * 4);
                    s += wf[i * 4 + 0] * xv.x + wf[i * 4 + 1] * xv.y + wf[i * 4 + 2] * xv.z +
                         wf[i * 4 + 3] * xv.w;
                }
                acc[b] += d * s;
            }
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, 8);
    }
    if (sub == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) y[static_cast<size_t>(b) * ys + row] = acc[b];
    }
}

template <int NB>
__global__ __launch_bounds__(256) void k_gemv_q8_0_lds_wide(const std::int8_t* __restrict__ qs,
                                                              const std::uint16_t* __restrict__ sc,
                                                              const float* __restrict__ x, int xs,
                                                              float* __restrict__ y, int ys, int rows, int width) {
    __shared__ float sx[NB][1024];
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wave;
    const int sub = lane;
    const int nblk = width >> 5;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int base_k = 0; base_k < width; base_k += 1024) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            reinterpret_cast<float4*>(sx[b])[threadIdx.x] =
                reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * xs + base_k)[threadIdx.x];
        }
        __syncthreads();
        if (row < rows) {
            const int u = (base_k >> 4) + sub;
            const std::int8_t* rp = qs + static_cast<size_t>(row) * width;
            const std::uint16_t* sp = sc + static_cast<size_t>(row) * nblk;
            const uint4 wv = *reinterpret_cast<const uint4*>(rp + u * 16);
            const float d = h2f(sp[u >> 1]);
            const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            float wf[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t word = words[i];
                wf[i * 4 + 0] = static_cast<float>(static_cast<std::int8_t>(word & 0xff));
                wf[i * 4 + 1] = static_cast<float>(static_cast<std::int8_t>((word >> 8) & 0xff));
                wf[i * 4 + 2] = static_cast<float>(static_cast<std::int8_t>((word >> 16) & 0xff));
                wf[i * 4 + 3] = static_cast<float>(static_cast<std::int8_t>(word >> 24));
            }
            const int lx = sub * 16;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const float* xp = &sx[b][lx];
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = *reinterpret_cast<const float4*>(xp + i * 4);
                    s += wf[i * 4 + 0] * xv.x + wf[i * 4 + 1] * xv.y + wf[i * 4 + 2] * xv.z +
                         wf[i * 4 + 3] * xv.w;
                }
                acc[b] += d * s;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, 64);
    }
    if (sub == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) y[static_cast<size_t>(b) * ys + row] = acc[b];
    }
}

// ---- BF16 (8 vals / 16 B per unit) ----
template <int NB, int LPR>
__global__ __launch_bounds__(256) void k_gemv_bf16(const std::uint16_t* __restrict__ w,
                                                    const float* __restrict__ x, int xs,
                                                    float* __restrict__ y, int ys, int nba, int rows, int width) {
    constexpr int rows_per_wave = 64 / LPR;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * 4 + wave) * rows_per_wave + lane / LPR;
    const int sub = lane % LPR;
    const int units = width >> 3;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if (row < rows) {
        const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * width);
        for (int u = sub; u < units; u += LPR) {
            const uint4 wv = wp[u];
            const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2 * i] = __uint_as_float(words[i] << 16);
                wf[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB <= 4 || b < nba) {
                    const float* xp = x + static_cast<size_t>(b) * xs + u * 8;
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    acc[b] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w +
                              wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, LPR);
    }
    if (sub == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB <= 4 || b < nba) y[static_cast<size_t>(b) * ys + row] = acc[b];
        }
    }
}

// ---- F32 (4 vals / 16 B per unit) ----
template <int NB, int LPR>
__global__ __launch_bounds__(256) void k_gemv_f32(const float* __restrict__ w,
                                                   const float* __restrict__ x, int xs,
                                                   float* __restrict__ y, int ys, int nba, int rows, int width) {
    constexpr int rows_per_wave = 64 / LPR;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int row = (blockIdx.x * 4 + wave) * rows_per_wave + lane / LPR;
    const int sub = lane % LPR;
    const int units = width >> 2;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if (row < rows) {
        const float4* wp = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * width);
        for (int u = sub; u < units; u += LPR) {
            const float4 wv = wp[u];
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB <= 4 || b < nba) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * xs + u * 4);
                    acc[b] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += __shfl_down(acc[b], off, LPR);
    }
    if (sub == 0 && row < rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB <= 4 || b < nba) y[static_cast<size_t>(b) * ys + row] = acc[b];
        }
    }
}

template <int LPR, int WAVES = 4, class LaunchFn>
hipError_t dispatch_lpr(int nb, int rows, LaunchFn&& fn) {
    constexpr int rpb = WAVES * (64 / LPR);
    const int blocks = (rows + rpb - 1) / rpb;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int nba = nb - b0 < 8 ? nb - b0 : 8;
        const hipError_t e = fn(blocks, b0, nba);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

} // namespace

hipError_t launch_gemv(const WeightView& w, const float* x, std::size_t x_stride, float* y, std::size_t y_stride,
                       int nb, std::size_t width, std::size_t rows, hipStream_t s) {
    if (nb <= 0 || rows == 0 || width == 0 || (x_stride & 3) != 0) return hipErrorInvalidValue;
    const int wi = static_cast<int>(width);
    const int ri = static_cast<int>(rows);
    const int xsi = static_cast<int>(x_stride);
    const int ysi = static_cast<int>(y_stride);

    switch (w.fmt) {
    case WFmt::Q6_K: {
        if (width % 256) return hipErrorInvalidValue;
        const int nsb = wi / 256;
        const auto* wp = static_cast<const std::uint8_t*>(w.data);
        const auto* dh = static_cast<const std::uint16_t*>(w.aux);
        auto run_q6 = [&]<int LPR>() {
            return dispatch_lpr<LPR>(nb, ri, [&](int blocks, int b0, int nba) {
                const float* xb = x + static_cast<size_t>(b0) * x_stride;
                float* yb = y + static_cast<size_t>(b0) * y_stride;
                switch (nba) {
                case 1: hipLaunchKernelGGL((k_gemv_q6_k<1, LPR>), dim3(blocks), dim3(256), 0, s, wp, dh, xb, xsi, yb, ysi, 1, ri, nsb); break;
                case 2: hipLaunchKernelGGL((k_gemv_q6_k<2, LPR>), dim3(blocks), dim3(256), 0, s, wp, dh, xb, xsi, yb, ysi, 2, ri, nsb); break;
                case 3: hipLaunchKernelGGL((k_gemv_q6_k<3, LPR>), dim3(blocks), dim3(256), 0, s, wp, dh, xb, xsi, yb, ysi, 3, ri, nsb); break;
                case 4: hipLaunchKernelGGL((k_gemv_q6_k<4, LPR>), dim3(blocks), dim3(256), 0, s, wp, dh, xb, xsi, yb, ysi, 4, ri, nsb); break;
                default: hipLaunchKernelGGL((k_gemv_q6_k<8, LPR>), dim3(blocks), dim3(256), 0, s, wp, dh, xb, xsi, yb, ysi, nba, ri, nsb); break;
                }
                return hipGetLastError();
            });
        };
        if (nb == 1 && ri <= 2048 && nsb >= 8) return run_q6.template operator()<32>();
        return run_q6.template operator()<16>();
    }
    case WFmt::Q4_K: {
        if (width % 256) return hipErrorInvalidValue;
        const int nsb = wi / 256;
        const auto* wp = static_cast<const std::uint8_t*>(w.data);
        auto run_q4 = [&]<int LPR>() {
            return dispatch_lpr<LPR>(nb, ri, [&](int blocks, int b0, int nba) {
                const float* xb = x + static_cast<size_t>(b0) * x_stride;
                float* yb = y + static_cast<size_t>(b0) * y_stride;
                switch (nba) {
                case 1: hipLaunchKernelGGL((k_gemv_q4_k<1, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 1, ri, nsb); break;
                case 2: hipLaunchKernelGGL((k_gemv_q4_k<2, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 2, ri, nsb); break;
                case 3: hipLaunchKernelGGL((k_gemv_q4_k<3, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 3, ri, nsb); break;
                case 4: hipLaunchKernelGGL((k_gemv_q4_k<4, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 4, ri, nsb); break;
                default: hipLaunchKernelGGL((k_gemv_q4_k<8, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, nba, ri, nsb); break;
                }
                return hipGetLastError();
            });
        };
        if (nb == 1 && ri <= 2048 && nsb >= 8) return run_q4.template operator()<32>();
        return run_q4.template operator()<16>();
    }
    case WFmt::Q5_K: {
        if (width % 256) return hipErrorInvalidValue;
        const int nsb = wi / 256;
        const auto* wp = static_cast<const std::uint8_t*>(w.data);
        auto run_q5 = [&]<int LPR>() {
            return dispatch_lpr<LPR>(nb, ri, [&](int blocks, int b0, int nba) {
                const float* xb = x + static_cast<size_t>(b0) * x_stride;
                float* yb = y + static_cast<size_t>(b0) * y_stride;
                switch (nba) {
                case 1: hipLaunchKernelGGL((k_gemv_q5_k<1, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 1, ri, nsb); break;
                case 2: hipLaunchKernelGGL((k_gemv_q5_k<2, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 2, ri, nsb); break;
                case 3: hipLaunchKernelGGL((k_gemv_q5_k<3, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 3, ri, nsb); break;
                case 4: hipLaunchKernelGGL((k_gemv_q5_k<4, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 4, ri, nsb); break;
                default: hipLaunchKernelGGL((k_gemv_q5_k<8, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, nba, ri, nsb); break;
                }
                return hipGetLastError();
            });
        };
        if (nb == 1 && ri <= 2048 && nsb >= 8) return run_q5.template operator()<32>();
        return run_q5.template operator()<16>();
    }
    case WFmt::IQ4_XS: {
        if (width % 256) return hipErrorInvalidValue;
        const int nsb = wi / 256;
        const auto* wp = static_cast<const std::uint8_t*>(w.data);
        auto run_iq4 = [&]<int LPR>() {
            return dispatch_lpr<LPR>(nb, ri, [&](int blocks, int b0, int nba) {
                const float* xb = x + static_cast<size_t>(b0) * x_stride;
                float* yb = y + static_cast<size_t>(b0) * y_stride;
                switch (nba) {
                case 1: hipLaunchKernelGGL((k_gemv_iq4_xs<1, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 1, ri, nsb); break;
                case 2: hipLaunchKernelGGL((k_gemv_iq4_xs<2, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 2, ri, nsb); break;
                case 3: hipLaunchKernelGGL((k_gemv_iq4_xs<3, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 3, ri, nsb); break;
                case 4: hipLaunchKernelGGL((k_gemv_iq4_xs<4, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 4, ri, nsb); break;
                default: hipLaunchKernelGGL((k_gemv_iq4_xs<8, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, nba, ri, nsb); break;
                }
                return hipGetLastError();
            });
        };
        if (nb == 1 && ri <= 2048 && nsb >= 8) return run_iq4.template operator()<32>();
        return run_iq4.template operator()<16>();
    }
    case WFmt::Q8_0: {
        if (width % 32) return hipErrorInvalidValue;
        const auto* qs = static_cast<const std::int8_t*>(w.data);
        const auto* sc = static_cast<const std::uint16_t*>(w.aux);
        if (wi <= 256 && nb <= 4) {
            const int blocks = (ri + 31) / 32;
            switch (nb) {
            case 1: hipLaunchKernelGGL((k_gemv_q8_0_lds_small<1>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            case 2: hipLaunchKernelGGL((k_gemv_q8_0_lds_small<2>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            case 3: hipLaunchKernelGGL((k_gemv_q8_0_lds_small<3>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            case 4: hipLaunchKernelGGL((k_gemv_q8_0_lds_small<4>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            }
            return hipGetLastError();
        }
        if (wi >= 2048 && (wi % 1024) == 0 && ri <= 1024 && nb <= 4) {
            const int blocks = (ri + 3) / 4;
            switch (nb) {
            case 1: hipLaunchKernelGGL((k_gemv_q8_0_lds_wide<1>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            case 2: hipLaunchKernelGGL((k_gemv_q8_0_lds_wide<2>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            case 3: hipLaunchKernelGGL((k_gemv_q8_0_lds_wide<3>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            case 4: hipLaunchKernelGGL((k_gemv_q8_0_lds_wide<4>), dim3(blocks), dim3(256), 0, s, qs, sc, x, xsi, y, ysi, ri, wi); break;
            }
            return hipGetLastError();
        }
        auto run_q8 = [&]<int LPR, int WAVES>() {
            return dispatch_lpr<LPR, WAVES>(nb, ri, [&](int blocks, int b0, int nba) {
                const float* xb = x + static_cast<size_t>(b0) * x_stride;
                float* yb = y + static_cast<size_t>(b0) * y_stride;
                switch (nba) {
                case 1: hipLaunchKernelGGL((k_gemv_q8_0<1, LPR, WAVES>), dim3(blocks), dim3(WAVES * 64), 0, s, qs, sc, xb, xsi, yb, ysi, 1, ri, wi); break;
                case 2: hipLaunchKernelGGL((k_gemv_q8_0<2, LPR, WAVES>), dim3(blocks), dim3(WAVES * 64), 0, s, qs, sc, xb, xsi, yb, ysi, 2, ri, wi); break;
                case 3: hipLaunchKernelGGL((k_gemv_q8_0<3, LPR, WAVES>), dim3(blocks), dim3(WAVES * 64), 0, s, qs, sc, xb, xsi, yb, ysi, 3, ri, wi); break;
                case 4: hipLaunchKernelGGL((k_gemv_q8_0<4, LPR, WAVES>), dim3(blocks), dim3(WAVES * 64), 0, s, qs, sc, xb, xsi, yb, ysi, 4, ri, wi); break;
                default: hipLaunchKernelGGL((k_gemv_q8_0<8, LPR, WAVES>), dim3(blocks), dim3(WAVES * 64), 0, s, qs, sc, xb, xsi, yb, ysi, nba, ri, wi); break;
                }
                return hipGetLastError();
            });
        };
        if (wi == 512 && ri >= 1024) return run_q8.template operator()<32, 4>();
        if (wi <= 512) return run_q8.template operator()<8, 4>();
        if (wi >= 4096 && ri <= 512) return run_q8.template operator()<64, 1>();
        if (wi == 2048 && ri <= 1024) return run_q8.template operator()<64, 2>();
        if (ri >= 1024) return run_q8.template operator()<32, 4>();
        return run_q8.template operator()<64, 4>();
    }
    case WFmt::BF16: {
        if (width % 8) return hipErrorInvalidValue;
        const auto* wp = static_cast<const std::uint16_t*>(w.data);
        auto run_bf = [&]<int LPR>() {
            return dispatch_lpr<LPR>(nb, ri, [&](int blocks, int b0, int nba) {
                const float* xb = x + static_cast<size_t>(b0) * x_stride;
                float* yb = y + static_cast<size_t>(b0) * y_stride;
                switch (nba) {
                case 1: hipLaunchKernelGGL((k_gemv_bf16<1, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 1, ri, wi); break;
                case 2: hipLaunchKernelGGL((k_gemv_bf16<2, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 2, ri, wi); break;
                case 3: hipLaunchKernelGGL((k_gemv_bf16<3, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 3, ri, wi); break;
                case 4: hipLaunchKernelGGL((k_gemv_bf16<4, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 4, ri, wi); break;
                default: hipLaunchKernelGGL((k_gemv_bf16<8, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, nba, ri, wi); break;
                }
                return hipGetLastError();
            });
        };
        if (wi <= 256) return run_bf.template operator()<16>();
        if (ri >= 1024) return run_bf.template operator()<32>();
        return run_bf.template operator()<64>();
    }
    case WFmt::F32: {
        if (width % 4) return hipErrorInvalidValue;
        const auto* wp = static_cast<const float*>(w.data);
        auto run_f = [&]<int LPR>() {
            return dispatch_lpr<LPR>(nb, ri, [&](int blocks, int b0, int nba) {
                const float* xb = x + static_cast<size_t>(b0) * x_stride;
                float* yb = y + static_cast<size_t>(b0) * y_stride;
                switch (nba) {
                case 1: hipLaunchKernelGGL((k_gemv_f32<1, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 1, ri, wi); break;
                case 2: hipLaunchKernelGGL((k_gemv_f32<2, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 2, ri, wi); break;
                case 3: hipLaunchKernelGGL((k_gemv_f32<3, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 3, ri, wi); break;
                case 4: hipLaunchKernelGGL((k_gemv_f32<4, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, 4, ri, wi); break;
                default: hipLaunchKernelGGL((k_gemv_f32<8, LPR>), dim3(blocks), dim3(256), 0, s, wp, xb, xsi, yb, ysi, nba, ri, wi); break;
                }
                return hipGetLastError();
            });
        };
        if (wi <= 256) return run_f.template operator()<16>();
        if (ri >= 1024) return run_f.template operator()<32>();
        return run_f.template operator()<64>();
    }
    }
    return hipErrorInvalidValue;
}

// ---- FP16 conversion & dequantization kernels for rocBLAS prefill GEMM ----
namespace {

__device__ __forceinline__ std::uint16_t f2h(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ std::uint32_t pack2h(float a, float b) {
    return static_cast<std::uint32_t>(f2h(a)) | (static_cast<std::uint32_t>(f2h(b)) << 16);
}

__global__ __launch_bounds__(256) void k_f32_to_fp16_vec4(const float* __restrict__ x, size_t x_stride,
                                                          std::uint16_t* __restrict__ dst, size_t width, int nb) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t w4 = width >> 2;
    const size_t total4 = static_cast<size_t>(nb) * w4;
    if (idx >= total4) return;
    const size_t b = idx / w4;
    const size_t k4 = idx - b * w4;
    const float4 v = reinterpret_cast<const float4*>(x + b * x_stride)[k4];
    uint2 out;
    out.x = pack2h(v.x, v.y);
    out.y = pack2h(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

__global__ __launch_bounds__(256) void k_f32_to_fp16_scalar(const float* __restrict__ x, size_t x_stride,
                                                            std::uint16_t* __restrict__ dst, size_t width, int nb) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(nb) * width;
    if (idx >= total) return;
    const size_t b = idx / width;
    const size_t k = idx - b * width;
    dst[idx] = f2h(x[b * x_stride + k]);
}

__global__ __launch_bounds__(256) void k_f32_to_fp16_nt(const float* __restrict__ x, size_t x_stride,
                                                        std::uint16_t* __restrict__ dst, size_t width, int nb) {
    __shared__ std::uint16_t sm[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int b_base = static_cast<int>(blockIdx.y) * 32;
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int b = b_base + ty + off;
        const int k = k_base + tx;
        sm[ty + off][tx] = (b < nb && k < static_cast<int>(width)) ? f2h(x[static_cast<size_t>(b) * x_stride + k]) : 0;
    }
    __syncthreads();
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int b = b_base + tx;
        const int k = k_base + ty + off;
        if (b < nb && k < static_cast<int>(width)) {
            dst[static_cast<size_t>(k) * nb + b] = sm[tx][ty + off];
        }
    }
}

__global__ __launch_bounds__(256) void k_fp16_to_f32_vec4(const std::uint16_t* __restrict__ src,
                                                          float* __restrict__ dst, size_t dst_stride, size_t rows,
                                                          int nb) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t r4 = rows >> 2;
    const size_t total4 = static_cast<size_t>(nb) * r4;
    if (idx >= total4) return;
    const size_t b = idx / r4;
    const size_t k4 = idx - b * r4;
    const uint2 v = reinterpret_cast<const uint2*>(src)[idx];
    float4 out;
    out.x = h2f(static_cast<std::uint16_t>(v.x & 0xffffu));
    out.y = h2f(static_cast<std::uint16_t>(v.x >> 16));
    out.z = h2f(static_cast<std::uint16_t>(v.y & 0xffffu));
    out.w = h2f(static_cast<std::uint16_t>(v.y >> 16));
    reinterpret_cast<float4*>(dst + b * dst_stride)[k4] = out;
}

__global__ __launch_bounds__(256) void k_fp16_to_f32_scalar(const std::uint16_t* __restrict__ src,
                                                            float* __restrict__ dst, size_t dst_stride, size_t rows,
                                                            int nb) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(nb) * rows;
    if (idx >= total) return;
    const size_t b = idx / rows;
    const size_t r = idx - b * rows;
    dst[b * dst_stride + r] = h2f(src[idx]);
}

__global__ __launch_bounds__(256) void k_dequant_f32_fp16(const float* __restrict__ w,
                                                          std::uint16_t* __restrict__ dst, size_t total4) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total4) return;
    const float4 v = reinterpret_cast<const float4*>(w)[idx];
    uint2 out;
    out.x = pack2h(v.x, v.y);
    out.y = pack2h(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

__global__ __launch_bounds__(256) void k_dequant_bf16_fp16(const std::uint16_t* __restrict__ w,
                                                           std::uint16_t* __restrict__ dst, size_t total4) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total4) return;
    const uint2 in = reinterpret_cast<const uint2*>(w)[idx];
    const float v0 = __uint_as_float((in.x & 0xffffu) << 16);
    const float v1 = __uint_as_float(in.x & 0xffff0000u);
    const float v2 = __uint_as_float((in.y & 0xffffu) << 16);
    const float v3 = __uint_as_float(in.y & 0xffff0000u);
    uint2 out;
    out.x = pack2h(v0, v1);
    out.y = pack2h(v2, v3);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

__global__ __launch_bounds__(256) void k_dequant_q8_0_fp16(const std::int8_t* __restrict__ qs,
                                                           const std::uint16_t* __restrict__ sc,
                                                           std::uint16_t* __restrict__ dst, size_t total2) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total2) return;
    const size_t elem = idx << 1;
    const float d = h2f(sc[elem >> 5]);
    const float v0 = d * static_cast<float>(qs[elem]);
    const float v1 = d * static_cast<float>(qs[elem + 1]);
    reinterpret_cast<std::uint32_t*>(dst)[idx] = pack2h(v0, v1);
}

__global__ __launch_bounds__(256) void k_dequant_q6_k_fp16(const std::uint8_t* __restrict__ w,
                                                           const std::uint16_t* __restrict__ dh,
                                                           std::uint16_t* __restrict__ dst, size_t total_sb) {
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    if (sb_idx >= total_sb) return;
    const int sub = threadIdx.x & 15;
    const int half_n = sub >> 3;
    const int l4 = sub & 7;
    const int is = l4 >> 2;
    const std::uint8_t* blk = w + sb_idx * 208;
    const float d = h2f(dh[sb_idx]);
    const std::uint32_t ql_lo = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + l4 * 4);
    const std::uint32_t ql_hi = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + 32 + l4 * 4);
    const std::uint32_t qh_w = *reinterpret_cast<const std::uint32_t*>(blk + 128 + 32 * half_n + l4 * 4);
    const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(blk + 192 + 8 * half_n + is);
    const float d0 = d * static_cast<float>(sc[0]);
    const float d2 = d * static_cast<float>(sc[2]);
    const float d4 = d * static_cast<float>(sc[4]);
    const float d6 = d * static_cast<float>(sc[6]);
    auto store4 = [&](std::uint16_t* p, std::uint32_t w0, std::uint32_t w1) {
        *reinterpret_cast<uint2*>(p) = make_uint2(w0, w1);
    };
    std::uint32_t p1[2], p2[2], p3[2], p4[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        float f1[2], f2[2], f3[2], f4[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int sh = 8 * (g * 2 + e);
            const int qa = static_cast<int>((ql_lo >> sh) & 0xff);
            const int qb = static_cast<int>((ql_hi >> sh) & 0xff);
            const int hq = static_cast<int>((qh_w >> sh) & 0xff);
            f1[e] = d0 * static_cast<float>(((qa & 0xF) | (((hq >> 0) & 3) << 4)) - 32);
            f2[e] = d2 * static_cast<float>(((qb & 0xF) | (((hq >> 2) & 3) << 4)) - 32);
            f3[e] = d4 * static_cast<float>(((qa >> 4) | (((hq >> 4) & 3) << 4)) - 32);
            f4[e] = d6 * static_cast<float>(((qb >> 4) | (((hq >> 6) & 3) << 4)) - 32);
        }
        p1[g] = pack2h(f1[0], f1[1]);
        p2[g] = pack2h(f2[0], f2[1]);
        p3[g] = pack2h(f3[0], f3[1]);
        p4[g] = pack2h(f4[0], f4[1]);
    }
    std::uint16_t* out = dst + sb_idx * 256 + half_n * 128 + l4 * 4;
    store4(out + 0, p1[0], p1[1]);
    store4(out + 32, p2[0], p2[1]);
    store4(out + 64, p3[0], p3[1]);
    store4(out + 96, p4[0], p4[1]);
}

__global__ __launch_bounds__(256) void k_dequant_q4_k_fp16(const std::uint8_t* __restrict__ w,
                                                           std::uint16_t* __restrict__ dst, size_t total_sb) {
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    if (sb_idx >= total_sb) return;
    const int sub = threadIdx.x & 15;
    const int c = sub >> 2;
    const int q2 = sub & 3;
    const std::uint8_t* blk = w + sb_idx * 144;
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
    const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
    const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
    const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
    int s1, m1, s2, m2;
    scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 16 + c * 32 + q2 * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    std::uint16_t* out = dst + sb_idx * 256 + c * 64 + q2 * 8;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t word = wv[p];
        const std::uint32_t lo0 = pack2h(d1 * static_cast<float>((word >> 0) & 0xF) - mm1,
                                         d1 * static_cast<float>((word >> 8) & 0xF) - mm1);
        const std::uint32_t lo1 = pack2h(d1 * static_cast<float>((word >> 16) & 0xF) - mm1,
                                         d1 * static_cast<float>((word >> 24) & 0xF) - mm1);
        const std::uint32_t hi0 = pack2h(d2 * static_cast<float>((word >> 4) & 0xF) - mm2,
                                         d2 * static_cast<float>((word >> 12) & 0xF) - mm2);
        const std::uint32_t hi1 = pack2h(d2 * static_cast<float>((word >> 20) & 0xF) - mm2,
                                         d2 * static_cast<float>((word >> 28) & 0xF) - mm2);
        *reinterpret_cast<uint2*>(out + p * 4) = make_uint2(lo0, lo1);
    *reinterpret_cast<uint2*>(out + 32 + p * 4) = make_uint2(hi0, hi1);
    }
}

__device__ __forceinline__ void dequant_sb_q6_k_fp16(const std::uint8_t* blk, std::uint16_t d_half, int sub,
                                                     std::uint16_t* sb_dst) {
    const int half_n = sub >> 3;
    const int l4 = sub & 7;
    const int is = l4 >> 2;
    const float d = h2f(d_half);
    const std::uint32_t ql_lo = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + l4 * 4);
    const std::uint32_t ql_hi = *reinterpret_cast<const std::uint32_t*>(blk + 64 * half_n + 32 + l4 * 4);
    const std::uint32_t qh_w = *reinterpret_cast<const std::uint32_t*>(blk + 128 + 32 * half_n + l4 * 4);
    const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(blk + 192 + 8 * half_n + is);
    const float d0 = d * static_cast<float>(sc[0]);
    const float d2 = d * static_cast<float>(sc[2]);
    const float d4 = d * static_cast<float>(sc[4]);
    const float d6 = d * static_cast<float>(sc[6]);
    auto store4 = [&](std::uint16_t* p, std::uint32_t w0, std::uint32_t w1) {
        *reinterpret_cast<uint2*>(p) = make_uint2(w0, w1);
    };
    std::uint32_t p1[2], p2[2], p3[2], p4[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        float f1[2], f2[2], f3[2], f4[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int sh = 8 * (g * 2 + e);
            const int qa = static_cast<int>((ql_lo >> sh) & 0xff);
            const int qb = static_cast<int>((ql_hi >> sh) & 0xff);
            const int hq = static_cast<int>((qh_w >> sh) & 0xff);
            f1[e] = d0 * static_cast<float>(((qa & 0xF) | (((hq >> 0) & 3) << 4)) - 32);
            f2[e] = d2 * static_cast<float>(((qb & 0xF) | (((hq >> 2) & 3) << 4)) - 32);
            f3[e] = d4 * static_cast<float>(((qa >> 4) | (((hq >> 4) & 3) << 4)) - 32);
            f4[e] = d6 * static_cast<float>(((qb >> 4) | (((hq >> 6) & 3) << 4)) - 32);
        }
        p1[g] = pack2h(f1[0], f1[1]);
        p2[g] = pack2h(f2[0], f2[1]);
        p3[g] = pack2h(f3[0], f3[1]);
        p4[g] = pack2h(f4[0], f4[1]);
    }
    std::uint16_t* out = sb_dst + half_n * 128 + l4 * 4;
    store4(out + 0, p1[0], p1[1]);
    store4(out + 32, p2[0], p2[1]);
    store4(out + 64, p3[0], p3[1]);
    store4(out + 96, p4[0], p4[1]);
}

__device__ __forceinline__ void dequant_sb_q4_k_fp16(const std::uint8_t* blk, int sub, std::uint16_t* sb_dst) {
    const int c = sub >> 2;
    const int q2 = sub & 3;
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
    const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
    const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
    const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
    int s1, m1, s2, m2;
    scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 16 + c * 32 + q2 * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    std::uint16_t* out = sb_dst + c * 64 + q2 * 8;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t word = wv[p];
        const std::uint32_t lo0 = pack2h(d1 * static_cast<float>((word >> 0) & 0xF) - mm1,
                                         d1 * static_cast<float>((word >> 8) & 0xF) - mm1);
        const std::uint32_t lo1 = pack2h(d1 * static_cast<float>((word >> 16) & 0xF) - mm1,
                                         d1 * static_cast<float>((word >> 24) & 0xF) - mm1);
        const std::uint32_t hi0 = pack2h(d2 * static_cast<float>((word >> 4) & 0xF) - mm2,
                                         d2 * static_cast<float>((word >> 12) & 0xF) - mm2);
        const std::uint32_t hi1 = pack2h(d2 * static_cast<float>((word >> 20) & 0xF) - mm2,
                                         d2 * static_cast<float>((word >> 28) & 0xF) - mm2);
        *reinterpret_cast<uint2*>(out + p * 4) = make_uint2(lo0, lo1);
        *reinterpret_cast<uint2*>(out + 32 + p * 4) = make_uint2(hi0, hi1);
    }
}

__device__ __forceinline__ void dequant_sb_q5_k_fp16(const std::uint8_t* blk, int sub, std::uint16_t* sb_dst) {
    const int c = sub >> 2;
    const int q2 = sub & 3;
    const int sh_lo = 2 * c, sh_hi = 2 * c + 1;
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
    const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
    const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
    const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
    int s1, m1, s2, m2;
    scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 48 + c * 32 + q2 * 8);
    const uint2 hw = *reinterpret_cast<const uint2*>(blk + 16 + q2 * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    const std::uint32_t hv[2] = {hw.x, hw.y};
    std::uint16_t* out = sb_dst + c * 64 + q2 * 8;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t word = wv[p];
        const std::uint32_t hword = hv[p];
        float lo_f[4], hi_f[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int qb = static_cast<int>((word >> (8 * e)) & 0xff);
            const int hb = static_cast<int>((hword >> (8 * e)) & 0xff);
            lo_f[e] = d1 * static_cast<float>((qb & 0xF) + (((hb >> sh_lo) & 1) << 4)) - mm1;
            hi_f[e] = d2 * static_cast<float>((qb >> 4) + (((hb >> sh_hi) & 1) << 4)) - mm2;
        }
        *reinterpret_cast<uint2*>(out + p * 4) = make_uint2(pack2h(lo_f[0], lo_f[1]), pack2h(lo_f[2], lo_f[3]));
        *reinterpret_cast<uint2*>(out + 32 + p * 4) = make_uint2(pack2h(hi_f[0], hi_f[1]), pack2h(hi_f[2], hi_f[3]));
    }
}

__device__ __forceinline__ void dequant_sb_iq4_xs_fp16(const std::uint8_t* blk, const std::int8_t* s_lut, int sub,
                                                       std::uint16_t* sb_dst) {
    const int ib = sub >> 1;
    const int hq = sub & 1;
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const int scales_h = *reinterpret_cast<const std::uint16_t*>(blk + 2);
    const int sl = blk[4 + (ib >> 1)];
    const int ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
    const float dl = d * static_cast<float>(ls - 32);
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 8 + ib * 16 + hq * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    std::uint16_t* out = sb_dst + ib * 32 + hq * 8;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t word = wv[p];
        float lo_f[4], hi_f[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int qb = static_cast<int>((word >> (8 * e)) & 0xff);
            lo_f[e] = dl * static_cast<float>(s_lut[qb & 0xf]);
            hi_f[e] = dl * static_cast<float>(s_lut[qb >> 4]);
        }
        *reinterpret_cast<uint2*>(out + p * 4) = make_uint2(pack2h(lo_f[0], lo_f[1]), pack2h(lo_f[2], lo_f[3]));
        *reinterpret_cast<uint2*>(out + 16 + p * 4) = make_uint2(pack2h(hi_f[0], hi_f[1]), pack2h(hi_f[2], hi_f[3]));
    }
}

__global__ __launch_bounds__(256) void k_dequant_f32_fp16_nt(const float* __restrict__ w,
                                                              std::uint16_t* __restrict__ dst, size_t width,
                                                              size_t rows) {
    __shared__ std::uint16_t sm[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int r_base = static_cast<int>(blockIdx.y) * 32;
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int r = r_base + ty + off;
        const int k = k_base + tx;
        sm[ty + off][tx] = (r < static_cast<int>(rows) && k < static_cast<int>(width))
                               ? f2h(w[static_cast<size_t>(r) * width + k])
                               : 0;
    }
    __syncthreads();
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int r = r_base + tx;
        const int k = k_base + ty + off;
        if (r < static_cast<int>(rows) && k < static_cast<int>(width)) {
            dst[static_cast<size_t>(k) * rows + r] = sm[tx][ty + off];
        }
    }
}

__global__ __launch_bounds__(256) void k_dequant_bf16_fp16_nt(const std::uint16_t* __restrict__ w,
                                                               std::uint16_t* __restrict__ dst, size_t width,
                                                               size_t rows) {
    __shared__ std::uint16_t sm[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int r_base = static_cast<int>(blockIdx.y) * 32;
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int r = r_base + ty + off;
        const int k = k_base + tx;
        std::uint16_t h = 0;
        if (r < static_cast<int>(rows) && k < static_cast<int>(width)) {
            const float f = __uint_as_float(static_cast<std::uint32_t>(w[static_cast<size_t>(r) * width + k]) << 16);
            h = f2h(f);
        }
        sm[ty + off][tx] = h;
    }
    __syncthreads();
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int r = r_base + tx;
        const int k = k_base + ty + off;
        if (r < static_cast<int>(rows) && k < static_cast<int>(width)) {
            dst[static_cast<size_t>(k) * rows + r] = sm[tx][ty + off];
        }
    }
}

__global__ __launch_bounds__(256) void k_dequant_q8_0_fp16_nt(const std::int8_t* __restrict__ qs,
                                                               const std::uint16_t* __restrict__ sc,
                                                               std::uint16_t* __restrict__ dst, size_t width,
                                                               size_t rows) {
    __shared__ std::uint16_t sm[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int r_base = static_cast<int>(blockIdx.y) * 32;
    const size_t n_blk = width >> 5;
    const int k = k_base + tx;
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int r = r_base + ty + off;
        std::uint16_t h = 0;
        if (r < static_cast<int>(rows) && k < static_cast<int>(width)) {
            const float d = h2f(sc[static_cast<size_t>(r) * n_blk + (k >> 5)]);
            h = f2h(d * static_cast<float>(qs[static_cast<size_t>(r) * width + k]));
        }
        sm[ty + off][tx] = h;
    }
    __syncthreads();
#pragma unroll
    for (int off = 0; off < 32; off += 8) {
        const int r = r_base + tx;
        const int k_out = k_base + ty + off;
        if (r < static_cast<int>(rows) && k_out < static_cast<int>(width)) {
            dst[static_cast<size_t>(k_out) * rows + r] = sm[tx][ty + off];
        }
    }
}

template <WFmt FMT>
__global__ __launch_bounds__(256) void k_dequant_sb_fp16_nt(const std::uint8_t* __restrict__ w,
                                                             const std::uint16_t* __restrict__ dh,
                                                             std::uint16_t* __restrict__ dst, size_t width,
                                                             size_t rows) {
    __shared__ std::uint16_t sm[16][264];
    __shared__ std::int8_t s_lut[16];
    if constexpr (FMT == WFmt::IQ4_XS) {
        if (threadIdx.x < 16) s_lut[threadIdx.x] = kv_iq4nl[threadIdx.x];
        __syncthreads();
    }
    const int row_local = threadIdx.x >> 4;
    const int sub = threadIdx.x & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + row_local;
    const int sb_k = static_cast<int>(blockIdx.y);
    const size_t n_sb_row = width / 256;
    if (row < static_cast<int>(rows)) {
        const size_t sb_idx = static_cast<size_t>(row) * n_sb_row + sb_k;
        if constexpr (FMT == WFmt::Q6_K) {
            dequant_sb_q6_k_fp16(w + sb_idx * 208, dh[sb_idx], sub, sm[row_local]);
        } else if constexpr (FMT == WFmt::Q4_K) {
            dequant_sb_q4_k_fp16(w + sb_idx * 144, sub, sm[row_local]);
        } else if constexpr (FMT == WFmt::Q5_K) {
            dequant_sb_q5_k_fp16(w + sb_idx * 176, sub, sm[row_local]);
        } else if constexpr (FMT == WFmt::IQ4_XS) {
            dequant_sb_iq4_xs_fp16(w + sb_idx * 136, s_lut, sub, sm[row_local]);
        }
    }
    __syncthreads();
    const int r = threadIdx.x & 15;
    const int kg = threadIdx.x >> 4;
    const int out_row = static_cast<int>(blockIdx.x) * 16 + r;
    if (out_row < static_cast<int>(rows)) {
        const size_t k_base = static_cast<size_t>(sb_k) * 256;
        for (int k = kg; k < 256; k += 16) {
            dst[(k_base + k) * rows + out_row] = sm[r][k];
        }
    }
}

__global__ __launch_bounds__(256) void k_dequant_q5_k_fp16(const std::uint8_t* __restrict__ w,
                                                           std::uint16_t* __restrict__ dst, size_t total_sb) {
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    if (sb_idx >= total_sb) return;
    const int sub = threadIdx.x & 15;
    const int c = sub >> 2;
    const int q2 = sub & 3;
    const int sh_lo = 2 * c, sh_hi = 2 * c + 1;
    const std::uint8_t* blk = w + sb_idx * 176;
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
    const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
    const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
    const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
    int s1, m1, s2, m2;
    scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 48 + c * 32 + q2 * 8);
    const uint2 hw = *reinterpret_cast<const uint2*>(blk + 16 + q2 * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    const std::uint32_t hv[2] = {hw.x, hw.y};
    std::uint16_t* out = dst + sb_idx * 256 + c * 64 + q2 * 8;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t word = wv[p];
        const std::uint32_t hword = hv[p];
        float lo_f[4], hi_f[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int qb = static_cast<int>((word >> (8 * e)) & 0xff);
            const int hb = static_cast<int>((hword >> (8 * e)) & 0xff);
            lo_f[e] = d1 * static_cast<float>((qb & 0xF) + (((hb >> sh_lo) & 1) << 4)) - mm1;
            hi_f[e] = d2 * static_cast<float>((qb >> 4) + (((hb >> sh_hi) & 1) << 4)) - mm2;
        }
        *reinterpret_cast<uint2*>(out + p * 4) = make_uint2(pack2h(lo_f[0], lo_f[1]), pack2h(lo_f[2], lo_f[3]));
        *reinterpret_cast<uint2*>(out + 32 + p * 4) = make_uint2(pack2h(hi_f[0], hi_f[1]), pack2h(hi_f[2], hi_f[3]));
    }
}

__global__ __launch_bounds__(256) void k_dequant_iq4_xs_fp16(const std::uint8_t* __restrict__ w,
                                                             std::uint16_t* __restrict__ dst, size_t total_sb) {
    __shared__ std::int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = kv_iq4nl[threadIdx.x];
    __syncthreads();
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    if (sb_idx >= total_sb) return;
    const int sub = threadIdx.x & 15;
    const int ib = sub >> 1;
    const int hq = sub & 1;
    const std::uint8_t* blk = w + sb_idx * 136;
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const int scales_h = *reinterpret_cast<const std::uint16_t*>(blk + 2);
    const int sl = blk[4 + (ib >> 1)];
    const int ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
    const float dl = d * static_cast<float>(ls - 32);
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 8 + ib * 16 + hq * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    std::uint16_t* out = dst + sb_idx * 256 + ib * 32 + hq * 8;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t word = wv[p];
        float lo_f[4], hi_f[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int qb = static_cast<int>((word >> (8 * e)) & 0xff);
            lo_f[e] = dl * static_cast<float>(s_lut[qb & 0xf]);
            hi_f[e] = dl * static_cast<float>(s_lut[qb >> 4]);
        }
        *reinterpret_cast<uint2*>(out + p * 4) = make_uint2(pack2h(lo_f[0], lo_f[1]), pack2h(lo_f[2], lo_f[3]));
        *reinterpret_cast<uint2*>(out + 16 + p * 4) = make_uint2(pack2h(hi_f[0], hi_f[1]), pack2h(hi_f[2], hi_f[3]));
    }
}

} // namespace

hipError_t launch_f32_to_fp16(const float* x, std::size_t x_stride, std::uint16_t* dst, std::size_t width,
                              int nb, hipStream_t s) {
    if (nb <= 0 || width == 0) return hipSuccess;
    if (width % 4 == 0 && x_stride % 4 == 0) {
        const size_t total4 = static_cast<size_t>(nb) * (width >> 2);
        const int blocks = static_cast<int>((total4 + 255) / 256);
        hipLaunchKernelGGL(k_f32_to_fp16_vec4, dim3(blocks), dim3(256), 0, s, x, x_stride, dst, width, nb);
    } else {
        const size_t total = static_cast<size_t>(nb) * width;
        const int blocks = static_cast<int>((total + 255) / 256);
        hipLaunchKernelGGL(k_f32_to_fp16_scalar, dim3(blocks), dim3(256), 0, s, x, x_stride, dst, width, nb);
    }
    return hipGetLastError();
}

hipError_t launch_f32_to_fp16_nt(const float* x, std::size_t x_stride, std::uint16_t* dst, std::size_t width,
                                 int nb, hipStream_t s) {
    if (nb <= 0 || width == 0) return hipSuccess;
    hipLaunchKernelGGL(k_f32_to_fp16_nt, dim3((static_cast<int>(width) + 31) / 32, (nb + 31) / 32), dim3(32, 8), 0, s,
                       x, x_stride, dst, width, nb);
    return hipGetLastError();
}

hipError_t launch_fp16_to_f32(const std::uint16_t* src, float* dst, std::size_t dst_stride, std::size_t rows, int nb,
                              hipStream_t s) {
    if (nb <= 0 || rows == 0) return hipSuccess;
    if ((rows & 3) == 0 && (dst_stride & 3) == 0) {
        const size_t total4 = static_cast<size_t>(nb) * (rows >> 2);
        const int blocks = static_cast<int>((total4 + 255) / 256);
        hipLaunchKernelGGL(k_fp16_to_f32_vec4, dim3(blocks), dim3(256), 0, s, src, dst, dst_stride, rows, nb);
    } else {
        const size_t total = static_cast<size_t>(nb) * rows;
        const int blocks = static_cast<int>((total + 255) / 256);
        hipLaunchKernelGGL(k_fp16_to_f32_scalar, dim3(blocks), dim3(256), 0, s, src, dst, dst_stride, rows, nb);
    }
    return hipGetLastError();
}

hipError_t launch_dequant_to_fp16(const WeightView& w, std::uint16_t* dst, std::size_t width, std::size_t rows,
                                  hipStream_t s) {
    if (rows == 0 || width == 0) return hipSuccess;
    switch (w.fmt) {
    case WFmt::F32: {
        if (width % 4) return hipErrorInvalidValue;
        const size_t total4 = (rows * width) >> 2;
        hipLaunchKernelGGL(k_dequant_f32_fp16, dim3(static_cast<int>((total4 + 255) / 256)), dim3(256), 0, s,
                           static_cast<const float*>(w.data), dst, total4);
        return hipGetLastError();
    }
    case WFmt::BF16: {
        if (width % 4) return hipErrorInvalidValue;
        const size_t total4 = (rows * width) >> 2;
        hipLaunchKernelGGL(k_dequant_bf16_fp16, dim3(static_cast<int>((total4 + 255) / 256)), dim3(256), 0, s,
                           static_cast<const std::uint16_t*>(w.data), dst, total4);
        return hipGetLastError();
    }
    case WFmt::Q8_0: {
        if (width % 32) return hipErrorInvalidValue;
        const size_t total2 = (rows * width) >> 1;
        hipLaunchKernelGGL(k_dequant_q8_0_fp16, dim3(static_cast<int>((total2 + 255) / 256)), dim3(256), 0, s,
                           static_cast<const std::int8_t*>(w.data), static_cast<const std::uint16_t*>(w.aux), dst,
                           total2);
        return hipGetLastError();
    }
    case WFmt::Q6_K: {
        if (width % 256) return hipErrorInvalidValue;
        const size_t total_sb = rows * (width / 256);
        hipLaunchKernelGGL(k_dequant_q6_k_fp16, dim3(static_cast<int>((total_sb + 15) / 16)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), static_cast<const std::uint16_t*>(w.aux), dst,
                           total_sb);
        return hipGetLastError();
    }
    case WFmt::Q4_K: {
        if (width % 256) return hipErrorInvalidValue;
        const size_t total_sb = rows * (width / 256);
        hipLaunchKernelGGL(k_dequant_q4_k_fp16, dim3(static_cast<int>((total_sb + 15) / 16)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), dst, total_sb);
        return hipGetLastError();
    }
    case WFmt::Q5_K: {
        if (width % 256) return hipErrorInvalidValue;
        const size_t total_sb = rows * (width / 256);
        hipLaunchKernelGGL(k_dequant_q5_k_fp16, dim3(static_cast<int>((total_sb + 15) / 16)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), dst, total_sb);
        return hipGetLastError();
    }
    case WFmt::IQ4_XS: {
        if (width % 256) return hipErrorInvalidValue;
        const size_t total_sb = rows * (width / 256);
        hipLaunchKernelGGL(k_dequant_iq4_xs_fp16, dim3(static_cast<int>((total_sb + 15) / 16)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), dst, total_sb);
        return hipGetLastError();
    }
    }
    return hipErrorInvalidValue;
}

hipError_t launch_dequant_to_fp16_nt(const WeightView& w, std::uint16_t* dst, std::size_t width, std::size_t rows,
                                     hipStream_t s) {
    if (rows == 0 || width == 0) return hipSuccess;
    switch (w.fmt) {
    case WFmt::F32:
        hipLaunchKernelGGL(k_dequant_f32_fp16_nt,
                           dim3(static_cast<int>((width + 31) / 32), static_cast<int>((rows + 31) / 32)), dim3(32, 8),
                           0, s, static_cast<const float*>(w.data), dst, width, rows);
        return hipGetLastError();
    case WFmt::BF16:
        hipLaunchKernelGGL(k_dequant_bf16_fp16_nt,
                           dim3(static_cast<int>((width + 31) / 32), static_cast<int>((rows + 31) / 32)), dim3(32, 8),
                           0, s, static_cast<const std::uint16_t*>(w.data), dst, width, rows);
        return hipGetLastError();
    case WFmt::Q8_0:
        if (width % 32) return hipErrorInvalidValue;
        hipLaunchKernelGGL(k_dequant_q8_0_fp16_nt,
                           dim3(static_cast<int>((width + 31) / 32), static_cast<int>((rows + 31) / 32)), dim3(32, 8),
                           0, s, static_cast<const std::int8_t*>(w.data), static_cast<const std::uint16_t*>(w.aux), dst,
                           width, rows);
        return hipGetLastError();
    case WFmt::Q6_K:
        if (width % 256) return hipErrorInvalidValue;
        hipLaunchKernelGGL(k_dequant_sb_fp16_nt<WFmt::Q6_K>,
                           dim3(static_cast<int>((rows + 15) / 16), static_cast<int>(width / 256)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), static_cast<const std::uint16_t*>(w.aux), dst,
                           width, rows);
        return hipGetLastError();
    case WFmt::Q4_K:
        if (width % 256) return hipErrorInvalidValue;
        hipLaunchKernelGGL(k_dequant_sb_fp16_nt<WFmt::Q4_K>,
                           dim3(static_cast<int>((rows + 15) / 16), static_cast<int>(width / 256)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), nullptr, dst, width, rows);
        return hipGetLastError();
    case WFmt::Q5_K:
        if (width % 256) return hipErrorInvalidValue;
        hipLaunchKernelGGL(k_dequant_sb_fp16_nt<WFmt::Q5_K>,
                           dim3(static_cast<int>((rows + 15) / 16), static_cast<int>(width / 256)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), nullptr, dst, width, rows);
        return hipGetLastError();
    case WFmt::IQ4_XS:
        if (width % 256) return hipErrorInvalidValue;
        hipLaunchKernelGGL(k_dequant_sb_fp16_nt<WFmt::IQ4_XS>,
                           dim3(static_cast<int>((rows + 15) / 16), static_cast<int>(width / 256)), dim3(256), 0, s,
                           static_cast<const std::uint8_t*>(w.data), nullptr, dst, width, rows);
        return hipGetLastError();
    }
    return hipErrorInvalidValue;
}

namespace {

__device__ __forceinline__ float q4k_sub16_dot(const std::uint8_t* blk, int c, int q2, const float* xp) {
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
    const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
    const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
    const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
    int s1, m1, s2, m2;
    scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 16 + c * 32 + q2 * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    float sl = 0.f, sh = 0.f, xl = 0.f, xh = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float4 xa = *reinterpret_cast<const float4*>(xp + p * 4);
        const float4 xb = *reinterpret_cast<const float4*>(xp + 32 + p * 4);
        const std::uint32_t word = wv[p];
        sl += static_cast<float>((word >> 0) & 0xF) * xa.x +
              static_cast<float>((word >> 8) & 0xF) * xa.y +
              static_cast<float>((word >> 16) & 0xF) * xa.z +
              static_cast<float>((word >> 24) & 0xF) * xa.w;
        sh += static_cast<float>((word >> 4) & 0xF) * xb.x +
              static_cast<float>((word >> 12) & 0xF) * xb.y +
              static_cast<float>((word >> 20) & 0xF) * xb.z +
              static_cast<float>((word >> 28) & 0xF) * xb.w;
        xl += xa.x + xa.y + xa.z + xa.w;
        xh += xb.x + xb.y + xb.z + xb.w;
    }
    return d1 * sl - mm1 * xl + d2 * sh - mm2 * xh;
}

__global__ __launch_bounds__(256) void k_q4k_moe_gate_up_silu(const std::uint8_t* const* __restrict__ exp_ptrs,
                                                               size_t up_off, const std::int32_t* __restrict__ chosen,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ exp_hid) {
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int e = blockIdx.y;
    const int t = blockIdx.z;
    const int c = lane16 >> 2;
    const int q2 = lane16 & 3;
    const int exp_id = chosen[t * 8 + e];
    const std::uint8_t* eptr = exp_ptrs[exp_id];
    const std::uint8_t* g_row = eptr + static_cast<size_t>(row) * 8 * 144;
    const std::uint8_t* u_row = g_row + up_off;
    const float* xt = x + static_cast<size_t>(t) * 2048;
    float ga = 0.0f, ua = 0.0f;
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const float* xp = xt + sb * 256 + c * 64 + q2 * 8;
        ga += q4k_sub16_dot(g_row + sb * 144, c, q2, xp);
        ua += q4k_sub16_dot(u_row + sb * 144, c, q2, xp);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        ga += __shfl_down(ga, off, 16);
        ua += __shfl_down(ua, off, 16);
    }
    if (lane16 == 0) exp_hid[(t * 8 + e) * 512 + row] = (ga / (1.0f + expf(-ga))) * ua;
}

__global__ __launch_bounds__(128) void k_q4k_moe_down_accum(const std::uint8_t* const* __restrict__ exp_ptrs,
                                                             size_t down_off, const std::int32_t* __restrict__ chosen,
                                                             const float* __restrict__ wts,
                                                             const float* __restrict__ exp_hid,
                                                             float* __restrict__ routed_out) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int t = blockIdx.y;
    const int c = lane16 >> 2;
    const int q2 = lane16 & 3;
    float acc = 0.0f;
    for (int e = 0; e < 8; ++e) {
        const int exp_id = chosen[t * 8 + e];
        const std::uint8_t* d_row = exp_ptrs[exp_id] + down_off + static_cast<size_t>(row) * 2 * 144;
        const float* xe = exp_hid + static_cast<size_t>(t * 8 + e) * 512;
        const float d0 = q4k_sub16_dot(d_row, c, q2, xe + c * 64 + q2 * 8);
        const float d1 = q4k_sub16_dot(d_row + 144, c, q2, xe + 256 + c * 64 + q2 * 8);
        acc = fmaf(wts[t * 8 + e], d0 + d1, acc);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down(acc, off, 16);
    if (lane16 == 0) routed_out[static_cast<size_t>(t) * 2048 + row] = acc;
}

__device__ __forceinline__ void q4k_sub16_dot_4(const std::uint8_t* blk, int c, int q2, const float* x0,
                                                const float* x1, const float* x2, const float* x3, float& o0,
                                                float& o1, float& o2, float& o3) {
    const float d = h2f(*reinterpret_cast<const std::uint16_t*>(blk));
    const float dmin = h2f(*reinterpret_cast<const std::uint16_t*>(blk + 2));
    const std::uint32_t sc0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
    const std::uint32_t sc1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
    const std::uint32_t sc2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
    int s1, m1, s2, m2;
    scale_min_k4_u32(c, sc0, sc1, sc2, s1, m1, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 qw = *reinterpret_cast<const uint2*>(blk + 16 + c * 32 + q2 * 8);
    const std::uint32_t wv[2] = {qw.x, qw.y};
    float w_lo[8], w_hi[8];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t word = wv[p];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w_lo[p * 4 + e] = d1 * static_cast<float>((word >> (8 * e)) & 0xF) - mm1;
            w_hi[p * 4 + e] = d2 * static_cast<float>((word >> (8 * e + 4)) & 0xF) - mm2;
        }
    }
    const float* xs[4] = {x0, x1, x2, x3};
    float* outs[4] = {&o0, &o1, &o2, &o3};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float4 xa0 = *reinterpret_cast<const float4*>(xs[b]);
        const float4 xa1 = *reinterpret_cast<const float4*>(xs[b] + 4);
        const float4 xb0 = *reinterpret_cast<const float4*>(xs[b] + 32);
        const float4 xb1 = *reinterpret_cast<const float4*>(xs[b] + 36);
        *outs[b] += w_lo[0] * xa0.x + w_lo[1] * xa0.y + w_lo[2] * xa0.z + w_lo[3] * xa0.w +
                    w_lo[4] * xa1.x + w_lo[5] * xa1.y + w_lo[6] * xa1.z + w_lo[7] * xa1.w +
                    w_hi[0] * xb0.x + w_hi[1] * xb0.y + w_hi[2] * xb0.z + w_hi[3] * xb0.w +
                    w_hi[4] * xb1.x + w_hi[5] * xb1.y + w_hi[6] * xb1.z + w_hi[7] * xb1.w;
    }
}

__global__ __launch_bounds__(256) void k_q4k_moe_gate_up_tiles(size_t up_off, const Q4kTile* __restrict__ tiles,
                                                                 const std::int32_t* __restrict__ pair_tok,
                                                                 const float* __restrict__ x,
                                                                 float* __restrict__ exp_hid) {
    const Q4kTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int c = lane16 >> 2;
    const int q2 = lane16 & 3;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    const std::uint8_t* g_row = tile.slot_ptr + static_cast<size_t>(row) * 8 * 144;
    const std::uint8_t* u_row = g_row + up_off;
    if (nb == 1) {
        const float* xt = x + static_cast<size_t>(pair_tok[ps]) * 2048;
        float ga = 0.0f, ua = 0.0f;
#pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            const float* xp = xt + sb * 256 + c * 64 + q2 * 8;
            ga += q4k_sub16_dot(g_row + sb * 144, c, q2, xp);
            ua += q4k_sub16_dot(u_row + sb * 144, c, q2, xp);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ga += __shfl_down(ga, off, 16);
            ua += __shfl_down(ua, off, 16);
        }
        if (lane16 == 0) exp_hid[ps * 512 + row] = (ga / (1.0f + expf(-ga))) * ua;
        return;
    }
    const float* x0 = x + static_cast<size_t>(pair_tok[ps]) * 2048;
    const float* x1 = x + static_cast<size_t>(pair_tok[ps + 1]) * 2048;
    const float* x2 = nb > 2 ? x + static_cast<size_t>(pair_tok[ps + 2]) * 2048 : x0;
    const float* x3 = nb > 3 ? x + static_cast<size_t>(pair_tok[ps + 3]) * 2048 : x0;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const int xoff = sb * 256 + c * 64 + q2 * 8;
        q4k_sub16_dot_4(g_row + sb * 144, c, q2, x0 + xoff, x1 + xoff, x2 + xoff, x3 + xoff, g0, g1, g2, g3);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        g0 += __shfl_down(g0, off, 16);
        g1 += __shfl_down(g1, off, 16);
        g2 += __shfl_down(g2, off, 16);
        g3 += __shfl_down(g3, off, 16);
    }
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const int xoff = sb * 256 + c * 64 + q2 * 8;
        q4k_sub16_dot_4(u_row + sb * 144, c, q2, x0 + xoff, x1 + xoff, x2 + xoff, x3 + xoff, u0, u1, u2, u3);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        u0 += __shfl_down(u0, off, 16);
        u1 += __shfl_down(u1, off, 16);
        u2 += __shfl_down(u2, off, 16);
        u3 += __shfl_down(u3, off, 16);
    }
    if (lane16 == 0) {
        exp_hid[(ps + 0) * 512 + row] = (g0 / (1.0f + expf(-g0))) * u0;
        exp_hid[(ps + 1) * 512 + row] = (g1 / (1.0f + expf(-g1))) * u1;
        if (nb > 2) exp_hid[(ps + 2) * 512 + row] = (g2 / (1.0f + expf(-g2))) * u2;
        if (nb > 3) exp_hid[(ps + 3) * 512 + row] = (g3 / (1.0f + expf(-g3))) * u3;
    }
}

__global__ __launch_bounds__(256) void k_q4k_moe_down_tiles(size_t down_off, const Q4kTile* __restrict__ tiles,
                                                              const float* __restrict__ exp_hid,
                                                              float* __restrict__ exp_out) {
    const Q4kTile tile = tiles[blockIdx.y];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    const int c = lane16 >> 2;
    const int q2 = lane16 & 3;
    const int ps = tile.pair_start;
    const int nb = tile.nb;
    const std::uint8_t* d_row = tile.slot_ptr + down_off + static_cast<size_t>(row) * 2 * 144;
    const int xoff = c * 64 + q2 * 8;
    if (nb == 1) {
        const float* xe = exp_hid + ps * 512;
        float acc = q4k_sub16_dot(d_row, c, q2, xe + xoff) + q4k_sub16_dot(d_row + 144, c, q2, xe + 256 + xoff);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_down(acc, off, 16);
        if (lane16 == 0) exp_out[ps * 2048 + row] = acc;
        return;
    }
    const float* x0 = exp_hid + (ps + 0) * 512;
    const float* x1 = exp_hid + (ps + 1) * 512;
    const float* x2 = nb > 2 ? exp_hid + (ps + 2) * 512 : x0;
    const float* x3 = nb > 3 ? exp_hid + (ps + 3) * 512 : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    q4k_sub16_dot_4(d_row, c, q2, x0 + xoff, x1 + xoff, x2 + xoff, x3 + xoff, a0, a1, a2, a3);
    q4k_sub16_dot_4(d_row + 144, c, q2, x0 + 256 + xoff, x1 + 256 + xoff, x2 + 256 + xoff, x3 + 256 + xoff, a0, a1,
                    a2, a3);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        a0 += __shfl_down(a0, off, 16);
        a1 += __shfl_down(a1, off, 16);
        a2 += __shfl_down(a2, off, 16);
        a3 += __shfl_down(a3, off, 16);
    }
    if (lane16 == 0) {
        exp_out[(ps + 0) * 2048 + row] = a0;
        exp_out[(ps + 1) * 2048 + row] = a1;
        if (nb > 2) exp_out[(ps + 2) * 2048 + row] = a2;
        if (nb > 3) exp_out[(ps + 3) * 2048 + row] = a3;
    }
}

} // namespace

hipError_t launch_q4k_moe_gate_up_silu(const std::uint8_t* const* exp_ptrs, std::size_t up_off,
                                       const std::int32_t* chosen, const float* x, float* exp_hid, int tokens,
                                       hipStream_t s) {
    if (tokens <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_q4k_moe_gate_up_silu, dim3(32, 8, tokens), dim3(256), 0, s, exp_ptrs, up_off, chosen, x,
                       exp_hid);
    return hipGetLastError();
}

hipError_t launch_q4k_moe_down_accum(const std::uint8_t* const* exp_ptrs, std::size_t down_off,
                                     const std::int32_t* chosen, const float* wts, const float* exp_hid,
                                     float* routed_out, int tokens, hipStream_t s) {
    if (tokens <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_q4k_moe_down_accum, dim3(256, tokens), dim3(128), 0, s, exp_ptrs, down_off, chosen, wts,
                       exp_hid, routed_out);
    return hipGetLastError();
}

hipError_t launch_dequant_q4k_raw_to_fp16(const std::uint8_t* w, std::uint16_t* dst, std::size_t width,
                                          std::size_t rows, hipStream_t s) {
    if (rows == 0 || width == 0) return hipSuccess;
    if (width % 256) return hipErrorInvalidValue;
    const size_t total_sb = rows * (width / 256);
    hipLaunchKernelGGL(k_dequant_q4_k_fp16, dim3(static_cast<int>((total_sb + 15) / 16)), dim3(256), 0, s, w, dst,
                       total_sb);
    return hipGetLastError();
}

hipError_t launch_q4k_moe_gate_up_tiles(std::size_t up_off, const Q4kTile* tiles, int num_tiles,
                                        const std::int32_t* pair_tok, const float* x, float* exp_hid, hipStream_t s) {
    if (num_tiles <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_q4k_moe_gate_up_tiles, dim3(32, num_tiles), dim3(256), 0, s, up_off, tiles, pair_tok, x,
                       exp_hid);
    return hipGetLastError();
}

hipError_t launch_q4k_moe_down_tiles(std::size_t down_off, const Q4kTile* tiles, int num_tiles, const float* exp_hid,
                                     float* exp_out, hipStream_t s) {
    if (num_tiles <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_q4k_moe_down_tiles, dim3(128, num_tiles), dim3(256), 0, s, down_off, tiles, exp_hid,
                       exp_out);
    return hipGetLastError();
}

} // namespace gfx900
