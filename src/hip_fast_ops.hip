#include "hip_fast_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Element-wise, normalization, recurrence and attention kernels for the fast trunk.
// Semantics mirror the CPU reference in src/{hyper_connection,ple,delta_net,sparse_*,moe}.cpp.

namespace gfx900 {
namespace {

__device__ __forceinline__ float h2f(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}
__device__ __forceinline__ std::uint16_t f2h(float f) {
    return __half_as_ushort(__float2half(f));
}
__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float siluf_(float x) {
    return x / (1.0f + expf(-x));
}

template <int WAVES>
__device__ __forceinline__ float block_sum(float v, float* sm) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
    if ((threadIdx.x & 63) == 0) sm[threadIdx.x >> 6] = v;
    __syncthreads();
    float r = 0.0f;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) r += sm[w];
    __syncthreads();
    return r;
}

constexpr int WIDTH = 2048;
constexpr int TOTAL = 8192;

__global__ void k_init_residual(const float* emb, float* res) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < TOTAL; i += blockDim.x) {
        res[static_cast<size_t>(t) * TOTAL + i] = emb[static_cast<size_t>(t) * WIDTH + (i & (WIDTH - 1))];
    }
}

__global__ __launch_bounds__(256) void k_hc_rmsnorm(const float* res, const float* norm, float* out, float eps) {
    __shared__ float sm[4];
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t base = static_cast<size_t>(t) * TOTAL + s * WIDTH;
    float v[8], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = res[base + threadIdx.x + k * 256];
        ss += v[k] * v[k];
    }
    ss = block_sum<4>(ss, sm);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(WIDTH) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = threadIdx.x + k * 256;
        out[base + idx] = v[k] * scale * norm[s * WIDTH + idx];
    }
}

__global__ __launch_bounds__(256) void k_hc_low_silu(const float* proj, int pw, float* low, float* inject) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float* p = proj + static_cast<size_t>(t) * pw;
    low[static_cast<size_t>(t) * 256 + i] = siluf_(0.25f * p[i]);
    if (inject != nullptr && i < 4) inject[t * 4 + i] = 0.25f * p[256 + i];
}

__global__ __launch_bounds__(256) void k_hc_mix(const float* nrm, const float* gate, float* out) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const size_t base = static_cast<size_t>(t) * TOTAL;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) acc += nrm[base + s * WIDTH + i] * sigmoidf_(gate[base + s * WIDTH + i]);
    out[static_cast<size_t>(t) * WIDTH + i] = acc * 0.25f;
}

__global__ __launch_bounds__(256) void k_hc_combine(float* res, const float* out, const float* inject) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const float o = out[static_cast<size_t>(t) * WIDTH + i];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        res[static_cast<size_t>(t) * TOTAL + s * WIDTH + i] += o * (2.0f * sigmoidf_(inject[t * 4 + s]));
    }
}

__device__ __forceinline__ void ple_impl(const float* key, const float* value, const float* nk,
                                           const float* nq, const float* nc, const float* convw, float* hist,
                                           int oldest, float* res, float eps) {
    __shared__ float sm[4];
    const int s = blockIdx.x, base = s * WIDTH;
    float ks = 0.f, qs = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + k * 256;
        const float kv = key[base + i], rv = res[base + i];
        ks += kv * kv;
        qs += rv * rv;
    }
    ks = block_sum<4>(ks, sm);
    qs = block_sum<4>(qs, sm);
    const float key_scale = 1.0f / sqrtf(ks / static_cast<float>(WIDTH) + eps);
    const float query_scale = 1.0f / sqrtf(qs / static_cast<float>(WIDTH) + eps);
    float dot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + k * 256;
        dot += (key[base + i] * key_scale * nk[base + i]) * (res[base + i] * query_scale * nq[base + i]);
    }
    dot = block_sum<4>(dot, sm);
    const float score = dot * (1.0f / sqrtf(static_cast<float>(WIDTH)));
    const float sign = score > 0.f ? 1.f : (score < 0.f ? -1.f : 0.f);
    const float gate = sigmoidf_(sign * sqrtf(fmaxf(fabsf(score), 1e-6f)));
    float gated[8], gs = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        gated[k] = value[threadIdx.x + k * 256] * gate;
        gs += gated[k] * gated[k];
    }
    gs = block_sum<4>(gs, sm);
    const float conv_scale = 1.0f / sqrtf(gs / static_cast<float>(WIDTH) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = base + threadIdx.x + k * 256;
        const float normalized = gated[k] * conv_scale * nc[c];
        float acc = 0.f;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
            acc = fmaf(convw[c * 4 + kk], hist[static_cast<size_t>((oldest + kk * 3) % 9) * TOTAL + c], acc);
        }
        const float conv = fmaf(convw[c * 4 + 3], normalized, acc);
        res[c] += gated[k] + siluf_(conv);
        hist[static_cast<size_t>(oldest) * TOTAL + c] = normalized;
    }
}

__global__ __launch_bounds__(256) void k_ple(const float* key, const float* value, const float* nk, const float* nq,
                                              const float* nc, const float* convw, float* hist, int oldest, float* res,
                                              float eps) {
    ple_impl(key, value, nk, nq, nc, convw, hist, oldest, res, eps);
}

__global__ __launch_bounds__(256) void k_ple_dyn(const float* key, const float* value, const float* nk, const float* nq,
                                                  const float* nc, const float* convw, float* hist,
                                                  const DecodeMeta* meta, float* res, float eps) {
    ple_impl(key, value, nk, nq, nc, convw, hist, meta->ple_oldest, res, eps);
}

__global__ __launch_bounds__(256) void k_ple_verify_snap_dyn(const float* key_all, const float* val_all, const float* nk,
                                                              const float* nq, const float* nc, const float* convw,
                                                              float* hist, float* hist_snap_base,
                                                              const DecodeMeta* meta, float* res_all, float eps,
                                                              int n) {
    const int s = blockIdx.x;
    const int oldest0 = meta->ple_oldest;
    for (int t = 0; t < n; ++t) {
        const int oldest = (oldest0 + t) % 9;
        ple_impl(key_all + static_cast<size_t>(t) * TOTAL, val_all + static_cast<size_t>(t) * WIDTH, nk, nq, nc, convw,
                 hist, oldest, res_all + static_cast<size_t>(t) * TOTAL, eps);
        __syncthreads();
        if (t < n - 1) {
            float* snap = hist_snap_base + static_cast<size_t>(t) * 9 * TOTAL + s * WIDTH;
#pragma unroll
            for (int slot = 0; slot < 9; ++slot) {
                const float* src = hist + static_cast<size_t>(slot) * TOTAL + s * WIDTH;
                float* dst = snap + static_cast<size_t>(slot) * TOTAL;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int idx = threadIdx.x + k * 256;
                    dst[idx] = src[idx];
                }
            }
            __syncthreads();
        }
    }
}

// ---- DeltaNet ----
constexpr int DN_CH = 8192;

__global__ __launch_bounds__(128) void k_dn_conv_norm(const float* qg, size_t qs, const float* hist, const float* cw,
                                                       float* qkv, float eps_head) {
    __shared__ float sm[2];
    const int t = blockIdx.y;
    const int c = blockIdx.x * 128 + threadIdx.x;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int r = t - 3 + k;
        const float v = r < 0 ? hist[(r + 3) * DN_CH + c] : qg[static_cast<size_t>(r) * qs + c];
        acc += v * cw[c * 4 + k];
    }
    float x = qg[static_cast<size_t>(t) * qs + c] * cw[c * 4 + 3] + acc;
    x = siluf_(x);
    if (blockIdx.x < 32) {
        const float ss = block_sum<2>(x * x, sm);
        const float scale = 1.0f / sqrtf(ss / 128.0f + eps_head);
        x = (x * scale) * (1.0f / sqrtf(128.0f));
    }
    qkv[static_cast<size_t>(t) * DN_CH + c] = x;
}

__global__ __launch_bounds__(128) void k_dn_hist_update(const float* qg, size_t qs, float* hist, int T) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    float nv[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int r = T - 3 + k;
        nv[k] = r < 0 ? hist[(r + 3) * DN_CH + c] : qg[static_cast<size_t>(r) * qs + c];
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) hist[k * DN_CH + c] = nv[k];
}

__global__ __launch_bounds__(128) void k_dn_recurrence_1(const float* qkv, const float* qg, const float* ba,
                                                          const float* decay_w, const float* bias_w,
                                                          const float* norm_w, std::uint16_t* state, float* hidden,
                                                          float eps) {
    __shared__ float key[128], qry[128], red[2];
    const int head = blockIdx.x, i = threadIdx.x;
    std::uint16_t* sp = state + static_cast<size_t>(head) * 128 * 128 + i;
    const int qo = (head % 16) * 128;
    key[i] = qkv[2048 + qo + i];
    qry[i] = qkv[qo + i];
    __syncthreads();
    const float head_scale = 1.0f / sqrtf(128.0f);
    const float beta = sigmoidf_(ba[head]);
    const float alpha = ba[32 + head] + bias_w[head];
    const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
    const float decay = expf(decay_w[head] * softplus);
    const float v = qkv[4096 + head * 128 + i];
    float dotk = 0.f;
    for (int j = 0; j < 128; ++j) {
        dotk += (h2f(sp[j * 128]) * decay) * key[j];
    }
    const float delta = (v - dotk) * beta;
    float dotq = 0.f;
    for (int j = 0; j < 128; ++j) {
        const float s_new = fmaf(delta, key[j], h2f(sp[j * 128]) * decay);
        sp[j * 128] = f2h(s_new);
        dotq += s_new * qry[j];
    }
    const float r = dotq * head_scale;
    const float ss = block_sum<2>(r * r, red);
    const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
    const float g = qg[8192 + head * 128 + i];
    hidden[head * 128 + i] = r * scale * norm_w[i] * sigmoidf_(g);
}

__global__ __launch_bounds__(256) void k_dn_recurrence_n(const float* qkv, const float* ba, const float* decay_w,
                                                          const float* bias_w, std::uint16_t* state, float* hidden,
                                                          int T) {
    __shared__ float key[128], qry[128], tmp[8][32], tmp_delta[32];
    const int head = blockIdx.x;
    const int i_sub = threadIdx.x & 31;
    const int col = blockIdx.y * 32 + i_sub;
    const int grp = threadIdx.x >> 5;
    const int j0 = grp * 16;
    float st[16];
    std::uint16_t* sp = state + static_cast<size_t>(head) * 128 * 128 + col;
#pragma unroll
    for (int j = 0; j < 16; ++j) st[j] = h2f(sp[(j0 + j) * 128]);
    const float head_scale = 1.0f / sqrtf(128.0f);
    for (int t = 0; t < T; ++t) {
        const float* qk = qkv + static_cast<size_t>(t) * DN_CH;
        const int qo = (head % 16) * 128;
        if (threadIdx.x < 128) {
            key[threadIdx.x] = qk[2048 + qo + threadIdx.x];
            qry[threadIdx.x] = qk[qo + threadIdx.x];
        }
        __syncthreads();
        const float beta = sigmoidf_(ba[t * 64 + head]);
        const float alpha = ba[t * 64 + 32 + head] + bias_w[head];
        const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
        const float decay = expf(decay_w[head] * softplus);
        float dotk = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st[j] *= decay;
            dotk += st[j] * key[j0 + j];
        }
        tmp[grp][i_sub] = dotk;
        __syncthreads();
        if (grp == 0) {
            float sumk = tmp[0][i_sub] + tmp[1][i_sub] + tmp[2][i_sub] + tmp[3][i_sub] +
                         tmp[4][i_sub] + tmp[5][i_sub] + tmp[6][i_sub] + tmp[7][i_sub];
            tmp_delta[i_sub] = (qk[4096 + head * 128 + col] - sumk) * beta;
        }
        __syncthreads();
        const float delta = tmp_delta[i_sub];
        float dotq = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st[j] = fmaf(delta, key[j0 + j], st[j]);
            dotq += st[j] * qry[j0 + j];
        }
        tmp[grp][i_sub] = dotq;
        __syncthreads();
        if (grp == 0) {
            float sumq = tmp[0][i_sub] + tmp[1][i_sub] + tmp[2][i_sub] + tmp[3][i_sub] +
                         tmp[4][i_sub] + tmp[5][i_sub] + tmp[6][i_sub] + tmp[7][i_sub];
            hidden[static_cast<size_t>(t) * 4096 + head * 128 + col] = sumq * head_scale;
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) sp[(j0 + j) * 128] = f2h(st[j]);
}

__global__ __launch_bounds__(128) void k_dn_post_norm(const float* qg, size_t qs, const float* norm_w,
                                                       float* hidden, float eps) {
    __shared__ float red[2];
    const int head = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t h_idx = static_cast<size_t>(t) * 4096 + head * 128 + i;
    const float r = hidden[h_idx];
    const float ss = block_sum<2>(r * r, red);
    const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
    const float g = qg[static_cast<size_t>(t) * qs + 8192 + head * 128 + i];
    hidden[h_idx] = r * scale * norm_w[i] * sigmoidf_(g);
}

__global__ __launch_bounds__(256) void k_dn_recurrence_verify_snap(
    const float* qkv, const float* qg, size_t qs, const float* ba, const float* decay_w, const float* bias_w,
    const float* norm_w, std::uint16_t* state, float* hidden, std::uint16_t* state_snap_base, size_t snap_layer_off,
    size_t snap_step_stride, float eps, int T) {
    __shared__ float key[128], qry[128], tmp_delta[128], tmp_dot[128], red[4];
    const int head = blockIdx.x, i = threadIdx.x & 127, half = threadIdx.x >> 7;
    const int j0 = half * 64;
    float st[64];
    std::uint16_t* sp = state + static_cast<size_t>(head) * 128 * 128 + i;
#pragma unroll
    for (int j = 0; j < 64; ++j) st[j] = h2f(sp[(j0 + j) * 128]);
    const float head_scale = 1.0f / sqrtf(128.0f);
    for (int t = 0; t < T; ++t) {
        const float* qk = qkv + static_cast<size_t>(t) * DN_CH;
        const int qo = (head % 16) * 128;
        if (half == 0) {
            key[i] = qk[2048 + qo + i];
            qry[i] = qk[qo + i];
        }
        __syncthreads();
        const float beta = sigmoidf_(ba[t * 64 + head]);
        const float alpha = ba[t * 64 + 32 + head] + bias_w[head];
        const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
        const float decay = expf(decay_w[head] * softplus);
        float dotk = 0.f;
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            st[j] *= decay;
            dotk += st[j] * key[j0 + j];
        }
        if (half == 1) tmp_dot[i] = dotk;
        __syncthreads();
        if (half == 0) tmp_delta[i] = (qk[4096 + head * 128 + i] - (dotk + tmp_dot[i])) * beta;
        __syncthreads();
        const float delta = tmp_delta[i];
        float dotq = 0.f;
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            st[j] = fmaf(delta, key[j0 + j], st[j]);
            dotq += st[j] * qry[j0 + j];
        }
        if (t < T - 1) {
            std::uint16_t* snap = state_snap_base + static_cast<size_t>(t) * snap_step_stride + snap_layer_off +
                                  static_cast<size_t>(head) * 128 * 128 + i;
#pragma unroll
            for (int j = 0; j < 64; ++j) {
                const std::uint16_t h = f2h(st[j]);
                snap[(j0 + j) * 128] = h;
                st[j] = h2f(h);
            }
        }
        if (half == 1) tmp_dot[i] = dotq;
        __syncthreads();
        float r = 0.f;
        if (half == 0) {
            r = (dotq + tmp_dot[i]) * head_scale;
            float s2 = r * r;
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) s2 += __shfl_down(s2, off, 64);
            if ((i & 63) == 0) red[i >> 6] = s2;
        }
        __syncthreads();
        if (half == 0) {
            const float ss = red[0] + red[1];
            const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
            const float g = qg[static_cast<size_t>(t) * qs + 8192 + head * 128 + i];
            hidden[static_cast<size_t>(t) * 4096 + head * 128 + i] = r * scale * norm_w[i] * sigmoidf_(g);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 64; ++j) sp[(j0 + j) * 128] = f2h(st[j]);
}

__global__ __launch_bounds__(128) void k_dn_hist_update_snap(const float* qg, size_t qs, float* hist,
                                                             float* hist_snap_base, size_t snap_layer_off,
                                                             size_t snap_step_stride, int T) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    float h0 = hist[0 * DN_CH + c];
    float h1 = hist[1 * DN_CH + c];
    float h2 = hist[2 * DN_CH + c];
    for (int t = 0; t < T; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = qg[static_cast<size_t>(t) * qs + c];
        if (t < T - 1) {
            float* hs = hist_snap_base + static_cast<size_t>(t) * snap_step_stride + snap_layer_off;
            hs[0 * DN_CH + c] = h0;
            hs[1 * DN_CH + c] = h1;
            hs[2 * DN_CH + c] = h2;
        }
    }
    hist[0 * DN_CH + c] = h0;
    hist[1 * DN_CH + c] = h1;
    hist[2 * DN_CH + c] = h2;
}

// ---- QSA ----
__global__ __launch_bounds__(128) void k_qsa_pool_store(const float* raw_k, std::uint16_t* tail, int tail_slot,
                                                         int complete, std::uint16_t* pooled_out, const float* knorm,
                                                         float eps, RopeTable rope) {
    __shared__ float sm[2];
    __shared__ float row[128];
    const int i = threadIdx.x;
    const std::uint16_t cur = f2h(raw_k[i]);
    if (!complete) {
        tail[tail_slot * 128 + i] = cur;
        return;
    }
    const float v = (h2f(tail[i]) + h2f(tail[128 + i]) + h2f(tail[256 + i]) + h2f(cur)) / 4.0f;
    const float ss = block_sum<2>(v * v, sm);
    const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
    row[i] = v * scale * knorm[i];
    __syncthreads();
    float outv = row[i];
    if (i < 32) {
        outv = row[i] * rope.c[i] - row[i + 32] * rope.s[i];
    } else if (i < 64) {
        const int j = i - 32;
        outv = row[j] * rope.s[j] + row[i] * rope.c[j];
    }
    pooled_out[i] = f2h(outv);
}

__global__ __launch_bounds__(128) void k_qsa_pool_store_dyn(const float* raw_k, std::uint16_t* tail,
                                                             std::uint16_t* pooled_base, const float* knorm, float eps,
                                                             const float* inv_freq, const DecodeMeta* meta) {
    __shared__ float sm[2];
    __shared__ float row[128];
    const int i = threadIdx.x;
    const int p = meta->pos;
    const int tail_size = (p + 1) & 3;
    const bool complete = (tail_size == 0);
    const std::uint16_t cur = f2h(raw_k[i]);
    if (!complete) {
        tail[(tail_size - 1) * 128 + i] = cur;
        return;
    }
    const float v = (h2f(tail[i]) + h2f(tail[128 + i]) + h2f(tail[256 + i]) + h2f(cur)) / 4.0f;
    const float ss = block_sum<2>(v * v, sm);
    const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
    row[i] = v * scale * knorm[i];
    __syncthreads();
    float outv = row[i];
    if (i < 64) {
        const int j = i & 31;
        float s, c;
        sincosf(static_cast<float>(p - 3) * inv_freq[j], &s, &c);
        outv = (i < 32) ? (row[j] * c - row[j + 32] * s) : (row[j] * s + row[j + 32] * c);
    }
    pooled_base[static_cast<size_t>(p >> 2) * 128 + i] = f2h(outv);
}

__global__ __launch_bounds__(256) void k_qsa_index_score(const float* raw_q, const std::uint16_t* pooled, int pools,
                                                          const float* qnorm, float eps, RopeTable rope,
                                                          float* scores) {
    __shared__ float qn[512];
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    {
        float a = raw_q[wave * 128 + lane], b = raw_q[wave * 128 + lane + 64];
        float ss = a * a + b * b;
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 64);
        const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
        qn[wave * 128 + lane] = a * scale * qnorm[lane];
        qn[wave * 128 + lane + 64] = b * scale * qnorm[lane + 64];
    }
    __syncthreads();
    if (lane < 32) {
        const float x1 = qn[wave * 128 + lane], x2 = qn[wave * 128 + lane + 32];
        qn[wave * 128 + lane] = x1 * rope.c[lane] - x2 * rope.s[lane];
        qn[wave * 128 + lane + 32] = x1 * rope.s[lane] + x2 * rope.c[lane];
    }
    __syncthreads();
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= pools) return;
    const uint4* kp = reinterpret_cast<const uint4*>(pooled + static_cast<size_t>(p) * 128);
    float dots[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int c = 0; c < 16; ++c) {
        const uint4 v = kp[c];
        const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lo = h2f(static_cast<std::uint16_t>(words[w] & 0xffff));
            const float hi = h2f(static_cast<std::uint16_t>(words[w] >> 16));
            const int e = c * 8 + w * 2;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                dots[h] = fmaf(lo, qn[h * 128 + e], dots[h]);
                dots[h] = fmaf(hi, qn[h * 128 + e + 1], dots[h]);
            }
        }
    }
    const float weight = 1.0f / sqrtf(128.0f);
    float score = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) score = fmaf(fmaxf(dots[h], 0.0f), weight, score);
    scores[p] = score;
}

__device__ __forceinline__ void quantize_q8_0_block(float x, std::uint16_t* d_out, std::int8_t* q_out) {
    const int lane32 = threadIdx.x & 31;
    float amax = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (lane32 == 0) *d_out = f2h(d);
    q_out[lane32] = static_cast<std::int8_t>(lrintf(x * id));
}

__global__ __launch_bounds__(256) void k_qsa_qkv_prep(const float* q_gate, const float* k_in, const float* v_in,
                                                       const float* qnorm, const float* knorm, float eps,
                                                       RopeTable rope, float* q_out, std::uint8_t* slot) {
    __shared__ float sm[4];
    __shared__ float row[256];
    const int b = blockIdx.x, i = threadIdx.x;
    const int sub = i >> 5;
    if (b < 18) {
        const bool is_q = b < 16;
        const float x = is_q ? q_gate[b * 512 + i] : k_in[(b - 16) * 256 + i];
        const float ss = block_sum<4>(x * x, sm);
        const float scale = 1.0f / sqrtf(ss / 256.0f + eps);
        row[i] = x * scale * (is_q ? qnorm[i] : knorm[i]);
        __syncthreads();
        if (i < 32) {
            const float a = row[i], c = row[i + 32];
            row[i] = a * rope.c[i] - c * rope.s[i];
            row[i + 32] = a * rope.s[i] + c * rope.c[i];
        }
        __syncthreads();
        if (is_q) {
            q_out[b * 256 + i] = row[i];
        } else {
            const int g = b - 16;
            quantize_q8_0_block(row[i], reinterpret_cast<std::uint16_t*>(slot) + g * 8 + sub,
                                reinterpret_cast<std::int8_t*>(slot + 32) + g * 256 + sub * 32);
        }
    } else {
        const int g = b - 18;
        quantize_q8_0_block(v_in[g * 256 + i], reinterpret_cast<std::uint16_t*>(slot + 544) + g * 8 + sub,
                            reinterpret_cast<std::int8_t*>(slot + 576) + g * 256 + sub * 32);
    }
}

__device__ __forceinline__ void qsa_attend_impl(const float* q, const float* q_gate, const std::uint8_t* ring,
                                                  int ring_slots, const std::uint8_t* spill,
                                                  const std::int32_t* slot_map, int n_sel, float* context) {
    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][256];
    const int h = blockIdx.x, wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int g = h >> 3;
    const int blk = lane >> 3;      // Q8_0 block within the kv head
    constexpr float kLog2eScale = (1.0f / 16.0f) * 1.4426950408889634f;
    float qv[4];
    const float4 q4 = *reinterpret_cast<const float4*>(q + h * 256 + lane * 4);
    qv[0] = q4.x * kLog2eScale;
    qv[1] = q4.y * kLog2eScale;
    qv[2] = q4.z * kLog2eScale;
    qv[3] = q4.w * kLog2eScale;
    float m = -INFINITY, l = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = wave; j < n_sel; j += 4) {
        int slot = slot_map ? slot_map[j] : (j % ring_slots);
        const std::uint8_t* base = slot >= 0 ? ring + static_cast<size_t>(slot) * 1088
                                             : spill + static_cast<size_t>(-(slot + 1)) * 1088;
        const float kd = h2f(reinterpret_cast<const std::uint16_t*>(base)[g * 8 + blk]);
        const float vd = h2f(reinterpret_cast<const std::uint16_t*>(base + 544)[g * 8 + blk]);
        const std::uint32_t kw = *reinterpret_cast<const std::uint32_t*>(base + 32 + g * 256 + lane * 4);
        const std::uint32_t vw = *reinterpret_cast<const std::uint32_t*>(base + 576 + g * 256 + lane * 4);
        const float kf[4] = {static_cast<float>(static_cast<std::int8_t>(kw & 0xffu)),
                             static_cast<float>(static_cast<std::int8_t>((kw >> 8) & 0xffu)),
                             static_cast<float>(static_cast<std::int8_t>((kw >> 16) & 0xffu)),
                             static_cast<float>(static_cast<std::int8_t>(kw >> 24))};
        const float vf[4] = {static_cast<float>(static_cast<std::int8_t>(vw & 0xffu)) * vd,
                             static_cast<float>(static_cast<std::int8_t>((vw >> 8) & 0xffu)) * vd,
                             static_cast<float>(static_cast<std::int8_t>((vw >> 16) & 0xffu)) * vd,
                             static_cast<float>(static_cast<std::int8_t>(vw >> 24)) * vd};
        float dot = (kf[0] * qv[0] + kf[1] * qv[1] + kf[2] * qv[2] + kf[3] * qv[3]) * kd;
#pragma unroll
        for (int d = 32; d > 0; d >>= 1) dot += __shfl_xor(dot, d, 64);
        const float m_new = fmaxf(m, dot);
        const float corr = exp2f(m - m_new);
        const float p = exp2f(dot - m_new);
        l = l * corr + p;
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = o[e] * corr + p * vf[e];
        m = m_new;
    }
    if (lane == 0) {
        sm_m[wave] = m;
        sm_l[wave] = l;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) sm_o[wave][lane * 4 + e] = o[e];
    __syncthreads();
    const int d = threadIdx.x;
    const float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float L = 0.f, O = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float f = sm_m[w] == -INFINITY ? 0.0f : exp2f(sm_m[w] - M);
        L += sm_l[w] * f;
        O += sm_o[w][d] * f;
    }
    context[h * 256 + d] = (O / L) * sigmoidf_(q_gate[h * 512 + 256 + d]);
}

__global__ __launch_bounds__(256) void k_qsa_qkv_prep_dyn(const float* q_gate, const float* k_in, const float* v_in,
                                                           const float* qnorm, const float* knorm, float eps,
                                                           const float* inv_freq, const DecodeMeta* meta, float* q_out,
                                                           std::uint8_t* ring) {
    __shared__ float sm[4];
    __shared__ float row[256];
    const int b = blockIdx.x, i = threadIdx.x;
    const int sub = i >> 5;
    const int p = meta->pos;
    std::uint8_t* slot = ring + static_cast<size_t>(p % meta->ring_slots) * 1088;
    if (b < 18) {
        const bool is_q = b < 16;
        const float x = is_q ? q_gate[b * 512 + i] : k_in[(b - 16) * 256 + i];
        const float ss = block_sum<4>(x * x, sm);
        const float scale = 1.0f / sqrtf(ss / 256.0f + eps);
        row[i] = x * scale * (is_q ? qnorm[i] : knorm[i]);
        __syncthreads();
        if (i < 32) {
            float s, c;
            sincosf(static_cast<float>(p) * inv_freq[i], &s, &c);
            const float a = row[i], d = row[i + 32];
            row[i] = a * c - d * s;
            row[i + 32] = a * s + d * c;
        }
        __syncthreads();
        if (is_q) {
            q_out[b * 256 + i] = row[i];
        } else {
            const int g = b - 16;
            quantize_q8_0_block(row[i], reinterpret_cast<std::uint16_t*>(slot) + g * 8 + sub,
                                reinterpret_cast<std::int8_t*>(slot + 32) + g * 256 + sub * 32);
        }
    } else {
        const int g = b - 18;
        quantize_q8_0_block(v_in[g * 256 + i], reinterpret_cast<std::uint16_t*>(slot + 544) + g * 8 + sub,
                            reinterpret_cast<std::int8_t*>(slot + 576) + g * 256 + sub * 32);
    }
}

__global__ __launch_bounds__(256) void k_qsa_attend(const float* q, const float* q_gate, const std::uint8_t* ring,
                                                     int ring_slots, const std::uint8_t* spill,
                                                     const std::int32_t* slot_map, int n_sel, float* context) {
    qsa_attend_impl(q, q_gate, ring, ring_slots, spill, slot_map, n_sel, context);
}

__global__ __launch_bounds__(256) void k_qsa_attend_dyn(const float* q, const float* q_gate, const std::uint8_t* ring,
                                                         const DecodeMeta* meta, float* context) {
    qsa_attend_impl(q, q_gate, ring, meta->ring_slots, nullptr, nullptr, meta->pos + 1, context);
}

// ---- MoE (1-Wave64 register-only top-8 router, zero LDS / zero barriers) ----
__global__ __launch_bounds__(64) void k_route_top8(const float* logits, size_t stride, std::int32_t* chosen,
                                                     float* weights) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float* row = logits + static_cast<size_t>(t) * stride;
    float x0 = row[i];
    float x1 = row[i + 64];
    float x2 = row[i + 128];
    float x3 = row[i + 192];
    float mx = 0.0f;
    float my_logit = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float lv = x0;
        int li = i;
        if (x1 > lv) { lv = x1; li = i + 64; }
        if (x2 > lv) { lv = x2; li = i + 128; }
        if (x3 > lv) { lv = x3; li = i + 192; }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(lv, off, 64);
            const int oi = __shfl_xor(li, off, 64);
            if (ov > lv || (ov == lv && oi < li)) {
                lv = ov;
                li = oi;
            }
        }
        if ((li & 63) == i) {
            const int grp = li >> 6;
            if (grp == 0) x0 = -INFINITY;
            else if (grp == 1) x1 = -INFINITY;
            else if (grp == 2) x2 = -INFINITY;
            else x3 = -INFINITY;
        }
        if (k == 0) mx = lv;
        if (i == 0) chosen[t * 8 + k] = li;
        if (i == k) my_logit = lv;
    }
    if (i < 8) {
        const float e = expf(my_logit - mx);
        float sum_e = e;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum_e += __shfl_xor(sum_e, off, 8);
        weights[t * 8 + i] = e / fmaxf(sum_e, 6.103515625e-05f);
    }
}

__global__ __launch_bounds__(256) void k_silu_mul(const float* gu, size_t stride, float* out, size_t n) {
    const int t = blockIdx.y;
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    out[static_cast<size_t>(t) * n + i] = siluf_(gu[static_cast<size_t>(t) * stride + i]) * gu[static_cast<size_t>(t) * stride + n + i];
}

__global__ __launch_bounds__(256) void k_moe_finalize(float* res, const float* routed_gpu, const float* routed_cpu,
                                                       const float* shared_out, const float* logits, size_t ls,
                                                       const float* inject, const std::int32_t* has_cpu) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const size_t idx = static_cast<size_t>(t) * WIDTH + i;
    const float sg = sigmoidf_(logits[static_cast<size_t>(t) * ls + 256]);
    float mixed = sg * shared_out[idx];
    if (routed_gpu) mixed += routed_gpu[idx];
    if (routed_cpu && (!has_cpu || *has_cpu)) mixed += routed_cpu[idx];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        res[static_cast<size_t>(t) * TOTAL + s * WIDTH + i] += mixed * (2.0f * sigmoidf_(inject[t * 4 + s]));
    }
}

__global__ __launch_bounds__(256) void k_hybrid_dispatch(HybridMailbox* d_mbox,
                                                          const std::uint8_t* const* layer_vram_ptrs,
                                                          const std::int32_t* chosen, const float* wts,
                                                          const float* x_in, int layer, int tokens) {
    __shared__ int s_miss;
    if (threadIdx.x == 0) s_miss = 0;
    __syncthreads();
    const int total = tokens * 8;
    if (static_cast<int>(threadIdx.x) < total) {
        const int id = chosen[threadIdx.x];
        if (id >= 0 && layer_vram_ptrs[id] == nullptr) s_miss = 1;
    }
    __syncthreads();
    if (!s_miss) {
        if (threadIdx.x == 0) d_mbox->has_miss[layer] = 0;
        return;
    }
    const int total4 = tokens * 512;
    const float4* src4 = reinterpret_cast<const float4*>(x_in);
    float4* dst4 = reinterpret_cast<float4*>(d_mbox->x_in);
    for (int i = static_cast<int>(threadIdx.x); i < total4; i += 256) dst4[i] = src4[i];
    if (static_cast<int>(threadIdx.x) < total) {
        d_mbox->chosen[threadIdx.x] = chosen[threadIdx.x];
        d_mbox->wts[threadIdx.x] = wts[threadIdx.x];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d_mbox->has_miss[layer] = 1;
        __threadfence_system();
        const std::uint64_t tag = (d_mbox->cur_epoch << 6) | static_cast<std::uint64_t>(layer + 1);
        __hip_atomic_store(const_cast<std::uint64_t*>(&d_mbox->req_tag), tag, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(64) void k_hybrid_wait(HybridMailbox* d_mbox, int layer) {
    if (threadIdx.x == 0 && d_mbox->has_miss[layer]) {
        const std::uint64_t tag = (d_mbox->cur_epoch << 6) | static_cast<std::uint64_t>(layer + 1);
        while (__hip_atomic_load(const_cast<std::uint64_t*>(&d_mbox->ack_tag), __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < tag) {
        }
        __threadfence_system();
    }
}

__global__ __launch_bounds__(1024) void k_argmax(const float* logits, size_t n, std::uint32_t* out) {
    __shared__ float sv[16];
    __shared__ std::uint32_t si[16];
    float best = -INFINITY;
    std::uint32_t bi = 0xffffffffu;
    for (size_t i = threadIdx.x; i < n; i += 1024) {
        const float v = logits[i];
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = static_cast<std::uint32_t>(i);
        }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best, off, 64);
        const std::uint32_t oi = __shfl_xor(bi, off, 64);
        if (ov > best || (ov == best && oi < bi)) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 63) == 0) {
        sv[threadIdx.x >> 6] = best;
        si[threadIdx.x >> 6] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0];
        std::uint32_t idx = si[0];
        for (int w = 1; w < 16; ++w) {
            if (sv[w] > b || (sv[w] == b && si[w] < idx)) {
                b = sv[w];
                idx = si[w];
            }
        }
        *out = idx;
    }
}

__global__ __launch_bounds__(1024) void k_argmax_prob(const float* logits, size_t n, std::uint32_t* out_idx,
                                                      float* out_prob) {
    __shared__ float sv[16];
    __shared__ float sl[16];
    __shared__ std::uint32_t si[16];
    float best = -INFINITY;
    float sum_e = 0.0f;
    std::uint32_t bi = 0xffffffffu;
    for (size_t i = threadIdx.x; i < n; i += 1024) {
        const float v = logits[i];
        if (bi == 0xffffffffu) {
            best = v;
            bi = static_cast<std::uint32_t>(i);
            sum_e = 1.0f;
        } else if (v > best) {
            sum_e = sum_e * __expf(best - v) + 1.0f;
            best = v;
            bi = static_cast<std::uint32_t>(i);
        } else {
            sum_e += __expf(v - best);
        }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_down(best, off, 64);
        const float ol = __shfl_down(sum_e, off, 64);
        const std::uint32_t oi = __shfl_down(bi, off, 64);
        if (ol > 0.0f) {
            if (sum_e == 0.0f) {
                best = ov;
                sum_e = ol;
                bi = oi;
            } else {
                const float nm = fmaxf(best, ov);
                sum_e = sum_e * __expf(best - nm) + ol * __expf(ov - nm);
                if (ov > best || (ov == best && oi < bi)) {
                    best = ov;
                    bi = oi;
                } else {
                    best = nm;
                }
            }
        }
    }
    if ((threadIdx.x & 63) == 0) {
        sv[threadIdx.x >> 6] = best;
        sl[threadIdx.x >> 6] = sum_e;
        si[threadIdx.x >> 6] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0];
        float l = sl[0];
        std::uint32_t idx = si[0];
        for (int w = 1; w < 16; ++w) {
            if (sl[w] <= 0.0f) continue;
            if (l <= 0.0f) {
                b = sv[w];
                l = sl[w];
                idx = si[w];
            } else {
                const float nm = fmaxf(b, sv[w]);
                l = l * __expf(b - nm) + sl[w] * __expf(sv[w] - nm);
                if (sv[w] > b || (sv[w] == b && si[w] < idx)) {
                    b = sv[w];
                    idx = si[w];
                } else {
                    b = nm;
                }
            }
        }
        *out_idx = idx;
        *out_prob = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
}

} // namespace

hipError_t launch_init_residual(const float* embedding, float* residual, int tokens, hipStream_t s) {
    hipLaunchKernelGGL(k_init_residual, dim3(tokens), dim3(256), 0, s, embedding, residual);
    return hipGetLastError();
}
hipError_t launch_hc_rmsnorm(const float* residual, const float* norm, float* normalized, float eps, int tokens,
                             hipStream_t s) {
    hipLaunchKernelGGL(k_hc_rmsnorm, dim3(4, tokens), dim3(256), 0, s, residual, norm, normalized, eps);
    return hipGetLastError();
}
hipError_t launch_hc_low_silu(const float* proj, std::size_t proj_width, float* low, float* inject, int tokens,
                              hipStream_t s) {
    hipLaunchKernelGGL(k_hc_low_silu, dim3(tokens), dim3(256), 0, s, proj, static_cast<int>(proj_width), low, inject);
    return hipGetLastError();
}
hipError_t launch_hc_mix(const float* normalized, const float* gate, float* out, int tokens, hipStream_t s) {
    hipLaunchKernelGGL(k_hc_mix, dim3(8, tokens), dim3(256), 0, s, normalized, gate, out);
    return hipGetLastError();
}
hipError_t launch_hc_combine(float* residual, const float* out, const float* inject, int tokens, hipStream_t s) {
    hipLaunchKernelGGL(k_hc_combine, dim3(8, tokens), dim3(256), 0, s, residual, out, inject);
    return hipGetLastError();
}
hipError_t launch_ple_step(const float* key, const float* value, const float* norm_key, const float* norm_query,
                           const float* norm_conv, const float* conv_w, float* history, int oldest, float* residual,
                           float eps, hipStream_t s) {
    hipLaunchKernelGGL(k_ple, dim3(4), dim3(256), 0, s, key, value, norm_key, norm_query, norm_conv, conv_w, history,
                       oldest, residual, eps);
    return hipGetLastError();
}
hipError_t launch_dn_conv_norm(const float* qg, std::size_t qg_stride, const float* hist, const float* conv_w,
                               float* qkv, float eps, int tokens, hipStream_t s) {
    hipLaunchKernelGGL(k_dn_conv_norm, dim3(64, tokens), dim3(128), 0, s, qg, qg_stride, hist, conv_w, qkv,
                       eps / 128.0f);
    return hipGetLastError();
}
hipError_t launch_dn_hist_update(const float* qg, std::size_t qg_stride, float* hist, int tokens, hipStream_t s) {
    hipLaunchKernelGGL(k_dn_hist_update, dim3(64), dim3(128), 0, s, qg, qg_stride, hist, tokens);
    return hipGetLastError();
}
hipError_t launch_dn_recurrence(const float* qkv, const float* qg, std::size_t qg_stride, const float* beta_alpha,
                                const float* decay_w, const float* bias_w, const float* norm_w, std::uint16_t* state,
                                float* hidden, float eps, int tokens, hipStream_t s) {
    if (tokens == 1) {
        hipLaunchKernelGGL(k_dn_recurrence_1, dim3(32), dim3(128), 0, s, qkv, qg, beta_alpha, decay_w,
                           bias_w, norm_w, state, hidden, eps);
    } else {
        hipLaunchKernelGGL(k_dn_recurrence_n, dim3(32, 4), dim3(256), 0, s, qkv, beta_alpha, decay_w,
                           bias_w, state, hidden, tokens);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return e;
        hipLaunchKernelGGL(k_dn_post_norm, dim3(32, tokens), dim3(128), 0, s, qg, qg_stride, norm_w, hidden, eps);
    }
    return hipGetLastError();
}
hipError_t launch_dn_recurrence_verify_snap(const float* qkv, const float* qg, std::size_t qg_stride,
                                            const float* beta_alpha, const float* decay_w, const float* bias_w,
                                            const float* norm_w, std::uint16_t* state, float* hidden,
                                            std::uint16_t* state_snap_base, std::size_t snap_layer_off,
                                            std::size_t snap_step_stride, float eps, int tokens, hipStream_t s) {
    if (tokens <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_dn_recurrence_verify_snap, dim3(32), dim3(256), 0, s, qkv, qg, qg_stride, beta_alpha,
                       decay_w, bias_w, norm_w, state, hidden, state_snap_base, snap_layer_off, snap_step_stride, eps,
                       tokens);
    return hipGetLastError();
}
hipError_t launch_dn_hist_update_snap(const float* qg, std::size_t qg_stride, float* hist, float* hist_snap_base,
                                      std::size_t snap_layer_off, std::size_t snap_step_stride, int tokens,
                                      hipStream_t s) {
    if (tokens <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_dn_hist_update_snap, dim3(64), dim3(128), 0, s, qg, qg_stride, hist, hist_snap_base,
                       snap_layer_off, snap_step_stride, tokens);
    return hipGetLastError();
}
hipError_t launch_qsa_pool_store(const float* raw_k, std::uint16_t* tail, int tail_slot, bool complete,
                                 std::uint16_t* pooled_out, const float* k_norm, float eps, RopeTable rope,
                                 hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_pool_store, dim3(1), dim3(128), 0, s, raw_k, tail, tail_slot, complete ? 1 : 0,
                       pooled_out, k_norm, eps, rope);
    return hipGetLastError();
}
hipError_t launch_qsa_index_score(const float* raw_q, const std::uint16_t* pooled, int pools, const float* q_norm,
                                  float eps, RopeTable rope, float* scores, hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_index_score, dim3((pools + 255) / 256), dim3(256), 0, s, raw_q, pooled, pools, q_norm,
                       eps, rope, scores);
    return hipGetLastError();
}
hipError_t launch_qsa_qkv_prep(const float* q_gate, const float* k_in, const float* v_in, const float* q_norm,
                               const float* k_norm, float eps, RopeTable rope, float* q_out, std::uint8_t* kv_slot,
                               hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_qkv_prep, dim3(20), dim3(256), 0, s, q_gate, k_in, v_in, q_norm, k_norm, eps, rope,
                       q_out, kv_slot);
    return hipGetLastError();
}
hipError_t launch_qsa_attend(const float* q, const float* q_gate, const std::uint8_t* ring, int ring_slots,
                             const std::uint8_t* spill, const std::int32_t* slot_map, int n_sel, float* context,
                             hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_attend, dim3(16), dim3(256), 0, s, q, q_gate, ring, ring_slots, spill, slot_map, n_sel,
                       context);
    return hipGetLastError();
}
hipError_t launch_moe_route_top8(const float* logits, std::size_t stride, std::int32_t* chosen, float* weights,
                                 int tokens, hipStream_t s) {
    hipLaunchKernelGGL(k_route_top8, dim3(tokens), dim3(64), 0, s, logits, stride, chosen, weights);
    return hipGetLastError();
}
hipError_t launch_silu_mul(const float* gate_up, std::size_t stride, float* out, std::size_t n, int tokens,
                           hipStream_t s) {
    hipLaunchKernelGGL(k_silu_mul, dim3((n + 255) / 256, tokens), dim3(256), 0, s, gate_up, stride, out, n);
    return hipGetLastError();
}
hipError_t launch_moe_finalize(float* residual, const float* routed_gpu, const float* routed_cpu,
                               const float* shared_out, const float* logits, std::size_t logits_stride,
                               const float* inject, int tokens, hipStream_t s, const std::int32_t* has_cpu) {
    hipLaunchKernelGGL(k_moe_finalize, dim3(8, tokens), dim3(256), 0, s, residual, routed_gpu, routed_cpu, shared_out,
                       logits, logits_stride, inject, has_cpu);
    return hipGetLastError();
}

hipError_t launch_hybrid_dispatch(HybridMailbox* d_mbox, const std::uint8_t* const* layer_vram_ptrs,
                                  const std::int32_t* chosen, const float* wts, const float* x_in, int layer,
                                  int tokens, hipStream_t s) {
    hipLaunchKernelGGL(k_hybrid_dispatch, dim3(1), dim3(256), 0, s, d_mbox, layer_vram_ptrs, chosen, wts, x_in, layer,
                       tokens);
    return hipGetLastError();
}

hipError_t launch_hybrid_wait(HybridMailbox* d_mbox, int layer, hipStream_t s) {
    hipLaunchKernelGGL(k_hybrid_wait, dim3(1), dim3(64), 0, s, d_mbox, layer);
    return hipGetLastError();
}
hipError_t launch_argmax(const float* logits, std::size_t n, std::uint32_t* out, hipStream_t s) {
    hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, s, logits, n, out);
    return hipGetLastError();
}
hipError_t launch_argmax_prob(const float* logits, std::size_t n, std::uint32_t* out_idx, float* out_prob,
                              hipStream_t s) {
    hipLaunchKernelGGL(k_argmax_prob, dim3(1), dim3(1024), 0, s, logits, n, out_idx, out_prob);
    return hipGetLastError();
}

hipError_t launch_ple_step_dyn(const float* key, const float* value, const float* norm_key, const float* norm_query,
                               const float* norm_conv, const float* conv_w, float* history, const DecodeMeta* meta,
                               float* residual, float eps, hipStream_t s) {
    hipLaunchKernelGGL(k_ple_dyn, dim3(4), dim3(256), 0, s, key, value, norm_key, norm_query, norm_conv, conv_w,
                       history, meta, residual, eps);
    return hipGetLastError();
}

hipError_t launch_qsa_pool_store_dyn(const float* raw_k, std::uint16_t* tail, std::uint16_t* pooled_base,
                                     const float* k_norm, float eps, const float* inv_freq, const DecodeMeta* meta,
                                     hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_pool_store_dyn, dim3(1), dim3(128), 0, s, raw_k, tail, pooled_base, k_norm, eps,
                       inv_freq, meta);
    return hipGetLastError();
}

hipError_t launch_qsa_qkv_prep_dyn(const float* q_gate, const float* k_in, const float* v_in, const float* q_norm,
                                   const float* k_norm, float eps, const float* inv_freq, const DecodeMeta* meta,
                                   float* q_out, std::uint8_t* ring, hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_qkv_prep_dyn, dim3(20), dim3(256), 0, s, q_gate, k_in, v_in, q_norm, k_norm, eps,
                       inv_freq, meta, q_out, ring);
    return hipGetLastError();
}

hipError_t launch_qsa_attend_dyn(const float* q, const float* q_gate, const std::uint8_t* ring,
                                 const DecodeMeta* meta, float* context, hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_attend_dyn, dim3(16), dim3(256), 0, s, q, q_gate, ring, meta, context);
    return hipGetLastError();
}

// ---- Batched QSA prefill kernels ----
namespace {

__global__ __launch_bounds__(128) void k_qsa_pool_store_batch(const float* kvi_all, std::uint16_t* tail,
                                                              std::uint16_t* pooled_base, const float* knorm,
                                                              float eps, const float* inv_freq, int pos0, int n) {
    __shared__ float sm[2];
    __shared__ float row[128];
    const int i = threadIdx.x;
    for (int t = 0; t < n; ++t) {
        const int p = pos0 + t;
        const int tail_size = (p + 1) & 3;
        const float cur = kvi_all[static_cast<size_t>(t) * 1664 + 1536 + i];
        if (tail_size != 0) {
            tail[(tail_size - 1) * 128 + i] = f2h(cur);
            __syncthreads();
            continue;
        }
        const float v = (h2f(tail[i]) + h2f(tail[128 + i]) + h2f(tail[256 + i]) + cur) * 0.25f;
        const float ss = block_sum<2>(v * v, sm);
        const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
        row[i] = v * scale * knorm[i];
        __syncthreads();
        float outv = row[i];
        if (i < 64) {
            const int j = i & 31;
            float s, c;
            sincosf(static_cast<float>(p - 3) * inv_freq[j], &s, &c);
            outv = (i < 32) ? (row[j] * c - row[j + 32] * s) : (row[j] * s + row[j + 32] * c);
        }
        pooled_base[static_cast<size_t>(p >> 2) * 128 + i] = f2h(outv);
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void k_qsa_qkv_prep_batch(const float* aq_all, const float* kvi_all,
                                                            const float* qnorm, const float* knorm, float eps,
                                                            const float* inv_freq, int pos0, int ring_slots,
                                                            float* q_all, std::uint8_t* ring) {
    __shared__ float sm[4];
    __shared__ float row[256];
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int sub = i >> 5;
    const int p = pos0 + t;
    const float* q_gate = aq_all + static_cast<size_t>(t) * 8192;
    const float* k_in = kvi_all + static_cast<size_t>(t) * 1664;
    const float* v_in = k_in + 512;
    float* q_out = q_all + static_cast<size_t>(t) * 4096;
    std::uint8_t* slot = ring + static_cast<size_t>(p % ring_slots) * 1088;
    if (b < 18) {
        const bool is_q = b < 16;
        const float x = is_q ? q_gate[b * 512 + i] : k_in[(b - 16) * 256 + i];
        const float ss = block_sum<4>(x * x, sm);
        const float scale = 1.0f / sqrtf(ss / 256.0f + eps);
        row[i] = x * scale * (is_q ? qnorm[i] : knorm[i]);
        __syncthreads();
        if (i < 32) {
            float s, c;
            sincosf(static_cast<float>(p) * inv_freq[i], &s, &c);
            const float a = row[i], d = row[i + 32];
            row[i] = a * c - d * s;
            row[i + 32] = a * s + d * c;
        }
        __syncthreads();
        if (is_q) {
            q_out[b * 256 + i] = row[i];
        } else {
            const int g = b - 16;
            quantize_q8_0_block(row[i], reinterpret_cast<std::uint16_t*>(slot) + g * 8 + sub,
                                reinterpret_cast<std::int8_t*>(slot + 32) + g * 256 + sub * 32);
        }
    } else {
        const int g = b - 18;
        quantize_q8_0_block(v_in[g * 256 + i], reinterpret_cast<std::uint16_t*>(slot + 544) + g * 8 + sub,
                            reinterpret_cast<std::int8_t*>(slot + 576) + g * 256 + sub * 32);
    }
}

__global__ __launch_bounds__(256) void k_qsa_index_score_batch(const float* kvi_all, const std::uint16_t* pooled,
                                                               int max_pools, const float* qnorm, float eps,
                                                               const float* inv_freq, int pos0, float* scores_all) {
    __shared__ float qn[512];
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int pools = (pos + 1) >> 2;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const float* raw_q = kvi_all + static_cast<size_t>(t) * 1664 + 1024;
    {
        const float a = raw_q[wave * 128 + lane], b = raw_q[wave * 128 + lane + 64];
        float ss = a * a + b * b;
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 64);
        const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
        qn[wave * 128 + lane] = a * scale * qnorm[lane];
        qn[wave * 128 + lane + 64] = b * scale * qnorm[lane + 64];
    }
    __syncthreads();
    if (lane < 32) {
        float s, c;
        sincosf(static_cast<float>(pos) * inv_freq[lane], &s, &c);
        const float x1 = qn[wave * 128 + lane], x2 = qn[wave * 128 + lane + 32];
        qn[wave * 128 + lane] = x1 * c - x2 * s;
        qn[wave * 128 + lane + 32] = x1 * s + x2 * c;
    }
    __syncthreads();
    const int pool = blockIdx.x * 256 + threadIdx.x;
    if (pool >= pools) return;
    const uint4* kp = reinterpret_cast<const uint4*>(pooled + static_cast<size_t>(pool) * 128);
    float dots[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int c = 0; c < 16; ++c) {
        const uint4 v = kp[c];
        const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lo = h2f(static_cast<std::uint16_t>(words[w] & 0xffff));
            const float hi = h2f(static_cast<std::uint16_t>(words[w] >> 16));
            const int e = c * 8 + w * 2;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                dots[h] = fmaf(lo, qn[h * 128 + e], dots[h]);
                dots[h] = fmaf(hi, qn[h * 128 + e + 1], dots[h]);
            }
        }
    }
    const float weight = 1.0f / sqrtf(128.0f);
    float score = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) score = fmaf(fmaxf(dots[h], 0.0f), weight, score);
    scores_all[static_cast<size_t>(t) * max_pools + pool] = score;
}

__device__ __forceinline__ void qsa_attend_gqa4_impl(const float* q, const float* q_gate, const std::uint8_t* ring,
                                                        int ring_slots, const std::uint8_t* spill,
                                                        const std::int32_t* slot_map, int n_sel, int half_g,
                                                        float* context) {
    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][256];
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int g = half_g >> 1;
    const int h0 = half_g * 4;
    const int blk = lane >> 3;
    constexpr float kLog2eScale = (1.0f / 16.0f) * 1.4426950408889634f;
    float qv[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + (h0 + k) * 256 + lane * 4);
        qv[k][0] = q4.x * kLog2eScale;
        qv[k][1] = q4.y * kLog2eScale;
        qv[k][2] = q4.z * kLog2eScale;
        qv[k][3] = q4.w * kLog2eScale;
    }
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.f, 0.f, 0.f, 0.f};
    float o[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int j = wave; j < n_sel; j += 4) {
        const int slot = slot_map ? slot_map[j] : (j % ring_slots);
        const std::uint8_t* base = slot >= 0 ? ring + static_cast<size_t>(slot) * 1088
                                             : spill + static_cast<size_t>(-(slot + 1)) * 1088;
        const float kd = h2f(reinterpret_cast<const std::uint16_t*>(base)[g * 8 + blk]);
        const float vd = h2f(reinterpret_cast<const std::uint16_t*>(base + 544)[g * 8 + blk]);
        const std::uint32_t kw = *reinterpret_cast<const std::uint32_t*>(base + 32 + g * 256 + lane * 4);
        const std::uint32_t vw = *reinterpret_cast<const std::uint32_t*>(base + 576 + g * 256 + lane * 4);
        const float kf[4] = {static_cast<float>(static_cast<std::int8_t>(kw & 0xffu)),
                             static_cast<float>(static_cast<std::int8_t>((kw >> 8) & 0xffu)),
                             static_cast<float>(static_cast<std::int8_t>((kw >> 16) & 0xffu)),
                             static_cast<float>(static_cast<std::int8_t>(kw >> 24))};
        const float vf[4] = {static_cast<float>(static_cast<std::int8_t>(vw & 0xffu)) * vd,
                             static_cast<float>(static_cast<std::int8_t>((vw >> 8) & 0xffu)) * vd,
                             static_cast<float>(static_cast<std::int8_t>((vw >> 16) & 0xffu)) * vd,
                             static_cast<float>(static_cast<std::int8_t>(vw >> 24)) * vd};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float dot = (kf[0] * qv[k][0] + kf[1] * qv[k][1] + kf[2] * qv[k][2] + kf[3] * qv[k][3]) * kd;
#pragma unroll
            for (int d = 32; d > 0; d >>= 1) dot += __shfl_xor(dot, d, 64);
            const float m_new = fmaxf(m[k], dot);
            const float corr = exp2f(m[k] - m_new);
            const float p = exp2f(dot - m_new);
            l[k] = l[k] * corr + p;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[k][e] = o[k][e] * corr + p * vf[e];
            m[k] = m_new;
        }
    }
    const int d = threadIdx.x;
    for (int k = 0; k < 4; ++k) {
        if (lane == 0) {
            sm_m[wave] = m[k];
            sm_l[wave] = l[k];
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) sm_o[wave][lane * 4 + e] = o[k][e];
        __syncthreads();
        const float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float L = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float f = sm_m[w] == -INFINITY ? 0.0f : exp2f(sm_m[w] - M);
            L += sm_l[w] * f;
            O += sm_o[w][d] * f;
        }
        const int h = h0 + k;
        context[h * 256 + d] = (O / L) * sigmoidf_(q_gate[h * 512 + 256 + d]);
        if (k < 3) __syncthreads();
    }
}

__global__ __launch_bounds__(256) void k_qsa_attend_causal_batch(const float* q_all, const float* aq_all,
                                                                 const std::uint8_t* ring, int ring_slots, int pos0,
                                                                 float* ctx_all) {
    const int half_g = blockIdx.x, t = blockIdx.y;
    qsa_attend_gqa4_impl(q_all + static_cast<size_t>(t) * 4096, aq_all + static_cast<size_t>(t) * 8192, ring,
                         ring_slots, nullptr, nullptr, pos0 + t + 1, half_g,
                         ctx_all + static_cast<size_t>(t) * 4096);
}

__global__ __launch_bounds__(256) void k_qsa_attend_mapped_batch(const float* q_all, const float* aq_all,
                                                                 const std::uint8_t* ring, int ring_slots,
                                                                 const std::uint8_t* spill,
                                                                 const std::int32_t* slot_maps,
                                                                 const std::int32_t* n_sels, int map_stride,
                                                                 float* ctx_all) {
    const int half_g = blockIdx.x, t = blockIdx.y;
    qsa_attend_gqa4_impl(q_all + static_cast<size_t>(t) * 4096, aq_all + static_cast<size_t>(t) * 8192, ring,
                         ring_slots, spill, slot_maps + static_cast<size_t>(t) * map_stride, n_sels[t], half_g,
                         ctx_all + static_cast<size_t>(t) * 4096);
}

} // namespace

hipError_t launch_qsa_pool_store_batch(const float* kvi_all, std::uint16_t* tail, std::uint16_t* pooled_base,
                                       const float* k_norm, float eps, const float* inv_freq, int pos0, int n,
                                       hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_pool_store_batch, dim3(1), dim3(128), 0, s, kvi_all, tail, pooled_base, k_norm, eps,
                       inv_freq, pos0, n);
    return hipGetLastError();
}

hipError_t launch_qsa_qkv_prep_batch(const float* aq_all, const float* kvi_all, const float* q_norm,
                                     const float* k_norm, float eps, const float* inv_freq, int pos0, int ring_slots,
                                     int n, float* q_all, std::uint8_t* ring, hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_qkv_prep_batch, dim3(20, n), dim3(256), 0, s, aq_all, kvi_all, q_norm, k_norm, eps,
                       inv_freq, pos0, ring_slots, q_all, ring);
    return hipGetLastError();
}

hipError_t launch_qsa_index_score_batch(const float* kvi_all, const std::uint16_t* pooled, int max_pools,
                                        const float* q_norm, float eps, const float* inv_freq, int pos0, int n,
                                        float* scores_all, hipStream_t s) {
    if (n <= 0 || max_pools <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_index_score_batch, dim3((max_pools + 255) / 256, n), dim3(256), 0, s, kvi_all, pooled,
                       max_pools, q_norm, eps, inv_freq, pos0, scores_all);
    return hipGetLastError();
}

hipError_t launch_qsa_attend_causal_batch(const float* q_all, const float* aq_all, const std::uint8_t* ring,
                                          int ring_slots, int pos0, int n, float* ctx_all, hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_attend_causal_batch, dim3(4, n), dim3(256), 0, s, q_all, aq_all, ring, ring_slots, pos0,
                       ctx_all);
    return hipGetLastError();
}

hipError_t launch_qsa_attend_mapped_batch(const float* q_all, const float* aq_all, const std::uint8_t* ring,
                                          int ring_slots, const std::uint8_t* spill, const std::int32_t* slot_maps,
                                          const std::int32_t* n_sels, int map_stride, int n, float* ctx_all,
                                          hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_attend_mapped_batch, dim3(4, n), dim3(256), 0, s, q_all, aq_all, ring, ring_slots,
                       spill, slot_maps, n_sels, map_stride, ctx_all);
    return hipGetLastError();
}

namespace {

__global__ __launch_bounds__(1024) void k_argmax_batch(const float* logits, size_t stride, size_t n,
                                                       std::uint32_t* out) {
    __shared__ float sv[16];
    __shared__ std::uint32_t si[16];
    const float* row = logits + static_cast<size_t>(blockIdx.x) * stride;
    float best = -INFINITY;
    std::uint32_t bi = 0xffffffffu;
    for (size_t i = threadIdx.x; i < n; i += 1024) {
        const float v = row[i];
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = static_cast<std::uint32_t>(i);
        }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best, off, 64);
        const std::uint32_t oi = __shfl_xor(bi, off, 64);
        if (ov > best || (ov == best && oi < bi)) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 63) == 0) {
        sv[threadIdx.x >> 6] = best;
        si[threadIdx.x >> 6] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0];
        std::uint32_t idx = si[0];
        for (int w = 1; w < 16; ++w) {
            if (sv[w] > b || (sv[w] == b && si[w] < idx)) {
                b = sv[w];
                idx = si[w];
            }
        }
        out[blockIdx.x] = idx;
    }
}

__global__ __launch_bounds__(256) void k_mtp_eh_prep(const float* emb, const float* h_res, const float* enorm_w,
                                                     const float* hnorm_w, float eps, float* eh_in) {
    __shared__ float sm[4];
    const int t = blockIdx.x;
    const int i = threadIdx.x;
    const float* eb = emb + static_cast<size_t>(t) * 2048;
    const float* hb = h_res + static_cast<size_t>(t) * 8192;

    float se = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = eb[k * 256 + i];
        se += v * v;
    }
    const float inv_e = 1.0f / sqrtf(block_sum<4>(se, sm) / 2048.0f + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = k * 256 + i;
        const float ev = eb[idx] * inv_e * enorm_w[idx];
        for (int s = 0; s < 4; ++s) {
            eh_in[(static_cast<size_t>(t) * 4 + s) * 4096 + idx] = ev;
        }
    }

    float sh = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const float v = hb[k * 256 + i];
        sh += v * v;
    }
    const float inv_h = 1.0f / sqrtf(block_sum<4>(sh, sm) / 8192.0f + eps);
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sub = k * 256 + i;
            const int idx = s * 2048 + sub;
            eh_in[(static_cast<size_t>(t) * 4 + s) * 4096 + 2048 + sub] = hb[idx] * inv_h * hnorm_w[idx];
        }
    }
}

__global__ __launch_bounds__(256) void k_argmax_batch_s1(const float* logits, size_t stride, size_t n4,
                                                          float* tmp_vals, std::uint32_t* tmp_idxs) {
    __shared__ float sv[4];
    __shared__ std::uint32_t si[4];
    const int t = blockIdx.y;
    const float4* row4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(t) * stride);
    float best = -INFINITY;
    std::uint32_t bi = 0xffffffffu;
    const size_t start4 = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t step4 = 64u * 256u;
    for (size_t i4 = start4; i4 < n4; i4 += step4) {
        const float4 v4 = row4[i4];
        const std::uint32_t b = static_cast<std::uint32_t>(i4 << 2);
        if (v4.x > best || (v4.x == best && b < bi)) { best = v4.x; bi = b; }
        if (v4.y > best || (v4.y == best && b + 1 < bi)) { best = v4.y; bi = b + 1; }
        if (v4.z > best || (v4.z == best && b + 2 < bi)) { best = v4.z; bi = b + 2; }
        if (v4.w > best || (v4.w == best && b + 3 < bi)) { best = v4.w; bi = b + 3; }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best, off, 64);
        const std::uint32_t oi = __shfl_xor(bi, off, 64);
        if (ov > best || (ov == best && oi < bi)) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 63) == 0) {
        sv[threadIdx.x >> 6] = best;
        si[threadIdx.x >> 6] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0];
        std::uint32_t idx = si[0];
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > b || (sv[w] == b && si[w] < idx)) {
                b = sv[w];
                idx = si[w];
            }
        }
        tmp_vals[t * 64 + blockIdx.x] = b;
        tmp_idxs[t * 64 + blockIdx.x] = idx;
    }
}

__global__ __launch_bounds__(64) void k_argmax_batch_s2(const float* tmp_vals, const std::uint32_t* tmp_idxs,
                                                         std::uint32_t* out) {
    const int t = blockIdx.x;
    const int i = threadIdx.x;
    float best = tmp_vals[t * 64 + i];
    std::uint32_t bi = tmp_idxs[t * 64 + i];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best, off, 64);
        const std::uint32_t oi = __shfl_xor(bi, off, 64);
        if (ov > best || (ov == best && oi < bi)) {
            best = ov;
            bi = oi;
        }
    }
    if (i == 0) out[t] = bi;
}

} // namespace

hipError_t launch_argmax_batch(const float* logits, std::size_t stride, std::size_t n, int tokens, std::uint32_t* out,
                               hipStream_t s, void* tmp) {
    if (tokens <= 0) return hipSuccess;
    if (tmp != nullptr && (n & 3) == 0 && (stride & 3) == 0 && n >= 16384) {
        float* tmp_vals = static_cast<float*>(tmp);
        std::uint32_t* tmp_idxs = reinterpret_cast<std::uint32_t*>(tmp_vals + static_cast<std::size_t>(tokens) * 64);
        hipLaunchKernelGGL(k_argmax_batch_s1, dim3(64, tokens), dim3(256), 0, s, logits, stride, n >> 2, tmp_vals,
                           tmp_idxs);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return e;
        hipLaunchKernelGGL(k_argmax_batch_s2, dim3(tokens), dim3(64), 0, s, tmp_vals, tmp_idxs, out);
        return hipGetLastError();
    }
    hipLaunchKernelGGL(k_argmax_batch, dim3(tokens), dim3(1024), 0, s, logits, stride, n, out);
    return hipGetLastError();
}

hipError_t launch_mtp_eh_prep(const float* emb, const float* h_res, const float* enorm_w, const float* hnorm_w,
                              float eps, float* eh_in, int tokens, hipStream_t s) {
    if (tokens <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_mtp_eh_prep, dim3(tokens), dim3(256), 0, s, emb, h_res, enorm_w, hnorm_w, eps, eh_in);
    return hipGetLastError();
}

namespace {

__global__ __launch_bounds__(128) void k_qsa_pool_store_verify_snap_dyn(
    const float* kvi_all, std::uint16_t* tail, std::uint16_t* pooled_base, std::uint16_t* tail_snap_base,
    int qsa_layer_idx, const float* knorm, float eps, const float* inv_freq, const DecodeMeta* meta, int n) {
    __shared__ float sm[2];
    __shared__ float row[128];
    const int i = threadIdx.x;
    const int pos0 = meta->pos;
    for (int t = 0; t < n; ++t) {
        const int p = pos0 + t;
        const int tail_size = (p + 1) & 3;
        const float cur = kvi_all[static_cast<size_t>(t) * 1664 + 1536 + i];
        if (tail_size != 0) {
            tail[(tail_size - 1) * 128 + i] = f2h(cur);
            __syncthreads();
        } else {
            const float v = (h2f(tail[i]) + h2f(tail[128 + i]) + h2f(tail[256 + i]) + cur) * 0.25f;
            const float ss = block_sum<2>(v * v, sm);
            const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
            row[i] = v * scale * knorm[i];
            __syncthreads();
            float outv = row[i];
            if (i < 64) {
                const int j = i & 31;
                float s, c;
                sincosf(static_cast<float>(p - 3) * inv_freq[j], &s, &c);
                outv = (i < 32) ? (row[j] * c - row[j + 32] * s) : (row[j] * s + row[j + 32] * c);
            }
            pooled_base[static_cast<size_t>(p >> 2) * 128 + i] = f2h(outv);
            __syncthreads();
        }
        if (t < n - 1) {
            std::uint16_t* dst = tail_snap_base + static_cast<size_t>(t * 10 + qsa_layer_idx) * 3 * 128;
            dst[0 + i] = tail[0 + i];
            dst[128 + i] = tail[128 + i];
            dst[256 + i] = tail[256 + i];
        }
    }
}

__global__ __launch_bounds__(256) void k_qsa_qkv_prep_batch_dyn(const float* aq_all, const float* kvi_all,
                                                                const float* qnorm, const float* knorm, float eps,
                                                                const float* inv_freq, const DecodeMeta* meta,
                                                                float* q_all, std::uint8_t* ring) {
    __shared__ float sm[4];
    __shared__ float row[256];
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int sub = i >> 5;
    const int p = meta->pos + t;
    const float* q_gate = aq_all + static_cast<size_t>(t) * 8192;
    const float* k_in = kvi_all + static_cast<size_t>(t) * 1664;
    const float* v_in = k_in + 512;
    float* q_out = q_all + static_cast<size_t>(t) * 4096;
    std::uint8_t* slot = ring + static_cast<size_t>(p % meta->ring_slots) * 1088;
    if (b < 18) {
        const bool is_q = b < 16;
        const float x = is_q ? q_gate[b * 512 + i] : k_in[(b - 16) * 256 + i];
        const float ss = block_sum<4>(x * x, sm);
        const float scale = 1.0f / sqrtf(ss / 256.0f + eps);
        row[i] = x * scale * (is_q ? qnorm[i] : knorm[i]);
        __syncthreads();
        if (i < 32) {
            float s, c;
            sincosf(static_cast<float>(p) * inv_freq[i], &s, &c);
            const float a = row[i], d = row[i + 32];
            row[i] = a * c - d * s;
            row[i + 32] = a * s + d * c;
        }
        __syncthreads();
        if (is_q) {
            q_out[b * 256 + i] = row[i];
        } else {
            const int g = b - 16;
            quantize_q8_0_block(row[i], reinterpret_cast<std::uint16_t*>(slot) + g * 8 + sub,
                                reinterpret_cast<std::int8_t*>(slot + 32) + g * 256 + sub * 32);
        }
    } else {
        const int g = b - 18;
        quantize_q8_0_block(v_in[g * 256 + i], reinterpret_cast<std::uint16_t*>(slot + 544) + g * 8 + sub,
                            reinterpret_cast<std::int8_t*>(slot + 576) + g * 256 + sub * 32);
    }
}

__global__ __launch_bounds__(256) void k_qsa_attend_causal_batch_dyn_h1(const float* q_all, const float* aq_all,
                                                                        const std::uint8_t* ring,
                                                                        const DecodeMeta* meta, float* ctx_all) {
    const int t = blockIdx.y;
    qsa_attend_impl(q_all + static_cast<size_t>(t) * 4096, aq_all + static_cast<size_t>(t) * 8192, ring,
                    meta->ring_slots, nullptr, nullptr, meta->pos + t + 1,
                    ctx_all + static_cast<size_t>(t) * 4096);
}

__global__ __launch_bounds__(128) void k_qsa_pool_store_batch_dyn(const float* kvi_all, std::uint16_t* tail,
                                                                   std::uint16_t* pooled_base, const float* knorm,
                                                                   float eps, const float* inv_freq,
                                                                   const DecodeMeta* meta, int n) {
    __shared__ float sm[2];
    __shared__ float row[128];
    const int i = threadIdx.x;
    const int pos0 = meta->pos;
    for (int t = 0; t < n; ++t) {
        const int p = pos0 + t;
        const int tail_size = (p + 1) & 3;
        const float cur = kvi_all[static_cast<size_t>(t) * 1664 + 1536 + i];
        if (tail_size != 0) {
            tail[(tail_size - 1) * 128 + i] = f2h(cur);
            __syncthreads();
            continue;
        }
        const float v = (h2f(tail[i]) + h2f(tail[128 + i]) + h2f(tail[256 + i]) + cur) * 0.25f;
        const float ss = block_sum<2>(v * v, sm);
        const float scale = 1.0f / sqrtf(ss / 128.0f + eps);
        row[i] = v * scale * knorm[i];
        __syncthreads();
        float outv = row[i];
        if (i < 64) {
            const int j = i & 31;
            float s, c;
            sincosf(static_cast<float>(p - 3) * inv_freq[j], &s, &c);
            outv = (i < 32) ? (row[j] * c - row[j + 32] * s) : (row[j] * s + row[j + 32] * c);
        }
        pooled_base[static_cast<size_t>(p >> 2) * 128 + i] = f2h(outv);
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void k_qsa_kv_prep_batch_dyn(const float* kvi_all, const float* knorm, float eps,
                                                               const float* inv_freq, const DecodeMeta* meta,
                                                               std::uint8_t* ring) {
    __shared__ float sm[4];
    __shared__ float row[256];
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int sub = i >> 5;
    const int p = meta->pos + t;
    const float* k_in = kvi_all + static_cast<size_t>(t) * 1664;
    const float* v_in = k_in + 512;
    std::uint8_t* slot = ring + static_cast<size_t>(p % meta->ring_slots) * 1088;
    if (b < 2) {
        const float x = k_in[b * 256 + i];
        const float ss = block_sum<4>(x * x, sm);
        const float scale = 1.0f / sqrtf(ss / 256.0f + eps);
        row[i] = x * scale * knorm[i];
        __syncthreads();
        if (i < 32) {
            float s, c;
            sincosf(static_cast<float>(p) * inv_freq[i], &s, &c);
            const float a = row[i], d = row[i + 32];
            row[i] = a * c - d * s;
            row[i + 32] = a * s + d * c;
        }
        __syncthreads();
        quantize_q8_0_block(row[i], reinterpret_cast<std::uint16_t*>(slot) + b * 8 + sub,
                            reinterpret_cast<std::int8_t*>(slot + 32) + b * 256 + sub * 32);
    } else {
        const int g = b - 2;
        quantize_q8_0_block(v_in[g * 256 + i], reinterpret_cast<std::uint16_t*>(slot + 544) + g * 8 + sub,
                            reinterpret_cast<std::int8_t*>(slot + 576) + g * 256 + sub * 32);
    }
}

} // namespace

hipError_t launch_ple_verify_snap_dyn(const float* key_all, const float* val_all, const float* norm_key,
                                      const float* norm_query, const float* norm_conv, const float* conv_w,
                                      float* history, float* hist_snap_base, const DecodeMeta* meta, float* res_all,
                                      float eps, int n, hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_ple_verify_snap_dyn, dim3(4), dim3(256), 0, s, key_all, val_all, norm_key, norm_query,
                       norm_conv, conv_w, history, hist_snap_base, meta, res_all, eps, n);
    return hipGetLastError();
}

hipError_t launch_qsa_pool_store_verify_snap_dyn(const float* kvi_all, std::uint16_t* tail, std::uint16_t* pooled_base,
                                                 std::uint16_t* tail_snap_base, int qsa_layer_idx, const float* k_norm,
                                                 float eps, const float* inv_freq, const DecodeMeta* meta, int n,
                                                 hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_pool_store_verify_snap_dyn, dim3(1), dim3(128), 0, s, kvi_all, tail, pooled_base,
                       tail_snap_base, qsa_layer_idx, k_norm, eps, inv_freq, meta, n);
    return hipGetLastError();
}

hipError_t launch_qsa_qkv_prep_batch_dyn(const float* aq_all, const float* kvi_all, const float* q_norm,
                                         const float* k_norm, float eps, const float* inv_freq, const DecodeMeta* meta,
                                         int n, float* q_all, std::uint8_t* ring, hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_qkv_prep_batch_dyn, dim3(20, n), dim3(256), 0, s, aq_all, kvi_all, q_norm, k_norm, eps,
                       inv_freq, meta, q_all, ring);
    return hipGetLastError();
}

hipError_t launch_qsa_attend_causal_batch_dyn(const float* q_all, const float* aq_all, const std::uint8_t* ring,
                                              const DecodeMeta* meta, int n, float* ctx_all, hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_attend_causal_batch_dyn_h1, dim3(16, n), dim3(256), 0, s, q_all, aq_all, ring, meta,
                       ctx_all);
    return hipGetLastError();
}

hipError_t launch_qsa_pool_store_batch_dyn(const float* kvi_all, std::uint16_t* tail, std::uint16_t* pooled_base,
                                           const float* k_norm, float eps, const float* inv_freq,
                                           const DecodeMeta* meta, int n, hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_pool_store_batch_dyn, dim3(1), dim3(128), 0, s, kvi_all, tail, pooled_base, k_norm, eps,
                       inv_freq, meta, n);
    return hipGetLastError();
}

hipError_t launch_qsa_kv_prep_batch_dyn(const float* kvi_all, const float* k_norm, float eps, const float* inv_freq,
                                        const DecodeMeta* meta, int n, std::uint8_t* ring, hipStream_t s) {
    if (n <= 0) return hipSuccess;
    hipLaunchKernelGGL(k_qsa_kv_prep_batch_dyn, dim3(4, n), dim3(256), 0, s, kvi_all, k_norm, eps, inv_freq, meta,
                       ring);
    return hipGetLastError();
}

} // namespace gfx900
