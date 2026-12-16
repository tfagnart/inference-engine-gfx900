#include "hip_iq3_xxs.hpp"

// Portions derived from ggml's IQ3_XXS dot products against Q8_K activations:
// ggml/src/ggml-cpu/quants.c (ggml_vec_dot_iq3_xxs_q8_K_generic), the AVX variant in
// ggml/src/ggml-cpu/arch/x86/quants.c, and the iq3xxs_grid, ksigns_iq2xs and
// kmask_iq2xs tables from ggml/src/ggml-common.h.
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// Source: https://github.com/ggml-org/llama.cpp/tree/ad4b0a3092d6ceec471ec6c973adbba817380351/ggml/src

#include <hip/hip_runtime.h>
#include <limits>

// ggml-common.h from the pinned checkout (same commit) must be on the include path.
#define GGML_COMMON_DECL_HIP
#include "ggml-common.h"
#undef GGML_COMMON_DECL_HIP

#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"
#undef GGML_COMMON_IMPL_HIP

namespace gfx900 {
namespace {

constexpr unsigned kWavefront = 64;
constexpr std::size_t kMaxGridRows = std::numeric_limits<std::uint32_t>::max() / kWavefront;
static_assert(sizeof(block_iq3_xxs) == 98 && sizeof(block_q8_K) == 292 && QK_K == 256);

// One wavefront per row. Each chunk of 64 blocks computes its float terms
// d * bsum in parallel (exact integer bsum per block, like the CPU reference),
// then lane 0 folds the chunk into one running sum in block order, so the float
// chain matches ggml_vec_dot_iq3_xxs_q8_K_generic bit-for-bit at any width.
// shortcut: for fewer than 64 blocks per row the extra lanes idle; split blocks
// across lanes if low-block-count occupancy ever matters.
__global__ void iq3_xxs_matvec_kernel(const block_iq3_xxs* __restrict__ weights,
                                      const block_q8_K* __restrict__ activation,
                                      float* __restrict__ output, std::size_t blocks_per_row) {
    __shared__ float partial[kWavefront];

    const std::size_t row = blockIdx.x;
    const std::size_t tid = threadIdx.x;
    float sumf = 0.f; // only lane 0 advances it

    for (std::size_t base = 0; base < blocks_per_row; base += kWavefront) {
        float term = 0.f;
        const std::size_t blk = base + tid;
        if (blk < blocks_per_row) {
            const block_iq3_xxs* w = weights + row * blocks_per_row + blk;
            const block_q8_K* a = activation + blk;

            int32_t bsum = 0;
            for (int sub = 0; sub < QK_K / 32; ++sub) {
                // Blocks are only 2-byte aligned: assemble the scale/signs word byte-wise.
                const uint8_t* gas = w->qs + QK_K / 4 + 4 * static_cast<std::size_t>(sub);
                const uint32_t aux32 = static_cast<uint32_t>(gas[0])
                                     | (static_cast<uint32_t>(gas[1]) << 8)
                                     | (static_cast<uint32_t>(gas[2]) << 16)
                                     | (static_cast<uint32_t>(gas[3]) << 24);
                const uint8_t* q3 = w->qs + 8 * static_cast<std::size_t>(sub);
                const int8_t* q8 = a->qs + 32 * static_cast<std::size_t>(sub);

                int32_t sumi = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t grid1 = iq3xxs_grid[q3[2 * l + 0]];
                    const uint32_t grid2 = iq3xxs_grid[q3[2 * l + 1]];
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                    const int8_t* q8l = q8 + 8 * l;
                    for (int j = 0; j < 4; ++j) {
                        sumi += static_cast<uint8_t>(grid1 >> (8 * j)) * q8l[j]
                              * ((signs & kmask_iq2xs[j]) ? -1 : 1);
                        sumi += static_cast<uint8_t>(grid2 >> (8 * j)) * q8l[j + 4]
                              * ((signs & kmask_iq2xs[j + 4]) ? -1 : 1);
                    }
                }
                bsum += sumi * static_cast<int32_t>(2 * (aux32 >> 28) + 1); // integer ls scale
            }

            const float d = __half2float(w->d) * a->d;
            term = d * static_cast<float>(bsum);
        }

        partial[tid] = term;
        __syncthreads();
        if (tid == 0) {
            std::size_t count = kWavefront;
            if (base + count > blocks_per_row) count = blocks_per_row - base;
            for (std::size_t i = 0; i < count; ++i) sumf += partial[i];
        }
        __syncthreads();
    }

    if (tid == 0) output[row] = 0.25f * sumf;
}

} // namespace

hipError_t launch_iq3_xxs_matvec(const void* weights, const void* activation, float* output,
                                 std::size_t width, std::size_t rows, hipStream_t stream) {
    if (weights == nullptr || activation == nullptr || output == nullptr) return hipErrorInvalidValue;
    if (rows == 0 || width == 0 || width % QK_K != 0) return hipErrorInvalidValue;
    std::size_t blocks_per_row = width / QK_K;
    constexpr auto max_bytes = std::numeric_limits<std::ptrdiff_t>::max();
    if (rows > kMaxGridRows || blocks_per_row > max_bytes / sizeof(block_iq3_xxs) / rows ||
        blocks_per_row > max_bytes / sizeof(block_q8_K)) return hipErrorInvalidValue;

    void* args[] = {&weights, &activation, &output, &blocks_per_row};
    return hipLaunchKernel(reinterpret_cast<const void*>(iq3_xxs_matvec_kernel),
                           dim3(static_cast<unsigned>(rows)), dim3(kWavefront), args, 0, stream);
}

} // namespace gfx900
