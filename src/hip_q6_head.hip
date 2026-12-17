#include "hip_q6_head.hpp"

// Portions derived from ggml's Q6_K dot product against Q8_K activations:
// ggml/src/ggml-cpu/arch/x86/quants.c (AVX2) and block_q6_K / block_q8_K from
// ggml/src/ggml-common.h.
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

namespace gfx900 {
namespace {

// The output head has 2048 input channels.
constexpr unsigned lanes_per_row = 8;
constexpr unsigned wave = 64;
constexpr unsigned rows_per_wave = wave / lanes_per_row;
constexpr unsigned blocks_per_row = 2048 / QK_K;
static_assert(sizeof(block_q6_K) == 210 && sizeof(block_q8_K) == 292);

// Keep the eight FMA chains of ggml_vec_dot_q6_K_q8_K in pinned AVX2.
__global__ void q6_head_matvec_kernel(const block_q6_K* weights, const block_q8_K* activation,
                                      float* output, unsigned rows) {
    const unsigned row = blockIdx.x * rows_per_wave + threadIdx.x / lanes_per_row;
    const unsigned lane = threadIdx.x % lanes_per_row;
    const unsigned row_data = row < rows ? row : rows - 1;
    float result = 0.0f;
    for (unsigned block = 0; block < blocks_per_row; ++block) {
        const auto& w = weights[row_data * blocks_per_row + block];
        const auto& a = activation[block];
        int dot = 0;
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int group = 0; group < 4; ++group) {
                const int scale = w.scales[8 * half + 2 * group + lane / 4];
                int part = 0;
                #pragma unroll
                for (int elem = 0; elem < 4; ++elem) {
                    const int col = 4 * lane + elem;
                    const unsigned low = w.ql[64 * half + 32 * (group % 2) + col];
                    const unsigned high = w.qh[32 * half + col];
                    const int q6 = ((low >> (4 * (group / 2))) & 15) | (((high >> (2 * group)) & 3) << 4);
                    part += q6 * a.qs[128 * half + 32 * group + col];
                }
                dot += part * scale;
            }
        }
        // AVX2 subtracts each adjacent pair of Q8_K sums from its assigned lane.
        dot -= 32 * (w.scales[2 * lane] * a.bsums[2 * lane] +
                     w.scales[2 * lane + 1] * a.bsums[2 * lane + 1]);
        const float scale = __half2float(w.d) * a.d;
        result = fmaf(scale, static_cast<float>(dot), result);
    }
    result += __shfl_xor(result, 4, lanes_per_row);
    result += __shfl_xor(result, 2, lanes_per_row);
    result += __shfl_xor(result, 1, lanes_per_row);
    if (row < rows && lane == 0) output[row] = result;
}

} // namespace

hipError_t launch_q6_head_matvec(const void* weights, const void* activation, float* output,
                                 std::size_t rows, hipStream_t stream) {
    if (weights == nullptr || activation == nullptr || output == nullptr) return hipErrorInvalidValue;
    if (rows == 0 || rows > std::numeric_limits<unsigned>::max() / blocks_per_row) return hipErrorInvalidValue;
    unsigned count = static_cast<unsigned>(rows);
    void* args[] = {&weights, &activation, &output, &count};
    return hipLaunchKernel(reinterpret_cast<const void*>(q6_head_matvec_kernel),
                           dim3((count + rows_per_wave - 1) / rows_per_wave), dim3(wave), args, 0, stream);
}

} // namespace gfx900
