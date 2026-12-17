#include "hip_q8_vision.hpp"

// Portions derived from ggml's Q8_0 x Q8_0 dot product: the AVX2 lane/FMA/fold
// order of ggml_vec_dot_q8_0_q8_0 in ggml/src/ggml-cpu/arch/x86/quants.c and the
// block_q8_0 layout of ggml/src/ggml-common.h.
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
#include <cmath>
#include <limits>

// ggml-common.h from the pinned checkout (same commit) must be on the include path.
// Only the DECL_HIP half is needed: block_q8_0, no quant tables.
#define GGML_COMMON_DECL_HIP
#include "ggml-common.h"
#undef GGML_COMMON_DECL_HIP

namespace gfx900 {
namespace {

constexpr std::size_t kWavefront = 64;
constexpr std::size_t kLanesPerRow = 8;
constexpr std::size_t kMaxRows = std::numeric_limits<std::uint32_t>::max() / kWavefront * kLanesPerRow;
static_assert(sizeof(block_q8_0) == 34 && QK8_0 == 32);

// Eight lanes per row mirror the pinned AVX2 dot: lane k accumulates quartet k
// of every block with an exact signed int32 sum and one fp32 FMA per block in
// block order, then folds with the hsum_float_8 XOR 4/2/1 order. Columns run
// inside the wavefront so the eight weight rows stay hot across the batch.
// Rows past the end repeat the last row to keep the wavefront converged.
__global__ void q8_vision_matmul_kernel(const block_q8_0* __restrict__ weights,
                                        const block_q8_0* __restrict__ input,
                                        float* __restrict__ output, std::size_t rows,
                                        std::size_t count, std::size_t blocks_per_row) {
    const std::size_t lane = threadIdx.x;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * kLanesPerRow + lane / kLanesPerRow;
    const std::size_t row_data = row < rows ? row : rows - 1;
    const int k = static_cast<int>(lane % kLanesPerRow);
    const block_q8_0* w_row = weights + row_data * blocks_per_row;

    for (std::size_t col = 0; col < count; ++col) {
        const block_q8_0* a_col = input + col * blocks_per_row;
        float accum = 0.f; // per-lane AVX2 accumulator chain
        for (std::size_t blk = 0; blk < blocks_per_row; ++blk) {
            // 34-byte blocks: d is 2-byte aligned, quants stay byte-wise.
            const int8_t* wq = w_row[blk].qs + 4 * static_cast<std::size_t>(k);
            const int8_t* aq = a_col[blk].qs + 4 * static_cast<std::size_t>(k);
            int dot = 0; // signed 4-byte quartet products, exact in int32
            for (int j = 0; j < 4; ++j) dot += wq[j] * aq[j];
            const float d = __half2float(w_row[blk].d) * __half2float(a_col[blk].d);
            accum = fmaf(d, static_cast<float>(dot), accum);
        }
        accum += __shfl_xor(accum, 4, static_cast<int>(kLanesPerRow));
        accum += __shfl_xor(accum, 2, static_cast<int>(kLanesPerRow));
        accum += __shfl_xor(accum, 1, static_cast<int>(kLanesPerRow));
        if (row < rows && k == 0) output[col * rows + row] = accum;
    }
}

} // namespace

hipError_t launch_q8_vision_matmul(const void* weights, const void* input, float* output,
                                   std::size_t width, std::size_t rows, std::size_t count,
                                   hipStream_t stream) {
    if (weights == nullptr || input == nullptr || output == nullptr) return hipErrorInvalidValue;
    if (width == 0 || rows == 0 || count == 0 || width % QK8_0 != 0) return hipErrorInvalidValue;
    std::size_t blocks_per_row = width / QK8_0;
    constexpr auto max_bytes = std::numeric_limits<std::ptrdiff_t>::max();
    if (rows > kMaxRows || blocks_per_row > max_bytes / sizeof(block_q8_0) / rows ||
        blocks_per_row > max_bytes / sizeof(block_q8_0) / count ||
        rows > max_bytes / sizeof(float) / count) return hipErrorInvalidValue;

    const unsigned row_groups = static_cast<unsigned>((rows + kLanesPerRow - 1) / kLanesPerRow);
    void* args[] = {&weights, &input, &output, &rows, &count, &blocks_per_row};
    return hipLaunchKernel(reinterpret_cast<const void*>(q8_vision_matmul_kernel),
                           dim3(row_groups), dim3(static_cast<unsigned>(kWavefront)), args, 0, stream);
}

} // namespace gfx900
