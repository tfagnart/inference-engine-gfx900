#include "hip_iq3_xxs.hpp"

// Portions derived from ggml's IQ3_XXS dot products against Q8_K activations:
// ggml/src/ggml-cpu/arch/x86/quants.c (AVX2) and the iq3xxs_grid, ksigns_iq2xs
// and kmask_iq2xs tables from ggml/src/ggml-common.h.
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
#define GGML_COMMON_DECL_HIP
#include "ggml-common.h"
#undef GGML_COMMON_DECL_HIP

#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"
#undef GGML_COMMON_IMPL_HIP

namespace gfx900 {
namespace {

constexpr std::size_t kWavefront = 64;
constexpr std::size_t kLanesPerRow = 8;
constexpr std::size_t kMaxRows = std::numeric_limits<std::uint32_t>::max() / kWavefront * kLanesPerRow;
static_assert(sizeof(block_iq3_xxs) == 98 && sizeof(block_q8_K) == 292 && QK_K == 256);

// Eight lanes per row mirror the pinned AVX2 dot: each lane accumulates
// one quartet per subgroup, with an exact integer sum and one FMA per block.
// Rows past the end repeat the last row to keep the wavefront converged.
__global__ void iq3_xxs_matvec_kernel(const block_iq3_xxs* __restrict__ weights,
                                      const block_q8_K* __restrict__ activation,
                                      float* __restrict__ output, std::size_t rows,
                                      std::size_t blocks_per_row) {
    const std::size_t lane = threadIdx.x;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * kLanesPerRow + lane / kLanesPerRow;
    const std::size_t row_data = row < rows ? row : rows - 1;
    const int k = static_cast<int>(lane % kLanesPerRow);

    float accum = 0.f; // per-lane AVX2 accumulator chain
    for (std::size_t blk = 0; blk < blocks_per_row; ++blk) {
        const block_iq3_xxs* w = weights + row_data * blocks_per_row + blk;
        const block_q8_K* a = activation + blk;

        int32_t sumi = 0;
        for (int sub = 0; sub < QK_K / 32; ++sub) {
            // Blocks are only 2-byte aligned: assemble the scale/signs word byte-wise.
            const uint8_t* gas = w->qs + QK_K / 4 + 4 * static_cast<std::size_t>(sub);
            const uint32_t aux32 = static_cast<uint32_t>(gas[0])
                                 | (static_cast<uint32_t>(gas[1]) << 8)
                                 | (static_cast<uint32_t>(gas[2]) << 16)
                                 | (static_cast<uint32_t>(gas[3]) << 24);
            const uint8_t q3 = w->qs[8 * static_cast<std::size_t>(sub) + static_cast<std::size_t>(k)];
            const int8_t* q8 = a->qs + 32 * static_cast<std::size_t>(sub) + 4 * static_cast<std::size_t>(k);

            const uint32_t grid = iq3xxs_grid[q3];
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * (k >> 1))) & 127];
            int32_t part = 0;
            for (int j = 0; j < 4; ++j) {
                part += static_cast<uint8_t>(grid >> (8 * j)) * q8[j]
                      * ((signs & kmask_iq2xs[(k & 1) * 4 + j]) ? -1 : 1);
            }
            sumi += part * static_cast<int32_t>(2 * (aux32 >> 28) + 1); // integer ls scale
        }

        const float d = __half2float(w->d) * a->d; // rounded before the FMA, like the CPU
        accum = fmaf(d, static_cast<float>(sumi), accum);
    }

    // hsum_float_8 reduction, then the 0.25f scale of the pinned dot product.
    accum += __shfl_xor(accum, 4, static_cast<int>(kLanesPerRow));
    accum += __shfl_xor(accum, 2, static_cast<int>(kLanesPerRow));
    accum += __shfl_xor(accum, 1, static_cast<int>(kLanesPerRow));

    if (row < rows && k == 0) output[row] = 0.25f * accum;
}

// Expert ids travel to the kernel as a by-value parameter, so grouping slices needs no
// extra host-to-device copy. count <= 8 is enforced by the launcher.
struct Iq3BatchIds {
    std::uint32_t id[8];
};

// Groups count expert slices into one launch. Slot = slice*rows + row; slot_data clamps the
// wavefront tail to the last valid (slice, row) pair so every warp stays converged. The dot
// product below is copied verbatim from iq3_xxs_matvec_kernel, so each output row is
// bit-identical to the mono-expert kernel for the same weights and Q8_K activation.
__global__ void iq3_xxs_matvec_batch_kernel(const block_iq3_xxs* __restrict__ weights,
                                            const block_q8_K* __restrict__ activation,
                                            float* __restrict__ output, std::size_t rows,
                                            std::size_t blocks_per_row, std::size_t count,
                                            int per_expert_activation, Iq3BatchIds ids) {
    const std::size_t lane = threadIdx.x;
    const std::size_t slot = static_cast<std::size_t>(blockIdx.x) * kLanesPerRow + lane / kLanesPerRow;
    const std::size_t total = count * rows;
    const std::size_t slot_data = slot < total ? slot : total - 1;
    const int k = static_cast<int>(lane % kLanesPerRow);

    // Slice e owns rows [e*rows, (e+1)*rows); its weights sit at ids[e] * rows * blocks_per_row.
    const std::size_t e = slot_data / rows;
    const std::size_t r = slot_data % rows;
    const block_iq3_xxs* w_base = weights + (static_cast<std::size_t>(ids.id[e]) * rows + r) * blocks_per_row;
    const block_q8_K* a_base = per_expert_activation ? activation + e * blocks_per_row : activation;

    float accum = 0.f; // per-lane AVX2 accumulator chain
    for (std::size_t blk = 0; blk < blocks_per_row; ++blk) {
        const block_iq3_xxs* w = w_base + blk;
        const block_q8_K* a = a_base + blk;

        int32_t sumi = 0;
        for (int sub = 0; sub < QK_K / 32; ++sub) {
            // Blocks are only 2-byte aligned: assemble the scale/signs word byte-wise.
            const uint8_t* gas = w->qs + QK_K / 4 + 4 * static_cast<std::size_t>(sub);
            const uint32_t aux32 = static_cast<uint32_t>(gas[0])
                                 | (static_cast<uint32_t>(gas[1]) << 8)
                                 | (static_cast<uint32_t>(gas[2]) << 16)
                                 | (static_cast<uint32_t>(gas[3]) << 24);
            const uint8_t q3 = w->qs[8 * static_cast<std::size_t>(sub) + static_cast<std::size_t>(k)];
            const int8_t* q8 = a->qs + 32 * static_cast<std::size_t>(sub) + 4 * static_cast<std::size_t>(k);

            const uint32_t grid = iq3xxs_grid[q3];
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * (k >> 1))) & 127];
            int32_t part = 0;
            for (int j = 0; j < 4; ++j) {
                part += static_cast<uint8_t>(grid >> (8 * j)) * q8[j]
                      * ((signs & kmask_iq2xs[(k & 1) * 4 + j]) ? -1 : 1);
            }
            sumi += part * static_cast<int32_t>(2 * (aux32 >> 28) + 1); // integer ls scale
        }

        const float d = __half2float(w->d) * a->d; // rounded before the FMA, like the CPU
        accum = fmaf(d, static_cast<float>(sumi), accum);
    }

    // hsum_float_8 reduction, then the 0.25f scale of the pinned dot product.
    accum += __shfl_xor(accum, 4, static_cast<int>(kLanesPerRow));
    accum += __shfl_xor(accum, 2, static_cast<int>(kLanesPerRow));
    accum += __shfl_xor(accum, 1, static_cast<int>(kLanesPerRow));

    if (slot < total && k == 0) output[slot] = 0.25f * accum;
}

} // namespace

hipError_t launch_iq3_xxs_matvec(const void* weights, const void* activation, float* output,
                                 std::size_t width, std::size_t rows, hipStream_t stream) {
    if (weights == nullptr || activation == nullptr || output == nullptr) return hipErrorInvalidValue;
    if (rows == 0 || width == 0 || width % QK_K != 0) return hipErrorInvalidValue;
    std::size_t blocks_per_row = width / QK_K;
    constexpr auto max_bytes = std::numeric_limits<std::ptrdiff_t>::max();
    if (rows > kMaxRows || blocks_per_row > max_bytes / sizeof(block_iq3_xxs) / rows ||
        blocks_per_row > max_bytes / sizeof(block_q8_K)) return hipErrorInvalidValue;

    const unsigned row_groups = static_cast<unsigned>((rows + kLanesPerRow - 1) / kLanesPerRow);
    void* args[] = {&weights, &activation, &output, &rows, &blocks_per_row};
    return hipLaunchKernel(reinterpret_cast<const void*>(iq3_xxs_matvec_kernel),
                           dim3(row_groups), dim3(static_cast<unsigned>(kWavefront)), args, 0, stream);
}

hipError_t launch_iq3_xxs_matvec_batch(const void* weights, const std::uint32_t* expert_ids,
                                       std::size_t count, const void* activation,
                                       bool per_expert_activation, float* output,
                                       std::size_t width, std::size_t rows, hipStream_t stream) {
    if (weights == nullptr || activation == nullptr || output == nullptr || expert_ids == nullptr) {
        return hipErrorInvalidValue;
    }
    if (count == 0 || count > 8 || rows == 0 || width == 0 || width % QK_K != 0) return hipErrorInvalidValue;
    std::size_t blocks_per_row = width / QK_K;
    if (rows > kMaxRows / count) return hipErrorInvalidValue; // keep count*rows inside the grid bound
    const std::size_t total = count * rows;
    constexpr auto max_bytes = std::numeric_limits<std::ptrdiff_t>::max();
    if (total > kMaxRows || blocks_per_row > max_bytes / sizeof(block_iq3_xxs) / total) return hipErrorInvalidValue;
    // A shared activation needs blocks_per_row Q8_K blocks; per-expert needs count of them.
    const std::size_t activation_sets = per_expert_activation ? count : 1;
    if (blocks_per_row > max_bytes / sizeof(block_q8_K) / activation_sets) return hipErrorInvalidValue;

    Iq3BatchIds ids{};
    for (std::size_t k = 0; k < count; ++k) ids.id[k] = expert_ids[k];
    // Not const: &per_expert feeds the launch args, and const T* does not convert to void*.
    int per_expert = per_expert_activation ? 1 : 0;

    const unsigned row_groups = static_cast<unsigned>((total + kLanesPerRow - 1) / kLanesPerRow);
    void* args[] = {&weights, &activation, &output, &rows, &blocks_per_row, &count, &per_expert, &ids};
    return hipLaunchKernel(reinterpret_cast<const void*>(iq3_xxs_matvec_batch_kernel),
                           dim3(row_groups), dim3(static_cast<unsigned>(kWavefront)), args, 0, stream);
}

} // namespace gfx900
