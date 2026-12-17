#pragma once

#include <cstddef>

#include <hip/hip_runtime_api.h>

namespace gfx900 {

// Standalone HIP kernel: batched Q8_0 x Q8_0 matrix multiply for the vision
// projector, reproducing the pinned ggml CPU AVX2 dot product
// ggml_vec_dot_q8_0_q8_0 bit for bit (8 lanes, signed int32 quartet products,
// one fp32 FMA per block in order, hsum_float_8 fold, no extra factor).
//
// weights:   rows weight rows resident on the GPU in native GGUF order; each row
//            holds width / QK8_0 contiguous block_q8_0 blocks back to back. The
//            34-byte blocks carry no alignment beyond the GGUF layout.
// input:     count activation rows quantized host-side by the pinned ggml CPU
//            type traits; each row holds width / QK8_0 contiguous block_q8_0.
// output:    count x rows floats, one contiguous run of rows per activation row:
//            output[i * rows + j] is weight row j dotted with input row i.
//
// No allocation, copy or synchronization happens here. Bad arguments return
// hipErrorInvalidValue; HIP launch errors are returned from hipLaunchKernel.
hipError_t launch_q8_vision_matmul(const void* weights, const void* input, float* output,
                                   std::size_t width, std::size_t rows, std::size_t count,
                                   hipStream_t stream = nullptr);

} // namespace gfx900
