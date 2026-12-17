#pragma once

#include <cstddef>

#include <hip/hip_runtime_api.h>

namespace gfx900 {

// Standalone HIP kernel: the Q6_K output-head projection dotted against host-side
// Q8_K activations, reproducing the pinned ggml CPU AVX2/FMA dot product
// ggml_vec_dot_q6_K_q8_K bit for bit (the Debian probe matched all 2,234,880
// logits against the CPU oracle).
//
// weights:    rows Q6_K weight rows resident on the GPU in native GGUF order;
//             each row holds 2048 / QK_K contiguous block_q6_K blocks. The row
//             width is fixed at model_width by the validated kernel.
// activation: 2048 / QK_K contiguous block_q8_K blocks quantized host-side by
//             the pinned ggml CPU; the kernel keeps Q8_K, like the CPU oracle.
// output:     rows floats, scaled as in the pinned CPU dot product.
//
// No allocation, copy or synchronization happens here. Bad arguments return
// hipErrorInvalidValue; HIP launch errors are returned from hipLaunchKernel.
hipError_t launch_q6_head_matvec(const void* weights, const void* activation, float* output,
                                 std::size_t rows, hipStream_t stream = nullptr);

} // namespace gfx900
