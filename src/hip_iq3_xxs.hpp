#pragma once

#include <cstddef>

#include <hip/hip_runtime_api.h>

namespace gfx900 {

// Standalone HIP kernel: IQ3_XXS weights dotted against host-side Q8_K activations,
// reproducing the pinned ggml CPU AVX2/FMA dot product ggml_vec_dot_iq3_xxs_q8_K.
//
// weights:    rows IQ3_XXS weight rows already resident on the GPU in native GGUF
//             order; each row holds width / 256 block_iq3_xxs blocks back to back.
// activation: width / 256 contiguous block_q8_K blocks quantized host-side by the
//             pinned ggml CPU; the kernel keeps Q8_K instead of re-quantizing to
//             Q8_1 like stock ggml HIP, which drifts ~0.43% RMS on Vega.
// output:     rows floats, scaled as in the pinned CPU dot product.
//
// No allocation, copy or synchronization happens here. Bad arguments return
// hipErrorInvalidValue; HIP launch errors are returned from hipLaunchKernel.
hipError_t launch_iq3_xxs_matvec(const void* weights, const void* activation,
                                 float* output, std::size_t width, std::size_t rows,
                                 hipStream_t stream = nullptr);

} // namespace gfx900
