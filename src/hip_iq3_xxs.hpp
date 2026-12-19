#pragma once

#include <cstddef>
#include <cstdint>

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

// Groups count (1..8) expert slices of one tensor into a single launch. Each slice
// uses the same arithmetic as launch_iq3_xxs_matvec, so its rows are bit-identical.
// weights points at expert 0; expert_ids[k] (< shape[2], validated by the caller) selects
// slice k with no extra H2D (ids travel as kernel parameters by value). Output is
// contiguous [slice][row], count*rows floats. activation is either one Q8_K matrix shared
// by every slice (per_expert_activation = false) or count back-to-back Q8_K matrices, one
// per slice (true). Bad arguments return hipErrorInvalidValue.
hipError_t launch_iq3_xxs_matvec_batch(const void* weights, const std::uint32_t* expert_ids,
                                       std::size_t count, const void* activation,
                                       bool per_expert_activation, float* output,
                                       std::size_t width, std::size_t rows,
                                       hipStream_t stream = nullptr);

} // namespace gfx900
