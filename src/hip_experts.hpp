#pragma once

#include <cstddef>
#include <memory>
#include <span>

#include "gguf.hpp"

namespace gfx900 {

// Optional GPU path for the routed IQ3_XXS expert projections and the final Q6_K
// output head. Both kernels and the host-side quantization were validated against
// the pinned CPU dot product on gfx900 (tools/reference/VEGA.md). Not copyable or
// movable.
//
// Construction requires a gfx900 device and the pinned AVX2/FMA ggml CPU build.
// Use from one thread; this backend and the GGUFs must outlive the model.
class HipExperts {
public:
    HipExperts();
    ~HipExperts();

    HipExperts(const HipExperts&) = delete;
    HipExperts& operator=(const HipExperts&) = delete;

    // True for a rank-3 IQ3_XXS tensor with a QK_K-aligned width that this class holds.
    static bool supports(const GgufTensor& tensor) noexcept;

    // Uploads the whole tensor to VRAM once per descriptor and reserves scratch.
    void register_weights(const GgufTensor& tensor);

    // Projects one expert slice: quantizes input to Q8_K on the host with the pinned
    // CPU traits, launches the validated kernel and copies the floats back to output.
    // Input and output must not overlap. Throws on invalid dimensions, non-finite
    // input, an unregistered tensor or any HIP failure; it never falls back to the CPU.
    void matvec(const GgufTensor& tensor, std::span<const float> input, std::span<float> output,
                std::size_t expert);

    // Projects count (1..8) expert slices that share one input in a single grouped launch.
    // input has width shape[0] floats and is quantized once; outputs is count*shape[1]
    // floats laid out [expert][row]. experts holds count distinct-in-range ids (< shape[2]).
    // One H2D, one launch and one D2H per call. Throws on invalid dimensions, non-finite
    // input, an unregistered tensor or any HIP failure; it never falls back to the CPU.
    void matvec_shared(const GgufTensor& tensor, std::span<const float> input, std::span<float> outputs,
                       std::span<const std::size_t> experts);

    // Projects count (1..8) expert slices, each with its own input, in a single grouped
    // launch. inputs is count*shape[0] floats (one width per expert, quantized in expert
    // order); outputs is count*shape[1] floats laid out [expert][row]. experts holds count
    // ids (< shape[2]). One H2D, one launch and one D2H per call. Throws on invalid
    // dimensions, non-finite input, an unregistered tensor or any HIP failure; it never
    // falls back to the CPU.
    void matvec_batch(const GgufTensor& tensor, std::span<const float> inputs, std::span<float> outputs,
                      std::span<const std::size_t> experts);

    // Uploads the Q6_K output projection (vocab rows of model_width) once per
    // descriptor and reserves the head scratch. Deduplicated by tensor pointer
    // like register_weights; requires the output.weight type, shape and size.
    void register_head(const GgufTensor& tensor);

    // Projects the mixed residual: quantizes input (model_width floats) to Q8_K
    // on the host with the pinned CPU traits, launches the validated Q6_K kernel
    // and copies the logits back to output (vocab floats). Input and output must
    // not overlap. Throws on invalid dimensions, non-finite input, an
    // unregistered tensor or any HIP failure; it never falls back to the CPU.
    void project_head(const GgufTensor& tensor, std::span<const float> input, std::span<float> output);

    // Resident weight bytes and tensor count after registration; both include
    // the output head once registered.
    std::size_t resident_bytes() const noexcept;
    std::size_t resident_tensors() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
