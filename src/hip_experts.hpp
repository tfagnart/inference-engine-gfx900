#pragma once

#include <cstddef>
#include <memory>
#include <span>

#include "gguf.hpp"

namespace gfx900 {

// Optional GPU path for the routed IQ3_XXS expert projections. The IQ3_XXS × Q8_K
// kernel and the host-side quantization were validated against the pinned CPU dot
// product on gfx900 (tools/reference/VEGA.md). Not copyable or movable.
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

    // Resident weight bytes and tensor count after registration.
    std::size_t resident_bytes() const noexcept;
    std::size_t resident_tensors() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
