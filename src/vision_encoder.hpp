#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "gguf.hpp"

namespace gfx900 {

// CPU Qwen3-VL vision tower and multimodal projector, mirroring the mtmd
// still-image path without deepstack: 27 vision blocks (v.blk.<layer>), a
// post-LayerNorm (v.post_ln), and the mm.0/mm.2 projection. Weight tensors
// are borrowed from the mapped GGUF file, which must outlive this object.
// With use_hip, the pimpl owns a HipVision backend: the Q8_0 projections of the
// blocks and of mm.0/mm.2 run on the gfx900 GPU for one image, BF16 and other
// weight types stay on CPU, and the backend frees its VRAM with this object.
class VisionEncoder {
public:
    // Validates the projector metadata, the post-LN and merger tensors (types
    // and shapes), and constructs the 27 vision blocks. Throws
    // std::invalid_argument.
    explicit VisionEncoder(const GgufFile& gguf, bool use_hip = false);
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Resident vision weight bytes and tensor count after construction; zero
    // without use_hip or without Q8_0 projection weights.
    std::size_t hip_resident_bytes() const noexcept;
    std::size_t hip_resident_tensors() const noexcept;

    // Runs the 27 vision blocks on patch-major input of width 1152 (positions
    // already added) and returns the final layer output in the same layout.
    // Throws std::invalid_argument when the patch counts are zero or odd, or
    // the input does not match the patch counts.
    std::vector<float> encode(std::span<const float> positioned, std::size_t patches_x,
                              std::size_t patches_y) const;

    // Post-LayerNorm per patch, then reshapes contiguous groups of four
    // patches into 4608 channels and applies mm.0 + bias, GELU, and mm.2 +
    // bias, returning 2048 floats per group. When normalized is given, it is
    // filled with the post-LayerNorm rows. Throws std::invalid_argument when
    // the encoded input is empty or its length is not a multiple of 4 * 1152.
    std::vector<float> project(std::span<const float> encoded,
                               std::vector<float>* normalized = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
