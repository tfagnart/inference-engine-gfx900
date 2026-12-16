#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "gguf.hpp"
#include "vision_image.hpp"

namespace gfx900 {

// CPU Qwen3-VL vision projector (clip.projector_type=qwen3vl_merger), mirroring the
// mtmd still-image path: two 16x16 patch-embed convs summed in F32, patch bias,
// 2x2 spatial merge, and learned position embeddings (bilinearly resized off the
// native 48x48 grid). Weight tensors are borrowed from the mapped GGUF file.
class VisionPatch {
public:
    // Validates the projector tensors (F32, contiguous-first shapes and sizes).
    // The GgufFile must outlive this object. Throws std::invalid_argument.
    explicit VisionPatch(const GgufFile& projector);
    ~VisionPatch();

    VisionPatch(const VisionPatch&) = delete;
    VisionPatch& operator=(const VisionPatch&) = delete;

    // Runs the still-image path (conv -> merge -> bias) on a prepared image and
    // returns patches_x * patches_y * 1152 floats, token-major
    // (row[token * 1152 + channel]). Throws std::invalid_argument when width and
    // height are not non-zero multiples of 32 or rgb does not match the dimensions.
    std::vector<float> project(const VisionImage& image) const;

    // Adds the learned position embeddings to rows in place (token-major). rows must
    // hold patches_x * patches_y * 1152 floats; patch counts must be non-zero and
    // even. Throws std::invalid_argument otherwise.
    void add_positions(std::span<float> rows, std::size_t patches_x, std::size_t patches_y) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
