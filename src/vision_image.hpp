#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "gguf.hpp"

namespace gfx900 {

// Prepared vision input: pixel-major interleaved RGB, one float per channel.
struct VisionImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<float> rgb; // width * height * 3, indexed [pixel * 3 + channel]
};

// CPU preprocessing for Qwen3-VL vision projectors (clip.projector_type=qwen3vl_merger):
// smart_resize to a multiple of patch_size * spatial_merge_size within the pixel budget,
// Pillow-compatible bicubic resampling, then float(pixel)/255 and per-channel
// (value - mean) / std taken from the projector metadata.
class VisionPreprocessor {
public:
    // Validates the projector metadata and throws std::runtime_error / std::invalid_argument.
    explicit VisionPreprocessor(const GgufFile& projector);

    // rgb is already-decoded RGB8 (width * height * 3 bytes, row-major). Throws
    // std::invalid_argument when the buffer does not match the given dimensions.
    VisionImage prepare(std::span<const std::uint8_t> rgb, std::size_t width, std::size_t height) const;

private:
    int min_pixels_;
    int max_pixels_;
    float mean_[3];
    float std_dev_[3];
};

} // namespace gfx900
