#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "gguf.hpp"

namespace gfx900 {

class HipVision;

// Intermediate activations of one Qwen3-VL vision block, patch-major and
// contiguous. q_rope and k_rope hold patches_x * patches_y * 72 * 16 floats
// ordered [patch, head, dim] (patch-major, head-major within a patch).
struct VisionBlockTrace {
    std::vector<std::int32_t> positions; // four I32 planes [y, x, y, x], each patches_x * patches_y long
    std::vector<float> ln1;              // [1152, patches] after the ln1 weight and bias
    std::vector<float> q_rope;           // [72, 16, patches] after 2D M-RoPE
    std::vector<float> k_rope;           // [72, 16, patches] after 2D M-RoPE
    std::vector<float> attention;        // [1152, patches] o projection and bias, before the residual add
    std::vector<float> ffn;              // [1152, patches] down projection and bias, before the residual add
};

// CPU Qwen3-VL vision transformer block (v.blk.<layer>), mirroring the mtmd
// still-image path with flash attention disabled: pre-LayerNorm, bidirectional
// attention with 2D M-RoPE, GELU FFN, and both residual adds. Weight tensors
// are borrowed from the mapped GGUF file. When hip is given, its Q8_0 qkv,
// attn_out and ffn_up projections run through that backend; BF16 and other
// weight types stay on the CPU graph. The hip backend must outlive this object.
class VisionBlock {
public:
    // Validates the vision-tower metadata and the block tensors (types and
    // shapes); layer must be smaller than clip.vision.block_count. The GgufFile
    // must outlive this object. Throws std::invalid_argument.
    VisionBlock(const GgufFile& gguf, std::size_t layer, HipVision* hip = nullptr);
    ~VisionBlock();

    VisionBlock(const VisionBlock&) = delete;
    VisionBlock& operator=(const VisionBlock&) = delete;

    // Runs one block on patch-major input of width 1152 (patches_x * patches_y
    // columns of 1152 floats, positions already added) and returns the layer
    // output (residual stream) in the same layout. When trace is given, it is
    // filled with the block intermediates. Throws std::invalid_argument when
    // the patch counts are zero or odd, or input does not match the patch counts.
    std::vector<float> forward(std::span<const float> input, std::size_t patches_x,
                               std::size_t patches_y, VisionBlockTrace* trace = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
