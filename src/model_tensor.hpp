#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>

#include "gguf.hpp"

namespace gfx900 {

// Blocks 0–39; block 40 is the MTP layer and is never loaded by the trunk.
inline std::string block_prefix(std::size_t layer) {
    if (layer > 39) {
        throw std::runtime_error("unsupported Qwen4 layer: " + std::to_string(layer));
    }
    return "blk." + std::to_string(layer) + ".";
}

// DeltaNet blocks: every index that is not a sparse-attention block.
inline std::string recurrent_block(std::size_t layer) {
    if (layer > 39 || layer % 4 == 3) {
        throw std::runtime_error("unsupported Qwen4 DeltaNet layer: " + std::to_string(layer));
    }
    return block_prefix(layer);
}

// Sparse-attention blocks: full_attention_interval 4 puts them at indices 3, 7, ..., 39.
inline std::string sparse_block(std::size_t layer) {
    if (layer > 39 || layer % 4 != 3) {
        throw std::runtime_error("unsupported Qwen4 sparse layer: " + std::to_string(layer));
    }
    return block_prefix(layer);
}

inline const GgufTensor& require_tensor(const GgufFile& weights, std::string_view name,
                                        std::span<const std::uint32_t> types,
                                        std::initializer_list<std::uint64_t> shape) {
    const auto& tensor = weights.tensor(name);
    if (std::ranges::find(types, tensor.type) == types.end() ||
        !std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin(), shape.end())) {
        throw std::runtime_error("unexpected tensor type or shape: " + std::string(name));
    }
    return tensor;
}

inline const GgufTensor& require_tensor(const GgufFile& weights, std::string_view name, std::uint32_t type,
                                        std::initializer_list<std::uint64_t> shape) {
    return require_tensor(weights, name, std::span(&type, 1), shape);
}

template<std::size_t Width>
void read_float_tensor(const GgufFile& weights, std::string_view name, std::initializer_list<std::uint64_t> shape,
                       std::array<float, Width>& output) {
    const auto bytes = require_tensor(weights, name, 0, shape).bytes;
    if (bytes.size() != output.size() * sizeof(float)) {
        throw std::runtime_error("unexpected float tensor size: " + std::string(name));
    }
    std::memcpy(output.data(), bytes.data(), bytes.size());
}

} // namespace gfx900
