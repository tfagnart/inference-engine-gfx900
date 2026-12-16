#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <stdexcept>

#include "gguf.hpp"

namespace gfx900 {

inline std::string linear_block(std::size_t layer) {
    if (layer > 2) {
        throw std::runtime_error("unsupported Qwen4 linear layer: " + std::to_string(layer));
    }
    return "blk." + std::to_string(layer) + ".";
}

inline std::string moe_block(std::size_t layer) {
    return layer == 3 ? "blk.3." : linear_block(layer);
}

inline const GgufTensor& require_tensor(const GgufFile& weights, std::string_view name, std::uint32_t type,
                                        std::initializer_list<std::uint64_t> shape) {
    const auto& tensor = weights.tensor(name);
    if (tensor.type != type || !std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin(), shape.end())) {
        throw std::runtime_error("unexpected tensor type or shape: " + std::string(name));
    }
    return tensor;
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
