#include "token_embedding.hpp"

#include <bit>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace gfx900 {
namespace {

// token_embd.weight is [2048, vocab]; each row is 2048 little-endian BF16 values.
constexpr std::size_t row_elements = 2048;
constexpr std::size_t row_bytes = row_elements * sizeof(std::uint16_t);
constexpr std::uint32_t bf16_type = 30;

} // namespace

TokenEmbedding::TokenEmbedding(const GgufFile& weights) {
    const GgufTensor& tensor = weights.tensor("token_embd.weight");
    if (tensor.type != bf16_type) {
        throw std::runtime_error("token_embd.weight must be BF16 (type 30)");
    }
    if (tensor.shape.size() != 2 || tensor.shape[0] != row_elements) {
        throw std::runtime_error("token_embd.weight must have shape [2048, vocab]");
    }
    const std::uint64_t vocab = tensor.shape[1];
    if (vocab == 0 || vocab > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("token_embd.weight vocabulary is out of range");
    }
    vocab_ = static_cast<std::uint32_t>(vocab);
    bytes_ = tensor.bytes;
}

void TokenEmbedding::read(std::uint32_t token, std::span<float, 2048> output) const {
    if (token >= vocab_) {
        throw std::out_of_range("token is outside the vocabulary");
    }
    const std::span<const std::byte> row =
        bytes_.subspan(static_cast<std::size_t>(token) * row_bytes, row_bytes);
    for (std::size_t i = 0; i < row_elements; ++i) {
        const std::uint16_t bits = static_cast<std::uint16_t>(row[2 * i])
                                 | (static_cast<std::uint16_t>(row[2 * i + 1]) << 8);
        // BF16 is the high 16 bits of an F32, so widening is an exact bit shift.
        output[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
}

} // namespace gfx900
