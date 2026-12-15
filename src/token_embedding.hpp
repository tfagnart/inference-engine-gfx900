#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "gguf.hpp"

namespace gfx900 {

// View over one row of token_embd.weight (shape [2048, vocab], BF16). This row is
// model.input_embed, the value duplicated into the hyper-connection branches before the
// first layer. The GgufFile that backs the view must outlive the TokenEmbedding.
class TokenEmbedding {
public:
    explicit TokenEmbedding(const GgufFile& weights);

    // Copies token's embedding row into output; throws std::out_of_range when token >= vocab.
    void read(std::uint32_t token, std::span<float, 2048> output) const;

private:
    std::span<const std::byte> bytes_;
    std::uint32_t vocab_;
};

} // namespace gfx900
