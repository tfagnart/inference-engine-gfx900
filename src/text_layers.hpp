#pragma once

#include "linear_layer.hpp"
#include "ngram.hpp"
#include "ple.hpp"
#include "token_embedding.hpp"

namespace gfx900 {

// Three initial Qwen4 layers for one contiguous text sequence. Both GGUFs must outlive it.
class TextLayers {
public:
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard);

    ResidualStreams step(std::uint32_t token, ResidualStreams* layer1_out = nullptr);

private:
    TokenEmbedding embedding_;
    Ngram ngram_;
    LinearLayer first_;
    Ple ple_;
    LinearLayer second_;
    LinearLayer third_;
    std::array<std::uint32_t, 2> previous_{};
    std::size_t previous_count_ = 0;
};

} // namespace gfx900
