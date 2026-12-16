#pragma once

#include <optional>

#include "linear_layer.hpp"
#include "ngram.hpp"
#include "ple.hpp"
#include "sparse_layer.hpp"
#include "token_embedding.hpp"

namespace gfx900 {

// Qwen4 text layers for one contiguous sequence. Both GGUFs must outlive it.
// The two-argument form covers blk.0–2; passing top_k_override opts into blk.3
// sparse attention (0 uses the model default indexer budget).
class TextLayers {
public:
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard);
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override);

    ResidualStreams step(std::uint32_t token, ResidualStreams* layer1_out = nullptr);

private:
    TokenEmbedding embedding_;
    Ngram ngram_;
    LinearLayer first_;
    Ple ple_;
    LinearLayer second_;
    LinearLayer third_;
    std::optional<SparseLayer> fourth_;
    std::array<std::uint32_t, 2> previous_{};
    std::size_t previous_count_ = 0;
};

} // namespace gfx900
