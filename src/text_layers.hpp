#pragma once

#include <array>
#include <cstddef>
#include <variant>
#include <vector>

#include "linear_layer.hpp"
#include "ngram.hpp"
#include "ple.hpp"
#include "sparse_layer.hpp"
#include "token_embedding.hpp"

namespace gfx900 {

// Qwen4 text layers for one contiguous sequence. Both GGUFs must outlive it.
// The two-argument form covers blk.0–2; passing top_k_override opts into blk.3
// sparse attention (0 uses the model default indexer budget). The four-argument
// form loads blk.0..layer_count-1 (3..40) after validating the trunk layout;
// sparse-attention blocks (index % 4 == 3) use the given indexer budget.
class TextLayers {
public:
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard);
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override);
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override,
               std::size_t layer_count);

    ResidualStreams step(std::uint32_t token, ResidualStreams* layer1_out = nullptr);

private:
    TokenEmbedding embedding_;
    Ngram ngram_;
    std::vector<std::variant<LinearLayer, SparseLayer>> layers_;
    Ple ple_;
    std::array<std::uint32_t, 2> previous_{};
    std::size_t previous_count_ = 0;
};

} // namespace gfx900
