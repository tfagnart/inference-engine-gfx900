#pragma once

#include "hyper_connection.hpp"
#include "text_rope.hpp"

#include <optional>

namespace gfx900 {

// QSA indexer for one sparse-attention block and one contiguous text sequence.
// The (weights, budget) form is the blk.3 shorthand. The GGUF must outlive it.
class SparseIndexer {
public:
    explicit SparseIndexer(const GgufFile& weights, std::size_t top_k_override = 0);
    explicit SparseIndexer(const GgufFile& weights, std::size_t layer, std::size_t top_k_override);

    // The returned positions are ascending and valid until the next step. A null rope_position
    // keeps plain text positions; the given position is copied, never retained.
    std::span<const std::size_t> step(std::span<const float, model_width> input,
                                      const RopePosition* rope_position = nullptr);

private:
    static constexpr std::size_t width = 128;
    static constexpr std::size_t heads = 4;
    // shortcut: the verified ISTA shard uses four tokens per pool; read signed metadata arrays for other variants.
    static constexpr std::size_t pool_size = 4;

    const GgufTensor& key_;
    const GgufTensor& query_;
    TextRope rope_;
    std::array<float, width> key_norm_, query_norm_;
    float epsilon_;
    std::size_t pool_budget_;
    std::size_t position_ = 0;
    std::array<std::array<std::uint16_t, width>, pool_size - 1> tail_;
    std::optional<RopePosition> first_pool_position_;
    std::vector<std::array<std::uint16_t, width>> pooled_;
    std::vector<std::pair<float, std::size_t>> scores_;
    std::vector<std::size_t> selected_;
};

} // namespace gfx900
