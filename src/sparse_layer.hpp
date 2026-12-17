#pragma once

#include "hyper_connection.hpp"
#include "moe.hpp"
#include "sparse_attention.hpp"
#include "sparse_indexer.hpp"
#include "text_rope.hpp"

namespace gfx900 {

// One sparse-attention block for one contiguous text sequence. The (weights, budget) form is
// the blk.3 shorthand. The GGUF must outlive it; experts may be null (CPU) or outlive the
// layer, as documented in HipExperts.
class SparseLayer {
public:
    explicit SparseLayer(const GgufFile& weights, std::size_t top_k_override = 0);
    SparseLayer(const GgufFile& weights, std::size_t layer, std::size_t top_k_override,
                HipExperts* experts = nullptr);

    void step(ResidualStreams& residual, const RopePosition* rope_position = nullptr);
    void attend(ResidualStreams& residual, const RopePosition* rope_position);
    bool groups_prefill() const noexcept { return moe_.groups_prefill(); }
    void prefill_ffn(std::span<ResidualStreams> rows) const { moe_.prefill(ffn_, rows); }

private:
    HyperConnection attn_, ffn_;
    SparseIndexer indexer_;
    SparseAttention attention_;
    Moe moe_;
};

} // namespace gfx900
