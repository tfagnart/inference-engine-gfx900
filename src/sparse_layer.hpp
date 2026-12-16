#pragma once

#include "hyper_connection.hpp"
#include "moe.hpp"
#include "sparse_attention.hpp"
#include "sparse_indexer.hpp"

namespace gfx900 {

// blk.3 sparse-attention block for one contiguous text sequence. The GGUF must outlive it.
class SparseLayer {
public:
    explicit SparseLayer(const GgufFile& weights, std::size_t top_k_override = 0);

    void step(ResidualStreams& residual);

private:
    HyperConnection attn_, ffn_;
    SparseIndexer indexer_;
    SparseAttention attention_;
    Moe moe_;
};

} // namespace gfx900
