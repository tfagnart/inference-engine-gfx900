#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "linear_layer.hpp"
#include "ngram.hpp"
#include "ple.hpp"
#include "sparse_layer.hpp"
#include "token_embedding.hpp"

namespace gfx900 {

class HipExperts;

// Qwen4 text layers for one contiguous sequence. Both GGUFs must outlive it.
// The two-argument form covers blk.0–2; passing top_k_override opts into blk.3
// sparse attention (0 uses the model default indexer budget). The four-argument
// form loads blk.0..layer_count-1 (3..40) after validating the trunk layout;
// sparse-attention blocks (index % 4 == 3) use the given indexer budget.
// experts may be null (CPU) or outlive these layers, as documented in HipExperts.
class TextLayers {
public:
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard);
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override);
    TextLayers(const GgufFile& weights, const GgufFile& ngram_shard, std::size_t top_k_override,
               std::size_t layer_count, HipExperts* experts = nullptr);

    ResidualStreams step(std::uint32_t token, ResidualStreams* layer1_out = nullptr);

    // Process cells in sequence order within each layer. rows holds one residual per token.
    // Two empty spans are a no-op; differing sizes are rejected before mutation.
    // Checks alive between attention cells and feed-forward batches; discard the sequence on cancellation.
    void prefill(std::span<const std::uint32_t> tokens, std::span<ResidualStreams> rows,
                 const std::function<bool()>& alive = {});

    // Feeds one row-major merged image (nx * ny rows of model_width floats) as image-token cells
    // at compact positions [base, base + i/nx, base + i%nx, 0]; returns the last row's residual.
    // Text steps after it resume at base + max(nx, ny) with explicit IM-RoPE positions.
    // Checks alive between image cells; discard the sequence on cancellation.
    ResidualStreams step_image(std::span<const float> projected, std::size_t nx, std::size_t ny,
                               const std::function<bool()>& alive = {});

private:
    // One cell through every layer; rope_position only reaches sparse layers.
    ResidualStreams advance(std::span<const float, model_width> input, std::uint32_t token,
                            const RopePosition* rope_position, ResidualStreams* layer1_out);

    void run_layer(std::size_t index, ResidualStreams& residual, const RopePosition* rope_position);
    std::optional<RopePosition> compact_rope(std::size_t position) const;
    void remember(std::uint32_t token);

    TokenEmbedding embedding_;
    Ngram ngram_;
    std::vector<std::variant<LinearLayer, SparseLayer>> layers_;
    Ple ple_;
    std::uint64_t image_token_id_;
    std::array<std::uint32_t, 2> previous_{};
    std::size_t previous_count_ = 0;
    std::size_t position_ = 0;
    bool multimodal_ = false;
};

} // namespace gfx900
