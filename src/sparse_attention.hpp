#pragma once

#include "hyper_connection.hpp"
#include "text_rope.hpp"

namespace gfx900 {

// Grouped-query attention for one sparse-attention block and one contiguous text sequence.
// The single-argument form is the blk.3 shorthand. The GGUF must outlive it.
class SparseAttention {
public:
    static constexpr std::size_t query_width = 4096;

    explicit SparseAttention(const GgufFile& weights);
    explicit SparseAttention(const GgufFile& weights, std::size_t layer);
    void step(std::span<const float, model_width> input, std::span<const std::size_t> selected,
              std::span<float, model_width> output, std::array<float, query_width>* pre_gate = nullptr,
              const RopePosition* rope_position = nullptr);

private:
    static constexpr std::size_t head_width = 256;
    static constexpr std::size_t kv_width = 2 * head_width;

    struct Kv {
        std::array<std::uint16_t, kv_width> key, value;
    };

    const GgufTensor& query_;
    const GgufTensor& key_;
    const GgufTensor& value_;
    const GgufTensor& output_;
    TextRope rope_;
    std::array<float, head_width> query_norm_, key_norm_;
    float epsilon_;
    std::vector<Kv> cache_;
    std::vector<float> packed_probs_;
    std::vector<std::uint16_t> packed_v_;
    std::vector<std::size_t> packed_lane_;
};

} // namespace gfx900
