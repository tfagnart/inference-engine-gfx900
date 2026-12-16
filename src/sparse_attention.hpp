#pragma once

#include "hyper_connection.hpp"
#include "text_rope.hpp"

namespace gfx900 {

// Grouped-query attention for blk.3 and one contiguous text sequence.
// The GGUF must outlive it.
class SparseAttention {
public:
    static constexpr std::size_t query_width = 4096;

    explicit SparseAttention(const GgufFile& weights);
    void step(std::span<const float, model_width> input, std::span<const std::size_t> selected,
              std::span<float, model_width> output, std::array<float, query_width>* pre_gate = nullptr);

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
    std::vector<float> logits_;
};

} // namespace gfx900
