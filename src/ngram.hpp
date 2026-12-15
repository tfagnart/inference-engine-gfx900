#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "gguf.hpp"

namespace gfx900 {

// One hashed row index per PLE head, in head order: bigram heads 0..7, trigram heads 8..15.
using NgramRows = std::array<std::uint32_t, 16>;

// Qwen4 PLE for a contiguous text sequence. The n-gram shard must outlive this view.
class Ngram {
public:
    Ngram(const GgufFile& weights, const GgufFile& shard);

    // Hashes current against the history before it (oldest -> newest; only the last two
    // entries feed the trigram). A missing or EOS predecessor resets everything at or before
    // it to EOS; the current token keeps its own history even when it is EOS itself.
    NgramRows rows(std::uint32_t current, std::span<const std::uint32_t> prior) const;

    // Dequantizes the 16 Q8_0 rows into output as 16 x 128 floats in head order, reading only
    // those 16 rows. Throws std::out_of_range when a row index is past the end of the table.
    void gather(const NgramRows& input, std::span<float, 2048> output) const;

private:
    std::uint32_t eos_;
    std::uint64_t multipliers_[3];
    std::uint64_t offsets_[16];
    std::uint64_t sizes_[16];
    std::uint64_t row_count_;
    std::span<const std::byte> table_;
};

} // namespace gfx900
