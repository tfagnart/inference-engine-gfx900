#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gguf.hpp"

namespace gfx900 {

// Byte-level BPE tokenizer for a Qwen4 GGUF (pre=qwen4, model=gpt2), built from the
// file's tokenizer metadata. encode() is literal: no BOS/EOS, no special parsing, and
// CONTROL/UNUSED tokens are never emitted. All token and merge strings are borrowed
// from the GgufFile, so a Tokenizer must not outlive it.
class Tokenizer {
public:
    explicit Tokenizer(const GgufFile& weights);

    // Literal byte-level BPE: pre-tokenize with the QWEN35 regex (byte-encoded), then
    // whole-word vocab match first, else priority-queue merges by table rank.
    std::vector<std::uint32_t> encode(std::string_view text) const;

    // Reverses each NORMAL token through the GPT byte table back to its original bytes.
    // CONTROL and UNUSED tokens contribute nothing.
    std::string decode(std::span<const std::uint32_t> ids) const;

    // Id of the explicit CONTROL token with this exact text; throws when unknown or typed otherwise.
    std::uint32_t control(std::string_view text) const;

private:
    struct PairHash {
        std::size_t operator()(const std::pair<std::string_view, std::string_view>& pair) const {
            return std::hash<std::string_view>{}(pair.first) ^ (std::hash<std::string_view>{}(pair.second) << 1);
        }
    };

    void encode_word(const std::string& word, std::vector<std::uint32_t>& out) const;

    std::span<const std::string_view> tokens_;
    std::span<const std::int32_t> types_;
    std::unordered_map<std::string_view, std::uint32_t> normal_to_id_;
    std::unordered_map<std::string_view, std::uint32_t> control_to_id_;
    std::unordered_map<std::pair<std::string_view, std::string_view>, std::uint32_t, PairHash> merge_rank_;
};

} // namespace gfx900
