#include "ngram.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gfx900 {
namespace {

// per_layer_token_embd.weight is [128, rows] Q8_0: one row per hashed n-gram index, 128 values
// per head, quantized as 4 blocks of 34 bytes (FP16 scale + 32 int8) each.
constexpr std::size_t head_dim = 128;
constexpr std::size_t block_elements = 32;
constexpr std::size_t block_bytes = 34;
constexpr std::size_t blocks_per_row = head_dim / block_elements;
constexpr std::size_t row_bytes = blocks_per_row * block_bytes;
constexpr std::uint32_t q8_0_type = 8;
constexpr std::size_t head_count = 16;
constexpr std::size_t heads_per_ngram = 8;
constexpr std::size_t ngram_size = 3;

std::uint64_t require_unsigned(const GgufFile& weights, std::string_view key) {
    const std::optional<std::uint64_t> value = weights.metadata_unsigned(key);
    if (!value) {
        throw std::runtime_error(std::string("missing metadata: ") + std::string(key));
    }
    return *value;
}

std::span<const std::uint64_t> require_array(const GgufFile& weights, std::string_view key,
                                             std::size_t count) {
    const std::optional<std::span<const std::uint64_t>> array = weights.metadata_uint64_array(key);
    if (!array || array->size() != count) {
        throw std::runtime_error(std::string("bad metadata array: ") + std::string(key));
    }
    return *array;
}

void dequantize_row(const std::span<const std::byte> row, float* output) {
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
        const std::byte* base = row.data() + block * block_bytes;
        const std::uint16_t half = std::to_integer<std::uint16_t>(base[0])
                                 | (std::to_integer<std::uint16_t>(base[1]) << 8);
        const float scale = static_cast<float>(std::bit_cast<_Float16>(half));
        for (std::size_t i = 0; i < block_elements; ++i) {
            const std::int8_t quantized =
                static_cast<std::int8_t>(static_cast<std::uint8_t>(base[sizeof(half) + i]));
            output[block * block_elements + i] = scale * static_cast<float>(quantized);
        }
    }
}

} // namespace

Ngram::Ngram(const GgufFile& weights, const GgufFile& shard) {
    if (require_unsigned(weights, "qwen4exp.ple.ngram_size") != ngram_size ||
        require_unsigned(weights, "qwen4exp.ple.heads_per_ngram") != heads_per_ngram) {
        throw std::runtime_error("qwen4exp.ple requires ngram_size 3 and heads_per_ngram 8");
    }
    const auto eos = require_unsigned(weights, "qwen4exp.ple.eos_token_id");
    if (eos > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("qwen4exp.ple EOS token ID is outside int32");
    }
    eos_ = static_cast<std::uint32_t>(eos);
    const auto multipliers = require_array(weights, "qwen4exp.ple.layer_multipliers", ngram_size);
    const auto offsets = require_array(weights, "qwen4exp.ple.head_offsets", head_count);
    const auto sizes = require_array(weights, "qwen4exp.ple.head_vocab_sizes", head_count);
    std::ranges::copy(multipliers, multipliers_);
    std::ranges::copy(offsets, offsets_);
    std::ranges::copy(sizes, sizes_);

    const GgufTensor& tensor = shard.tensor("per_layer_token_embd.weight");
    if (tensor.type != q8_0_type) {
        throw std::runtime_error("per_layer_token_embd.weight must be Q8_0 (type 8)");
    }
    if (tensor.shape.size() != 2 || tensor.shape[0] != head_dim) {
        throw std::runtime_error("per_layer_token_embd.weight must have shape [128, rows]");
    }
    row_count_ = tensor.shape[1];
    if (row_count_ > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("per_layer_token_embd.weight row count is outside int32");
    }
    table_ = tensor.bytes;
    if (table_.size() % row_bytes != 0 || table_.size() / row_bytes != row_count_) {
        throw std::runtime_error("per_layer_token_embd.weight size does not match its shape");
    }
    for (std::size_t head = 0; head < head_count; ++head) {
        if (sizes_[head] == 0 || offsets_[head] > row_count_ ||
            sizes_[head] > row_count_ - offsets_[head]) {
            throw std::runtime_error("qwen4exp.ple head range falls outside per_layer_token_embd.weight");
        }
    }
}

NgramRows Ngram::rows(std::uint32_t current, std::span<const std::uint32_t> prior) const {
    // ctx[0] is the current token (never cut); ctx[1] and ctx[2] are the 1 and 2 positions
    // back. prior is oldest -> newest, so position s back is prior[prior.size() - s].
    std::uint64_t ctx[3] = {current, eos_, eos_};
    bool cut = false;
    for (std::size_t s = 1; s < ngram_size; ++s) {
        const std::uint64_t token = (cut || prior.size() < s) ? eos_ : prior[prior.size() - s];
        cut = cut || token == eos_;
        ctx[s] = cut ? eos_ : token;
    }

    const std::uint64_t bigram = (ctx[0] * multipliers_[0]) ^ (ctx[1] * multipliers_[1]);
    const std::uint64_t trigram = bigram ^ (ctx[2] * multipliers_[2]);
    NgramRows result{};
    for (std::size_t head = 0; head < head_count; ++head) {
        const std::uint64_t mixed = head < heads_per_ngram ? bigram : trigram;
        result[head] = static_cast<std::uint32_t>(mixed % sizes_[head] + offsets_[head]);
    }
    return result;
}

void Ngram::gather(const NgramRows& input, std::span<float, 2048> output) const {
    if (std::ranges::any_of(input, [this](std::uint32_t row) { return row >= row_count_; })) {
        throw std::out_of_range("n-gram row is outside per_layer_token_embd.weight");
    }
    for (std::size_t head = 0; head < head_count; ++head) {
        const auto row = input[head];
        dequantize_row(table_.subspan(static_cast<std::size_t>(row) * row_bytes, row_bytes),
                       output.data() + head * head_dim);
    }
}

} // namespace gfx900
