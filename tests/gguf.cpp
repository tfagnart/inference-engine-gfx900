#include "gguf.hpp"
#include "ngram.hpp"
#include "token_embedding.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

void check(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void append_uint(std::vector<std::byte>& bytes, std::uint64_t value, unsigned width) {
    for (unsigned index = 0; index < width; ++index) {
        bytes.push_back(static_cast<std::byte>(value & 0xff));
        value >>= 8;
    }
}

void append_string(std::vector<std::byte>& bytes, std::string_view text) {
    append_uint(bytes, text.size(), 8);
    for (unsigned char character : text) {
        bytes.push_back(static_cast<std::byte>(character));
    }
}

std::vector<std::byte> gguf_header(std::uint64_t metadata_count) {
    std::vector<std::byte> bytes;
    append_uint(bytes, 0x46554747, 4); // GGUF
    append_uint(bytes, 3, 4);         // Version
    append_uint(bytes, 1, 8);         // Tensor count
    append_uint(bytes, metadata_count, 8);
    return bytes;
}

void append_matrix(std::vector<std::byte>& bytes, std::string_view name, std::uint64_t width,
                   std::uint64_t rows, std::uint32_t type, std::uint64_t offset = 0) {
    append_string(bytes, name);
    append_uint(bytes, 2, 4);
    append_uint(bytes, width, 8);
    append_uint(bytes, rows, 8);
    append_uint(bytes, type, 4);
    append_uint(bytes, offset, 8);
}

std::vector<std::byte> sample(std::uint64_t row_size = 128, std::uint64_t tensor_offset = 0,
                              std::uint64_t rows = 2, std::uint8_t recurrent = 1) {
    auto bytes = gguf_header(9);
    append_string(bytes, "general.architecture");
    append_uint(bytes, 8, 4);         // String
    append_string(bytes, "qwen4exp");
    append_string(bytes, "tokenizer.ggml.tokens");
    append_uint(bytes, 9, 4);         // String array
    append_uint(bytes, 8, 4);
    append_uint(bytes, 2, 8);
    append_string(bytes, "one");
    append_string(bytes, "two");
    append_string(bytes, "test.nested_strings");
    append_uint(bytes, 9, 4);         // Array of arrays
    append_uint(bytes, 9, 4);
    append_uint(bytes, 1, 8);
    append_uint(bytes, 8, 4);         // Nested string array
    append_uint(bytes, 1, 8);
    append_string(bytes, "nested");
    append_string(bytes, "general.alignment");
    append_uint(bytes, 4, 4);         // UINT32
    append_uint(bytes, 64, 4);
    append_string(bytes, "split.tensors.count");
    append_uint(bytes, 5, 4);         // INT32
    append_uint(bytes, 912, 4);
    append_string(bytes, "qwen4exp.attention.layer_norm_rms_epsilon");
    append_uint(bytes, 6, 4);         // FLOAT32
    append_uint(bytes, std::bit_cast<std::uint32_t>(1e-6f), 4);
    append_string(bytes, "qwen4exp.attention.compress_ratios");
    append_uint(bytes, 9, 4);         // ARRAY of INT32
    append_uint(bytes, 5, 4);
    append_uint(bytes, 2, 8);
    append_uint(bytes, UINT32_MAX, 4);
    append_uint(bytes, 4, 4);
    append_string(bytes, "qwen4exp.attention.recurrent_layers");
    append_uint(bytes, 9, 4);         // ARRAY of BOOL
    append_uint(bytes, 7, 4);
    append_uint(bytes, 2, 8);
    append_uint(bytes, recurrent, 1);
    append_uint(bytes, 0, 1);
    append_string(bytes, "clip.vision.image_mean");
    append_uint(bytes, 9, 4);         // ARRAY of FLOAT32
    append_uint(bytes, 6, 4);
    append_uint(bytes, 3, 8);
    for (const float channel : {0.5f, 0.25f, -0.75f}) {
        append_uint(bytes, std::bit_cast<std::uint32_t>(channel), 4);
    }

    append_matrix(bytes, "per_layer_token_embd.weight", row_size, rows, 8, tensor_offset);
    bytes.resize((bytes.size() + 63) / 64 * 64);
    bytes.resize(bytes.size() + 2 * 4 * 34, std::byte{0x2a});
    return bytes;
}

class Fixture {
public:
    Fixture() {
        char name[] = "gguf-test.XXXXXX";
        const int file = mkstemp(name);
        check(file >= 0, "could not create fixture");
        close(file);
        path_ = name;
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }

    void write(std::span<const std::byte> bytes) const {
        std::ofstream out(path_, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        out.close();
        check(static_cast<bool>(out), "could not write fixture");
    }

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

void expect_rejected(const Fixture& fixture, std::span<const std::byte> bytes, std::string_view message) {
    fixture.write(bytes);
    try {
        gfx900::GgufFile file(fixture.path());
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

void append_u64_array(std::vector<std::byte>& bytes, std::string_view key,
                      std::span<const std::uint64_t> values) {
    append_string(bytes, key);
    append_uint(bytes, 9, 4);     // ARRAY
    append_uint(bytes, 10, 4);    // UINT64
    append_uint(bytes, values.size(), 8);
    for (const auto value : values) {
        append_uint(bytes, value, 8);
    }
}

void append_u32(std::vector<std::byte>& bytes, std::string_view key, std::uint32_t value) {
    append_string(bytes, key);
    append_uint(bytes, 4, 4);
    append_uint(bytes, value, 4);
}

void test_embeddings() {
    constexpr std::uint32_t eos = 4;
    constexpr std::array<std::uint64_t, 3> multipliers{UINT64_MAX, 3, 7};
    std::array<std::uint64_t, 16> offsets{};
    std::array<std::uint64_t, 16> sizes{};
    for (std::size_t head = 0; head < offsets.size(); ++head) {
        offsets[head] = head * 5;
        sizes[head] = 5;
    }
    Fixture weights_fixture;
    auto weights_data = gguf_header(6);
    append_u32(weights_data, "qwen4exp.ple.ngram_size", 3);
    append_u32(weights_data, "qwen4exp.ple.heads_per_ngram", 8);
    append_u32(weights_data, "qwen4exp.ple.eos_token_id", eos);
    append_u64_array(weights_data, "qwen4exp.ple.layer_multipliers", multipliers);
    append_u64_array(weights_data, "qwen4exp.ple.head_offsets", offsets);
    append_u64_array(weights_data, "qwen4exp.ple.head_vocab_sizes", sizes);
    append_matrix(weights_data, "token_embd.weight", 2048, 5, 30); // BF16
    weights_data.resize((weights_data.size() + 31) / 32 * 32);
    weights_data.resize(weights_data.size() + 2048 * 2);
    append_uint(weights_data, 0xc020, 2); // First value of token 1: -2.5
    append_uint(weights_data, 0x8000, 2); // Negative zero
    weights_data.resize(weights_data.size() + 4 * 2048 * 2 - 4);
    weights_fixture.write(weights_data);

    Fixture ngram_fixture;
    auto ngram_data = gguf_header(0);
    append_matrix(ngram_data, "per_layer_token_embd.weight", 128, 80, 8); // Q8_0
    ngram_data.resize((ngram_data.size() + 31) / 32 * 32);
    constexpr std::array<std::uint16_t, 4> scales{0x3800, 0x0001, 0x8000, 0x7bff};
    for (unsigned row = 0; row < 80; ++row) {
        for (const auto scale : scales) {
            append_uint(ngram_data, scale, 2);
            ngram_data.push_back(static_cast<std::byte>(row));
            ngram_data.push_back(std::byte{0xfc}); // int8: -4
            ngram_data.resize(ngram_data.size() + 30);
        }
    }
    ngram_fixture.write(ngram_data);

    const gfx900::GgufFile weights(weights_fixture.path());
    const gfx900::GgufFile shard(ngram_fixture.path());
    const auto metadata = weights.metadata_uint64_array("qwen4exp.ple.layer_multipliers");
    check(metadata && metadata->size() == 3 && metadata->front() == UINT64_MAX, "UINT64 array");
    check(!weights.metadata_uint64_array("qwen4exp.ple.eos_token_id"), "array type check");

    std::array<float, 2048> output{};
    const gfx900::TokenEmbedding embedding(weights);
    embedding.read(1, output);
    check(output[0] == -2.5f && output[1] == 0.0f && std::signbit(output[1]), "BF16 values");
    bool rejected_token = false;
    try {
        embedding.read(5, output);
    } catch (const std::exception&) {
        rejected_token = true;
    }
    check(rejected_token, "accepted out-of-range token");

    const gfx900::Ngram ngram(weights, shard);
    const auto start = ngram.rows(2, {});
    check(start[0] == 2 && start[8] == 43, "hashed bigram/trigram with uint64 wrap");
    constexpr std::array history{1u, eos};
    constexpr std::array previous{1u, 3u};
    check(ngram.rows(2, history) == start, "EOS must reset older history");
    check(ngram.rows(eos, previous)[8] == 42, "current EOS must retain history");
    ngram.gather(start, output);
    check(output[0] == 1.0f && output[1] == -2.0f && output[1024] == 21.5f, "Q8_0 values and head order");
    check(output[32] == 0x1.0p-23f && output[64] == 0.0f && std::signbit(output[64])
              && output[96] == 131008.0f,
          "Q8_0 FP16 edge values");
    const auto previous_output = output;
    auto invalid = start;
    invalid.back() = 80;
    bool rejected_row = false;
    try {
        ngram.gather(invalid, output);
    } catch (const std::exception&) {
        rejected_row = true;
    }
    check(rejected_row && output == previous_output, "invalid row modified the output");
}

} // namespace

int main() {
    try {
        Fixture fixture;
        auto bytes = sample();
        fixture.write(bytes);
        {
            const gfx900::GgufFile file(fixture.path());
            check(file.metadata_string("general.architecture") == "qwen4exp", "architecture");
            check(file.metadata_unsigned("general.alignment") == 64, "alignment");
            check(file.metadata_int32("split.tensors.count") == 912, "signed tensor count");
            check(file.metadata_float32("qwen4exp.attention.layer_norm_rms_epsilon") == 1e-6f,
                  "RMSNorm epsilon");
            check(!file.metadata_float32("split.tensors.count"), "signed integer read as float");
            check(!file.metadata_unsigned("split.tensors.count"), "integer type check");
            check(!file.metadata_string("tokenizer.ggml.tokens"), "string type check");
            const auto tokens = file.metadata_string_array("tokenizer.ggml.tokens");
            check(tokens && tokens->size() == 2 && (*tokens)[0] == "one" && (*tokens)[1] == "two",
                  "string array");
            check(!file.metadata_string_array("test.nested_strings"), "nested string array type check");
            check(!file.metadata_string_array("general.architecture"), "scalar string array type check");
            check(!file.metadata_unsigned("missing"), "absent key");
            const auto ratios = file.metadata_int32_array("qwen4exp.attention.compress_ratios");
            check(ratios && ratios->size() == 2 && (*ratios)[0] == -1 && (*ratios)[1] == 4, "INT32 array");
            const auto recurrent = file.metadata_bool_array("qwen4exp.attention.recurrent_layers");
            check(recurrent && recurrent->size() == 2 && (*recurrent)[0] == 1 && (*recurrent)[1] == 0, "BOOL array");
            check(!file.metadata_bool_array("qwen4exp.attention.compress_ratios"), "boolean array type check");
            check(!file.metadata_int32_array("qwen4exp.attention.recurrent_layers"), "integer array type check");
            const auto mean = file.metadata_float32_array("clip.vision.image_mean");
            check(mean && mean->size() == 3 && (*mean)[0] == 0.5f && (*mean)[1] == 0.25f &&
                  (*mean)[2] == -0.75f, "FLOAT32 array");
            check(!file.metadata_float32_array("qwen4exp.attention.compress_ratios"), "float array type check");
            check(file.tensors().size() == 1, "tensor count");
            const auto& tensor = file.tensor("per_layer_token_embd.weight");
            check(tensor.type == 8 && tensor.shape == std::vector<std::uint64_t>{128, 2}, "tensor descriptor");
            check(tensor.bytes.size() == 272 && tensor.bytes.back() == std::byte{0x2a}, "tensor data");
        }
        expect_rejected(fixture, std::span(bytes).first(16), "accepted truncated header");
        expect_rejected(fixture, std::span(bytes).first(135), "accepted truncated metadata array");
        bytes.pop_back();
        expect_rejected(fixture, bytes, "accepted truncated tensor");
        expect_rejected(fixture, sample(144), "accepted partial quantization block per row");
        expect_rejected(fixture, sample(128, 1), "accepted unaligned tensor offset");
        expect_rejected(fixture, sample(128, UINT64_MAX - 63), "accepted out-of-range tensor offset");
        expect_rejected(fixture, sample(128, 0, UINT64_MAX), "accepted overflowing tensor size");
        expect_rejected(fixture, sample(128, 0, 2, 2), "accepted invalid boolean array element");
        auto gap = sample(128, 64);
        gap.resize(gap.size() + 64);
        expect_rejected(fixture, gap, "accepted gap before the first tensor");
        test_embeddings();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
