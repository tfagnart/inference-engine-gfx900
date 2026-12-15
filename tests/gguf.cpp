#include "gguf.hpp"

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

std::vector<std::byte> sample(std::uint64_t row_size = 128, std::uint64_t tensor_offset = 0,
                              std::uint64_t rows = 2) {
    std::vector<std::byte> bytes;
    append_uint(bytes, 0x46554747, 4); // GGUF
    append_uint(bytes, 3, 4);         // Version
    append_uint(bytes, 1, 8);         // Tensor count
    append_uint(bytes, 4, 8);         // Metadata count

    append_string(bytes, "general.architecture");
    append_uint(bytes, 8, 4);         // String
    append_string(bytes, "qwen4exp");
    append_string(bytes, "tokenizer.ggml.tokens");
    append_uint(bytes, 9, 4);         // String array
    append_uint(bytes, 8, 4);
    append_uint(bytes, 2, 8);
    append_string(bytes, "one");
    append_string(bytes, "two");
    append_string(bytes, "general.alignment");
    append_uint(bytes, 4, 4);         // UINT32
    append_uint(bytes, 64, 4);
    append_string(bytes, "split.tensors.count");
    append_uint(bytes, 5, 4);         // INT32
    append_uint(bytes, 912, 4);

    append_string(bytes, "per_layer_token_embd.weight");
    append_uint(bytes, 2, 4);         // Dimensions
    append_uint(bytes, row_size, 8);
    append_uint(bytes, rows, 8);
    append_uint(bytes, 8, 4);         // Q8_0
    append_uint(bytes, tensor_offset, 8);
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
            check(!file.metadata_unsigned("split.tensors.count"), "integer type check");
            check(!file.metadata_string("tokenizer.ggml.tokens"), "string type check");
            check(!file.metadata_unsigned("missing"), "absent key");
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
        auto gap = sample(128, 64);
        gap.resize(gap.size() + 64);
        expect_rejected(fixture, gap, "accepted gap before the first tensor");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
