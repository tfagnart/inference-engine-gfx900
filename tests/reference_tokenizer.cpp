#include "reference_tsv.hpp"
#include "tokenizer.hpp"

#include <fstream>
#include <iostream>

namespace {

std::string unhex(std::string_view value) {
    if (value.size() % 2 != 0) throw std::runtime_error("odd hex-encoded input length");
    std::string decoded;
    decoded.reserve(value.size() / 2);
    for (std::size_t offset = 0; offset < value.size(); offset += 2) {
        unsigned byte = 0;
        const auto start = value.data() + offset;
        const auto result = std::from_chars(start, start + 2, byte, 16);
        if (result.ec != std::errc{} || result.ptr != start + 2) {
            throw std::runtime_error("invalid hex-encoded input");
        }
        decoded.push_back(static_cast<char>(byte));
    }
    return decoded;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "usage: gfx900-check-tokenizer FIRST_SHARD.gguf TOKENS.tsv\n";
        return 2;
    }
    using reference_tsv::field;
    using reference_tsv::number;
    const gfx900::GgufFile weights(argv[1]);
    const gfx900::Tokenizer tokenizer(weights);
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("cannot open tokenizer fixture");
    std::size_t literal = 0, control = 0, ids = 0;
    for (std::string storage; std::getline(input, storage);) {
        std::string_view row(storage);
        const auto kind = field(row), name = field(row), bytes = field(row);
        const auto text = unhex(bytes);
        std::vector<std::uint32_t> expected;
        while (!row.empty()) expected.push_back(number<std::uint32_t>(field(row)));
        ids += expected.size();
        if (kind == "literal") {
            const auto actual = tokenizer.encode(text);
            if (actual != expected) {
                std::cerr << name << ": expected";
                for (auto id : expected) std::cerr << ' ' << id;
                std::cerr << ", got";
                for (auto id : actual) std::cerr << ' ' << id;
                std::cerr << '\n';
                return 1;
            }
            if (tokenizer.decode(actual) != text) {
                throw std::runtime_error(std::string(name) + ": round trip changed input bytes");
            }
            ++literal;
        } else if (kind == "control") {
            if (expected.size() != 1 || tokenizer.control(text) != expected.front() ||
                !tokenizer.decode(expected).empty()) {
                throw std::runtime_error(std::string(name) + ": control token mismatch");
            }
            ++control;
        } else {
            throw std::runtime_error("unexpected tokenizer fixture row");
        }
    }
    if (input.bad() || literal < 12 || control < 8 || !tokenizer.encode("").empty()) {
        throw std::runtime_error("incomplete fixture or wrong empty prompt encoding");
    }
    std::cout << ids << " exact token IDs across " << literal << " literal and "
              << control << " control fixtures; exact literal byte round trips\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
