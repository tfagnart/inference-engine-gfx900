#include "gguf.hpp"
#include "ngram.hpp"
#include "token_embedding.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Reference {
    std::vector<std::uint32_t> tokens;
    std::vector<std::uint32_t> rows;
    std::vector<float> token_embedding;
    std::vector<float> ngram_embedding;
};

std::string_view field(std::string_view& line) {
    const auto tab = line.find('\t');
    const auto value = line.substr(0, tab);
    line.remove_prefix(tab == std::string_view::npos ? line.size() : tab + 1);
    return value;
}

template<typename Number>
Number number(std::string_view value) {
    Number result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::runtime_error("invalid reference value: " + std::string(value));
    }
    return result;
}

template<typename Number>
void append_value(std::vector<Number>& values, std::string_view line) {
    if (number<std::size_t>(field(line)) != values.size()) {
        throw std::runtime_error("out-of-order value in reference");
    }
    values.push_back(number<Number>(line));
}

Reference load_reference(const char* path) {
    std::ifstream input(path);
    Reference reference;
    for (std::string storage; std::getline(input, storage);) {
        std::string_view line(storage);
        const auto key = field(line);
        if (key == "prompt_ids") {
            while (!line.empty()) {
                reference.tokens.push_back(number<std::uint32_t>(field(line)));
            }
        } else if (key == "token_embedding") {
            append_value(reference.token_embedding, line);
        } else if (key == "ngram_row") {
            append_value(reference.rows, line);
        } else if (key == "ngram_embedding") {
            append_value(reference.ngram_embedding, line);
        }
    }
    const auto tokens = reference.tokens.size();
    const auto rows = reference.rows.size();
    const auto values = reference.token_embedding.size();
    if (!input.eof() || tokens == 0 || rows / 16 != tokens || rows % 16 != 0
        || values / 2048 != tokens || values % 2048 != 0 || reference.ngram_embedding.size() != values) {
        throw std::runtime_error("incomplete reference embeddings");
    }
    return reference;
}

template<typename Number, std::size_t Size>
void compare(const std::array<Number, Size>& actual, const std::vector<Number>& expected,
             std::size_t token_position, std::string_view name) {
    for (std::size_t i = 0; i < Size; ++i) {
        if (actual[i] != expected[token_position * Size + i]) {
            throw std::runtime_error(std::string(name) + " mismatch at token " + std::to_string(token_position)
                                     + ", index " + std::to_string(i));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " FIRST_SHARD.gguf NGRAM_SHARD.gguf REFERENCE.tsv\n";
        return EXIT_FAILURE;
    }
    try {
        const auto reference = load_reference(argv[3]);
        const gfx900::GgufFile weights(argv[1]);
        const gfx900::GgufFile shard(argv[2]);
        const gfx900::TokenEmbedding embedding(weights);
        const gfx900::Ngram ngram(weights, shard);
        std::array<float, 2048> output{};
        for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
            embedding.read(reference.tokens[i], output);
            compare(output, reference.token_embedding, i, "BF16 token embedding");
            const auto rows = ngram.rows(reference.tokens[i], std::span(reference.tokens).first(i));
            compare(rows, reference.rows, i, "n-gram row IDs");
            ngram.gather(rows, output);
            compare(output, reference.ngram_embedding, i, "Q8_0 n-gram embedding");
        }
        std::cout << "Exact embedding and n-gram match for " << reference.tokens.size() << " tokens\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
