#include "tokenizer.hpp"

#include <queue>
#include <stdexcept>
#include <utility>

#include "unicode.h"

namespace gfx900 {
namespace {

// GGUF tokenizer.ggml.token_type values.
constexpr std::int32_t type_normal = 1;
constexpr std::int32_t type_control = 3;
constexpr std::int32_t type_unused = 5;

// The QWEN35 pre-tokenizer regex from llama-vocab.cpp (pre=qwen4 selects it).
const std::vector<std::string>& qwen35_regex() {
    static const std::vector<std::string> exprs = {
        "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    };
    return exprs;
}

struct Symbol {
    int prev;
    int next;
    const char* text;
    std::size_t n;
};

struct Bigram {
    int left;
    int right;
    std::uint32_t rank;
    std::size_t size;

    struct Comparator {
        // Lowest rank first; leftmost pair first on a rank tie.
        bool operator()(const Bigram& l, const Bigram& r) const {
            return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
        }
    };
};

} // namespace

Tokenizer::Tokenizer(const GgufFile& weights) {
    if (weights.metadata_string("tokenizer.ggml.pre") != std::string_view("qwen4")) {
        throw std::runtime_error("expected tokenizer.ggml.pre=qwen4");
    }
    if (weights.metadata_string("tokenizer.ggml.model") != std::string_view("gpt2")) {
        throw std::runtime_error("expected tokenizer.ggml.model=gpt2");
    }
    const auto tokens = weights.metadata_string_array("tokenizer.ggml.tokens");
    if (!tokens || tokens->empty()) {
        throw std::runtime_error("missing or empty tokenizer.ggml.tokens");
    }
    const auto types = weights.metadata_int32_array("tokenizer.ggml.token_type");
    if (!types || types->size() != tokens->size()) {
        throw std::runtime_error("invalid tokenizer.ggml.token_type");
    }
    const auto merges = weights.metadata_string_array("tokenizer.ggml.merges");
    if (!merges || merges->empty()) {
        throw std::runtime_error("missing or empty tokenizer.ggml.merges");
    }

    tokens_ = *tokens;
    types_ = *types;
    normal_to_id_.reserve(tokens_.size());
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        if (types_[i] == type_normal) {
            if (!normal_to_id_.emplace(tokens_[i], static_cast<std::uint32_t>(i)).second) {
                throw std::runtime_error("duplicate literal token");
            }
        } else if (types_[i] == type_control) {
            if (!control_to_id_.emplace(tokens_[i], static_cast<std::uint32_t>(i)).second) {
                throw std::runtime_error("duplicate control token");
            }
        } else if (types_[i] != type_unused) {
            throw std::runtime_error("unsupported Qwen4 token type");
        }
    }

    merge_rank_.reserve(merges->size());
    for (std::size_t i = 0; i < merges->size(); ++i) {
        const std::string_view merge = (*merges)[i];
        const auto sep = merge.find(' ');
        if (sep == std::string_view::npos || sep == 0 || sep + 1 == merge.size() ||
            merge.find(' ', sep + 1) != std::string_view::npos) {
            throw std::runtime_error("invalid Qwen4 merge pair");
        }
        const std::pair pair{merge.substr(0, sep), merge.substr(sep + 1)};
        if (!merge_rank_.emplace(pair, static_cast<std::uint32_t>(i)).second) {
            throw std::runtime_error("duplicate Qwen4 merge pair");
        }
    }
}

std::vector<std::uint32_t> Tokenizer::encode(std::string_view text) const {
    if (!std::in_range<int>(text.size())) {
        throw std::invalid_argument("text exceeds tokenizer index range");
    }
    const std::string input(text);
    const auto words = unicode_regex_split(input, qwen35_regex(), true);

    std::vector<std::uint32_t> out;
    for (const auto& word : words) {
        // ignore_merges pre=qwen4: a whole pretoken that is in the vocab wins outright.
        if (const auto it = normal_to_id_.find(std::string_view{word}); it != normal_to_id_.end()) {
            out.push_back(it->second);
            continue;
        }
        encode_word(word, out);
    }
    return out;
}

void Tokenizer::encode_word(const std::string& word, std::vector<std::uint32_t>& out) const {
    std::vector<Symbol> symbols;
    for (std::size_t offset = 0; offset < word.size();) {
        const auto len = unicode_len_utf8(word[offset]);
        symbols.push_back(Symbol{-1, -1, word.data() + offset, len});
        offset += len;
    }
    for (std::size_t i = 0; i < symbols.size(); ++i) {
        if (i > 0) {
            symbols[i].prev = static_cast<int>(i) - 1;
        }
        if (i + 1 < symbols.size()) {
            symbols[i].next = static_cast<int>(i) + 1;
        }
    }

    std::priority_queue<Bigram, std::vector<Bigram>, Bigram::Comparator> queue;
    auto add_bigram = [this, &symbols, &queue](int left, int right) {
        if (left < 0 || right < 0) {
            return;
        }
        const std::pair<std::string_view, std::string_view> pair{
            std::string_view(symbols[left].text, symbols[left].n),
            std::string_view(symbols[right].text, symbols[right].n)};
        if (const auto it = merge_rank_.find(pair); it != merge_rank_.end()) {
            queue.push(Bigram{left, right, it->second, symbols[left].n + symbols[right].n});
        }
    };
    for (int i = 1; i < static_cast<int>(symbols.size()); ++i) {
        add_bigram(i - 1, i);
    }

    while (!queue.empty()) {
        const auto bigram = queue.top();
        queue.pop();
        auto& left = symbols[bigram.left];
        auto& right = symbols[bigram.right];
        if (left.n == 0 || right.n == 0 || left.n + right.n != bigram.size) {
            continue;  // stale bigram
        }
        left.n += right.n;
        right.n = 0;
        left.next = right.next;
        if (right.next >= 0) {
            symbols[right.next].prev = bigram.left;
        }
        add_bigram(left.prev, bigram.left);
        add_bigram(bigram.left, left.next);
    }

    for (const auto& sym : symbols) {
        if (sym.n == 0) {
            continue;
        }
        const auto it = normal_to_id_.find(std::string_view(sym.text, sym.n));
        if (it == normal_to_id_.end()) {
            throw std::runtime_error("Qwen4 BPE produced a symbol outside the literal vocabulary");
        }
        out.push_back(it->second);
    }
}

std::string Tokenizer::decode(std::span<const std::uint32_t> ids) const {
    std::string out;
    for (const auto id : ids) {
        if (id >= tokens_.size()) {
            throw std::out_of_range("token id out of range: " + std::to_string(id));
        }
        if (types_[id] != type_normal) {
            continue;  // suppress CONTROL, UNUSED, and any other typed token
        }
        const std::string token(tokens_[id]);
        for (std::size_t offset = 0; offset < token.size();) {
            const auto cpt = unicode_cpt_from_utf8(token, offset);
            out.push_back(static_cast<char>(unicode_cpt_to_byte(cpt)));
        }
    }
    return out;
}

std::uint32_t Tokenizer::control(std::string_view text) const {
    if (const auto it = control_to_id_.find(text); it != control_to_id_.end()) {
        return it->second;
    }
    throw std::invalid_argument("not a CONTROL token: " + std::string(text));
}

} // namespace gfx900
