#include "hyper_connection.hpp"
#include "reference_tsv.hpp"
#include "token_embedding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>

namespace {

using gfx900::model_width;
using gfx900::residual_count;
using reference_tsv::field;
using reference_tsv::number;

struct Trace {
    std::string_view name;
    std::size_t width;
    std::vector<float> values;
    float max_error = 0.0f;
};

struct Reference {
    std::vector<std::uint32_t> tokens;
    Trace init{"hc_init", model_width * residual_count, {}};
    Trace attn_input{"hc_attn_input", model_width, {}};
    Trace attn_inject{"hc_attn_inject", residual_count, {}};
    Trace attn_output{"linear_attn_out", model_width, {}};
    Trace after_attn{"hc_after_attn", model_width * residual_count, {}};
    Trace ffn_input{"hc_ffn_input", model_width, {}};
    Trace ffn_inject{"hc_ffn_inject", residual_count, {}};
    Trace ffn_output{"ffn_out", model_width, {}};
    Trace last{"l_last", model_width * residual_count, {}};
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    Reference reference;
    const std::array tensors{&reference.init, &reference.attn_input, &reference.attn_inject,
                             &reference.attn_output, &reference.after_attn, &reference.ffn_input,
                             &reference.ffn_inject, &reference.ffn_output, &reference.last};
    for (std::string storage; std::getline(input, storage);) {
        std::string_view line(storage);
        const auto key = field(line);
        if (key == "prompt_ids") {
            while (!line.empty()) {
                reference.tokens.push_back(number<std::uint32_t>(field(line)));
            }
        } else {
            const auto found = std::ranges::find(tensors, key, &Trace::name);
            if (found != tensors.end()) {
                reference_tsv::append_value((*found)->values, line);
            }
        }
    }
    if (!input.eof() || reference.tokens.empty()) {
        throw std::runtime_error("missing layer 0 reference prompt");
    }
    for (const Trace* tensor : tensors) {
        if (tensor->values.size() / tensor->width != reference.tokens.size() ||
            tensor->values.size() % tensor->width != 0) {
            throw std::runtime_error("incomplete layer 0 reference tensor: " + std::string(tensor->name));
        }
    }
    return reference;
}

template<std::size_t Width>
std::span<const float, Width> token_slice(const Trace& trace, std::size_t token) {
    return std::span<const float>(trace.values).subspan(token * Width).first<Width>();
}

template<std::size_t Width>
void compare(const std::array<float, Width>& actual, Trace& trace, std::size_t token, float tolerance) {
    const auto expected = token_slice<Width>(trace, token);
    for (std::size_t i = 0; i < Width; ++i) {
        const float error = std::abs(actual[i] - expected[i]);
        const float limit = tolerance * (1.0f + std::abs(expected[i]));
        if (!std::isfinite(error) || error > limit) {
            std::cerr << trace.name << " token " << token << ", index " << i << ": expected "
                      << expected[i] << ", got " << actual[i] << ", abs error " << error << '\n';
            throw std::runtime_error("layer 0 reference mismatch");
        }
        trace.max_error = std::max(trace.max_error, error);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " FIRST_SHARD.gguf LAYER0_REFERENCE.tsv\n";
        return EXIT_FAILURE;
    }
    try {
        auto reference = load_reference(argv[2]);
        const gfx900::GgufFile weights(argv[1]);
        const gfx900::TokenEmbedding embedding(weights);
        const gfx900::HyperConnection attention(weights, "blk.0.hc_attn");
        const gfx900::HyperConnection ffn(weights, "blk.0.hc_ffn");
        constexpr float mix_tolerance = 1e-5f;
        constexpr float combine_tolerance = 2e-6f;
        for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
            std::array<float, model_width> hidden;
            embedding.read(reference.tokens[i], hidden);
            auto residual = gfx900::initial_residual(hidden);
            compare(residual, reference.init, i, 0.0f);

            const auto mixed = attention.mix(residual);
            compare(mixed.input, reference.attn_input, i, mix_tolerance);
            compare(mixed.inject_logits, reference.attn_inject, i, mix_tolerance);
            gfx900::HyperConnection::combine(residual, token_slice<model_width>(reference.attn_output, i),
                                              mixed.inject_logits);
            compare(residual, reference.after_attn, i, combine_tolerance);

            // Use the reference input so an earlier rounding difference cannot shift a Q8_0 rounding bin.
            std::ranges::copy(token_slice<model_width * residual_count>(reference.after_attn, i), residual.begin());
            const auto ffn_mixed = ffn.mix(residual);
            compare(ffn_mixed.input, reference.ffn_input, i, mix_tolerance);
            compare(ffn_mixed.inject_logits, reference.ffn_inject, i, mix_tolerance);
            gfx900::HyperConnection::combine(residual, token_slice<model_width>(reference.ffn_output, i),
                                              ffn_mixed.inject_logits);
            compare(residual, reference.last, i, combine_tolerance);
        }
        std::cout << "Layer 0 hyper-connections match for " << reference.tokens.size() << " tokens\n";
        for (const auto* trace : {&reference.init, &reference.attn_input, &reference.attn_inject,
                                  &reference.after_attn, &reference.ffn_input, &reference.ffn_inject,
                                  &reference.last}) {
            std::cout << trace->name << ": max abs error " << trace->max_error << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
