#include "linear_layer.hpp"
#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "token_embedding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>

namespace {

using gfx900::model_width;
using reference_tsv::Trace;
using reference_tsv::append_value;
using reference_tsv::compare;
using reference_tsv::field;
using reference_tsv::number;

constexpr std::size_t prompt_size = 5;
constexpr std::size_t expert_count = 256;
constexpr reference_tsv::Tolerance tolerance{5e-6, 2e-6};

struct Reference {
    std::vector<std::uint32_t> tokens;
    Trace<float> attn_input{"hc_attn_input", model_width, {}};
    Trace<float> attn_output{"linear_attn_out", model_width, {}};
    Trace<float> ffn_input{"hc_ffn_input", model_width, {}};
    Trace<float> ffn_output{"ffn_out", model_width, {}};
    Trace<std::size_t> experts{"ffn_experts", gfx900::ExpertIds{}.size(), {}};
    Trace<float> last{"l_last", gfx900::ResidualStreams{}.size(), {}};
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open layer 0 reference: " + std::string(path));
    }
    Reference reference;
    const std::array tensors{&reference.attn_input, &reference.attn_output, &reference.ffn_input,
                             &reference.ffn_output, &reference.last};
    for (std::string storage; std::getline(input, storage);) {
        std::string_view line(storage);
        const auto key = field(line);
        if (key == "prompt_ids") {
            if (!reference.tokens.empty() || line.empty() || line.back() == '\t') {
                throw std::runtime_error("invalid prompt_ids row");
            }
            while (!line.empty()) {
                reference.tokens.push_back(number<std::uint32_t>(field(line)));
            }
        } else if (key == reference.experts.name) {
            append_value(reference.experts.values, line);
        } else {
            const auto found = std::ranges::find(tensors, key, &Trace<float>::name);
            if (found != tensors.end()) {
                append_value((*found)->values, line);
            }
        }
    }
    if (input.bad() || !input.eof() || reference.tokens.size() != prompt_size) {
        throw std::runtime_error("expected a layer 0 reference with five prompt IDs");
    }
    for (const auto* trace : tensors) {
        trace->check_size(prompt_size);
    }
    reference.experts.check_size(prompt_size);
    if (!std::ranges::all_of(reference.experts.values, [](std::size_t id) { return id < expert_count; })) {
        throw std::runtime_error("ffn_experts: expert ID out of range");
    }
    return reference;
}

std::span<const float, model_width> token_input(const Trace<float>& trace, std::size_t token) {
    return std::span(trace.values).subspan(token * model_width).first<model_width>();
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " FIRST_SHARD.gguf LAYER0.tsv\n";
        return EXIT_FAILURE;
    }
    try {
        auto reference = load_reference(argv[2]);
        const gfx900::GgufFile weights(argv[1]);
        gfx900::DeltaNet delta(weights);
        const gfx900::Moe moe(weights);
        std::array<float, model_width> output;
        for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
            delta.step(token_input(reference.attn_input, i), output);
            compare(output, reference.attn_output, i, tolerance);
            const auto ids = moe.step(token_input(reference.ffn_input, i), output);
            compare(ids, reference.experts, i);
            compare(output, reference.ffn_output, i, tolerance);
        }

        const gfx900::TokenEmbedding embedding(weights);
        gfx900::LinearLayer layer(weights, 0);
        for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
            embedding.read(reference.tokens[i], output);
            auto residual = gfx900::initial_residual(output);
            layer.step(residual);
            compare(residual, reference.last, i, tolerance);
        }

        reference.attn_output.report();
        reference.ffn_output.report();
        reference.experts.report();
        reference.last.report();
        return reference.attn_output.matched && reference.ffn_output.matched
            && reference.experts.matched && reference.last.matched ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
