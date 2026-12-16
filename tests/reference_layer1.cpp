#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "text_layers.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>

namespace {

using gfx900::model_width;
using gfx900::residual_count;
using gfx900::ResidualStreams;
using reference_tsv::Trace;
using reference_tsv::append_value;
using reference_tsv::compare;
using reference_tsv::field;
using reference_tsv::number;

constexpr std::size_t min_prompt_size = 10;
constexpr std::size_t residual_width = model_width * residual_count;
constexpr std::size_t expert_count = 256;
constexpr reference_tsv::Tolerance tolerance{5e-6, 2e-6};
// On this fixture llama.cpp's batched and serial paths differ by 8.44e-4 max, 7.32e-5 RMS.
constexpr reference_tsv::Tolerance integrated_tolerance{1e-3, 0.0};
constexpr double integrated_rms_limit = 1e-4;

struct Reference {
    std::vector<std::uint32_t> tokens;
    Trace<float> layer0_out{"layer0_out", residual_width, {}};
    Trace<float> ple_residual{"ple_residual", residual_width, {}};
    Trace<float> attn_input{"layer1_attn_input", model_width, {}};
    Trace<float> attn_output{"layer1_attn_out", model_width, {}};
    Trace<float> ffn_input{"layer1_ffn_input", model_width, {}};
    Trace<float> ffn_output{"layer1_ffn_out", model_width, {}};
    Trace<std::size_t> experts{"layer1_experts", gfx900::ExpertIds{}.size(), {}};
    Trace<float> layer1_out{"layer1_out", residual_width, {}};
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open layer 1 reference: " + std::string(path));
    }
    Reference reference;
    const std::array tensors{&reference.layer0_out, &reference.ple_residual, &reference.attn_input,
                             &reference.attn_output, &reference.ffn_input, &reference.ffn_output,
                             &reference.layer1_out};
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
    if (input.bad() || !input.eof() || reference.tokens.size() < min_prompt_size) {
        throw std::runtime_error("expected a layer 1 reference with at least "
                                 + std::to_string(min_prompt_size) + " prompt IDs");
    }
    const std::size_t prompt_size = reference.tokens.size();
    for (const auto* trace : tensors) {
        trace->check_size(prompt_size);
    }
    reference.experts.check_size(prompt_size);
    if (!std::ranges::all_of(reference.experts.values, [](std::size_t id) { return id < expert_count; })) {
        throw std::runtime_error("layer1_experts: expert ID out of range");
    }
    return reference;
}

template<std::size_t Width>
std::span<const float, Width> token_input(const Trace<float>& trace, std::size_t token) {
    return std::span<const float, Width>(trace.values.data() + token * Width, Width);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " FIRST_SHARD.gguf NGRAM_SHARD.gguf LAYER1.tsv\n";
        return EXIT_FAILURE;
    }
    try {
        auto reference = load_reference(argv[3]);
        const gfx900::GgufFile weights(argv[1]);
        const gfx900::GgufFile ngram_shard(argv[2]);
        const std::size_t prompt_size = reference.tokens.size();
        const auto history = std::span(reference.tokens);

        // Isolated PLE: same Ngram and Ple instances across the whole sequence.
        {
            gfx900::Ngram ngram(weights, ngram_shard);
            gfx900::Ple ple(weights);
            ResidualStreams residual;
            std::array<float, model_width> gathered;
            for (std::size_t i = 0; i < prompt_size; ++i) {
                std::ranges::copy(token_input<residual_width>(reference.layer0_out, i),
                                  residual.begin());
                ngram.gather(ngram.rows(reference.tokens[i], history.first(i)), gathered);
                ple.step(gathered, residual);
                compare(residual, reference.ple_residual, i, tolerance);
            }
        }

        // Isolated Delta/MoE of layer 1, fed with the captured layer-1 inputs.
        {
            gfx900::DeltaNet delta(weights, 1);
            gfx900::Moe moe(weights, 1);
            std::array<float, model_width> output;
            for (std::size_t i = 0; i < prompt_size; ++i) {
                delta.step(token_input<model_width>(reference.attn_input, i), output);
                compare(output, reference.attn_output, i, tolerance);
                const auto ids = moe.step(token_input<model_width>(reference.ffn_input, i), output);
                compare(ids, reference.experts, i);
                compare(output, reference.ffn_output, i, tolerance);
            }
        }

        // Integrated layer 0 + PLE + layer 1 through TextLayers; step() now returns
        // the blk.2 residual, so blk.1 arrives through the layer1_out pointer.
        {
            gfx900::TextLayers layers(weights, ngram_shard);
            for (std::size_t i = 0; i < prompt_size; ++i) {
                ResidualStreams captured;
                layers.step(reference.tokens[i], &captured);
                compare(captured, reference.layer1_out, i, integrated_tolerance);
            }
        }

        reference.ple_residual.report();
        reference.attn_output.report();
        reference.experts.report();
        reference.ffn_output.report();
        reference.layer1_out.report();
        const double integrated_rms = reference.layer1_out.rms_error();
        std::cout << reference.layer1_out.name << ": RMS error " << integrated_rms << '\n';
        return reference.ple_residual.matched && reference.attn_output.matched
            && reference.experts.matched && reference.ffn_output.matched
            && reference.layer1_out.matched && integrated_rms <= integrated_rms_limit ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
