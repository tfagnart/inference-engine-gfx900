#include "cpu_matvec.hpp"
#include "linear_layer.hpp"
#include "model_tensor.hpp"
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
constexpr std::size_t projection_width = 4096;
constexpr std::size_t expert_count = 256;
constexpr reference_tsv::Tolerance tolerance{5e-6, 2e-6};
// The repacked projections can move later quantized activations across code boundaries.
constexpr reference_tsv::Tolerance isolated_block_tolerance{5e-4, 0.0};
constexpr reference_tsv::Tolerance batch_delta_tolerance{1.6e-3, 0.0};
constexpr reference_tsv::Tolerance repacked_integrated_tolerance{1.8e-2, 0.0};

struct Reference {
    bool unpacked = false;
    std::vector<std::uint32_t> tokens;
    Trace<float> layer1_out{"layer1_out", residual_width, {}};
    Trace<float> attn_input{"layer2_attn_input", model_width, {}};
    Trace<float> attn_output{"layer2_attn_out", model_width, {}};
    Trace<float> projection_input{"layer2_projection_input", projection_width, {}};
    Trace<float> ffn_input{"layer2_ffn_input", model_width, {}};
    Trace<float> ffn_output{"layer2_ffn_out", model_width, {}};
    Trace<std::size_t> experts{"layer2_experts", gfx900::ExpertIds{}.size(), {}};
    Trace<float> layer2_out{"layer2_out", residual_width, {}};
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open layer 2 reference: " + std::string(path));
    }
    Reference reference;
    const std::array tensors{&reference.layer1_out, &reference.attn_input, &reference.attn_output,
                             &reference.projection_input,
                             &reference.ffn_input, &reference.ffn_output, &reference.layer2_out};
    for (std::string storage; std::getline(input, storage);) {
        std::string_view line(storage);
        const auto key = field(line);
        if (key == "cpu_repack") {
            reference.unpacked = line == "disabled";
        } else if (key == "prompt_ids") {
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
        throw std::runtime_error("expected a layer 2 reference with at least "
                                 + std::to_string(min_prompt_size) + " prompt IDs");
    }
    const std::size_t prompt_size = reference.tokens.size();
    for (const auto* trace : tensors) {
        trace->check_size(prompt_size);
    }
    reference.experts.check_size(prompt_size);
    if (!std::ranges::all_of(reference.experts.values, [](std::size_t id) { return id < expert_count; })) {
        throw std::runtime_error("layer2_experts: expert ID out of range");
    }
    return reference;
}

template<std::size_t Width>
std::span<const float, Width> token_input(const Trace<float>& trace, std::size_t token) {
    return std::span<const float, Width>(trace.values.data() + token * Width, Width);
}

} // namespace

int main(int argc, char** argv) {
    const bool batch = argc == 5 && std::string_view(argv[4]) == "--batch";
    if (argc != 4 && !batch) {
        std::cerr << "Usage: " << argv[0]
                  << " FIRST_SHARD.gguf NGRAM_SHARD.gguf LAYER2.tsv [--batch]\n";
        return EXIT_FAILURE;
    }
    try {
        auto reference = load_reference(argv[3]);
        if (batch && reference.unpacked) {
            throw std::runtime_error("the unpacked fixture is serial");
        }
        const gfx900::GgufFile weights(argv[1]);
        const gfx900::GgufFile ngram_shard(argv[2]);
        const std::size_t prompt_size = reference.tokens.size();
        const auto integrated_tolerance = reference.unpacked ? tolerance : repacked_integrated_tolerance;
        const double integrated_rms_limit = reference.unpacked ? 1e-6 : 6.5e-4;
        auto projection_out = reference.attn_output;
        projection_out.name = "layer2_attn_out (Q4_K projection replay)";
        auto post_out = reference.layer2_out;
        post_out.name = "layer2_out (captured attention and MoE)";

        // Feed identical inputs to each primitive; also replay the connections
        // with both sublayer outputs captured to avoid propagating their errors.
        {
            gfx900::DeltaNet delta(weights, 2);
            gfx900::Moe moe(weights, 2);
            gfx900::HyperConnection attn(weights, "blk.2.hc_attn"), ffn(weights, "blk.2.hc_ffn");
            const auto& projection = gfx900::require_tensor(weights, "blk.2.ssm_out.weight", 12,
                                                            {projection_width, model_width});
            std::array<float, model_width> output;
            for (std::size_t i = 0; i < prompt_size; ++i) {
                delta.step(token_input<model_width>(reference.attn_input, i), output);
                compare(output, reference.attn_output, i, batch ? batch_delta_tolerance : tolerance);
                gfx900::cpu_matvec(projection, token_input<projection_width>(reference.projection_input, i), output);
                compare(output, projection_out, i, tolerance);
                const auto ids = moe.step(token_input<model_width>(reference.ffn_input, i), output);
                compare(ids, reference.experts, i);
                compare(output, reference.ffn_output, i, tolerance);

                ResidualStreams residual;
                std::ranges::copy(token_input<residual_width>(reference.layer1_out, i), residual.begin());
                const auto attn_mix = attn.mix(residual);
                gfx900::HyperConnection::combine(residual, token_input<model_width>(reference.attn_output, i),
                                                  attn_mix.inject_logits);
                const auto ffn_mix = ffn.mix(residual);
                gfx900::HyperConnection::combine(residual, token_input<model_width>(reference.ffn_output, i),
                                                  ffn_mix.inject_logits);
                compare(residual, post_out, i, tolerance);
            }
        }

        // Isolated layer 2 fed with the captured layer-1 residual. Its errors are
        // captured separately from the end-to-end trace below.
        Trace<float> isolated_out = reference.layer2_out;
        isolated_out.name = "layer2_out (isolated)";
        {
            gfx900::LinearLayer layer(weights, 2);
            ResidualStreams residual;
            for (std::size_t i = 0; i < prompt_size; ++i) {
                std::ranges::copy(token_input<residual_width>(reference.layer1_out, i),
                                  residual.begin());
                layer.step(residual);
                compare(residual, isolated_out, i, reference.unpacked ? tolerance : isolated_block_tolerance);
            }
        }

        // End-to-end blk.2 through TextLayers; step() returns the blk.2 residual.
        {
            gfx900::TextLayers layers(weights, ngram_shard);
            for (std::size_t i = 0; i < prompt_size; ++i) {
                const auto residual = layers.step(reference.tokens[i]);
                compare(residual, reference.layer2_out, i, integrated_tolerance);
            }
        }

        reference.attn_output.report();
        projection_out.report();
        reference.experts.report();
        reference.ffn_output.report();
        post_out.report();
        isolated_out.report();
        reference.layer2_out.report();
        const double integrated_rms = reference.layer2_out.rms_error();
        std::cout << reference.layer2_out.name << ": RMS error " << integrated_rms << '\n';
        return reference.attn_output.matched && projection_out.matched && post_out.matched && reference.experts.matched
            && reference.ffn_output.matched && isolated_out.matched
            && reference.layer2_out.matched && integrated_rms <= integrated_rms_limit ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
