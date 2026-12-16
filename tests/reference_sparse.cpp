#include "moe.hpp"
#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "sparse_attention.hpp"
#include "sparse_indexer.hpp"
#include "sparse_layer.hpp"
#include "text_layers.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <span>

namespace {

using gfx900::model_width;
using gfx900::ResidualStreams;
using gfx900::SparseAttention;
using reference_tsv::Trace;
using reference_tsv::append_value;
using reference_tsv::compare;
using reference_tsv::field;
using reference_tsv::number;

constexpr std::size_t residual_width = model_width * gfx900::residual_count;
constexpr reference_tsv::Tolerance tolerance{5e-6, 2e-6};
// The repacked projections can move later quantized activations across code boundaries.
constexpr reference_tsv::Tolerance repacked_chained_tolerance{3.3e-2, 0.0};

struct Reference {
    bool unpacked = false;
    std::size_t budget = 0;
    std::vector<std::uint32_t> tokens;
    std::vector<std::vector<std::size_t>> selected;
    Trace<float> incoming{"layer2_out", residual_width, {}};
    Trace<float> input{"layer3_attn_input", model_width, {}};
    Trace<float> pre_gate{"layer3_attn_pregate", SparseAttention::query_width, {}};
    Trace<float> output{"layer3_attn_out", model_width, {}};
    Trace<float> ffn_input{"layer3_ffn_input", model_width, {}};
    Trace<float> ffn_output{"layer3_ffn_out", model_width, {}};
    Trace<std::size_t> experts{"layer3_experts", gfx900::ExpertIds{}.size(), {}};
    Trace<float> residual{"layer3_out", residual_width, {}};
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open sparse reference: " + std::string(path));
    }
    Reference reference;
    const std::array tensors{&reference.incoming, &reference.input, &reference.pre_gate, &reference.output,
                             &reference.ffn_input, &reference.ffn_output, &reference.residual};
    for (std::string storage; std::getline(input, storage);) {
        std::string_view row(storage);
        const auto key = field(row);
        if (key == "cpu_repack") {
            reference.unpacked = row == "disabled";
        } else if (key == "prompt_ids") {
            if (!reference.tokens.empty() || row.empty() || row.back() == '\t') {
                throw std::runtime_error("invalid prompt_ids row");
            }
            while (!row.empty()) {
                reference.tokens.push_back(number<std::uint32_t>(field(row)));
            }
        } else if (key == "indexer_top_k") {
            if (reference.budget != 0) {
                throw std::runtime_error("duplicate indexer budget");
            }
            reference.budget = number<std::size_t>(row);
        } else if (key == "layer3_selected") {
            const auto position = reference.selected.size();
            if (row.empty() || row.back() == '\t' || number<std::size_t>(field(row)) != position || row.empty()) {
                throw std::runtime_error("invalid sparse selection row");
            }
            auto& selection = reference.selected.emplace_back();
            while (!row.empty()) {
                const auto selected = number<std::size_t>(field(row));
                if (selected > position || (!selection.empty() && selected <= selection.back())) {
                    throw std::runtime_error("unordered or non-causal sparse selection");
                }
                selection.push_back(selected);
            }
        } else if (key == reference.experts.name) {
            append_value(reference.experts.values, row);
        } else {
            const auto found = std::ranges::find(tensors, key, &Trace<float>::name);
            if (found != tensors.end()) {
                append_value((*found)->values, row);
            }
        }
    }
    if (input.bad() || !input.eof() || reference.tokens.size() < 15 ||
        reference.selected.size() != reference.tokens.size() ||
        (reference.budget != 8 && reference.budget != 2048)) {
        throw std::runtime_error("incomplete sparse trace or invalid budget");
    }
    for (std::size_t i = 0; i < reference.selected.size(); ++i) {
        const auto count = i + 1;
        const auto expected = std::min(count / 4 * 4, reference.budget) + count % 4;
        if (reference.selected[i].size() != expected) {
            throw std::runtime_error("unexpected sparse selection size at token " + std::to_string(i));
        }
    }
    for (const auto* trace : tensors) {
        trace->check_size(reference.selected.size());
    }
    reference.experts.check_size(reference.selected.size());
    if (!std::ranges::all_of(reference.experts.values, [](std::size_t id) { return id < 256; })) {
        throw std::runtime_error("layer3_experts: expert ID out of range");
    }
    return reference;
}

template<std::size_t Width>
std::span<const float, Width> token_input(const Trace<float>& trace, std::size_t token) {
    return std::span<const float, Width>(trace.values.data() + token * Width, Width);
}

bool check_moe_and_connections(const gfx900::GgufFile& weights, Reference& reference) {
    const gfx900::Moe moe(weights, 3);
    const gfx900::HyperConnection attn(weights, "blk.3.hc_attn"), ffn(weights, "blk.3.hc_ffn");
    auto replay = reference.residual;
    replay.name = "layer3_out (captured attention and MoE)";
    std::array<float, model_width> output;
    for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
        const auto ids = moe.step(token_input<model_width>(reference.ffn_input, i), output);
        compare(ids, reference.experts, i);
        compare(output, reference.ffn_output, i, tolerance);

        ResidualStreams residual;
        std::ranges::copy(token_input<residual_width>(reference.incoming, i), residual.begin());
        const auto attn_mix = attn.mix(residual);
        compare(attn_mix.input, reference.input, i, tolerance);
        gfx900::HyperConnection::combine(residual, token_input<model_width>(reference.output, i),
                                         attn_mix.inject_logits);
        const auto ffn_mix = ffn.mix(residual);
        compare(ffn_mix.input, reference.ffn_input, i, tolerance);
        gfx900::HyperConnection::combine(residual, token_input<model_width>(reference.ffn_output, i),
                                         ffn_mix.inject_logits);
        compare(residual, replay, i, tolerance);
    }
    reference.input.report();
    reference.ffn_input.report();
    reference.experts.report();
    reference.ffn_output.report();
    replay.report();
    return reference.input.matched && reference.ffn_input.matched && reference.experts.matched &&
           reference.ffn_output.matched && replay.matched;
}

bool check_block(const gfx900::GgufFile& weights, const char* ngram_path,
                 std::size_t budget_override, Reference& reference) {
    auto isolated = reference.residual;
    isolated.name = "layer3_out (isolated block)";
    {
        gfx900::SparseLayer block(weights, budget_override);
        for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
            ResidualStreams residual;
            std::ranges::copy(token_input<residual_width>(reference.incoming, i), residual.begin());
            block.step(residual);
            compare(residual, isolated, i, tolerance);
        }
    }
    isolated.report();
    std::cout << isolated.name << ": RMS error " << isolated.rms_error() << '\n';
    if (!ngram_path) {
        return isolated.matched;
    }

    const gfx900::GgufFile ngram(ngram_path);
    gfx900::TextLayers layers(weights, ngram, budget_override);
    const auto chained_tolerance = reference.unpacked ? tolerance : repacked_chained_tolerance;
    const double chained_rms_limit = reference.unpacked ? 1e-6 : 1.1e-3;
    for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
        compare(layers.step(reference.tokens[i]), reference.residual, i, chained_tolerance);
    }
    reference.residual.report();
    const double rms = reference.residual.rms_error();
    std::cout << reference.residual.name << ": RMS error " << rms << '\n';
    if (rms > chained_rms_limit) {
        std::cerr << reference.residual.name << ": exceeds RMS limit " << chained_rms_limit << '\n';
    }
    return isolated.matched && reference.residual.matched && rms <= chained_rms_limit;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: " << argv[0] << " FIRST_SHARD.gguf LAYER3.tsv [NGRAM_SHARD.gguf]\n";
        return EXIT_FAILURE;
    }
    try {
        auto reference = load_reference(argv[2]);
        const gfx900::GgufFile weights(argv[1]);
        const auto budget_override = reference.budget == 2048 ? 0 : reference.budget;
        gfx900::SparseIndexer indexer(weights, budget_override);
        gfx900::SparseAttention attention(weights);
        std::array<float, model_width> output;
        std::array<float, SparseAttention::query_width> pre_gate;
        bool positions_match = true;
        for (std::size_t i = 0; i < reference.selected.size(); ++i) {
            const auto in = token_input<model_width>(reference.input, i);
            const auto positions = indexer.step(in);
            if (positions_match && !std::ranges::equal(positions, reference.selected[i])) {
                std::cerr << "layer3_selected: position mismatch at token " << i << '\n';
                positions_match = false;
            }
            // Use the reference selections to isolate attention even if the indexer differs.
            attention.step(in, reference.selected[i], output, &pre_gate);
            compare(pre_gate, reference.pre_gate, i, tolerance);
            compare(output, reference.output, i, tolerance);
        }
        std::cout << "layer3_selected: " << (positions_match ? "exact match" : "mismatch")
                  << " over " << reference.selected.size() << " tokens (budget " << reference.budget << ")\n";
        reference.pre_gate.report();
        reference.output.report();
        const bool block_components_match = check_moe_and_connections(weights, reference);
        const bool block_matches = check_block(weights, argc == 4 ? argv[3] : nullptr, budget_override, reference);
        return positions_match && reference.pre_gate.matched && reference.output.matched &&
                       block_components_match && block_matches
                   ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
