#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "sparse_attention.hpp"
#include "sparse_indexer.hpp"

#include <array>
#include <cstdlib>
#include <fstream>

namespace {

using gfx900::model_width;
using gfx900::SparseAttention;
using reference_tsv::Trace;
using reference_tsv::append_value;
using reference_tsv::compare;
using reference_tsv::field;
using reference_tsv::number;

struct Reference {
    std::size_t budget = 0;
    std::vector<std::vector<std::size_t>> selected;
    Trace<float> input{"layer3_attn_input", model_width, {}};
    Trace<float> pre_gate{"layer3_attn_pregate", SparseAttention::query_width, {}};
    Trace<float> output{"layer3_attn_out", model_width, {}};
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open sparse reference: " + std::string(path));
    }
    Reference reference;
    const std::array tensors{&reference.input, &reference.pre_gate, &reference.output};
    for (std::string storage; std::getline(input, storage);) {
        std::string_view row(storage);
        const auto key = field(row);
        if (key == "indexer_top_k") {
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
        } else {
            const auto found = std::ranges::find(tensors, key, &Trace<float>::name);
            if (found != tensors.end()) {
                append_value((*found)->values, row);
            }
        }
    }
    if (input.bad() || !input.eof() || reference.selected.size() < 15 ||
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
    return reference;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " FIRST_SHARD.gguf LAYER3.tsv\n";
        return EXIT_FAILURE;
    }
    try {
        auto reference = load_reference(argv[2]);
        const gfx900::GgufFile weights(argv[1]);
        gfx900::SparseIndexer indexer(weights, reference.budget == 2048 ? 0 : reference.budget);
        gfx900::SparseAttention attention(weights);
        std::array<float, model_width> output;
        std::array<float, SparseAttention::query_width> pre_gate;
        bool positions_match = true;
        constexpr reference_tsv::Tolerance tolerance{5e-6, 2e-6};
        for (std::size_t i = 0; i < reference.selected.size(); ++i) {
            const auto in = std::span<const float, model_width>(reference.input.values.data() + i * model_width,
                                                                model_width);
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
        return positions_match && reference.pre_gate.matched && reference.output.matched ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
