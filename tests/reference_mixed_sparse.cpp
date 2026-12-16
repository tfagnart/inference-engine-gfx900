#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "sparse_attention.hpp"
#include "sparse_indexer.hpp"

#include <fstream>
#include <span>

namespace {

using gfx900::model_width;
using gfx900::RopePosition;
using gfx900::SparseAttention;
using reference_tsv::field;
using reference_tsv::number;
using reference_tsv::Trace;

struct Fixture {
    std::size_t budget = 0;
    std::size_t first_image = 0;
    std::vector<RopePosition> positions;
    std::vector<std::vector<std::size_t>> selected;
    Trace<float> projection_input{"sparse_input", model_width, {}};
    Trace<float> pre_gate{"sparse_pre_gate", SparseAttention::query_width, {}};
    Trace<float> output{"sparse_attention", model_width, {}};
};

Fixture load(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open mixed fixture");
    Fixture fixture;
    const std::array traces{&fixture.projection_input, &fixture.pre_gate, &fixture.output};
    for (std::string storage; std::getline(input, storage);) {
        std::string_view row(storage);
        const auto key = field(row);
        if (key == "budget") {
            fixture.budget = number<std::size_t>(row);
        } else if (key == "position") {
            if (number<std::size_t>(field(row)) != fixture.positions.size()) {
                throw std::runtime_error("unordered positions in mixed fixture");
            }
            auto& coords = fixture.positions.emplace_back();
            for (auto& plane : coords) plane = number<std::int32_t>(field(row));
            if (!row.empty()) throw std::runtime_error("extra RoPE planes");
        } else if (key == "selected") {
            const auto cell = fixture.selected.size();
            if (number<std::size_t>(field(row)) != cell || row.empty()) {
                throw std::runtime_error("invalid sparse selection row");
            }
            auto& selected = fixture.selected.emplace_back();
            while (!row.empty()) {
                const auto index = number<std::size_t>(field(row));
                if (index > cell || (!selected.empty() && index <= selected.back())) {
                    throw std::runtime_error("unordered or non-causal cell ID");
                }
                selected.push_back(index);
            }
        } else if (key == "image" && fixture.first_image == 0) {
            fixture.first_image = number<std::size_t>(field(row));
        } else if (const auto found = std::ranges::find(traces, key, &Trace<float>::name); found != traces.end()) {
            auto& trace = **found;
            if (number<std::size_t>(field(row)) != trace.values.size() / trace.width) {
                throw std::runtime_error("unordered sparse tensor row");
            }
            for (std::size_t j = 0; j < trace.width; ++j) trace.values.push_back(number<float>(field(row)));
            if (!row.empty()) throw std::runtime_error("extra sparse tensor columns");
        }
    }
    if (input.bad() || (fixture.positions.size() != 17 && fixture.positions.size() != 65) ||
        fixture.first_image == 0 ||
        fixture.first_image >= fixture.positions.size() || fixture.selected.size() != fixture.positions.size() ||
        (fixture.budget != 8 && fixture.budget != 2048)) {
        throw std::runtime_error("incomplete mixed fixture");
    }
    for (const auto* trace : traces) trace->check_size(fixture.positions.size());
    return fixture;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "usage: gfx900-check-mixed-sparse FIRST_SHARD.gguf MIXED.tsv\n";
        return 2;
    }
    auto fixture = load(argv[2]);
    const gfx900::GgufFile weights(argv[1]);
    gfx900::SparseIndexer indexer(weights, fixture.budget);
    SparseAttention attention(weights);
    // The oracle projects the whole image batch together. Projection rounding
    // can cross an FP16 cache or output-activation quantization boundary.
    const bool wide = fixture.positions.size() == 65;
    const reference_tsv::Tolerance pre_gate_tolerance{wide ? 1.5e-4 : 7e-5, 0.0};
    const reference_tsv::Tolerance output_tolerance = wide ? reference_tsv::Tolerance{5e-4, 0.0}
                                                           : reference_tsv::Tolerance{5e-6, 2e-6};
    const double pre_gate_rms_limit = wide ? 1.2e-6 : 4.5e-7;
    const double output_rms_limit = wide ? 1.8e-5 : 1e-7;
    std::array<float, model_width> output;
    std::array<float, SparseAttention::query_width> pre_gate;
    bool exact = true;
    for (std::size_t i = 0; i < fixture.positions.size(); ++i) {
        const std::span<const float, model_width> input(fixture.projection_input.values.data() + i * model_width,
                                                       model_width);
        const auto* position = i < fixture.first_image ? nullptr : &fixture.positions[i];
        const auto selected = indexer.step(input, position);
        if (!std::ranges::equal(selected, fixture.selected[i])) {
            std::cerr << "selection differs at cell " << i << '\n';
            exact = false;
        }
        attention.step(input, fixture.selected[i], output, &pre_gate, position);
        reference_tsv::compare(pre_gate, fixture.pre_gate, i, pre_gate_tolerance);
        reference_tsv::compare(output, fixture.output, i, output_tolerance);
    }
    std::cout << (exact ? "Exact" : "Different") << " selection across " << fixture.positions.size()
              << " cells at budget " << fixture.budget << '\n';
    for (const auto* trace : {&fixture.pre_gate, &fixture.output}) {
        trace->report();
        std::cout << trace->name << ": RMS error " << trace->rms_error() << '\n';
    }
    return exact && fixture.pre_gate.matched && fixture.output.matched &&
            fixture.pre_gate.rms_error() <= pre_gate_rms_limit && fixture.output.rms_error() <= output_rms_limit ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
