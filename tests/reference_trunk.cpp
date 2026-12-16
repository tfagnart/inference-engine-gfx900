#include "cpu_matvec.hpp"
#include "linear_layer.hpp"
#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "text_layers.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <span>

namespace {

using gfx900::model_width;
using gfx900::ResidualStreams;
using reference_tsv::Trace;
using reference_tsv::compare;

constexpr std::size_t residual_width = model_width * gfx900::residual_count;
constexpr reference_tsv::Tolerance strict{5e-6, 2e-6};

struct BlockTrace {
    Trace<float> incoming;
    Trace<float> attention_input;
    Trace<float> attention_output;
    Trace<float> ffn_input;
    Trace<float> ffn_output;
    Trace<std::size_t> experts;
    Trace<float> residual;
};

struct Reference {
    std::vector<std::uint32_t> tokens;
    Trace<float> sparse_pre_gate{"layer39_attn_pregate", gfx900::SparseAttention::query_width, {}};
    Trace<float> sparse_gated{"layer39_attn_gated", gfx900::SparseAttention::query_width, {}};
    BlockTrace delta{
        {"layer7_out", residual_width, {}},
        {"layer8_attn_input", model_width, {}},
        {"layer8_attn_out", model_width, {}},
        {"layer8_ffn_input", model_width, {}},
        {"layer8_ffn_out", model_width, {}},
        {"layer8_experts", gfx900::ExpertIds{}.size(), {}},
        {"layer8_out", residual_width, {}},
    };
    BlockTrace sparse{
        {"layer38_out", residual_width, {}},
        {"layer39_attn_input", model_width, {}},
        {"layer39_attn_out", model_width, {}},
        {"layer39_ffn_input", model_width, {}},
        {"layer39_ffn_out", model_width, {}},
        {"layer39_experts", gfx900::ExpertIds{}.size(), {}},
        {"layer39_out", residual_width, {}},
    };
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open trunk reference: " + std::string(path));
    }
    Reference ref;
    auto& a = ref.delta;
    auto& b = ref.sparse;
    const std::array tensors{&a.incoming, &a.attention_input, &a.attention_output, &a.ffn_input, &a.ffn_output,
                             &a.residual, &b.incoming, &b.attention_input, &b.attention_output, &b.ffn_input,
                             &b.ffn_output, &b.residual, &ref.sparse_pre_gate, &ref.sparse_gated};
    using namespace reference_tsv;
    bool unpacked = false;
    for (std::string storage; std::getline(input, storage);) {
        std::string_view row(storage);
        const auto key = field(row);
        if (key == "cpu_repack") {
            unpacked = row == "disabled";
        } else if (key == "prompt_ids") {
            if (!ref.tokens.empty() || row.empty() || row.back() == '\t') {
                throw std::runtime_error("invalid prompt_ids row");
            }
            while (!row.empty()) {
                ref.tokens.push_back(number<std::uint32_t>(field(row)));
            }
        } else if (key == a.experts.name) {
            append_value(a.experts.values, row);
        } else if (key == b.experts.name) {
            append_value(b.experts.values, row);
        } else {
            const auto found = std::ranges::find(tensors, key, &Trace<float>::name);
            if (found != tensors.end()) {
                append_value((*found)->values, row);
            }
        }
    }
    if (input.bad() || !input.eof() || !unpacked || ref.tokens.size() != 15) {
        throw std::runtime_error("expected the 15-token serial trunk trace without CPU repacking");
    }
    for (const auto* trace : tensors) {
        trace->check_size(ref.tokens.size());
    }
    for (const auto* ids : {&a.experts, &b.experts}) {
        ids->check_size(ref.tokens.size());
        if (!std::ranges::all_of(ids->values, [](std::size_t id) { return id < 256; })) {
            throw std::runtime_error("expert ID out of range");
        }
    }
    return ref;
}

template<std::size_t Width>
std::span<const float, Width> token_input(const Trace<float>& trace, std::size_t token) {
    return std::span<const float, Width>(trace.values.data() + token * Width, Width);
}

template<typename Block, typename Attention>
bool check_isolated(const gfx900::GgufFile& weights, std::size_t layer, std::size_t tokens,
                    BlockTrace& ref, Block& block, Attention attention) {
    const gfx900::Moe moe(weights, layer);
    const auto prefix = "blk." + std::to_string(layer) + ".hc_";
    const gfx900::HyperConnection attn_hc(weights, prefix + "attn"), ffn_hc(weights, prefix + "ffn");
    const auto replay_name = std::string(ref.residual.name) + " (captured attention and MoE)";
    auto replay = ref.residual;
    replay.name = replay_name;
    std::array<float, model_width> output;
    for (std::size_t i = 0; i < tokens; ++i) {
        attention(token_input<model_width>(ref.attention_input, i), output, i);
        compare(output, ref.attention_output, i, strict);
        const auto ids = moe.step(token_input<model_width>(ref.ffn_input, i), output);
        compare(ids, ref.experts, i);
        compare(output, ref.ffn_output, i, strict);

        ResidualStreams residual;
        std::ranges::copy(token_input<residual_width>(ref.incoming, i), residual.begin());
        auto captured = residual;
        const auto am = attn_hc.mix(captured);
        compare(am.input, ref.attention_input, i, strict);
        gfx900::HyperConnection::combine(captured, token_input<model_width>(ref.attention_output, i),
                                         am.inject_logits);
        const auto fm = ffn_hc.mix(captured);
        compare(fm.input, ref.ffn_input, i, strict);
        gfx900::HyperConnection::combine(captured, token_input<model_width>(ref.ffn_output, i), fm.inject_logits);
        compare(captured, replay, i);
        block.step(residual);
        compare(residual, ref.residual, i, strict);
    }
    ref.attention_input.report();
    ref.attention_output.report();
    ref.ffn_input.report();
    ref.experts.report();
    ref.ffn_output.report();
    replay.report();
    ref.residual.report();
    std::cout << ref.residual.name << " isolated: RMS error " << ref.residual.rms_error() << '\n';
    return ref.attention_input.matched && ref.attention_output.matched && ref.ffn_input.matched &&
           ref.experts.matched && ref.ffn_output.matched && replay.matched && ref.residual.matched;
}

bool check_chain(const gfx900::GgufFile& weights, const gfx900::GgufFile& ngram,
                 std::span<const std::uint32_t> tokens, Trace<float> output, std::size_t layers,
                 double max_limit, double rms_limit) {
    gfx900::TextLayers trunk(weights, ngram, 0, layers);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        compare(trunk.step(tokens[i]), output, i, {max_limit, 0.0});
    }
    output.report();
    const auto rms = output.rms_error();
    std::cout << output.name << " chained: RMS error " << rms << ", limit " << rms_limit << '\n';
    return output.matched && rms <= rms_limit;
}

void check_native_budget(const gfx900::GgufFile& weights, const Reference& ref) {
    constexpr std::size_t budget = 2048, pool = 4;
    gfx900::SparseIndexer indexer(weights, 39, 0);
    for (std::size_t pos = 0; pos <= budget + pool; ++pos) {
        const auto in = token_input<model_width>(ref.sparse.attention_input, pos % ref.tokens.size());
        const auto selected = indexer.step(in);
        const auto count = pos + 1;
        const auto pooled = std::min(budget, count / pool * pool);
        const auto tail = count % pool;
        if (selected.size() != pooled + tail || selected.back() > pos ||
            !std::ranges::is_sorted(selected) || std::ranges::adjacent_find(selected) != selected.end()) {
            throw std::runtime_error("invalid native-budget selection at token " + std::to_string(pos));
        }
        for (std::size_t i = 0; i < pooled; i += pool) {
            if (selected[i] % pool != 0 || selected[i + pool - 1] != selected[i] + pool - 1) {
                throw std::runtime_error("incomplete ranked pool at token " + std::to_string(pos));
            }
        }
        if (tail != 0 && selected[pooled] != count - tail) {
            throw std::runtime_error("missing unpooled tail at token " + std::to_string(pos));
        }
    }
    std::cout << "layer39 indexer: native budget first excludes a pool at token 2052, keeps tail at 2053\n";
}

void check_masked_group(const gfx900::GgufFile& weights, const Reference& ref) {
    gfx900::SparseAttention attention(weights, 39);
    const auto input = token_input<model_width>(ref.sparse.attention_input, 0);
    std::array<float, model_width> output;
    std::array<float, gfx900::SparseAttention::query_width> before, after;
    for (std::size_t pos = 0; pos < 64; ++pos) {
        const std::array selected{pos};
        attention.step(input, selected, output, pos == 0 ? &before : nullptr);
    }
    // Both selected cells have identical values; the wholly masked middle group contributes nothing.
    constexpr std::array<std::size_t, 2> selected{0, 64};
    attention.step(input, selected, output, &after);
    auto expected = Trace<float>{"layer39 masked middle group", before.size(), {before.begin(), before.end()}};
    compare(after, expected, 0, strict);
    expected.report();
    if (!expected.matched) {
        throw std::runtime_error("incorrect weighted values across a masked group");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " FIRST_SHARD.gguf NGRAM_SHARD.gguf TRUNK.tsv\n";
        return EXIT_FAILURE;
    }
    try {
        auto ref = load_reference(argv[3]);
        const gfx900::GgufFile weights(argv[1]), ngram(argv[2]);
        const auto tokens = ref.tokens.size();
        // Fixture bounds for propagated rounding; isolated components keep the strict limits.
        const bool prefix = check_chain(weights, ngram, ref.tokens, ref.delta.incoming, 8, 0.0025, 0.0003);
        const bool trunk = check_chain(weights, ngram, ref.tokens, ref.sparse.residual, 40, 2.9, 0.23);

        gfx900::LinearLayer linear(weights, 8);
        gfx900::DeltaNet delta(weights, 8);
        const bool isolated_delta = check_isolated(weights, 8, tokens, ref.delta, linear,
            [&delta](auto in, auto& out, std::size_t) { delta.step(in, out); });

        gfx900::SparseLayer sparse(weights, 39, 0);
        gfx900::SparseIndexer indexer(weights, 39, 0);
        gfx900::SparseAttention attention(weights, 39);
        const auto& projection = weights.tensor("blk.39.attn_output.weight");
        auto projection_out = ref.sparse.attention_output;
        projection_out.name = "layer39_attn_out (Q4_K projection replay)";
        std::array<float, gfx900::SparseAttention::query_width> pre_gate;
        std::array<float, model_width> output;
        for (std::size_t i = 0; i < tokens; ++i) {
            gfx900::cpu_matvec(projection, token_input<gfx900::SparseAttention::query_width>(ref.sparse_gated, i),
                               output);
            compare(output, projection_out, i, strict);
        }
        projection_out.report();
        const bool isolated_sparse = check_isolated(weights, 39, tokens, ref.sparse, sparse,
            [&](auto in, auto& out, std::size_t i) {
                attention.step(in, indexer.step(in), out, &pre_gate);
                compare(pre_gate, ref.sparse_pre_gate, i, strict);
            });
        ref.sparse_pre_gate.report();

        check_native_budget(weights, ref);
        check_masked_group(weights, ref);
        return prefix && trunk && isolated_delta && isolated_sparse && projection_out.matched &&
                       ref.sparse_pre_gate.matched
                   ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
