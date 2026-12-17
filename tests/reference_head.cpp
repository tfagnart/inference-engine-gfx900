#include "hip_experts.hpp"
#include "logit_head.hpp"
#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "text_model.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>

namespace {

using gfx900::model_width;
using gfx900::ResidualStreams;
using reference_tsv::Trace;
using reference_tsv::append_value;
using reference_tsv::compare;
using reference_tsv::field;
using reference_tsv::number;

constexpr std::size_t vocab = 248320;
constexpr std::array<std::uint32_t, 5> prompt{760, 6511, 314, 9338, 369};
constexpr reference_tsv::Tolerance strict{5e-6, 2e-6};
// Fixture bounds for propagated rounding; both CPU oracle variants agree on the greedy IDs.
constexpr reference_tsv::Tolerance chained{0.95, 0.0};
constexpr double chained_rms_limit = 0.17;

struct Reference {
    std::vector<std::uint32_t> tokens;
    Trace<float> residual{"head_residual", model_width * gfx900::residual_count, {}};
    Trace<float> mixed{"head_mixed", model_width, {}};
    Trace<float> logits{"logit", vocab, {}};
    std::vector<std::uint32_t> greedy;
    std::vector<float> scores;
    std::vector<float> margins;
};

Reference load_reference(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open output-head reference: " + std::string(path));
    }
    Reference ref;
    const std::array tensors{&ref.residual, &ref.mixed, &ref.logits};
    for (std::string storage; std::getline(input, storage);) {
        std::string_view row(storage);
        const auto key = field(row);
        if (key == "prompt_ids") {
            if (!ref.tokens.empty() || row.empty() || row.back() == '\t') {
                throw std::runtime_error("invalid prompt_ids row");
            }
            while (!row.empty()) {
                const auto token = number<std::uint32_t>(field(row));
                if (token >= vocab) {
                    throw std::runtime_error("prompt token outside the vocabulary");
                }
                ref.tokens.push_back(token);
            }
        } else if (key == "greedy") {
            const auto step = number<std::size_t>(field(row));
            const auto token = number<std::uint32_t>(field(row));
            const auto score = number<float>(row);
            if (step != ref.greedy.size() + 1 || token >= vocab || !std::isfinite(score)) {
                throw std::runtime_error("invalid greedy reference row");
            }
            ref.greedy.push_back(token);
            ref.scores.push_back(score);
        } else if (key == "greedy_margin") {
            const auto step = number<std::size_t>(field(row));
            const auto margin = number<float>(row);
            if (step != ref.margins.size() + 1 || !std::isfinite(margin) || margin < 0) {
                throw std::runtime_error("invalid greedy margin row");
            }
            ref.margins.push_back(margin);
        } else {
            const auto found = std::ranges::find(tensors, key, &Trace<float>::name);
            if (found != tensors.end()) {
                append_value((*found)->values, row);
            }
        }
    }
    if (input.bad() || !input.eof() || !std::ranges::equal(ref.tokens, prompt) ||
        ref.greedy.size() != 32 || ref.margins.size() != ref.greedy.size()) {
        throw std::runtime_error("expected the five-token reference prompt and 32 greedy steps");
    }
    for (const auto* trace : tensors) {
        trace->check_size(1);
    }
    return ref;
}

bool check_isolated(const gfx900::GgufFile& weights, Reference& ref, std::array<float, vocab>& scores,
                    gfx900::HipExperts* hip) {
    const gfx900::LogitHead head(weights);
    ResidualStreams residual;
    std::ranges::copy(ref.residual.values, residual.begin());
    const auto mixed = head.mix(residual);
    compare(mixed, ref.mixed, 0, strict);
    const auto oracle_mixed = std::span<const float, model_width>(ref.mixed.values.data(), model_width);
    auto projection = ref.logits;
    projection.name = "logit (Q6_K projection replay)";
    head.project(oracle_mixed, scores);
    compare(scores, projection, 0, strict);
    if (hip) {
        const gfx900::LogitHead gpu_head(weights, hip);
        std::vector<float> gpu_scores(vocab);
        gpu_head.project(oracle_mixed, gpu_scores);
        if (std::memcmp(scores.data(), gpu_scores.data(), vocab * sizeof(float)) != 0) {
            throw std::runtime_error("HIP projection differs from CPU on the pinned head activation");
        }
    }
    auto isolated = ref.logits;
    isolated.name = "logit (isolated head)";
    head.project(mixed, scores);
    compare(scores, isolated, 0, strict);
    ref.mixed.report();
    projection.report();
    isolated.report();
    return ref.mixed.matched && projection.matched && isolated.matched;
}

bool check_generation(const gfx900::GgufFile& weights, const gfx900::GgufFile& ngram,
                      Reference& ref, std::array<float, vocab>& scores, gfx900::HipExperts* hip) {
    gfx900::TextModel model(weights, ngram, hip);
    std::array<float, 1> too_short;
    bool invalid_size = false;
    try {
        model.step(ref.tokens.front(), too_short);
    } catch (const std::invalid_argument&) {
        invalid_size = true;
    }
    if (!invalid_size) {
        throw std::runtime_error("accepted a logit buffer of the wrong size");
    }
    for (const auto token : std::span(ref.tokens).first(ref.tokens.size() - 1)) {
        model.step(token);
    }
    model.step(ref.tokens.back(), scores);
    compare(scores, ref.logits, 0, chained);
    ref.logits.report();
    const auto rms = ref.logits.rms_error();
    std::cout << ref.logits.name << ": RMS error " << rms << ", limit " << chained_rms_limit << '\n';
    for (std::size_t i = 0; i < ref.greedy.size(); ++i) {
        if (!std::ranges::all_of(scores, [](float score) { return std::isfinite(score); })) {
            throw std::runtime_error("non-finite output logit");
        }
        const auto best = std::ranges::max_element(scores);
        const auto token = static_cast<std::uint32_t>(best - scores.begin());
        std::cout << "greedy " << i + 1 << ": " << token << ", score error "
                  << std::abs(*best - ref.scores[i]) << '\n';
        if (token != ref.greedy[i]) {
            std::cerr << "expected greedy token " << ref.greedy[i] << " (reference margin "
                      << ref.margins[i] << ", engine margin over reference choice "
                      << *best - scores[ref.greedy[i]] << ")\n";
            return false;
        }
        if (i + 1 < ref.greedy.size()) {
            model.step(token, scores);
        }
    }
    return ref.logits.matched && rms <= chained_rms_limit;
}

} // namespace

int main(int argc, char** argv) {
    const bool use_hip = argc == 5 && std::string_view(argv[4]) == "--hip";
    if (argc != 4 && !use_hip) {
        std::cerr << "Usage: " << argv[0] << " FIRST_SHARD.gguf NGRAM_SHARD.gguf HEAD.tsv [--hip]\n";
        return EXIT_FAILURE;
    }
    try {
        auto ref = load_reference(argv[3]);
        const gfx900::GgufFile weights(argv[1]), ngram(argv[2]);
        auto scores = std::make_unique<std::array<float, vocab>>();
        auto hip = use_hip ? std::make_unique<gfx900::HipExperts>() : nullptr;
        const bool isolated = check_isolated(weights, ref, *scores, hip.get());
        const bool generated = check_generation(weights, ngram, ref, *scores, hip.get());
        return isolated && generated ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
