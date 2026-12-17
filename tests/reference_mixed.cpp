#include "hip_experts.hpp"
#include "reference_tensor.hpp"
#include "reference_tsv.hpp"
#include "text_model.hpp"
#include "vision_encoder.hpp"
#include "vision_image.hpp"
#include "vision_patch.hpp"

#include <fstream>
#include <memory>
#include <optional>

namespace {

using gfx900::model_width;
using gfx900::ResidualStreams;
using reference_tsv::field;
using reference_tsv::number;
using reference_tsv::Trace;

constexpr std::size_t vocab = 248320;
constexpr std::size_t width = 80, height = 112;
constexpr std::size_t nx = 2, ny = 4;
constexpr std::size_t prefix = 5, resume = prefix + nx * ny, cells = 17;
constexpr std::uint32_t image_token = 248056;

struct Reference {
    std::array<std::optional<std::uint32_t>, cells> tokens;
    std::array<gfx900::NgramRows, cells> ple{};
    Trace<float> projected{"image", model_width, {}};
    Trace<float> early{"residual3", ResidualStreams{}.size(), {}};
    Trace<float> logits{"logit", vocab, {}};
    std::size_t greedy = vocab;
};

Reference load(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open mixed fixture");
    Reference ref;
    std::size_t ple_count = 0, budget = 0;
    for (std::string storage; std::getline(input, storage);) {
        std::string_view row(storage);
        const auto key = field(row);
        if (key == "budget") {
            budget = number<std::size_t>(row);
        } else if (key == "token") {
            const auto cell = number<std::size_t>(field(row));
            const auto token = number<std::uint32_t>(row);
            if (ref.tokens.at(cell) || token >= vocab) throw std::runtime_error("invalid text token");
            ref.tokens[cell] = token;
        } else if (key == "ple") {
            if (number<std::size_t>(field(row)) != ple_count) throw std::runtime_error("unordered PLE rows");
            for (auto& id : ref.ple.at(ple_count++)) id = number<std::uint32_t>(field(row));
            if (!row.empty()) throw std::runtime_error("extra PLE IDs");
        } else if (key == "image" || key == "residual3") {
            auto& trace = key == "image" ? ref.projected : ref.early;
            const auto start = key == "image" ? prefix : 0;
            if (number<std::size_t>(field(row)) != start + trace.values.size() / trace.width) {
                throw std::runtime_error("unordered mixed fixture rows");
            }
            for (std::size_t j = 0; j < trace.width; ++j) trace.values.push_back(number<float>(field(row)));
            if (!row.empty()) throw std::runtime_error("extra mixed fixture values");
        } else if (key == "logit") {
            reference_tsv::append_value(ref.logits.values, row);
        } else if (key == "greedy") {
            ref.greedy = number<std::size_t>(row);
        }
    }
    if (input.bad() || budget != 2048 || ple_count != cells || ref.greedy >= vocab) {
        throw std::runtime_error("expected native-budget 17-cell mixed fixture");
    }
    for (std::size_t cell = 0; cell < cells; ++cell) {
        if (ref.tokens[cell].has_value() != (cell < prefix || cell >= resume)) {
            throw std::runtime_error("unexpected mixed fixture text cells");
        }
    }
    ref.projected.check_size(nx * ny);
    ref.early.check_size(cells);
    ref.logits.check_size(1);
    return ref;
}

void check_ple(const gfx900::GgufFile& weights, const gfx900::GgufFile& shard, const Reference& ref) {
    const gfx900::Ngram ngram(weights, shard);
    std::array<std::uint32_t, 2> previous{};
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const auto token = ref.tokens[cell].value_or(image_token);
        if (ngram.rows(token, std::span(previous).last(std::min(cell, previous.size()))) != ref.ple[cell]) {
            throw std::runtime_error("PLE row mismatch at cell " + std::to_string(cell));
        }
        previous = {previous[1], token};
    }
    std::cout << cells * gfx900::NgramRows{}.size() << " exact PLE row IDs\n";
}

std::vector<float> project(const gfx900::GgufFile& weights, const Reference& ref, bool use_hip) {
    std::vector<std::uint8_t> rgb(width * height * 3);
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = (i * 37 + i / 7) % 256;
    const gfx900::VisionPreprocessor processor(weights);
    const auto image = processor.prepare(rgb, width, height);
    if (image.width != nx * 32 || image.height != ny * 32) {
        throw std::runtime_error("unexpected merged image dimensions");
    }
    const gfx900::VisionPatch patches(weights);
    auto positioned = patches.project(image);
    patches.add_positions(positioned, nx * 2, ny * 2);
    // With --hip the Q8_0 projections must stay bit-exact; a BF16 projector
    // keeps every projection on CPU.
    const gfx900::VisionEncoder encoder(weights, use_hip);
    auto projected = encoder.project(encoder.encode(positioned, nx * 2, ny * 2));
    if (projected != ref.projected.values) throw std::runtime_error("projected RGB rows differ from the oracle");
    std::cout << projected.size() << " exact projected RGB values\n";
    return projected;
}

bool check_trunk(const gfx900::GgufFile& weights, const gfx900::GgufFile& shard, Reference& ref,
                 std::span<const float> projected) {
    gfx900::TextLayers layers(weights, shard, 0, 4);
    constexpr reference_tsv::Tolerance strict{5e-6, 2e-6};
    constexpr reference_tsv::Tolerance chained{6e-3, 0.0};
    const auto check_prefill = [&](std::size_t first, std::size_t last, reference_tsv::Tolerance tolerance) {
        std::vector<std::uint32_t> tokens;
        for (auto i = first; i < last; ++i) tokens.push_back(*ref.tokens[i]);
        std::vector<ResidualStreams> rows(tokens.size());
        layers.prefill(tokens, rows);
        for (std::size_t i = 0; i < rows.size(); ++i) reference_tsv::compare(rows[i], ref.early, first + i, tolerance);
    };
    check_prefill(0, prefix, strict);
    reference_tsv::compare(layers.step_image(projected, nx, ny), ref.early, resume - 1, chained);
    check_prefill(resume, cells - 1, chained);
    reference_tsv::compare(layers.step(*ref.tokens.back()), ref.early, cells - 1, chained);
    ref.early.report();
    const auto checked_values = (prefix + 1 + cells - resume) * ref.early.width;
    const auto rms = std::sqrt(ref.early.squared_error / checked_values);
    std::cout << ref.early.name << ": RMS error " << rms << '\n';
    return ref.early.matched && rms <= 4e-4;
}

bool check_logits(const gfx900::GgufFile& weights, const gfx900::GgufFile& shard, Reference& ref,
                  std::span<const float> projected, gfx900::HipExperts* hip) {
    gfx900::TextModel model(weights, shard, hip);
    auto scores = std::make_unique<std::array<float, vocab>>();
    for (std::size_t i = 0; i < prefix; ++i) model.step(*ref.tokens[i]);
    try {
        std::array<float, 1> invalid_logits{};
        model.step_image(projected, nx, ny, invalid_logits);
        throw std::runtime_error("accepted a logit buffer of the wrong size");
    } catch (const std::invalid_argument&) {
        // The valid call below uses the same prefix state.
    }
    try {
        model.step_image(projected.first(projected.size() - 1), nx, ny);
        throw std::runtime_error("accepted a truncated image");
    } catch (const std::invalid_argument&) {
    }
    auto invalid_image = std::vector<float>(projected.begin(), projected.end());
    invalid_image.back() = std::numeric_limits<float>::quiet_NaN();
    try {
        model.step_image(invalid_image, nx, ny);
        throw std::runtime_error("accepted a non-finite image row");
    } catch (const std::invalid_argument&) {
    }
    scores->fill(std::numeric_limits<float>::quiet_NaN());
    model.step_image(projected, nx, ny, *scores);
    if (!std::ranges::all_of(*scores, [](float score) { return std::isfinite(score); })) {
        throw std::runtime_error("invalid logits on the last image row");
    }
    for (std::size_t i = resume; i + 1 < cells; ++i) model.step(*ref.tokens[i]);
    model.step(*ref.tokens.back(), *scores);
    constexpr reference_tsv::Tolerance chained{3.3, 0.0};
    reference_tsv::compare(*scores, ref.logits, 0, chained);
    ref.logits.report();
    const auto rms = ref.logits.rms_error();
    std::cout << ref.logits.name << ": RMS error " << rms << '\n';
    const auto best = std::ranges::max_element(*scores);
    const auto greedy = static_cast<std::size_t>(best - scores->begin());
    std::cout << "greedy " << greedy << " (reference " << ref.greedy << ")\n";
    return ref.logits.matched && rms <= 0.61 && greedy == ref.greedy;
}

} // namespace

int main(int argc, char** argv) try {
    const bool use_hip = argc == 6 && std::string_view(argv[5]) == "--hip";
    if (argc != 5 && !use_hip) {
        std::cerr << "usage: gfx900-check-mixed FIRST_SHARD.gguf NGRAM_SHARD.gguf PROJECTOR.gguf NATIVE.tsv [--hip]\n";
        return 2;
    }
    auto ref = load(argv[4]);
    const gfx900::GgufFile weights(argv[1]), shard(argv[2]), projector(argv[3]);
    check_ple(weights, shard, ref);
    const auto projected = project(projector, ref, use_hip);
    const bool trunk = check_trunk(weights, shard, ref, projected);
    auto hip = use_hip ? std::make_unique<gfx900::HipExperts>() : nullptr;
    const bool logits = check_logits(weights, shard, ref, projected, hip.get());
    return trunk && logits ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
