#include "layer0.hpp"
#include "reference_tsv.hpp"
#include "token_embedding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <type_traits>

namespace {

using gfx900::model_width;
using reference_tsv::append_value;
using reference_tsv::field;
using reference_tsv::number;

constexpr std::size_t prompt_size = 5;
constexpr std::size_t expert_count = 256;
constexpr double abs_tolerance = 5e-6;
constexpr double rel_tolerance = 2e-6;

template<typename Number>
struct Trace {
    std::string_view name;
    std::size_t width;
    std::vector<Number> values;
    double max_error = 0.0;
    bool matched = true;

    void check_size() const {
        if (values.size() != prompt_size * width) {
            throw std::runtime_error(std::string(name) + ": expected "
                                     + std::to_string(prompt_size * width) + " values, got "
                                     + std::to_string(values.size()));
        }
    }

    void report() const {
        std::cout << name << ": max abs error " << max_error << '\n';
    }
};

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
        trace->check_size();
        if (!std::ranges::all_of(trace->values, [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error(std::string(trace->name) + ": non-finite reference value");
        }
    }
    reference.experts.check_size();
    if (!std::ranges::all_of(reference.experts.values, [](std::size_t id) { return id < expert_count; })) {
        throw std::runtime_error("ffn_experts: expert ID out of range");
    }
    return reference;
}

std::span<const float, model_width> token_input(const Trace<float>& trace, std::size_t token) {
    return std::span(trace.values).subspan(token * model_width).first<model_width>();
}

template<typename Number, std::size_t Width>
void compare(const std::array<Number, Width>& actual, Trace<Number>& trace, std::size_t token) {
    for (std::size_t i = 0; i < Width; ++i) {
        const auto expected = trace.values[token * Width + i];
        const double error = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected));
        const double limit = std::is_floating_point_v<Number>
            ? abs_tolerance + rel_tolerance * std::abs(static_cast<double>(expected)) : 0.0;
        const bool finite = std::isfinite(error);
        trace.max_error = std::max(trace.max_error, finite ? error : std::numeric_limits<double>::infinity());
        if (trace.matched && (!finite || error > limit)) {
            std::cerr << std::setprecision(std::numeric_limits<float>::max_digits10)
                      << trace.name << " token " << token << ", index " << i << ": expected "
                      << expected << ", got " << actual[i] << ", abs error " << error
                      << ", limit " << limit << '\n';
            trace.matched = false;
        }
    }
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
            compare(output, reference.attn_output, i);
            const auto ids = moe.step(token_input(reference.ffn_input, i), output);
            compare(ids, reference.experts, i);
            compare(output, reference.ffn_output, i);
        }

        const gfx900::TokenEmbedding embedding(weights);
        gfx900::Layer0 layer(weights);
        for (std::size_t i = 0; i < reference.tokens.size(); ++i) {
            embedding.read(reference.tokens[i], output);
            compare(layer.step(output), reference.last, i);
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
