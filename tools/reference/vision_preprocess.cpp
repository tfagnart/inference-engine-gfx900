#include "mtmd-image.h"
#include "vision_image.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

bool check(const gfx900::VisionPreprocessor& engine, const mtmd_image_preprocessor_qwen3vl& oracle,
           mtmd_image_size size) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(size.width) * size.height * 3);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<std::uint8_t>((i * 37 + i / 7) % 256);
    }

    mtmd_image_u8 input;
    input.set_size(size, false);
    input.cpy_buf(rgb);
    const auto expected = oracle.preprocess(input);
    if (expected.entries.size() != 1) {
        throw std::runtime_error("expected one reference image");
    }
    const auto& image = expected.entries.front();
    const auto actual = engine.prepare(rgb, size.width, size.height);
    const bool match = actual.width == static_cast<std::size_t>(image.nx()) &&
                       actual.height == static_cast<std::size_t>(image.ny()) &&
                       std::ranges::equal(actual.rgb, image.get_ro_buf());
    std::cout << size.width << 'x' << size.height << " -> " << actual.width << 'x' << actual.height << ": "
              << (match ? "exact" : "mismatch") << '\n';
    return match;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " MMPROJ.gguf\n";
        return EXIT_FAILURE;
    }
    try {
        const gfx900::GgufFile weights(argv[1]);
        const gfx900::VisionPreprocessor engine(weights);
        mtmd_hparams parameters;
        parameters.patch_size = 16;
        parameters.n_merge = 2;
        parameters.image_resize_algo = RESIZE_ALGO_BICUBIC;
        parameters.image_resize_pad = PAD_NONE;
        parameters.image_round_half_even = true;
        parameters.set_limit_image_tokens(8, 4096);
        parameters.set_default_max_tokens(46 * 46);
        std::ranges::fill(parameters.image_mean, 0.5f);
        std::ranges::fill(parameters.image_std, 0.5f);
        const mtmd_image_preprocessor_qwen3vl oracle(parameters);

        bool matched = true;
        constexpr std::array sizes{mtmd_image_size{1, 1}, mtmd_image_size{96, 96}, mtmd_image_size{80, 112},
                                   mtmd_image_size{41, 37}, mtmd_image_size{452, 137},
                                   mtmd_image_size{1593, 1499}};
        for (const auto size : sizes) {
            matched = check(engine, oracle, size) && matched;
        }
        const auto rejects = [&engine](std::size_t width, std::size_t height) {
            try {
                const std::array<std::uint8_t, 4> invalid{};
                engine.prepare(invalid, width, height);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        const bool rejected = rejects(2, 1) && rejects(0, 1) &&
                              rejects(std::numeric_limits<std::size_t>::max(), 2);
        if (!rejected) {
            std::cerr << "accepted invalid RGB input\n";
        }
        return matched && rejected ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
