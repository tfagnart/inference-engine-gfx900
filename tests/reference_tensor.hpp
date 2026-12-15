#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace reference_tsv {

template<typename Number>
struct Trace {
    std::string_view name;
    std::size_t width;
    std::vector<Number> values;
    double max_error = 0.0;
    double squared_error = 0.0;
    bool matched = true;

    void check_size(std::size_t tokens) const {
        if (values.size() != tokens * width) {
            throw std::runtime_error(std::string(name) + ": expected "
                                     + std::to_string(tokens * width) + " values, got "
                                     + std::to_string(values.size()));
        }
        if constexpr (std::is_floating_point_v<Number>) {
            if (!std::ranges::all_of(values, [](Number value) { return std::isfinite(value); })) {
                throw std::runtime_error(std::string(name) + ": non-finite reference value");
            }
        }
    }

    void report() const {
        std::cout << name << ": max abs error " << max_error << '\n';
    }

    double rms_error() const {
        return std::sqrt(squared_error / values.size());
    }
};

struct Tolerance {
    double absolute;
    double relative;
};

template<typename Number, std::size_t Width>
void compare(const std::array<Number, Width>& actual, Trace<Number>& trace, std::size_t token,
             Tolerance tolerance = {}) {
    for (std::size_t i = 0; i < Width; ++i) {
        const auto expected = trace.values[token * Width + i];
        const double error = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected));
        const double limit = tolerance.absolute + tolerance.relative * std::abs(static_cast<double>(expected));
        const bool finite = std::isfinite(error);
        trace.max_error = std::max(trace.max_error, finite ? error : std::numeric_limits<double>::infinity());
        trace.squared_error += error * error;
        if (trace.matched && (!finite || error > limit)) {
            std::cerr << std::setprecision(std::numeric_limits<float>::max_digits10)
                      << trace.name << " token " << token << ", index " << i << ": expected "
                      << expected << ", got " << actual[i] << ", abs error " << error
                      << ", limit " << limit << '\n';
            trace.matched = false;
        }
    }
}

} // namespace reference_tsv
