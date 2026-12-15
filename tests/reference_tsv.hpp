#pragma once

#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace reference_tsv {

inline std::string_view field(std::string_view& line) {
    const auto tab = line.find('\t');
    const auto value = line.substr(0, tab);
    line.remove_prefix(tab == std::string_view::npos ? line.size() : tab + 1);
    return value;
}

template<typename Number>
Number number(std::string_view value) {
    Number result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::runtime_error("invalid reference value: " + std::string(value));
    }
    return result;
}

template<typename Number>
void append_value(std::vector<Number>& values, std::string_view line) {
    if (number<std::size_t>(field(line)) != values.size()) {
        throw std::runtime_error("out-of-order value in reference");
    }
    values.push_back(number<Number>(line));
}

} // namespace reference_tsv
