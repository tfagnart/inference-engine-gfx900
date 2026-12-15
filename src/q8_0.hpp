#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace gfx900::q8_0 {

inline constexpr std::uint32_t type = 8;
inline constexpr std::size_t elements = 32;
inline constexpr std::size_t block_bytes = 34;

inline float scale(const std::byte* block) {
    const std::uint16_t bits = std::to_integer<std::uint16_t>(block[0])
                               | (std::to_integer<std::uint16_t>(block[1]) << 8);
    return static_cast<float>(std::bit_cast<_Float16>(bits));
}

inline std::int8_t value(const std::byte* block, std::size_t i) {
    return std::to_integer<std::int8_t>(block[2 + i]);
}

} // namespace gfx900::q8_0
