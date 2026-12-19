#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gfx900 {

// Hard limits shared by the OpenAI parser and the vision service.
constexpr std::size_t kMaxImageBytes = 16 * 1024 * 1024; // decoded binary payload per image
constexpr std::size_t kMaxImageDimension = 8192;         // max width or height in pixels
constexpr std::size_t kMaxImagesPerRequest = 16;

struct ParsedDataUri {
    std::string mime; // canonical: image/png, image/jpeg, image/gif, image/bmp, image/webp
    std::vector<std::uint8_t> bytes;
};

struct DecodedImage {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb; // width * height * 3, row-major RGB8
};

// Strict base64 decoder: rejects invalid characters, bad padding and non-zero pad bits.
// ASCII whitespace (space, tab, CR, LF) inside the payload is ignored.
std::vector<std::uint8_t> base64_decode(std::string_view input);

// Parses data:image/<mime>;base64,... and rejects http(s) URLs, other schemes,
// unsupported media types and invalid base64. Throws std::invalid_argument.
ParsedDataUri parse_image_data_uri(std::string_view url);

// Decodes PNG, JPEG, GIF, BMP (stb_image) and WebP (libwebp when built with GFX900_WEBP).
// Enforces kMaxImageBytes / kMaxImageDimension and throws std::invalid_argument on
// unsupported, truncated or corrupted input.
DecodedImage decode_image(std::span<const std::uint8_t> bytes);

std::string sha256_hex(std::span<const std::uint8_t> bytes);

} // namespace gfx900
