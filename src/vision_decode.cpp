#include "vision_decode.hpp"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_MAX_DIMENSIONS 8192
#include <stb_image.h>

#ifdef GFX900_WEBP
#include <webp/decode.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace gfx900 {
namespace {

std::string lowercase(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

int base64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool is_webp(std::span<const std::uint8_t> bytes) {
    return bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
           std::memcmp(bytes.data() + 8, "WEBP", 4) == 0;
}

constexpr std::array<std::uint32_t, 64> sha256_k = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

std::uint32_t rotr(std::uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

} // namespace

std::vector<std::uint8_t> base64_decode(std::string_view input) {
    std::string clean;
    clean.reserve(input.size());
    for (const char c : input) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        clean.push_back(c);
    }
    if (clean.empty()) throw std::invalid_argument("image base64 payload is empty");
    if (clean.size() % 4 != 0) throw std::invalid_argument("image base64 payload has invalid length");

    std::vector<std::uint8_t> out;
    out.reserve(clean.size() / 4 * 3);
    for (std::size_t i = 0; i < clean.size(); i += 4) {
        const char c0 = clean[i], c1 = clean[i + 1], c2 = clean[i + 2], c3 = clean[i + 3];
        const int a = base64_value(c0), b = base64_value(c1);
        if (a < 0 || b < 0) throw std::invalid_argument("image base64 payload contains invalid characters");
        const bool pad2 = c2 == '=', pad3 = c3 == '=';
        if (pad2 && !pad3) throw std::invalid_argument("image base64 payload has invalid padding");
        if ((pad2 || pad3) && i + 4 != clean.size()) {
            throw std::invalid_argument("image base64 payload has padding before the end");
        }
        if (pad3) {
            if (b & 0x0f) throw std::invalid_argument("image base64 payload has non-zero padding bits");
            out.push_back(static_cast<std::uint8_t>((a << 2) | (b >> 4)));
        } else {
            const int c = base64_value(c2);
            if (c < 0) throw std::invalid_argument("image base64 payload contains invalid characters");
            out.push_back(static_cast<std::uint8_t>((a << 2) | (b >> 4)));
            if (pad2) {
                if (c & 0x03) throw std::invalid_argument("image base64 payload has non-zero padding bits");
                out.push_back(static_cast<std::uint8_t>(((b & 0x0f) << 4) | (c >> 2)));
            } else {
                const int d = base64_value(c3);
                if (d < 0) throw std::invalid_argument("image base64 payload contains invalid characters");
                out.push_back(static_cast<std::uint8_t>(((b & 0x0f) << 4) | (c >> 2)));
                out.push_back(static_cast<std::uint8_t>(((c & 0x03) << 6) | d));
            }
        }
        if (out.size() > kMaxImageBytes) throw std::invalid_argument("image exceeds the 16 MiB limit");
    }
    return out;
}

ParsedDataUri parse_image_data_uri(std::string_view url) {
    if (url.starts_with("http://") || url.starts_with("https://")) {
        throw std::invalid_argument("remote image URLs are disabled; use a data:image/...;base64 URI");
    }
    const std::string lower = lowercase(url.substr(0, std::min<std::size_t>(url.size(), 5)));
    if (lower != "data:") throw std::invalid_argument("image URL must be a data:image/...;base64 URI");

    const std::size_t comma = url.find(',');
    if (comma == std::string_view::npos) throw std::invalid_argument("image data URI lacks a base64 payload");
    const std::string_view header = url.substr(5, comma - 5);

    const std::size_t semi = header.find(';');
    const std::string media = lowercase(header.substr(0, semi == std::string_view::npos ? header.size() : semi));
    if (!media.starts_with("image/")) throw std::invalid_argument("data URI is not an image: " + std::string(media));
    const std::string subtype = media.substr(6);
    std::string canonical;
    if (subtype == "png") canonical = "image/png";
    else if (subtype == "jpeg" || subtype == "jpg") canonical = "image/jpeg";
    else if (subtype == "gif") canonical = "image/gif";
    else if (subtype == "bmp") canonical = "image/bmp";
    else if (subtype == "webp") canonical = "image/webp";
    else throw std::invalid_argument("unsupported image media type: " + media);

    bool is_base64 = false;
    if (semi != std::string_view::npos) {
        std::size_t pos = semi + 1;
        while (pos <= header.size()) {
            const std::size_t next = header.find(';', pos);
            const std::string_view param =
                header.substr(pos, next == std::string_view::npos ? std::string_view::npos : next - pos);
            const std::size_t eq = param.find('=');
            const std::string key = lowercase(param.substr(0, eq == std::string_view::npos ? param.size() : eq));
            if (key == "base64") is_base64 = true;
            if (next == std::string_view::npos) break;
            pos = next + 1;
        }
    }
    if (!is_base64) throw std::invalid_argument("image data URI must use base64 encoding");

    ParsedDataUri parsed;
    parsed.mime = canonical;
    parsed.bytes = base64_decode(url.substr(comma + 1));
    return parsed;
}

DecodedImage decode_image(std::span<const std::uint8_t> bytes) {
    if (bytes.empty()) throw std::invalid_argument("image data is empty");
    if (bytes.size() > kMaxImageBytes) throw std::invalid_argument("image exceeds the 16 MiB limit");
    if (bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("image buffer is too large");
    }

    DecodedImage result;
    if (is_webp(bytes)) {
#ifdef GFX900_WEBP
        WebPBitstreamFeatures features{};
        if (WebPGetFeatures(bytes.data(), bytes.size(), &features) != VP8_STATUS_OK) {
            throw std::invalid_argument("invalid or corrupted WebP image");
        }
        if (features.width <= 0 || features.height <= 0 || features.has_animation) {
            throw std::invalid_argument("unsupported or corrupted WebP image");
        }
        if (static_cast<std::size_t>(features.width) > kMaxImageDimension ||
            static_cast<std::size_t>(features.height) > kMaxImageDimension) {
            throw std::invalid_argument("image dimensions exceed 8192 pixels");
        }
        int width = 0, height = 0;
        std::uint8_t* decoded = WebPDecodeRGB(bytes.data(), bytes.size(), &width, &height);
        if (!decoded) throw std::invalid_argument("invalid or corrupted WebP image");
        const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
        result.width = width;
        result.height = height;
        result.rgb.assign(decoded, decoded + count);
        WebPFree(decoded);
        return result;
#else
        throw std::invalid_argument("WebP images are not supported in this build");
#endif
    }

    int width = 0, height = 0, channels = 0;
    unsigned char* decoded = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height,
                                                   &channels, 3);
    if (!decoded) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("invalid, corrupted or unsupported image: ") +
                                    (reason ? reason : "decode failed"));
    }
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> guard(decoded, stbi_image_free);
    if (width <= 0 || height <= 0 || static_cast<std::size_t>(width) > kMaxImageDimension ||
        static_cast<std::size_t>(height) > kMaxImageDimension) {
        throw std::invalid_argument("image dimensions exceed 8192 pixels");
    }
    result.width = width;
    result.height = height;
    const auto count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
    result.rgb.assign(decoded, decoded + count);
    return result;
}

std::string sha256_hex(std::span<const std::uint8_t> bytes) {
    std::array<std::uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const std::uint64_t bit_len = static_cast<std::uint64_t>(bytes.size()) * 8;
    std::vector<std::uint8_t> padded(bytes.begin(), bytes.end());
    padded.push_back(0x80);
    while (padded.size() % 64 != 56) padded.push_back(0);
    for (int i = 7; i >= 0; --i) padded.push_back(static_cast<std::uint8_t>((bit_len >> (i * 8)) & 0xff));

    std::array<std::uint32_t, 64> w{};
    for (std::size_t off = 0; off < padded.size(); off += 64) {
        for (int i = 0; i < 16; ++i) {
            const std::uint8_t* p = padded.data() + off + i * 4;
            w[i] = (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
                   (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ (~e & g);
            const std::uint32_t t1 = hh + s1 + ch + sha256_k[i] + w[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    static constexpr char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<std::size_t>(i * 8 + j)] = hex[(h[i] >> (28 - j * 4)) & 0xf];
        }
    }
    return out;
}

} // namespace gfx900
