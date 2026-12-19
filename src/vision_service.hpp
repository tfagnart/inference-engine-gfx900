#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "chat.hpp"

namespace gfx900 {

// Server-side vision pipeline: projector GGUF, preprocessor, patch embedding and
// CPU VisionEncoder, plus a bounded in-RAM LRU cache keyed by image SHA-256.
// One instance is built once at server start; project() serializes access.
class VisionService {
public:
    explicit VisionService(const std::filesystem::path& projector_path,
                           std::size_t max_cache_entries = 32,
                           std::size_t max_cache_bytes = 64ull * 1024 * 1024);
    ~VisionService();

    VisionService(const VisionService&) = delete;
    VisionService& operator=(const VisionService&) = delete;

    // Decodes and encodes one image. Cache hits skip decoding and VisionEncoder.
    // Throws std::invalid_argument for corrupt/unsupported images or bad dimensions.
    std::shared_ptr<const ProjectedImage> project(const ImageRef& image, bool* cache_hit = nullptr);

    struct CacheStats {
        std::size_t entries = 0;
        std::size_t bytes = 0;
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t evictions = 0;
    };
    CacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
