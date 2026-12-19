#include "vision_service.hpp"

#include "gguf.hpp"
#include "vision_decode.hpp"
#include "vision_encoder.hpp"
#include "vision_image.hpp"
#include "vision_patch.hpp"

#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gfx900 {

struct VisionService::Impl {
    std::unique_ptr<GgufFile> projector;
    std::unique_ptr<VisionPreprocessor> preprocessor;
    std::unique_ptr<VisionPatch> patch;
    std::unique_ptr<VisionEncoder> encoder;

    mutable std::mutex mutex;
    std::size_t max_entries = 32;
    std::size_t max_bytes = 64ull * 1024 * 1024;
    struct Entry {
        std::shared_ptr<const ProjectedImage> image;
        std::size_t bytes = 0;
    };
    std::list<std::string> lru; // most recent at front
    std::unordered_map<std::string, std::pair<std::list<std::string>::iterator, Entry>> cache;
    std::size_t cache_bytes = 0;
    CacheStats stats;
};

VisionService::VisionService(const std::filesystem::path& projector_path, std::size_t max_cache_entries,
                             std::size_t max_cache_bytes)
    : impl_(std::make_unique<Impl>()) {
    impl_->max_entries = max_cache_entries == 0 ? 1 : max_cache_entries;
    impl_->max_bytes = max_cache_bytes;
    impl_->projector = std::make_unique<GgufFile>(projector_path);
    impl_->preprocessor = std::make_unique<VisionPreprocessor>(*impl_->projector);
    impl_->patch = std::make_unique<VisionPatch>(*impl_->projector);
    // CPU encoder: keeps the resident text experts' VRAM untouched.
    impl_->encoder = std::make_unique<VisionEncoder>(*impl_->projector, false);
}

VisionService::~VisionService() = default;

std::shared_ptr<const ProjectedImage> VisionService::project(const ImageRef& image, bool* cache_hit) {
    if (cache_hit) *cache_hit = false;
    std::lock_guard<std::mutex> lock(impl_->mutex);

    if (!image.sha256.empty()) {
        const auto it = impl_->cache.find(image.sha256);
        if (it != impl_->cache.end()) {
            impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second.first);
            ++impl_->stats.hits;
            if (cache_hit) *cache_hit = true;
            return it->second.second.image;
        }
    }
    ++impl_->stats.misses;

    const DecodedImage decoded = decode_image(image.bytes);
    const VisionImage prepared =
        impl_->preprocessor->prepare(decoded.rgb, static_cast<std::size_t>(decoded.width),
                                     static_cast<std::size_t>(decoded.height));
    const std::size_t nx = prepared.width / 32;
    const std::size_t ny = prepared.height / 32;
    auto positioned = impl_->patch->project(prepared);
    impl_->patch->add_positions(positioned, nx * 2, ny * 2);
    const auto encoded = impl_->encoder->encode(positioned, nx * 2, ny * 2);
    auto projected = std::make_shared<ProjectedImage>();
    projected->rows = impl_->encoder->project(encoded);
    projected->nx = nx;
    projected->ny = ny;
    const std::size_t bytes = projected->rows.size() * sizeof(float);

    if (image.sha256.empty()) return projected;

    impl_->lru.push_front(image.sha256);
    const auto list_it = impl_->lru.begin();
    impl_->cache.emplace(image.sha256, std::make_pair(list_it, Impl::Entry{projected, bytes}));
    impl_->cache_bytes += bytes;
    while (!impl_->cache.empty() &&
           (impl_->cache.size() > impl_->max_entries ||
            (impl_->cache_bytes > impl_->max_bytes && impl_->cache.size() > 1))) {
        auto& victim_key = impl_->lru.back();
        auto victim = impl_->cache.find(victim_key);
        if (victim != impl_->cache.end()) {
            impl_->cache_bytes -= victim->second.second.bytes;
            impl_->cache.erase(victim);
        }
        impl_->lru.pop_back();
        ++impl_->stats.evictions;
    }
    return projected;
}

VisionService::CacheStats VisionService::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s = impl_->stats;
    s.entries = impl_->cache.size();
    s.bytes = impl_->cache_bytes;
    return s;
}

} // namespace gfx900
