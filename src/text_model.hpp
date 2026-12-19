#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include "gguf.hpp"
#include "logit_head.hpp"
#include "text_layers.hpp"

namespace gfx900 {

class HipExperts;
class HipFastContext;
class HipFastState;

// Full token-ID model: the 40-block trunk plus the output head over one contiguous
// sequence. Both GGUFs must outlive it. No tokenizer, sampling or MTP.
// hip may be null (CPU) or outlive the model, as documented in HipExperts; its
// IQ3_XXS expert matrices and the Q6_K output head are registered once here and
// projected on every step.
class TextModel {
public:
    TextModel(const GgufFile& weights, const GgufFile& ngram_shard, HipExperts* hip = nullptr);
    TextModel(const GgufFile& weights, const GgufFile& ngram_shard, HipFastContext* fast);
    ~TextModel();

    // Advances one token. An empty logits span skips the projection; a nonempty
    // span must hold vocab_size values and receives the logits for that token.
    void step(std::uint32_t token, std::span<float> logits = {});

    // Prefill a text span in bounded chunks; project only the final row when requested.
    // An empty span does no work. Discard the model if cancelled.
    void prefill(std::span<const std::uint32_t> tokens, std::span<float> logits = {},
                 const std::function<bool()>& alive = {});

    // Feeds one row-major merged image (nx * ny rows of 2048 floats). A nonempty logits
    // span must hold vocab_size values and receives the logits for the last image row.
    // alive, when given, cancels the image pass and throws std::runtime_error.
    void step_image(std::span<const float> projected, std::size_t nx, std::size_t ny,
                    std::span<float> logits = {}, const std::function<bool()>& alive = {});

    std::size_t vocab_size() const noexcept {
        return vocab;
    }

    HipFastState* fast_state() noexcept {
        return fast_.get();
    }

private:
    std::optional<TextLayers> layers_;
    std::optional<LogitHead> head_;
    std::unique_ptr<HipFastState> fast_;
};

} // namespace gfx900
