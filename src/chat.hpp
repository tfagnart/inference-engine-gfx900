#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gfx900 {

class Tokenizer;
class TextModel;

// Encoded image bytes carried in an ordered prompt segment. sha256 keys the vision cache.
struct ImageRef {
    std::vector<std::uint8_t> bytes;
    std::string sha256;
    std::string mime;
};

// One ordered prompt segment: either tokens or one image (injected through step_image).
struct PromptSegment {
    std::vector<std::uint32_t> tokens;
    std::optional<ImageRef> image;

    bool is_image() const noexcept { return image.has_value(); }
};

// Resolved image tensors for a PromptSegment image, ready for TextModel::step_image.
struct ProjectedImage {
    std::vector<float> rows; // nx * ny rows of 2048 floats
    std::size_t nx = 0;
    std::size_t ny = 0;
};

// The single-turn chat profile of the GGUF's embedded Jinja template, reproduced
// literally: reasoning off, controls pushed explicitly, every literal chunk encoded.
// With an image, the image segment sits between <|vision_start|> and <|vision_end|>.
// Shared by gfx900-generate and gfx900-server.
struct ChatPrompt {
    std::vector<PromptSegment> segments;
    std::size_t text_tokens = 0;
};

ChatPrompt chat_prompt(const Tokenizer& tokenizer, std::string_view prompt, bool with_image);

// Ids of the pinned oracle end-of-generation controls; generation stops before
// emitting any of them.
std::vector<std::uint32_t> eog_ids(const Tokenizer& tokenizer);

// Greedy generation over a ChatPrompt. prefill() times the prompt pass and returns
// the first candidate; next() feeds the previous candidate and returns the next one.
// The caller stops on is_eog() or its own limit; the decode loop never runs a
// forward pass whose logits go unused.
class GreedyGenerator {
public:
    GreedyGenerator(TextModel& model, std::span<const std::uint32_t> eog);

    // Single-image profile: optional image rows step between the text segments.
    // Times prefill and returns the first candidate token. alive(), when given, is
    // checked throughout prefill so a long request can be cancelled; it throws if false.
    std::uint32_t prefill(const ChatPrompt& prompt, std::span<const float> image = {},
                          std::size_t image_nx = 0, std::size_t image_ny = 0,
                          std::function<bool()> alive = {});

    // Multi-segment profile: each image segment consumes the next resolved image.
    // Text segments step with prefill(), image segments with step_image(); logits
    // are requested only on the final segment.
    std::uint32_t prefill_resolved(const ChatPrompt& prompt,
                                   const std::vector<std::shared_ptr<const ProjectedImage>>& images,
                                   std::function<bool()> alive = {});

    // One decode step feeding the previous candidate; returns the next candidate.
    std::uint32_t next();

    // One decode step feeding an explicit token (e.g. forced </think> on budget); returns the next candidate.
    std::uint32_t step_forced(std::uint32_t token);

    bool is_eog(std::uint32_t token) const;

    std::size_t decode_steps() const noexcept {
        return decode_steps_;
    }
    double prefill_ms() const noexcept {
        return prefill_ms_;
    }
    double decode_ms() const noexcept {
        return decode_ms_;
    }

private:
    TextModel& model_;
    std::span<const std::uint32_t> eog_;
    std::vector<float> logits_;
    std::uint32_t previous_ = 0;
    std::size_t decode_steps_ = 0;
    double prefill_ms_ = 0;
    double decode_ms_ = 0;
};

} // namespace gfx900
