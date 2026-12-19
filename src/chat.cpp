#include "chat.hpp"

#include "text_model.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <string_view>

namespace gfx900 {
namespace {

// Pinned oracle end-of-generation controls: generation stops before emitting these.
constexpr std::array<std::string_view, 5> eog_controls = {
    "<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"};

// Greedy pick; max_element keeps the lowest id on ties.
std::uint32_t greedy(std::span<const float> logits) {
    return static_cast<std::uint32_t>(std::ranges::max_element(logits) - logits.begin());
}

double milliseconds(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

ChatPrompt chat_prompt(const Tokenizer& tokenizer, std::string_view prompt, bool with_image) {
    // Fixed single-turn profile from the GGUF's embedded Jinja template. Literal
    // chunks are encoded as-is; controls are pushed explicitly.
    ChatPrompt result;
    std::vector<std::uint32_t> before;
    before.push_back(tokenizer.control("<|im_start|>"));
    const auto system = tokenizer.encode("system\nReasoning effort is set to off.");
    before.insert(before.end(), system.begin(), system.end());
    before.push_back(tokenizer.control("<|im_end|>"));
    const auto newline = tokenizer.encode("\n");
    before.insert(before.end(), newline.begin(), newline.end());
    before.push_back(tokenizer.control("<|im_start|>"));
    const auto user = tokenizer.encode("user\n");
    before.insert(before.end(), user.begin(), user.end());
    if (with_image) {
        before.push_back(tokenizer.control("<|vision_start|>"));
    }
    result.text_tokens += before.size();
    result.segments.push_back(PromptSegment{std::move(before), std::nullopt});

    if (with_image) {
        result.segments.push_back(PromptSegment{{}, ImageRef{}});
    }

    std::vector<std::uint32_t> after;
    if (with_image) {
        after.push_back(tokenizer.control("<|vision_end|>"));
    }
    const auto tokens = tokenizer.encode(prompt);
    after.insert(after.end(), tokens.begin(), tokens.end());
    after.push_back(tokenizer.control("<|im_end|>"));
    after.insert(after.end(), newline.begin(), newline.end());
    after.push_back(tokenizer.control("<|im_start|>"));
    const auto assistant = tokenizer.encode("assistant\n");
    after.insert(after.end(), assistant.begin(), assistant.end());
    after.push_back(tokenizer.control(" thinking"));
    after.push_back(tokenizer.control("</think>"));
    result.text_tokens += after.size();
    result.segments.push_back(PromptSegment{std::move(after), std::nullopt});
    return result;
}

std::vector<std::uint32_t> eog_ids(const Tokenizer& tokenizer) {
    std::vector<std::uint32_t> ids;
    ids.reserve(eog_controls.size());
    for (const auto control : eog_controls) {
        ids.push_back(tokenizer.control(control));
    }
    return ids;
}

GreedyGenerator::GreedyGenerator(TextModel& model, std::span<const std::uint32_t> eog)
    : model_(model), eog_(eog) {}

std::uint32_t GreedyGenerator::prefill(const ChatPrompt& prompt, std::span<const float> image,
                                       std::size_t image_nx, std::size_t image_ny,
                                       std::function<bool()> alive) {
    logits_.resize(model_.vocab_size());
    const auto started = std::chrono::steady_clock::now();
    bool stepped_image = false;
    for (std::size_t i = 0; i < prompt.segments.size(); ++i) {
        const auto& segment = prompt.segments[i];
        const bool last = (i + 1 == prompt.segments.size());
        const std::span<float> logits = last ? std::span<float>(logits_) : std::span<float>{};
        if (segment.is_image()) {
            if (image.empty()) continue; // text-only profile kept an empty image placeholder
            if (alive && !alive()) throw std::runtime_error("prefill cancelled");
            model_.step_image(image, image_nx, image_ny, logits, alive);
            stepped_image = true;
        } else {
            model_.prefill(segment.tokens, logits, alive);
        }
    }
    (void)stepped_image;
    prefill_ms_ = milliseconds(started, std::chrono::steady_clock::now());
    previous_ = greedy(logits_);
    return previous_;
}

std::uint32_t GreedyGenerator::prefill_resolved(
    const ChatPrompt& prompt, const std::vector<std::shared_ptr<const ProjectedImage>>& images,
    std::function<bool()> alive) {
    logits_.resize(model_.vocab_size());
    const auto started = std::chrono::steady_clock::now();
    std::size_t next_image = 0;
    for (std::size_t i = 0; i < prompt.segments.size(); ++i) {
        const auto& segment = prompt.segments[i];
        const bool last = (i + 1 == prompt.segments.size());
        const std::span<float> logits = last ? std::span<float>(logits_) : std::span<float>{};
        if (segment.is_image()) {
            if (next_image >= images.size() || !images[next_image]) {
                throw std::runtime_error("missing resolved image for prompt segment");
            }
            if (alive && !alive()) throw std::runtime_error("prefill cancelled");
            const auto& projected = *images[next_image++];
            model_.step_image(projected.rows, projected.nx, projected.ny, logits, alive);
        } else {
            model_.prefill(segment.tokens, logits, alive);
        }
    }
    if (next_image != images.size()) throw std::runtime_error("unused resolved image for prompt");
    prefill_ms_ = milliseconds(started, std::chrono::steady_clock::now());
    previous_ = greedy(logits_);
    return previous_;
}

std::uint32_t GreedyGenerator::next() {
    const auto started = std::chrono::steady_clock::now();
    model_.step(previous_, logits_);
    ++decode_steps_;
    previous_ = greedy(logits_);
    decode_ms_ += milliseconds(started, std::chrono::steady_clock::now());
    return previous_;
}

std::uint32_t GreedyGenerator::step_forced(std::uint32_t token) {
    const auto started = std::chrono::steady_clock::now();
    model_.step(token, logits_);
    ++decode_steps_;
    previous_ = greedy(logits_);
    decode_ms_ += milliseconds(started, std::chrono::steady_clock::now());
    return previous_;
}

bool GreedyGenerator::is_eog(std::uint32_t token) const {
    return std::ranges::find(eog_, token) != eog_.end();
}

} // namespace gfx900
