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
    result.before.push_back(tokenizer.control("<|im_start|>"));
    const auto system = tokenizer.encode("system\nReasoning effort is set to off.");
    result.before.insert(result.before.end(), system.begin(), system.end());
    result.before.push_back(tokenizer.control("<|im_end|>"));
    const auto newline = tokenizer.encode("\n");
    result.before.insert(result.before.end(), newline.begin(), newline.end());
    result.before.push_back(tokenizer.control("<|im_start|>"));
    const auto user = tokenizer.encode("user\n");
    result.before.insert(result.before.end(), user.begin(), user.end());
    if (with_image) {
        result.before.push_back(tokenizer.control("<|vision_start|>"));
        result.after.push_back(tokenizer.control("<|vision_end|>"));
    }
    const auto tokens = tokenizer.encode(prompt);
    result.after.insert(result.after.end(), tokens.begin(), tokens.end());
    result.after.push_back(tokenizer.control("<|im_end|>"));
    result.after.insert(result.after.end(), newline.begin(), newline.end());
    result.after.push_back(tokenizer.control("<|im_start|>"));
    const auto assistant = tokenizer.encode("assistant\n");
    result.after.insert(result.after.end(), assistant.begin(), assistant.end());
    result.after.push_back(tokenizer.control("<think>"));
    result.after.push_back(tokenizer.control("</think>"));
    result.text_tokens = result.before.size() + result.after.size();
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
    const auto cancelled = [&]() {
        if (alive && !alive()) throw std::runtime_error("generation cancelled");
    };
    // Prefill: every cell but the last skips the head projection; the last cell logs
    // the full vocabulary and its greedy pick is the first emitted token.
    const auto started = std::chrono::steady_clock::now();
    for (const auto token : prompt.before) {
        cancelled();
        model_.step(token);
    }
    if (!image.empty()) {
        cancelled();
        model_.step_image(image, image_nx, image_ny);
    }
    for (std::size_t i = 0; i + 1 < prompt.after.size(); ++i) {
        cancelled();
        model_.step(prompt.after[i]);
    }
    cancelled();
    model_.step(prompt.after.back(), logits_);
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

bool GreedyGenerator::is_eog(std::uint32_t token) const {
    return std::ranges::find(eog_, token) != eog_.end();
}

} // namespace gfx900
