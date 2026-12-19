#pragma once

#include "chat.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gfx900 {

class Tokenizer;

struct ToolCallInput {
    std::string id;
    std::string name;
    nlohmann::json arguments = nlohmann::json::object();
};

// One ordered content part of a message: text or one validated image.
struct MessagePart {
    std::string text;
    std::optional<ImageRef> image;
};

struct ChatMessage {
    std::string role; // "system", "user", "assistant", "tool"
    std::string content; // concatenated text content (compatibility)
    std::vector<MessagePart> parts; // ordered text and image parts
    std::string reasoning;
    std::string tool_call_id;
    std::vector<ToolCallInput> tool_calls;
};

// Maps function_name -> (parameter_name -> JSON Schema type string).
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct OpenAiChatRequest {
    std::vector<ChatMessage> messages;
    std::vector<nlohmann::json> tools;
    ToolSchemaMap tool_schemas;
    std::string reasoning_effort = "off"; // "off", "low", "high", "xhigh"
    std::size_t reasoning_budget_tokens = 0; // 0 = unlimited
    bool preserve_thinking = true;
    std::size_t max_tokens = 16384;
    bool max_tokens_explicit = false;
    bool stream = false;
    bool include_usage = false;
    std::vector<std::string> stop;

    std::size_t image_count() const {
        std::size_t count = 0;
        for (const auto& msg : messages) {
            for (const auto& part : msg.parts) {
                if (part.image.has_value()) ++count;
            }
        }
        return count;
    }
    bool has_images() const { return image_count() > 0; }
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct OutputEvent {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ParsedToolCall> tool_calls;
};

std::string dump_json_safe(const nlohmann::json& value);

OpenAiChatRequest parse_openai_chat_request(const nlohmann::json& request, std::string_view expected_model,
                                            std::size_t default_max_tokens, std::size_t max_allowed_tokens);

// Tokenizer hooks so the template assembly can be tested without a GGUF.
struct PromptEncoder {
    std::function<std::vector<std::uint32_t>(std::string_view)> encode;
    std::function<std::uint32_t(std::string_view)> control;
};

ChatPrompt encode_qwen4_chat(const PromptEncoder& encoder, const OpenAiChatRequest& req);
ChatPrompt encode_qwen4_chat(const Tokenizer& tokenizer, const OpenAiChatRequest& req);

std::optional<ParsedToolCall> parse_qwen4_tool_call(std::string_view raw, const ToolSchemaMap& schemas,
                                                    const std::string& call_id);

class Qwen4OutputParser {
public:
    Qwen4OutputParser(std::uint32_t tok_think_start, std::uint32_t tok_think_end, std::uint32_t tok_tool_start,
                      std::uint32_t tok_tool_end, bool start_in_think, std::string call_id_prefix,
                      const ToolSchemaMap& schemas);

    OutputEvent feed(std::uint32_t token_id, std::string_view decoded_bytes);
    OutputEvent finish();

    bool in_think() const noexcept { return state_ == State::InThink; }
    std::size_t reasoning_tokens() const noexcept { return reasoning_tokens_; }
    OutputEvent force_end_think();

    bool has_tool_calls() const noexcept { return tool_call_count_ > 0; }
    std::size_t tool_call_count() const noexcept { return tool_call_count_; }

private:
    enum class State { InThink, InContent, InToolCall };

    std::uint32_t tok_think_start_;
    std::uint32_t tok_think_end_;
    std::uint32_t tok_tool_start_;
    std::uint32_t tok_tool_end_;
    State state_;
    std::string call_id_prefix_;
    ToolSchemaMap schemas_;
    std::string utf8_pending_;
    std::string tool_buf_;
    std::size_t reasoning_tokens_ = 0;
    std::size_t tool_call_count_ = 0;

    std::string drain_utf8(std::string_view bytes);
    std::string flush_utf8();
};

} // namespace gfx900
