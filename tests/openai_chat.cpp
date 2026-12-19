#include "openai_chat.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "CHECK failed at line " << __LINE__ << ": " #cond << '\n';                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

using gfx900::OpenAiChatRequest;
using gfx900::Qwen4OutputParser;
using gfx900::ToolSchemaMap;
using json = nlohmann::json;

namespace {

void test_request_parsing_and_reordering() {
    const json body = {
        {"model", "qwen4-test"},
        {"temperature", 0.7},
        {"stream", true},
        {"stream_options", {{"include_usage", true}}},
        {"reasoning_effort", "medium"},
        {"reasoning_budget_tokens", 2048},
        {"tools",
         json::array({json{{"type", "function"},
                           {"function",
                            {{"name", "read_file"},
                             {"parameters",
                              {{"type", "object"},
                               {"properties",
                                {{"path", {{"type", "string"}}}, {"offset", {{"type", "integer"}}}}}}}}}}})},
        {"messages",
         json::array({
             json{{"role", "system"}, {"content", "Be concise."}},
             json{{"role", "user"}, {"content", json::array({json{{"type", "text"}, {"text", "Inspect foo.txt"}}})}},
             json{{"role", "assistant"},
                  {"content", ""},
                  {"reasoning_content", "Need to read foo.txt"},
                  {"tool_calls",
                   json::array({
                       json{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "read_file"}, {"arguments", "{\"path\":\"a\"}"}}}},
                       json{{"id", "c2"}, {"type", "function"}, {"function", {{"name", "read_file"}, {"arguments", {{"path", "b"}}}}}},
                   })}},
             json{{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "content b"}},
             json{{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "content a"}},
             json{{"role", "user"}, {"content", "Summarize."}},
         })},
    };

    const OpenAiChatRequest req = gfx900::parse_openai_chat_request(body, "qwen4-test", 16384, 131072);
    CHECK(req.stream);
    CHECK(req.include_usage);
    CHECK(req.reasoning_effort == "high"); // medium -> high
    CHECK(req.reasoning_budget_tokens == 2048);
    CHECK(!req.max_tokens_explicit);
    CHECK(req.max_tokens == 16384);
    CHECK(req.tools.size() == 1);
    CHECK(req.tool_schemas.at("read_file").at("offset") == "integer");
    CHECK(req.messages.size() == 6);
    CHECK(req.messages[1].content == "Inspect foo.txt");
    // Tool responses reordered to match c1, c2
    CHECK(req.messages[3].tool_call_id == "c1");
    CHECK(req.messages[4].tool_call_id == "c2");
}

void test_reasoning_effort_mapping() {
    const json none_req = {
        {"model", "m"},
        {"reasoning_effort", "none"},
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
    };
    CHECK(gfx900::parse_openai_chat_request(none_req, "m", 128, 1024).reasoning_effort == "off");

    const json budget_only = {
        {"model", "m"},
        {"reasoning_budget_tokens", 4096},
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
    };
    CHECK(gfx900::parse_openai_chat_request(budget_only, "m", 128, 1024).reasoning_effort == "high");

    const json image_req = {
        {"model", "m"},
        {"messages",
         json::array({json{{"role", "user"},
                           {"content", json::array({json{{"type", "image_url"}, {"image_url", {{"url", "x"}}}}})}}})},
    };
    bool threw = false;
    try {
        (void)gfx900::parse_openai_chat_request(image_req, "m", 128, 1024);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void test_qwen4_tool_call_parsing() {
    const ToolSchemaMap schemas = {
        {"read_file", {{"path", "string"}, {"offset", "integer"}, {"recursive", "boolean"}}},
    };
    const std::string xml =
        "\n<function=read_file>\n"
        "<parameter=path>\n123\n</parameter>\n"
        "<parameter=offset>\n42\n</parameter>\n"
        "<parameter=recursive>\ntrue\n</parameter>\n"
        "</function>\n";
    const auto parsed = gfx900::parse_qwen4_tool_call(xml, schemas, "call_0");
    CHECK(parsed.has_value());
    CHECK(parsed->id == "call_0");
    CHECK(parsed->name == "read_file");
    const json args = json::parse(parsed->arguments_json);
    CHECK(args.at("path").is_string() && args.at("path") == "123");
    CHECK(args.at("offset").is_number_integer() && args.at("offset") == 42);
    CHECK(args.at("recursive").is_boolean() && args.at("recursive") == true);

    const std::string json_raw = R"({"name":"bash","arguments":{"command":"ls -la"}})";
    const auto parsed_json = gfx900::parse_qwen4_tool_call(json_raw, schemas, "call_1");
    CHECK(parsed_json.has_value());
    CHECK(parsed_json->name == "bash");
    CHECK(json::parse(parsed_json->arguments_json).at("command") == "ls -la");
}

void test_output_parser_streaming() {
    const ToolSchemaMap schemas = {{"echo", {{"text", "string"}}}};
    constexpr std::uint32_t kThinkStart = 1000;
    constexpr std::uint32_t kThinkEnd = 1001;
    constexpr std::uint32_t kToolStart = 1002;
    constexpr std::uint32_t kToolEnd = 1003;

    Qwen4OutputParser parser(kThinkStart, kThinkEnd, kToolStart, kToolEnd, true, "call_x_", schemas);
    CHECK(parser.in_think());
    auto e1 = parser.feed(10, "plan");
    CHECK(e1.reasoning_delta == "plan");
    CHECK(parser.reasoning_tokens() == 1);

    auto e_budget = parser.force_end_think();
    (void)e_budget;
    CHECK(!parser.in_think());

    // Split UTF-8 "é" (0xc3 0xa9) across two tokens
    auto e2 = parser.feed(11, "\xc3");
    CHECK(e2.content_delta.empty());
    auto e3 = parser.feed(12, "\xa9!");
    CHECK(e3.content_delta == "é!");

    auto e4 = parser.feed(kToolStart, "");
    CHECK(e4.tool_calls.empty());
    auto e5 = parser.feed(13, "\n<function=echo>\n<parameter=text>\nhi\n</parameter>\n</function>\n");
    CHECK(e5.content_delta.empty());
    auto e6 = parser.feed(kToolEnd, "");
    CHECK(e6.tool_calls.size() == 1);
    CHECK(e6.tool_calls[0].id == "call_x_0");
    CHECK(e6.tool_calls[0].name == "echo");
    CHECK(json::parse(e6.tool_calls[0].arguments_json).at("text") == "hi");
    CHECK(parser.has_tool_calls());
}

} // namespace

int main() {
    test_request_parsing_and_reordering();
    test_reasoning_effort_mapping();
    test_qwen4_tool_call_parsing();
    test_output_parser_streaming();
    std::cout << "openai_chat: all tests passed\n";
    return 0;
}
