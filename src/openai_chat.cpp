#include "openai_chat.hpp"

#include "tokenizer.hpp"
#include "vision_decode.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace gfx900 {
namespace {

using json = nlohmann::json;

std::string trim_copy(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

std::string_view trim_view(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

std::string strip_single_edge_newline(std::string_view sv) {
    if (sv.starts_with("\r\n")) sv.remove_prefix(2);
    else if (sv.starts_with('\n')) sv.remove_prefix(1);
    if (sv.ends_with("\r\n")) sv.remove_suffix(2);
    else if (sv.ends_with('\n')) sv.remove_suffix(1);
    return std::string(sv);
}

void append_encoded(const PromptEncoder& tokenizer, std::vector<std::uint32_t>& out, std::string_view text) {
    if (text.empty()) return;
    const auto ids = tokenizer.encode(text);
    out.insert(out.end(), ids.begin(), ids.end());
}

ImageRef make_image_ref(std::string url) {
    ParsedDataUri parsed = parse_image_data_uri(url);
    ImageRef ref;
    ref.mime = std::move(parsed.mime);
    ref.bytes = std::move(parsed.bytes);
    ref.sha256 = sha256_hex(ref.bytes);
    return ref;
}

std::string image_url_string(const json& field, const char* context) {
    if (field.is_string()) return field.get<std::string>();
    if (field.is_object()) {
        const auto url = field.find("url");
        if (url == field.end() || !url->is_string()) {
            throw std::invalid_argument(std::string(context) + " object must have a string url");
        }
        if (const auto detail = field.find("detail"); detail != field.end() && !detail->is_null() && !detail->is_string()) {
            throw std::invalid_argument(std::string(context) + ".detail must be a string");
        }
        return url->get<std::string>();
    }
    throw std::invalid_argument(std::string(context) + " must be a string or object with a url");
}

ImageRef parse_image_part(const json& part) {
    const std::string type = part.at("type").get<std::string>();
    if (type == "image_url") {
        const auto field = part.find("image_url");
        if (field == part.end()) throw std::invalid_argument("image_url part lacks image_url");
        return make_image_ref(image_url_string(*field, "image_url"));
    }
    // type == "image": OpenAI/Anthropic/AI SDK variants
    if (const auto source = part.find("source"); source != part.end()) {
        if (!source->is_object()) throw std::invalid_argument("image.source must be an object");
        const auto st = source->find("type");
        const std::string source_type = (st != source->end() && st->is_string()) ? st->get<std::string>() : "";
        if (source_type == "base64") {
            const auto media = source->find("media_type");
            const auto data = source->find("data");
            if (media == source->end() || !media->is_string() || data == source->end() || !data->is_string()) {
                throw std::invalid_argument("image.source base64 requires media_type and data strings");
            }
            return make_image_ref("data:" + media->get<std::string>() + ";base64," + data->get<std::string>());
        }
        if (source_type == "url") {
            const auto url = source->find("url");
            if (url == source->end() || !url->is_string()) throw std::invalid_argument("image.source url requires url");
            return make_image_ref(url->get<std::string>());
        }
        throw std::invalid_argument("unsupported image.source type: " + source_type);
    }
    for (const char* key : {"image_url", "image", "url"}) {
        if (const auto field = part.find(key); field != part.end()) {
            return make_image_ref(image_url_string(*field, key));
        }
    }
    if (const auto data = part.find("data"); data != part.end() && data->is_string()) {
        std::string payload = data->get<std::string>();
        if (payload.starts_with("data:")) return make_image_ref(std::move(payload));
        std::string media = "image/png";
        for (const char* key : {"media_type", "mimeType", "mime_type"}) {
            if (const auto field = part.find(key); field != part.end() && field->is_string()) {
                media = field->get<std::string>();
                break;
            }
        }
        return make_image_ref("data:" + media + ";base64," + payload);
    }
    throw std::invalid_argument("image part lacks image_url/source/data");
}

struct ParsedContent {
    std::string text;
    std::vector<MessagePart> parts;
};

ParsedContent parse_content_parts(const json& content) {
    ParsedContent out;
    auto append_text = [&](std::string_view text) {
        out.text.append(text);
        if (!out.parts.empty() && !out.parts.back().image.has_value()) {
            out.parts.back().text.append(text);
        } else {
            MessagePart part;
            part.text = std::string(text);
            out.parts.push_back(std::move(part));
        }
    };
    if (content.is_null()) return out;
    if (content.is_string()) {
        append_text(content.get_ref<const std::string&>());
        return out;
    }
    if (content.is_array()) {
        for (const auto& part : content) {
            if (part.is_string()) {
                append_text(part.get_ref<const std::string&>());
            } else if (part.is_object()) {
                const auto type_it = part.find("type");
                if (type_it == part.end() || !type_it->is_string()) {
                    throw std::invalid_argument("content part object must have a string type");
                }
                const std::string type = type_it->get<std::string>();
                if (type == "text") {
                    const auto text_it = part.find("text");
                    if (text_it != part.end() && text_it->is_string()) {
                        append_text(text_it->get_ref<const std::string&>());
                    }
                } else if (type == "image_url" || type == "image") {
                    MessagePart image_part;
                    image_part.image = parse_image_part(part);
                    out.parts.push_back(std::move(image_part));
                } else if (type == "video" || type == "video_url" || type == "audio" || type == "audio_url") {
                    throw std::invalid_argument("video and audio content parts are not supported");
                } else {
                    throw std::invalid_argument("unsupported content part type: " + type);
                }
            } else {
                throw std::invalid_argument("invalid content part");
            }
        }
        return out;
    }
    out.text = dump_json_safe(content);
    MessagePart part;
    part.text = out.text;
    out.parts.push_back(std::move(part));
    return out;
}

std::string extract_reasoning(const json& val) {
    if (val.is_null()) return {};
    if (val.is_string()) return val.get<std::string>();
    if (val.is_array()) {
        std::string out;
        for (const auto& part : val) {
            if (part.is_string()) {
                out += part.get<std::string>();
            } else if (part.is_object()) {
                const auto type_it = part.find("type");
                if (type_it == part.end() || type_it->is_null() ||
                    (type_it->is_string() && type_it->get<std::string>() == "text")) {
                    const auto text_it = part.find("text");
                    if (text_it != part.end() && text_it->is_string()) {
                        out += text_it->get<std::string>();
                    }
                } else {
                    out += dump_json_safe(part);
                }
            } else {
                out += dump_json_safe(part);
            }
        }
        return out;
    }
    return dump_json_safe(val);
}

json parse_tool_arguments(const json& args) {
    if (args.is_object()) return args;
    if (args.is_string()) {
        const std::string s = trim_copy(args.get<std::string>());
        if (s.empty()) return json::object();
        try {
            json parsed = json::parse(s);
            if (parsed.is_object()) return parsed;
        } catch (const json::exception&) {
        }
    }
    return json::object();
}

std::string normalize_effort(std::string_view raw) {
    if (raw == "none" || raw == "off") return "off";
    if (raw == "low") return "low";
    if (raw == "medium" || raw == "high") return "high";
    if (raw == "xhigh") return "xhigh";
    throw std::invalid_argument("unsupported reasoning_effort: " + std::string(raw));
}

std::vector<ChatMessage> reorder_tool_messages(std::vector<ChatMessage> input) {
    struct PendingTool {
        bool has_pos = false;
        std::size_t pos = 0;
        ChatMessage msg;
    };
    std::vector<ChatMessage> out;
    out.reserve(input.size());
    std::vector<std::string> call_ids;
    std::vector<PendingTool> pending;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const PendingTool& a, const PendingTool& b) { return a.pos < b.pos; });
        }
        for (auto& item : pending) current.push_back(std::move(item.msg));
        pending.clear();
        unresolved = false;
    };

    for (auto& msg : input) {
        if (msg.role != "tool") {
            flush_pending();
            if (msg.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : msg.tool_calls) {
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
                }
            }
            current.push_back(std::move(msg));
        } else {
            PendingTool pt;
            if (!msg.tool_call_id.empty()) {
                for (std::size_t idx = 0; idx < call_ids.size(); ++idx) {
                    if (call_ids[idx] == msg.tool_call_id) {
                        pt.has_pos = true;
                        pt.pos = idx;
                        break;
                    }
                }
            }
            if (!pt.has_pos) unresolved = true;
            pt.msg = std::move(msg);
            pending.push_back(std::move(pt));
        }
    }
    flush_pending();
    return out;
}

json coerce_param_value(std::string_view raw_val, const std::string* schema_type) {
    const std::string_view trimmed = trim_view(raw_val);
    if (schema_type != nullptr) {
        if (*schema_type == "string") return std::string(raw_val);
        if (*schema_type == "integer" || *schema_type == "number" || *schema_type == "boolean" ||
            *schema_type == "array" || *schema_type == "object") {
            if (!trimmed.empty()) {
                try {
                    return json::parse(trimmed);
                } catch (const json::exception&) {
                }
            }
            return std::string(raw_val);
        }
    }
    if (trimmed == "true") return true;
    if (trimmed == "false") return false;
    if (trimmed == "null") return nullptr;
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        try {
            return json::parse(trimmed);
        } catch (const json::exception&) {
        }
    }
    return std::string(raw_val);
}

std::string render_tools_block(const std::vector<json>& tools) {
    std::string out =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& t : tools) {
        out += dump_json_safe(t);
        current.push_back('\n');
    }
    out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
    return out;
}

void encode_tool_calls(const PromptEncoder& tokenizer, std::vector<std::uint32_t>& out,
                       const std::vector<ToolCallInput>& tool_calls, std::uint32_t tok_tool_start,
                       std::uint32_t tok_tool_end) {
    for (const auto& tc : tool_calls) {
        current.push_back(tok_tool_start);
        std::string body = "\n<function=" + tc.name + ">\n";
        if (tc.arguments.is_object()) {
            for (const auto& [k, v] : tc.arguments.items()) {
                body += "<parameter=" + k + ">\n";
                body += v.is_string() ? v.get<std::string>() : dump_json_safe(v);
                body += "\n</parameter>\n";
            }
        }
        body += "</function>\n";
        append_encoded(tokenizer, current, body);
        current.push_back(tok_tool_end);
    }
}

} // namespace

std::string dump_json_safe(const nlohmann::json& value) {
    return value.dump(-1, ' ', true, json::error_handler_t::replace);
}

OpenAiChatRequest parse_openai_chat_request(const nlohmann::json& request, std::string_view expected_model,
                                            std::size_t default_max_tokens, std::size_t max_allowed_tokens) {
    if (!request.is_object()) throw std::invalid_argument("request body must be a JSON object");
    const auto model = request.find("model");
    if (model == request.end() || !model->is_string() || model->get<std::string>() != expected_model) {
        throw std::invalid_argument("unsupported model; this server only serves " + std::string(expected_model));
    }
    const auto messages_it = request.find("messages");
    if (messages_it == request.end() || !messages_it->is_array() || messages_it->empty()) {
        throw std::invalid_argument("messages must be a non-empty array");
    }

    OpenAiChatRequest req;
    req.max_tokens = default_max_tokens;

    std::vector<ChatMessage> raw_messages;
    raw_messages.reserve(messages_it->size());
    for (const auto& msg : *messages_it) {
        if (!msg.is_object()) throw std::invalid_argument("each message must be a JSON object");
        const auto role_it = msg.find("role");
        if (role_it == msg.end() || !role_it->is_string()) {
            throw std::invalid_argument("each message must have a string role");
        }
        ChatMessage parsed;
        parsed.role = role_it->get<std::string>();
        if (parsed.role == "developer") parsed.role = "system";
        if (parsed.role != "system" && parsed.role != "user" && parsed.role != "assistant" && parsed.role != "tool") {
            throw std::invalid_argument("unsupported message role: " + parsed.role);
        }
        if (const auto content_it = msg.find("content"); content_it != msg.end()) {
            ParsedContent content = parse_content_parts(*content_it);
            parsed.content = std::move(content.text);
            parsed.parts = std::move(content.parts);
        }
        if (parsed.role != "user" && parsed.role != "tool") {
            for (const auto& part : parsed.parts) {
                if (part.image.has_value()) {
                    throw std::invalid_argument("images are only supported in user and tool messages");
                }
            }
        }
        if (parsed.role == "assistant") {
            if (const auto rc = msg.find("reasoning_content"); rc != msg.end()) {
                parsed.reasoning = trim_copy(extract_reasoning(*rc));
            } else if (const auto r = msg.find("reasoning"); r != msg.end()) {
                parsed.reasoning = trim_copy(extract_reasoning(*r));
            }
            if (const auto tc_it = msg.find("tool_calls"); tc_it != msg.end() && !tc_it->is_null()) {
                if (!tc_it->is_array()) throw std::invalid_argument("tool_calls must be an array");
                for (const auto& call : *tc_it) {
                    if (!call.is_object()) throw std::invalid_argument("each tool_call must be an object");
                    ToolCallInput tci;
                    if (const auto id_it = call.find("id"); id_it != call.end()) {
                        if (id_it->is_string()) tci.id = id_it->get<std::string>();
                        else if (!id_it->is_null()) tci.id = dump_json_safe(*id_it);
                    }
                    const auto fn_it = call.find("function");
                    if (fn_it != call.end() && fn_it->is_object()) {
                        if (const auto n = fn_it->find("name"); n != fn_it->end() && n->is_string()) {
                            tci.name = n->get<std::string>();
                        }
                        if (const auto a = fn_it->find("arguments"); a != fn_it->end()) {
                            tci.arguments = parse_tool_arguments(*a);
                        }
                    } else {
                        if (const auto n = call.find("name"); n != call.end() && n->is_string()) {
                            tci.name = n->get<std::string>();
                        }
                        if (const auto a = call.find("arguments"); a != call.end()) {
                            tci.arguments = parse_tool_arguments(*a);
                        }
                    }
                    parsed.tool_calls.push_back(std::move(tci));
                }
            }
        } else if (parsed.role == "tool") {
            if (const auto cid = msg.find("tool_call_id"); cid != msg.end() && !cid->is_null()) {
                parsed.tool_call_id = cid->is_string() ? cid->get<std::string>() : dump_json_safe(*cid);
            }
        }
        raw_messages.push_back(std::move(parsed));
    }
    std::size_t image_count = 0;
    for (const auto& msg : raw_messages) {
        for (const auto& part : msg.parts) {
            if (part.image.has_value()) ++image_count;
        }
    }
    if (image_count > kMaxImagesPerRequest) {
        throw std::invalid_argument("at most " + std::to_string(kMaxImagesPerRequest) + " images per request");
    }
    req.messages = reorder_tool_messages(std::move(raw_messages));

    bool disable_tools = false;
    if (const auto tc = request.find("tool_choice"); tc != request.end() && tc->is_string() && *tc == "none") {
        disable_tools = true;
    }
    if (!disable_tools) {
        if (const auto tools_it = request.find("tools"); tools_it != request.end() && !tools_it->is_null()) {
            if (!tools_it->is_array()) throw std::invalid_argument("tools must be an array");
            for (const auto& tool : *tools_it) {
                if (!tool.is_object()) throw std::invalid_argument("each tool spec must be an object");
                json norm;
                if (tool.contains("type") && tool.at("type") == "function" && tool.contains("function")) {
                    norm = tool;
                } else if (tool.contains("function")) {
                    norm = json{{"type", "function"}, {"function", tool.at("function")}};
                } else {
                    norm = json{{"type", "function"}, {"function", tool}};
                }
                const auto& fn = norm.at("function");
                if (fn.is_object() && fn.contains("name") && fn.at("name").is_string()) {
                    const std::string fn_name = fn.at("name").get<std::string>();
                    auto& param_map = req.tool_schemas[fn_name];
                    if (fn.contains("parameters") && fn.at("parameters").is_object()) {
                        const auto& params = fn.at("parameters");
                        if (params.contains("properties") && params.at("properties").is_object()) {
                            for (const auto& [pname, pspec] : params.at("properties").items()) {
                                if (pspec.is_object() && pspec.contains("type") && pspec.at("type").is_string()) {
                                    param_map[pname] = pspec.at("type").get<std::string>();
                                }
                            }
                        }
                    }
                }
                req.tools.push_back(std::move(norm));
            }
        }
    }

    if (const auto pt = request.find("preserve_thinking"); pt != request.end() && !pt->is_null()) {
        if (!pt->is_boolean()) throw std::invalid_argument("preserve_thinking must be a boolean");
        req.preserve_thinking = pt->get<bool>();
    }

    if (const auto rb = request.find("reasoning_budget_tokens"); rb != request.end() && !rb->is_null()) {
        if (!rb->is_number_integer() || rb->get<std::int64_t>() < 0) {
            throw std::invalid_argument("reasoning_budget_tokens must be a non-negative integer");
        }
        req.reasoning_budget_tokens = static_cast<std::size_t>(rb->get<std::int64_t>());
    }

    std::optional<bool> enable_thinking;
    if (const auto et = request.find("enable_thinking"); et != request.end() && !et->is_null()) {
        if (!et->is_boolean()) throw std::invalid_argument("enable_thinking must be a boolean");
        enable_thinking = et->get<bool>();
    }

    std::optional<std::string> effort;
    if (const auto re = request.find("reasoning_effort"); re != request.end() && !re->is_null()) {
        if (!re->is_string()) throw std::invalid_argument("reasoning_effort must be a string");
        effort = normalize_effort(re->get<std::string>());
    }
    if (const auto r = request.find("reasoning"); r != request.end() && r->is_object()) {
        if (const auto en = r->find("enabled"); en != r->end() && !en->is_null()) {
            if (!en->is_boolean()) throw std::invalid_argument("reasoning.enabled must be a boolean");
            if (!enable_thinking.has_value()) enable_thinking = en->get<bool>();
        }
        if (const auto ef = r->find("effort"); ef != r->end() && !ef->is_null()) {
            if (!ef->is_string()) throw std::invalid_argument("reasoning.effort must be a string");
            if (!effort.has_value()) effort = normalize_effort(ef->get<std::string>());
        }
    }

    if (enable_thinking.has_value()) {
        if (!*enable_thinking) {
            req.reasoning_effort = "off";
        } else {
            req.reasoning_effort = effort.has_value() && *effort != "off" ? *effort : "high";
        }
    } else if (effort.has_value()) {
        req.reasoning_effort = *effort;
    } else if (req.reasoning_budget_tokens > 0) {
        req.reasoning_effort = (req.reasoning_budget_tokens <= 2048) ? "low" : "high";
    } else {
        req.reasoning_effort = "off";
    }

    for (const auto key : {"max_tokens", "max_completion_tokens"}) {
        const auto field = request.find(key);
        if (field == request.end() || field->is_null()) continue;
        if (!field->is_number_integer() || field->get<std::int64_t>() <= 0 ||
            static_cast<std::size_t>(field->get<std::int64_t>()) > max_allowed_tokens) {
            throw std::invalid_argument(std::string(key) + " must be an integer in 1.." +
                                        std::to_string(max_allowed_tokens));
        }
        req.max_tokens = static_cast<std::size_t>(field->get<std::int64_t>());
        req.max_tokens_explicit = true;
    }

    if (const auto stream = request.find("stream"); stream != request.end() && !stream->is_null()) {
        if (!stream->is_boolean()) throw std::invalid_argument("stream must be a boolean");
        req.stream = stream->get<bool>();
    }
    if (const auto so = request.find("stream_options"); so != request.end() && so->is_object()) {
        if (const auto iu = so->find("include_usage"); iu != so->end() && !iu->is_null()) {
            if (!iu->is_boolean()) throw std::invalid_argument("stream_options.include_usage must be a boolean");
            req.include_usage = iu->get<bool>();
        }
    }
    if (const auto st = request.find("stop"); st != request.end() && !st->is_null()) {
        if (st->is_string()) {
            const auto s = st->get<std::string>();
            if (!s.empty()) req.stop.push_back(s);
        } else if (st->is_array()) {
            for (const auto& item : *st) {
                if (!item.is_string()) throw std::invalid_argument("stop sequences must be strings");
                const auto s = item.get<std::string>();
                if (!s.empty()) req.stop.push_back(s);
            }
        } else {
            throw std::invalid_argument("stop must be a string or array of strings");
        }
    }

    return req;
}

ChatPrompt encode_qwen4_chat(const PromptEncoder& tokenizer, const OpenAiChatRequest& req) {
    const std::uint32_t tok_im_start = tokenizer.control("<|im_start|>");
    const std::uint32_t tok_im_end = tokenizer.control("<|im_end|>");
    const std::uint32_t tok_think_start = tokenizer.control("<think>");
    const std::uint32_t tok_think_end = tokenizer.control("</think>");
    const std::uint32_t tok_tool_start = tokenizer.control("<tool_call>");
    const std::uint32_t tok_tool_end = tokenizer.control("</tool_call>");
    const std::uint32_t tok_vision_start = tokenizer.control("<|vision_start|>");
    const std::uint32_t tok_vision_end = tokenizer.control("<|vision_end|>");
    const auto tok_newline = tokenizer.encode("\n");

    ChatPrompt result;
    std::vector<std::uint32_t> current;
    auto push_nl = [&]() { current.insert(current.end(), tok_newline.begin(), tok_newline.end()); };
    auto flush = [&]() {
        if (current.empty()) return;
        result.text_tokens += current.size();
        result.segments.push_back(PromptSegment{std::move(current), std::nullopt});
        current.clear();
    };
    auto render_parts = [&](const ChatMessage& msg) {
        if (msg.parts.empty()) {
            append_encoded(tokenizer, current, msg.content);
            return;
        }
        for (const auto& part : msg.parts) {
            if (part.image.has_value()) {
                // Text before the image ends with <|vision_start|>; the text after
                // it resumes with <|vision_end|>, matching the Qwen4 template.
                current.push_back(tok_vision_start);
                flush();
                result.segments.push_back(PromptSegment{{}, *part.image});
                current.push_back(tok_vision_end);
            } else {
                append_encoded(tokenizer, current, part.text);
            }
        }
    };

    // System header: Reasoning effort + optional <tools> schema block.
    current.push_back(tok_im_start);
    append_encoded(tokenizer, current, "system\nReasoning effort is set to " + req.reasoning_effort + ".");
    if (!req.tools.empty()) {
        append_encoded(tokenizer, current, "\n\n" + render_tools_block(req.tools));
        current.push_back(tok_tool_start);
        append_encoded(
            tokenizer, current,
            "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        current.push_back(tok_tool_end);
    }
    current.push_back(tok_im_end);
    push_nl();

    std::size_t last_user = 0;
    bool has_user = false;
    if (!req.preserve_thinking) {
        for (std::size_t i = 0; i < req.messages.size(); ++i) {
            if (req.messages[i].role == "user") {
                last_user = i;
                has_user = true;
            }
        }
    }

    for (std::size_t i = 0; i < req.messages.size(); ++i) {
        const auto& msg = req.messages[i];
        if (msg.role == "system" || msg.role == "user") {
            current.push_back(tok_im_start);
            append_encoded(tokenizer, current, msg.role + "\n");
            render_parts(msg);
            current.push_back(tok_im_end);
            push_nl();
        } else if (msg.role == "assistant") {
            current.push_back(tok_im_start);
            append_encoded(tokenizer, current, "assistant\n");
            current.push_back(tok_think_start);
            const std::string reasoning =
                (!req.preserve_thinking && has_user && i < last_user) ? std::string{} : msg.reasoning;
            if (!reasoning.empty()) append_encoded(tokenizer, current, reasoning);
            current.push_back(tok_think_end);
            const std::string content = trim_copy(msg.content);
            if (!content.empty()) append_encoded(tokenizer, current, content);
            if (!msg.tool_calls.empty()) {
                encode_tool_calls(tokenizer, current, msg.tool_calls, tok_tool_start, tok_tool_end);
            }
            current.push_back(tok_im_end);
            push_nl();
        } else if (msg.role == "tool") {
            current.push_back(tok_im_start);
            append_encoded(tokenizer, current, "tool\n");
            render_parts(msg);
            push_nl();
            current.push_back(tok_im_end);
            push_nl();
        }
    }

    // Generation prompt: <|im_start|>assistant\n<think>[</think>]
    current.push_back(tok_im_start);
    append_encoded(tokenizer, current, "assistant\n");
    current.push_back(tok_think_start);
    if (req.reasoning_effort == "off") {
        current.push_back(tok_think_end);
    }
    flush();
    return result;
}

ChatPrompt encode_qwen4_chat(const Tokenizer& tokenizer, const OpenAiChatRequest& req) {
    PromptEncoder encoder;
    encoder.encode = [&tokenizer](std::string_view text) { return tokenizer.encode(text); };
    encoder.control = [&tokenizer](std::string_view text) { return tokenizer.control(text); };
    return encode_qwen4_chat(encoder, req);
}

std::optional<ParsedToolCall> parse_qwen4_tool_call(std::string_view raw, const ToolSchemaMap& schemas,
                                                    const std::string& call_id) {
    const std::size_t fn_pos = raw.find("<function=");
    if (fn_pos != std::string_view::npos) {
        const std::size_t name_start = fn_pos + 10; // strlen("<function=")
        const std::size_t name_end = raw.find('>', name_start);
        if (name_end == std::string_view::npos) return std::nullopt;
        const std::string fn_name = trim_copy(raw.substr(name_start, name_end - name_start));
        if (fn_name.empty()) return std::nullopt;

        const std::size_t body_start = name_end + 1;
        const std::size_t fn_close = raw.find("</function>", body_start);
        const std::string_view body =
            (fn_close != std::string_view::npos) ? raw.substr(body_start, fn_close - body_start) : raw.substr(body_start);

        const auto schema_it = schemas.find(fn_name);
        const auto* param_types = (schema_it != schemas.end()) ? &schema_it->second : nullptr;

        json args = json::object();
        std::size_t pos = 0;
        while (pos < body.size()) {
            const std::size_t p_pos = body.find("<parameter=", pos);
            if (p_pos == std::string_view::npos) break;
            const std::size_t pname_start = p_pos + 11; // strlen("<parameter=")
            const std::size_t pname_end = body.find('>', pname_start);
            if (pname_end == std::string_view::npos) break;
            const std::string pname = trim_copy(body.substr(pname_start, pname_end - pname_start));
            const std::size_t val_start = pname_end + 1;
            const std::size_t val_end = body.find("</parameter>", val_start);
            const std::string_view raw_val =
                (val_end != std::string_view::npos) ? body.substr(val_start, val_end - val_start) : body.substr(val_start);
            const std::string val = strip_single_edge_newline(raw_val);
            const std::string* ptype = nullptr;
            if (param_types != nullptr) {
                if (const auto pit = param_types->find(pname); pit != param_types->end()) {
                    ptype = &pit->second;
                }
            }
            if (!pname.empty()) {
                args[pname] = coerce_param_value(val, ptype);
            }
            pos = (val_end != std::string_view::npos) ? (val_end + 12) : body.size();
        }
        return ParsedToolCall{call_id, fn_name, dump_json_safe(args)};
    }

    const std::string_view trimmed = trim_view(raw);
    if (!trimmed.empty() && trimmed.front() == '{') {
        try {
            const json obj = json::parse(trimmed);
            if (obj.is_object() && obj.contains("name") && obj.at("name").is_string()) {
                const std::string fn_name = obj.at("name").get<std::string>();
                json args = json::object();
                if (obj.contains("arguments")) args = parse_tool_arguments(obj.at("arguments"));
                return ParsedToolCall{call_id, fn_name, dump_json_safe(args)};
            }
        } catch (const json::exception&) {
        }
    }
    return std::nullopt;
}

Qwen4OutputParser::Qwen4OutputParser(std::uint32_t tok_think_start, std::uint32_t tok_think_end,
                                     std::uint32_t tok_tool_start, std::uint32_t tok_tool_end, bool start_in_think,
                                     std::string call_id_prefix, const ToolSchemaMap& schemas)
    : tok_think_start_(tok_think_start),
      tok_think_end_(tok_think_end),
      tok_tool_start_(tok_tool_start),
      tok_tool_end_(tok_tool_end),
      state_(start_in_think ? State::InThink : State::InContent),
      call_id_prefix_(std::move(call_id_prefix)),
      schemas_(schemas) {}

std::string Qwen4OutputParser::drain_utf8(std::string_view bytes) {
    utf8_pending_.append(bytes);
    if (utf8_pending_.empty()) return {};

    std::size_t start = utf8_pending_.size() - 1;
    while (start > 0 && utf8_pending_.size() - start < 4 &&
           (static_cast<std::uint8_t>(utf8_pending_[start]) & 0xc0) == 0x80) {
        --start;
    }
    const auto lead = static_cast<std::uint8_t>(utf8_pending_[start]);
    const std::size_t width = lead < 0xc2 || lead > 0xf4 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    const auto suffix = utf8_pending_.size() - start;
    bool split = suffix < width;
    if (split && suffix > 1) {
        const auto second = static_cast<std::uint8_t>(utf8_pending_[start + 1]);
        split = (lead != 0xe0 || second >= 0xa0) && (lead != 0xed || second < 0xa0) &&
                (lead != 0xf0 || second >= 0x90) && (lead != 0xf4 || second < 0x90);
    }
    const auto count = split ? start : utf8_pending_.size();
    auto out = utf8_pending_.substr(0, count);
    utf8_pending_.erase(0, count);
    return out;
}

std::string Qwen4OutputParser::flush_utf8() {
    auto out = std::move(utf8_pending_);
    utf8_pending_.clear();
    return out;
}

OutputEvent Qwen4OutputParser::feed(std::uint32_t token_id, std::string_view decoded_bytes) {
    OutputEvent ev;
    if (token_id == tok_think_start_) return ev;

    if (token_id == tok_think_end_) {
        if (state_ == State::InThink) {
            ev.reasoning_delta = flush_utf8();
            state_ = State::InContent;
        }
        return ev;
    }

    if (token_id == tok_tool_start_) {
        if (state_ == State::InThink) {
            ev.reasoning_delta = flush_utf8();
        } else if (state_ == State::InContent) {
            ev.content_delta = flush_utf8();
        }
        tool_buf_.clear();
        state_ = State::InToolCall;
        return ev;
    }

    if (token_id == tok_tool_end_) {
        if (state_ == State::InToolCall) {
            const std::string call_id = call_id_prefix_ + std::to_string(tool_call_count_);
            if (auto tc = parse_qwen4_tool_call(tool_buf_, schemas_, call_id)) {
                ++tool_call_count_;
                ev.tool_calls.push_back(std::move(*tc));
            } else if (!tool_buf_.empty()) {
                ev.content_delta = std::move(tool_buf_);
            }
            tool_buf_.clear();
            state_ = State::InContent;
        }
        return ev;
    }

    if (state_ == State::InThink) {
        ++reasoning_tokens_;
        ev.reasoning_delta = drain_utf8(decoded_bytes);
    } else if (state_ == State::InToolCall) {
        tool_buf_.append(decoded_bytes);
    } else {
        ev.content_delta = drain_utf8(decoded_bytes);
    }
    return ev;
}

OutputEvent Qwen4OutputParser::force_end_think() {
    OutputEvent ev;
    if (state_ == State::InThink) {
        ev.reasoning_delta = flush_utf8();
        state_ = State::InContent;
    }
    return ev;
}

OutputEvent Qwen4OutputParser::finish() {
    OutputEvent ev;
    if (state_ == State::InThink) {
        ev.reasoning_delta = flush_utf8();
    } else if (state_ == State::InContent) {
        ev.content_delta = flush_utf8();
    } else if (state_ == State::InToolCall) {
        const std::string call_id = call_id_prefix_ + std::to_string(tool_call_count_);
        if (auto tc = parse_qwen4_tool_call(tool_buf_, schemas_, call_id)) {
            ++tool_call_count_;
            ev.tool_calls.push_back(std::move(*tc));
        } else if (!tool_buf_.empty()) {
            ev.content_delta = std::move(tool_buf_);
        }
        tool_buf_.clear();
        state_ = State::InContent;
    }
    return ev;
}

} // namespace gfx900
