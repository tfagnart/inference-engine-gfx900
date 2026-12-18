// gfx900-server: OpenAI-compatible text endpoint for Qwen4-35B-A3B GSQ-RCO IQ3_XXS.
// GET /v1/models and POST /v1/chat/completions on 127.0.0.1 only. One user text
// message per request, greedy decoding identical to gfx900-generate; images are
// rejected with 400 and the vision path stays in the CLI. The GGUFs, the tokenizer
// and the resident HIP experts outlive every request; each request builds a fresh
// TextModel, and HipExperts deduplicates registration by tensor pointer, so nothing
// reloads. A single worker thread serves one request at a time.

#include "chat.hpp"
#include "gguf.hpp"
#include "hip_experts.hpp"
#include "hip_fast.hpp"
#include "text_model.hpp"
#include "tokenizer.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using gfx900::ChatPrompt;
using gfx900::GgufFile;
using gfx900::GreedyGenerator;
using gfx900::TextModel;
using gfx900::Tokenizer;
using json = nlohmann::json;

// Same GGUF filenames as src/generate.cpp; the served id matches the OpenAI contract.
constexpr std::string_view weights_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
constexpr std::string_view ngram_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf";
constexpr std::string_view model_id = "qwen4-35b-a3b-gsq-rco-iq3_xxs";

constexpr std::size_t default_tokens = 128;
constexpr std::size_t max_tokens = 131072;
constexpr std::uint64_t server_context = 131072;
constexpr std::size_t max_body_bytes = 4 * 1024 * 1024; // one user message; guards absurd bodies

// Invalid UTF-8 can never reach the wire: replace turns it into U+FFFD instead
// of throwing during serialization.
std::string dump_json(const json& value) {
    return value.dump(-1, ' ', true, json::error_handler_t::replace);
}

constexpr std::string_view usage =
    "Usage: gfx900-server [--models DIR] [--port N] [--hip] [--exact] [--spec N]\n"
    "\n"
    "  --models DIR   models directory (default: models)\n"
    "  --port N       TCP port on 127.0.0.1 (default: 8080)\n"
    "  --hip          run on the gfx900 GPU (fast mode by default; build with\n"
    "                 -DGFX900_ROCM_SDK; CPU-only builds reject the flag)\n"
    "  --exact        with --hip, use the legacy bit-exact IQ3_XXS/Q6_K path\n"
    "  --spec N       MTP speculative draft length 0..4 (default: 1 with --hip)\n";

double milliseconds(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Invalid chat-completions input; answered as an OpenAI 400.
struct InvalidRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Options {
    std::filesystem::path models_dir = "models";
    int port = 8080;
    bool hip = false;
    bool exact = false;
    int spec = -1;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto value = [&]() {
            if (i + 1 == argc) throw UsageError(std::string(arg) + " requires a value");
            return std::string_view(argv[++i]);
        };
        if (arg == "--models") {
            options.models_dir = value();
        } else if (arg == "--port") {
            const auto text = value();
            int port = 0;
            const auto [last, error] = std::from_chars(text.data(), text.data() + text.size(), port);
            if (error != std::errc() || last != text.data() + text.size() || port < 1 || port > 65535) {
                throw UsageError("--port must be an integer in 1..65535");
            }
            options.port = port;
        } else if (arg == "--hip") {
            options.hip = true;
        } else if (arg == "--exact") {
            options.exact = true;
        } else if (arg == "--spec") {
            const auto text = value();
            int spec = -1;
            const auto [last, error] = std::from_chars(text.data(), text.data() + text.size(), spec);
            if (error != std::errc() || last != text.data() + text.size() || spec < 0 || spec > 4) {
                throw UsageError("--spec must be an integer in 0..4");
            }
            options.spec = spec;
        } else {
            throw UsageError("unknown option " + std::string(arg));
        }
    }
    return options;
}

// Buffer only a UTF-8 sequence that might finish in the next token. JSON
// serialization replaces malformed bytes the same way for both response modes.
std::string drain_utf8(std::string& pending, std::string_view bytes) {
    pending.append(bytes);
    if (pending.empty()) return {};

    std::size_t start = pending.size() - 1;
    while (start > 0 && pending.size() - start < 4 &&
           (static_cast<std::uint8_t>(pending[start]) & 0xc0) == 0x80) {
        --start;
    }
    const auto lead = static_cast<std::uint8_t>(pending[start]);
    const std::size_t width = lead < 0xc2 || lead > 0xf4 ? 1 :
                              lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    const auto suffix = pending.size() - start;
    bool split = suffix < width;
    if (split && suffix > 1) {
        const auto second = static_cast<std::uint8_t>(pending[start + 1]);
        split = (lead != 0xe0 || second >= 0xa0) && (lead != 0xed || second < 0xa0) &&
                (lead != 0xf0 || second >= 0x90) && (lead != 0xf4 || second < 0x90);
    }
    const auto count = split ? start : pending.size();
    auto content = pending.substr(0, count);
    pending.erase(0, count);
    return content;
}

// Streaming state; the per-request TextModel lives here so it outlives the handler.
struct StreamState {
    std::string id;
    std::int64_t created = 0;
    ChatPrompt prompt;
    std::size_t limit = 0;
    std::unique_ptr<TextModel> model;
    std::unique_ptr<GreedyGenerator> generator;
    std::string pending;
    std::size_t completion_tokens = 0;
    int spec_k = 0;
    bool use_mtp = false;
    double decode_ms = 0.0;
    std::size_t decode_steps = 0;
    std::vector<std::uint32_t> queued;
    std::size_t q_pos = 0;
    std::uint32_t next_tok = 0;
    bool done_eog = false;
};

struct ChatParams {
    std::string prompt;
    std::size_t limit = default_tokens;
    bool stream = false;
};

bool serve(const Options& options) {
    const GgufFile weights(options.models_dir / weights_name);
    const GgufFile shard(options.models_dir / ngram_name);
    const Tokenizer tokenizer(weights);
    const auto eog = gfx900::eog_ids(tokenizer);
    const auto model_context = weights.metadata_unsigned("qwen4exp.context_length");
    if (!model_context || *model_context == 0) {
        throw std::runtime_error("weights lack qwen4exp.context_length");
    }
    const auto context = std::min(*model_context, server_context);

    std::unique_ptr<gfx900::HipExperts> hip;
    std::unique_ptr<gfx900::HipFastContext> fast_ctx;
    if (options.hip && options.exact) {
        hip = std::make_unique<gfx900::HipExperts>();
    } else if (options.hip) {
        fast_ctx = std::make_unique<gfx900::HipFastContext>(weights);
    }

    const auto make_model = [&]() {
        return fast_ctx ? std::make_unique<TextModel>(weights, shard, fast_ctx.get())
                        : std::make_unique<TextModel>(weights, shard, hip.get());
    };

    const int spec_k = (options.spec >= 0) ? options.spec : ((options.hip && !options.exact) ? 1 : 0);

    // Preload before listening: one TextModel validates and uploads the HIP weights.
    // Per-request models reuse the resident tensors through the same backend.
    {
        const auto preload = make_model();
        if (hip) {
            std::cerr << "hip_resident_bytes=" << hip->resident_bytes()
                      << " hip_resident_tensors=" << hip->resident_tensors() << '\n';
        }
    }

    httplib::Server server;
    // One worker: requests serialize, so exactly one inference runs at a time.
    server.new_task_queue = [] { return new httplib::ThreadPool(1); };
    // One request per connection: an idle keep-alive must not park the single worker.
    server.set_keep_alive_max_count(1);
    server.set_tcp_nodelay(true);
    server.set_payload_max_length(max_body_bytes);

    std::uint64_t ids = 0;

    const auto send_error = [](httplib::Response& res, int status, const std::string& type,
                               const std::string& message) {
        res.status = status;
        json body;
        body["error"] = json{{"message", message}, {"type", type}};
        body["type"] = type; // some OpenAI clients read the type from the top level
        res.set_content(dump_json(body), "application/json");
    };

    server.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(dump_json(json{{"object", "list"},
                                      {"data", json::array({json{{"id", model_id}, {"object", "model"},
                                                                 {"created", std::time(nullptr)},
                                                                 {"owned_by", "gfx900"}}})}}),
                        "application/json");
    });

    const auto validate = [](const json& request) {
        if (!request.is_object()) throw InvalidRequest("request body must be a JSON object");
        const auto model = request.find("model");
        if (model == request.end() || !model->is_string() || model->get<std::string>() != model_id) {
            throw InvalidRequest("unsupported model; this server only serves " + std::string(model_id));
        }
        const auto messages = request.find("messages");
        if (messages == request.end() || !messages->is_array() || messages->size() != 1) {
            throw InvalidRequest("messages must hold exactly one user message; chat history is not supported");
        }
        const auto& message = messages->at(0);
        if (!message.is_object()) throw InvalidRequest("each message must be a JSON object");
        const auto role = message.find("role");
        if (role == message.end() || !role->is_string() || role->get<std::string>() != "user") {
            throw InvalidRequest("only a single user message is supported");
        }
        const auto content = message.find("content");
        if (content == message.end() || !content->is_string()) {
            throw InvalidRequest("images are not supported; message content must be a plain text string");
        }
        ChatParams params;
        params.prompt = content->get<std::string>();
        if (const auto temperature = request.find("temperature");
            temperature != request.end() && (!temperature->is_number() || temperature->get<double>() != 0)) {
            throw InvalidRequest("only temperature=0 is supported; decoding is greedy");
        }
        // Both names are accepted; max_completion_tokens wins when both are present.
        for (const auto key : {"max_tokens", "max_completion_tokens"}) {
            const auto field = request.find(key);
            if (field == request.end()) continue;
            if (!field->is_number_integer() || field->get<std::uint64_t>() == 0 ||
                field->get<std::uint64_t>() > max_tokens) {
                throw InvalidRequest(std::string(key) + " must be an integer in 1.." + std::to_string(max_tokens));
            }
            params.limit = field->get<std::size_t>();
        }
        if (const auto stream = request.find("stream"); stream != request.end()) {
            if (!stream->is_boolean()) throw InvalidRequest("stream must be a boolean");
            params.stream = stream->get<bool>();
        }
        return params;
    };

    const auto complete = [&](const std::string& id, const ChatPrompt& prompt, const ChatParams& params,
                              const httplib::Request& req, httplib::Response& res) {
        const auto alive = [&] { return !req.is_connection_closed(); };
        if (!alive()) return;
        auto model = make_model();
        GreedyGenerator generator(*model, eog);
        auto* fast = model->fast_state();
        const bool use_mtp = (spec_k > 0 && fast && fast->has_mtp());
        if (use_mtp) fast->set_mtp_enabled(true);
        std::uint32_t candidate = generator.prefill(prompt, {}, 0, 0, alive);
        std::vector<std::uint32_t> generated;
        double decode_ms = 0.0;
        std::size_t decode_steps = 0;
        if (use_mtp) {
            while (!generator.is_eog(candidate)) {
                generated.push_back(candidate);
                if (generated.size() == params.limit) break;
                if (!alive()) return;
                const auto t0 = std::chrono::steady_clock::now();
                const auto batch = fast->step_spec(candidate, spec_k);
                decode_ms += milliseconds(t0, std::chrono::steady_clock::now());
                ++decode_steps;
                bool stop = false;
                for (std::size_t j = 0; j + 1 < batch.size(); ++j) {
                    if (generator.is_eog(batch[j]) || generated.size() == params.limit) {
                        stop = true;
                        break;
                    }
                    generated.push_back(batch[j]);
                    if (generated.size() == params.limit) {
                        stop = true;
                        break;
                    }
                }
                if (stop) break;
                candidate = batch.back();
            }
            const auto st = fast->spec_stats();
            const double acc = st.drafted ? (100.0 * static_cast<double>(st.accepted) / st.drafted) : 0.0;
            const double tpc = st.cycles ? (static_cast<double>(st.emitted) / st.cycles) : 0.0;
            std::cerr << std::fixed << std::setprecision(1)
                      << "image_ms=0.0 text_tokens=" << prompt.text_tokens
                      << " prefill_ms=" << generator.prefill_ms()
                      << " decode_ms=" << decode_ms << " decode_steps=" << decode_steps
                      << " generated_tokens=" << generated.size()
                      << " spec_k=" << spec_k << " spec_accept=" << acc << "%"
                      << std::setprecision(2) << " tok_per_cyc=" << tpc << '\n';
        } else {
            while (!generator.is_eog(candidate)) {
                generated.push_back(candidate);
                if (generated.size() == params.limit) break;
                if (!alive()) return;
                candidate = generator.next();
            }
            std::cerr << std::fixed << std::setprecision(1)
                      << "image_ms=0.0 text_tokens=" << prompt.text_tokens
                      << " prefill_ms=" << generator.prefill_ms()
                      << " decode_ms=" << generator.decode_ms()
                      << " decode_steps=" << generator.decode_steps()
                      << " generated_tokens=" << generated.size() << '\n';
        }
        const json response = {
            {"id", id},
            {"object", "chat.completion"},
            {"created", std::time(nullptr)},
            {"model", model_id},
            {"choices", json::array({json{
                {"index", 0},
                {"message", {{"role", "assistant"}, {"content", tokenizer.decode(generated)}, {"refusal", json()}}},
                {"finish_reason", generated.size() == params.limit ? "length" : "stop"},
                {"logprobs", json()}}})},
            {"usage", {{"prompt_tokens", prompt.text_tokens},
                       {"completion_tokens", generated.size()},
                       {"total_tokens", prompt.text_tokens + generated.size()}}},
        };
        res.set_content(dump_json(response), "application/json");
    };

    const auto stream = [&](const std::string& id, const ChatPrompt& prompt, const ChatParams& params,
                            httplib::Response& res) {
        auto state = std::make_shared<StreamState>();
        state->id = id;
        state->created = std::time(nullptr);
        state->prompt = prompt;
        state->limit = params.limit;
        state->model = make_model();
        state->generator = std::make_unique<GreedyGenerator>(*state->model, eog);
        auto* fast = state->model->fast_state();
        state->spec_k = spec_k;
        state->use_mtp = (spec_k > 0 && fast && fast->has_mtp());
        if (state->use_mtp) fast->set_mtp_enabled(true);

        const auto finish = [](StreamState& state, httplib::DataSink& sink, const char* reason) {
            // A character split across tokens ends here; replace sanitizes the tail.
            json delta = json::object();
            if (!state.pending.empty()) delta["content"] = state.pending;
            if (state.completion_tokens == 0) delta["role"] = "assistant";
            const json chunk = {
                {"id", state.id}, {"object", "chat.completion.chunk"}, {"created", state.created},
                {"model", model_id},
                {"choices", json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", reason}}})}};
            const std::string event = "data: " + dump_json(chunk) + "\n\n" "data: [DONE]\n\n";
            if (!sink.write(event.data(), event.size())) return false;
            std::cerr << std::fixed << std::setprecision(1)
                      << "image_ms=0.0 text_tokens=" << state.prompt.text_tokens
                      << " prefill_ms=" << state.generator->prefill_ms()
                      << " decode_ms=" << (state.use_mtp ? state.decode_ms : state.generator->decode_ms())
                      << " decode_steps=" << (state.use_mtp ? state.decode_steps : state.generator->decode_steps())
                      << " generated_tokens=" << state.completion_tokens;
            if (state.use_mtp) std::cerr << " spec_k=" << state.spec_k;
            std::cerr << '\n';
            sink.done();
            return true;
        };

        // One SSE event per provider call. httplib checks the peer between calls, so
        // a disconnect stops generation instead of draining the remaining tokens.
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [state, finish, &tokenizer](std::size_t, httplib::DataSink& sink) {
                // The provider runs outside the handler's try/catch; an exception
                // here would escape into the worker thread, so abort the stream.
                try {
                    if (state->completion_tokens == state->limit || state->done_eog) {
                        return finish(*state, sink, state->done_eog ? "stop" : "length");
                    }
                    const bool first = state->completion_tokens == 0;
                    std::uint32_t candidate = 0;
                    if (state->use_mtp) {
                        if (first) {
                            candidate = state->generator->prefill(state->prompt, {}, 0, 0, sink.is_writable);
                            state->next_tok = candidate;
                        } else {
                            if (state->q_pos >= state->queued.size()) {
                                auto* fast = state->model->fast_state();
                                const auto t0 = std::chrono::steady_clock::now();
                                state->queued = fast->step_spec(state->next_tok, state->spec_k);
                                state->decode_ms += milliseconds(t0, std::chrono::steady_clock::now());
                                ++state->decode_steps;
                                state->q_pos = 0;
                                state->next_tok = state->queued.back();
                            }
                            candidate = state->queued[state->q_pos++];
                        }
                    } else {
                        candidate = first
                            ? state->generator->prefill(state->prompt, {}, 0, 0, sink.is_writable)
                            : state->generator->next();
                    }
                    if (state->generator->is_eog(candidate)) {
                        state->done_eog = true;
                        return finish(*state, sink, "stop");
                    }
                    const std::array<std::uint32_t, 1> token{candidate};
                    const std::string content = drain_utf8(state->pending, tokenizer.decode(token));
                    ++state->completion_tokens;
                    json delta = {{"content", content}};
                    if (first) delta["role"] = "assistant";
                    const json chunk = {
                        {"id", state->id}, {"object", "chat.completion.chunk"}, {"created", state->created},
                        {"model", model_id},
                        {"choices", json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", json()}}})}};
                    const std::string event = "data: " + dump_json(chunk) + "\n\n";
                    return sink.write(event.data(), event.size());
                } catch (const std::exception& error) {
                    std::cerr << "gfx900-server: stream aborted: " << error.what() << '\n';
                    return false;
                }
            });
    };

    server.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json request;
        try {
            request = json::parse(req.body);
        } catch (const json::exception&) {
            send_error(res, 400, "invalid_request_error", "request body is not valid JSON");
            return;
        }
        try {
            const auto params = validate(request);
            const ChatPrompt prompt = gfx900::chat_prompt(tokenizer, params.prompt, false);
            const std::uint64_t cells = static_cast<std::uint64_t>(prompt.text_tokens) + params.limit;
            if (cells > context) {
                throw InvalidRequest("prompt plus max_tokens exceeds the " + std::to_string(context) +
                                    " token context");
            }
            const auto id = "chatcmpl-" + std::to_string(ids++);
            if (params.stream) {
                stream(id, prompt, params, res);
            } else {
                complete(id, prompt, params, req, res);
            }
        } catch (const InvalidRequest& error) {
            send_error(res, 400, "invalid_request_error", error.what());
        } catch (const std::exception& error) {
            if (!req.is_connection_closed()) send_error(res, 500, "server_error", error.what());
        }
    });

    return server.listen("127.0.0.1", options.port);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return EXIT_SUCCESS;
    }
    try {
        const auto options = parse(argc, argv);
        if (!serve(options)) {
            std::cerr << "gfx900-server: cannot listen on 127.0.0.1:" << options.port << '\n';
            return EXIT_FAILURE;
        }
    } catch (const UsageError& error) {
        std::cerr << "gfx900-server: " << error.what() << '\n' << usage;
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "gfx900-server: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
