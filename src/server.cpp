// gfx900-server: OpenAI-compatible multimodal endpoint for Qwen4-35B-A3B GSQ-RCO IQ3_XXS.
// GET /v1/models and POST /v1/chat/completions on 127.0.0.1 only. Chat messages can
// carry data-URI images in ordered content parts; the CPU vision service projects them
// (with an in-RAM LRU cache) and the prompt prefills text and image segments. Greedy
// decoding matches gfx900-generate. The GGUFs, tokenizer, projector and resident HIP
// experts outlive every request; each request builds a fresh TextModel, and HipExperts
// deduplicates registration by tensor pointer, so nothing reloads. One request runs
// at a time.

#include "chat.hpp"
#include "gguf.hpp"
#include "hip_experts.hpp"
#include "hip_fast.hpp"
#include "monitor.hpp"
#include "monitor_ui.hpp"
#include "openai_chat.hpp"
#include "text_model.hpp"
#include "tokenizer.hpp"
#include "vision_service.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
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
constexpr std::string_view projector_name = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";

constexpr std::size_t default_tokens = 16384;
constexpr std::size_t max_tokens = 131072;
constexpr std::uint64_t server_context = 131072;
constexpr std::size_t max_body_bytes = 32 * 1024 * 1024; // guards absurd multi-turn + tool bodies

// Invalid UTF-8 can never reach the wire: replace turns it into U+FFFD instead
// of throwing during serialization.
std::string dump_json(const json& value) {
    return value.dump(-1, ' ', true, json::error_handler_t::replace);
}

constexpr std::string_view usage =
    "Usage: gfx900-server [--models DIR] [--projector FILE] [--host ADDR] [--port N] [--hip] [--exact] [--spec N]\n"
    "                     [--metrics-log FILE] [--monitor-dir DIR]\n"
    "\n"
    "  --models DIR       models directory (default: models)\n"
    "  --projector FILE   vision projector GGUF (default: DIR/mmproj-Qwen4-35B-A3B-Q8_0.gguf)\n"
    "  --host ADDR        bind address (default: 127.0.0.1)\n"
    "  --port N           TCP port (default: 8080)\n"
    "  --hip              run on the gfx900 GPU (fast mode by default; build with\n"
    "                     -DGFX900_ROCM_SDK; CPU-only builds reject the flag)\n"
    "  --exact            with --hip, use the legacy bit-exact IQ3_XXS/Q6_K path\n"
    "  --spec N           MTP speculative draft length 0..4 (default: 1 with --hip)\n"
    "  --spec-min-p F     MTP confidence gate 0.0..1.0 (default: 0.50 when spec>=2)\n"
    "  --metrics-log FILE append request history JSONL to FILE and reload on start\n"
    "  --monitor-dir DIR  optional directory with index.html overriding embedded UI\n";

double milliseconds(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

gfx900::CacheSnapshot to_cache_snapshot(const gfx900::HipFastContext* fast_ctx) {
    if (!fast_ctx) return {};
    const auto t = fast_ctx->telemetry();
    gfx900::CacheSnapshot c;
    c.vram_alloc_bytes = t.vram_alloc_bytes;
    c.arena_bytes = t.arena_bytes;
    c.zero_copy = t.zero_copy;
    c.cache_slots = t.cache_slots;
    c.cache_filled = t.cache_filled;
    c.cache_slot_bytes = t.cache_slot_bytes;
    c.cache_promotions = t.cache_promotions;
    c.decode_hits = t.decode_hits;
    c.decode_misses = t.decode_misses;
    c.prefill_hits = t.prefill_hits;
    c.prefill_misses = t.prefill_misses;
    c.mtp_present = t.mtp_present;
    c.mtp_cache_slots = t.mtp_cache_slots;
    c.mtp_cache_filled = t.mtp_cache_filled;
    c.mtp_cache_hits = t.mtp_cache_hits;
    c.mtp_cache_misses = t.mtp_cache_misses;
    c.mtp_cache_promos = t.mtp_cache_promos;
    return c;
}

gfx900::SpecSnapshot to_spec_snapshot(const gfx900::HipFastState::SpecStats& st) {
    return {st.cycles, st.drafted, st.accepted, st.emitted};
}

std::optional<std::string> read_file_opt(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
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
    std::optional<std::filesystem::path> projector;
    std::string host = "127.0.0.1";
    int port = 8080;
    bool hip = false;
    bool exact = false;
    int spec = -1;
    float spec_min_p = -1.0f;
    std::filesystem::path metrics_log;
    std::filesystem::path monitor_dir;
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
        } else if (arg == "--projector") {
            options.projector = std::filesystem::path(value());
        } else if (arg == "--host") {
            options.host = std::string(value());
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
        } else if (arg == "--spec-min-p") {
            const auto text = value();
            float p = -1.0f;
            const auto [last, error] = std::from_chars(text.data(), text.data() + text.size(), p);
            if (error != std::errc() || last != text.data() + text.size() || p < 0.0f || p > 1.0f) {
                throw UsageError("--spec-min-p must be a float in 0.0..1.0");
            }
            options.spec_min_p = p;
        } else if (arg == "--metrics-log") {
            options.metrics_log = value();
        } else if (arg == "--monitor-dir") {
            options.monitor_dir = value();
        } else {
            throw UsageError("unknown option " + std::string(arg));
        }
    }
    return options;
}

// Streaming state; the per-request TextModel lives here so it outlives the handler.
struct StreamState {
    std::string id;
    std::int64_t created = 0;
    ChatPrompt prompt;
    gfx900::OpenAiChatRequest req;
    std::size_t limit = 0;
    std::unique_ptr<TextModel> model;
    std::unique_ptr<GreedyGenerator> generator;
    std::unique_ptr<gfx900::Qwen4OutputParser> parser;
    bool sent_role = false;
    std::size_t emitted_tool_calls = 0;
    std::string content_tail;
    std::size_t prompt_tokens = 0;
    std::vector<std::shared_ptr<const gfx900::ProjectedImage>> images;
    double image_ms = 0.0;
    std::size_t completion_tokens = 0;
    int spec_k = 0;
    bool use_mtp = false;
    double decode_ms = 0.0;
    std::size_t decode_steps = 0;
    std::vector<std::uint32_t> queued;
    std::size_t q_pos = 0;
    std::uint32_t next_tok = 0;
    bool done_eog = false;
    bool stopped_seq = false;
    std::unique_lock<std::mutex> inference_lock;
    std::unique_ptr<gfx900::Monitor::RequestGuard> guard;
};

bool serve(const Options& options) {
    const GgufFile weights(options.models_dir / weights_name);
    const GgufFile shard(options.models_dir / ngram_name);
    const Tokenizer tokenizer(weights);
    const auto eog = gfx900::eog_ids(tokenizer);
    const std::uint32_t tok_think_start = tokenizer.control("<think>");
    const std::uint32_t tok_think_end = tokenizer.control("</think>");
    const std::uint32_t tok_tool_start = tokenizer.control("<tool_call>");
    const std::uint32_t tok_tool_end = tokenizer.control("</tool_call>");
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

    // Vision projector: auto-detected in the models directory or given by --projector.
    // Runs on CPU so the resident text experts keep all their VRAM.
    const auto projector_path = options.projector.value_or(options.models_dir / std::string(projector_name));
    std::unique_ptr<gfx900::VisionService> vision;
    if (std::filesystem::exists(projector_path)) {
        vision = std::make_unique<gfx900::VisionService>(projector_path);
        std::cerr << "vision: enabled (cpu)\n";
    } else if (options.projector) {
        throw std::runtime_error("projector not found: " + projector_path.string());
    } else {
        std::cerr << "vision: disabled (no projector)\n";
    }

    const int spec_k = (options.spec >= 0) ? options.spec : ((options.hip && !options.exact) ? 1 : 0);
    const float spec_min_p = (options.spec_min_p >= 0.0f) ? options.spec_min_p : (spec_k >= 2 ? 0.50f : 0.0f);

    // Preload before listening: one TextModel validates and uploads the HIP weights.
    // Per-request models reuse the resident tensors through the same backend.
    std::size_t resident_bytes = 0;
    std::size_t resident_tensors = 0;
    bool mtp_available = false;
    {
        const auto preload = make_model();
        if (hip) {
            resident_bytes = hip->resident_bytes();
            resident_tensors = hip->resident_tensors();
            std::cerr << "hip_resident_bytes=" << resident_bytes
                      << " hip_resident_tensors=" << resident_tensors << '\n';
        } else if (fast_ctx) {
            resident_bytes = fast_ctx->resident_bytes();
            resident_tensors = fast_ctx->resident_tensors();
            mtp_available = preload->fast_state() && preload->fast_state()->has_mtp();
        }
    }

    const auto get_cache_snap = [&]() { return to_cache_snapshot(fast_ctx.get()); };
    gfx900::EngineInfo engine_info;
    engine_info.model_id = std::string(model_id);
    engine_info.backend = fast_ctx ? "hip-fast" : (hip ? "hip-exact" : "cpu");
    engine_info.host = options.host;
    engine_info.port = options.port;
    engine_info.spec_k = spec_k;
    engine_info.mtp_available = mtp_available;
    engine_info.context_limit = context;
    engine_info.resident_bytes = resident_bytes;
    engine_info.resident_tensors = resident_tensors;

    gfx900::Monitor monitor(engine_info, get_cache_snap(), options.metrics_log);

    httplib::Server server;
    // Multi-threaded HTTP pool so /monitor and /api/metrics stay responsive while
    // inference runs; inference itself is strictly serialized by inference_mutex.
    server.new_task_queue = [] { return new httplib::ThreadPool(8); };
    // One request per connection: an idle keep-alive must not park a worker.
    server.set_keep_alive_max_count(1);
    server.set_tcp_nodelay(true);
    server.set_payload_max_length(max_body_bytes);

    std::mutex inference_mutex;
    std::atomic<std::uint64_t> ids{0};
    std::atomic<int> sse_clients{0};

    server.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_redirect("/monitor", 302);
    });

    server.Get("/monitor", [&](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        if (!options.monitor_dir.empty()) {
            if (const auto custom = read_file_opt(options.monitor_dir / "index.html")) {
                res.set_content(*custom, "text/html; charset=utf-8");
                return;
            }
        }
        const auto html = gfx900::monitor_html();
        res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    });

    server.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        res.set_content(monitor.health_json(), "application/json");
    });

    server.Get("/api/metrics", [&](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        res.set_header("Access-Control-Allow-Origin", "*");
        monitor.update_cache(get_cache_snap());
        res.set_content(monitor.snapshot_json(), "application/json");
    });

    server.Get("/api/history", [&](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        res.set_header("Access-Control-Allow-Origin", "*");
        std::size_t limit = gfx900::Monitor::kMaxHistory;
        if (req.has_param("limit")) {
            const auto text = req.get_param_value("limit");
            std::size_t parsed = 0;
            const auto [last, ec] = std::from_chars(text.data(), text.data() + text.size(), parsed);
            if (ec == std::errc() && last == text.data() + text.size() && parsed > 0) {
                limit = std::min(parsed, gfx900::Monitor::kMaxHistory);
            }
        }
        res.set_content(monitor.history_json(limit), "application/json");
    });

    server.Post("/api/metrics/reset", [&](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        res.set_header("Access-Control-Allow-Origin", "*");
        monitor.reset();
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    server.Get("/api/metrics/stream", [&](const httplib::Request&, httplib::Response& res) {
        int cur = sse_clients.load();
        while (cur < 2 && !sse_clients.compare_exchange_weak(cur, cur + 1)) {}
        if (cur >= 2) {
            res.status = 503;
            res.set_content("{\"error\":\"too many metric stream clients\"}", "application/json");
            return;
        }
        struct SseLease {
            std::atomic<int>& counter;
            ~SseLease() { --counter; }
        };
        auto lease = std::make_shared<SseLease>(sse_clients);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&monitor, &get_cache_snap, lease](std::size_t, httplib::DataSink& sink) {
                if (!sink.is_writable()) return false;
                monitor.update_cache(get_cache_snap());
                const std::string payload = "event: metrics\ndata: " + monitor.snapshot_json() + "\n\n";
                if (!sink.write(payload.data(), payload.size())) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                return sink.is_writable();
            });
    });

    const auto set_cors = [](httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    };

    const auto send_error = [&set_cors](httplib::Response& res, int status, const std::string& type,
                                        const std::string& message) {
        set_cors(res);
        res.status = status;
        json body;
        body["error"] = json{{"message", message}, {"type", type}};
        body["type"] = type; // some OpenAI clients read the type from the top level
        res.set_content(dump_json(body), "application/json");
    };

    server.Options("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.status = 204;
    });
    server.Options("/v1/chat/completions", [&](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.status = 204;
    });

    server.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.set_content(dump_json(json{{"object", "list"},
                                      {"data", json::array({json{{"id", model_id}, {"object", "model"},
                                                                 {"created", std::time(nullptr)},
                                                                 {"owned_by", "gfx900"}}})}}),
                        "application/json");
    });

    const auto append_event_text = [](const gfx900::OutputEvent& ev, std::string& reasoning, std::string& content,
                                      std::vector<gfx900::ParsedToolCall>& tool_calls) {
        if (!ev.reasoning_delta.empty()) reasoning += ev.reasoning_delta;
        if (!ev.content_delta.empty()) content += ev.content_delta;
        for (const auto& tc : ev.tool_calls) tool_calls.push_back(tc);
    };

    const auto matches_stop = [](const std::string& text, const std::vector<std::string>& stops) -> std::size_t {
        for (const auto& s : stops) {
            if (!s.empty() && text.size() >= s.size() &&
                text.compare(text.size() - s.size(), s.size(), s) == 0) {
                return s.size();
            }
        }
        return 0;
    };

    struct ResolvedImages {
        std::vector<std::shared_ptr<const gfx900::ProjectedImage>> images;
        std::size_t image_tokens = 0;
        double image_ms = 0.0;
    };
    const auto resolve_images = [&](const ChatPrompt& prompt, const std::function<bool()>& alive) {
        ResolvedImages resolved;
        for (const auto& segment : prompt.segments) {
            if (!segment.is_image()) continue;
            if (alive && !alive()) throw std::runtime_error("request cancelled");
            const auto t0 = std::chrono::steady_clock::now();
            bool cache_hit = false;
            auto projected = vision->project(*segment.image, &cache_hit);
            resolved.image_ms += milliseconds(t0, std::chrono::steady_clock::now());
            resolved.image_tokens += projected->nx * projected->ny;
            resolved.images.push_back(std::move(projected));
        }
        return resolved;
    };

    const auto complete = [&](const std::string& id, const ChatPrompt& prompt,
                              const gfx900::OpenAiChatRequest& req_obj, std::size_t limit,
                              const httplib::Request& req, httplib::Response& res) {
        const auto alive = [&] { return !req.is_connection_closed(); };
        if (!alive()) return;
        std::unique_lock<std::mutex> lock(inference_mutex);
        if (!alive()) return;
        const auto resolved = resolve_images(prompt, alive);
        const std::size_t prompt_tokens = prompt.text_tokens + resolved.image_tokens;
        if (prompt_tokens >= context) {
            throw InvalidRequest("prompt exceeds the " + std::to_string(context) + " token context");
        }
        if (prompt_tokens + limit > context) {
            if (!req_obj.max_tokens_explicit) {
                limit = static_cast<std::size_t>(context - prompt_tokens);
            } else {
                throw InvalidRequest("prompt plus max_tokens exceeds the " + std::to_string(context) +
                                     " token context");
            }
        }
        const bool has_images = !resolved.images.empty();
        auto model = make_model();
        GreedyGenerator generator(*model, eog);
        auto* fast = model->fast_state();
        const bool use_mtp = (spec_k > 0 && fast && fast->has_mtp() && !has_images);
        if (use_mtp) fast->set_mtp_enabled(true);
        gfx900::Monitor::RequestGuard guard(
            monitor, id, prompt_tokens, limit, false, use_mtp ? spec_k : 0, get_cache_snap());
        if (fast) {
            fast->set_prefill_progress([&](std::size_t n) { monitor.on_prefill_progress(n, get_cache_snap()); });
        }
        std::uint32_t candidate = 0;
        try {
            candidate = generator.prefill_resolved(prompt, resolved.images, alive);
        } catch (const std::exception& error) {
            if (!alive()) return; // destructor records aborted
            guard.fail(error.what(), {}, get_cache_snap());
            throw;
        }
        guard.on_prefill_done(generator.prefill_ms(), !generator.is_eog(candidate), get_cache_snap());

        gfx900::Qwen4OutputParser parser(tok_think_start, tok_think_end, tok_tool_start, tok_tool_end,
                                         req_obj.reasoning_effort != "off", "call_" + id + "_",
                                         req_obj.tool_schemas);
        std::string reasoning_content;
        std::string content;
        std::vector<gfx900::ParsedToolCall> tool_calls;
        std::size_t generated_count = 0;
        double decode_ms = 0.0;
        std::size_t decode_steps = 0;
        bool stopped_by_seq = false;

        auto feed_tok = [&](std::uint32_t tok) {
            const std::array<std::uint32_t, 1> arr{tok};
            append_event_text(parser.feed(tok, tokenizer.decode(arr)), reasoning_content, content, tool_calls);
            ++generated_count;
            if (!req_obj.stop.empty()) {
                if (const auto len = matches_stop(content, req_obj.stop)) {
                    content.resize(content.size() - len);
                    stopped_by_seq = true;
                    return true;
                }
            }
            return false;
        };

        if (use_mtp) {
            while (!generator.is_eog(candidate)) {
                if (feed_tok(candidate)) break;
                if (generated_count == limit) break;
                if (!alive()) return;
                std::uint32_t step_in = candidate;
                if (req_obj.reasoning_budget_tokens > 0 && parser.in_think() &&
                    parser.reasoning_tokens() >= req_obj.reasoning_budget_tokens) {
                    append_event_text(parser.force_end_think(), reasoning_content, content, tool_calls);
                    if (generated_count + 1 < limit) {
                        step_in = tok_think_end;
                        ++generated_count;
                    }
                }
                const auto prev_gen = generated_count;
                const auto t0 = std::chrono::steady_clock::now();
                const auto batch = fast->step_spec(step_in, spec_k, spec_min_p);
                const double step_ms = milliseconds(t0, std::chrono::steady_clock::now());
                decode_ms += step_ms;
                ++decode_steps;
                bool stop = false;
                for (std::size_t j = 0; j + 1 < batch.size(); ++j) {
                    if (generator.is_eog(batch[j]) || generated_count == limit) {
                        stop = true;
                        break;
                    }
                    if (feed_tok(batch[j])) {
                        stop = true;
                        break;
                    }
                    if (generated_count == limit) {
                        stop = true;
                        break;
                    }
                }
                const std::size_t added = (generated_count - prev_gen) +
                                          (!stop && !generator.is_eog(batch.back()) ? 1 : 0);
                guard.on_decode_step(added, step_ms, to_spec_snapshot(fast->spec_stats()), get_cache_snap());
                if (stop) break;
                if (req_obj.reasoning_budget_tokens > 0 && parser.in_think() &&
                    parser.reasoning_tokens() >= req_obj.reasoning_budget_tokens) {
                    append_event_text(parser.force_end_think(), reasoning_content, content, tool_calls);
                    candidate = tok_think_end;
                } else {
                    candidate = batch.back();
                }
            }
            append_event_text(parser.finish(), reasoning_content, content, tool_calls);
            const char* reason = !tool_calls.empty() ? "tool_calls"
                                 : (stopped_by_seq || generator.is_eog(candidate) ? "stop" : "length");
            const auto st = fast->spec_stats();
            const double acc = st.drafted ? (100.0 * static_cast<double>(st.accepted) / st.drafted) : 0.0;
            const double tpc = st.cycles ? (static_cast<double>(st.emitted) / st.cycles) : 0.0;
            std::cerr << std::fixed << std::setprecision(1)
                      << "image_ms=" << resolved.image_ms << " image_tokens=" << resolved.image_tokens
                      << " text_tokens=" << prompt.text_tokens
                      << " prefill_ms=" << generator.prefill_ms()
                      << " decode_ms=" << decode_ms << " decode_steps=" << decode_steps
                      << " generated_tokens=" << generated_count
                      << " spec_k=" << spec_k << " spec_accept=" << acc << "%"
                      << std::setprecision(2) << " tok_per_cyc=" << tpc << '\n';
            guard.complete(reason, generated_count, to_spec_snapshot(st), get_cache_snap());
        } else {
            while (!generator.is_eog(candidate)) {
                if (feed_tok(candidate)) break;
                if (generated_count == limit) break;
                if (!alive()) return;
                const auto t0 = std::chrono::steady_clock::now();
                if (req_obj.reasoning_budget_tokens > 0 && parser.in_think() &&
                    parser.reasoning_tokens() >= req_obj.reasoning_budget_tokens) {
                    append_event_text(parser.force_end_think(), reasoning_content, content, tool_calls);
                    candidate = generator.step_forced(tok_think_end);
                } else {
                    candidate = generator.next();
                }
                const double step_ms = milliseconds(t0, std::chrono::steady_clock::now());
                guard.on_decode_step(generator.is_eog(candidate) ? 0 : 1, step_ms, {}, get_cache_snap());
            }
            append_event_text(parser.finish(), reasoning_content, content, tool_calls);
            std::cerr << std::fixed << std::setprecision(1)
                      << "image_ms=" << resolved.image_ms << " image_tokens=" << resolved.image_tokens
                      << " text_tokens=" << prompt.text_tokens
                      << " prefill_ms=" << generator.prefill_ms()
                      << " decode_ms=" << generator.decode_ms()
                      << " decode_steps=" << generator.decode_steps()
                      << " generated_tokens=" << generated_count << '\n';
            const char* reason = !tool_calls.empty() ? "tool_calls"
                                 : (stopped_by_seq || generator.is_eog(candidate) ? "stop" : "length");
            guard.complete(reason, generated_count, {}, get_cache_snap());
        }

        const char* finish_reason = !tool_calls.empty() ? "tool_calls"
                                    : (stopped_by_seq || generated_count < limit ? "stop" : "length");
        json message = {{"role", "assistant"}, {"refusal", json()}};
        if (!tool_calls.empty()) {
            message["content"] = content.empty() ? json() : json(content);
            json tcs = json::array();
            for (const auto& tc : tool_calls) {
                tcs.push_back(json{{"id", tc.id},
                                   {"type", "function"},
                                   {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}});
            }
            message["tool_calls"] = std::move(tcs);
        } else {
            message["content"] = content;
        }
        if (!reasoning_content.empty()) {
            message["reasoning_content"] = reasoning_content;
        }

        const json response = {
            {"id", id},
            {"object", "chat.completion"},
            {"created", std::time(nullptr)},
            {"model", model_id},
            {"choices", json::array({json{
                {"index", 0},
                {"message", std::move(message)},
                {"finish_reason", finish_reason},
                {"logprobs", json()}}})},
            {"usage", {{"prompt_tokens", prompt_tokens},
                       {"completion_tokens", generated_count},
                       {"total_tokens", prompt_tokens + generated_count}}},
        };
        set_cors(res);
        res.set_content(dump_json(response), "application/json");
    };

    const auto stream = [&](const std::string& id, const ChatPrompt& prompt,
                            const gfx900::OpenAiChatRequest& req_obj, std::size_t limit, httplib::Response& res) {
        auto state = std::make_shared<StreamState>();
        state->inference_lock = std::unique_lock<std::mutex>(inference_mutex);
        const auto resolved = resolve_images(prompt, [] { return true; });
        const std::size_t prompt_tokens = prompt.text_tokens + resolved.image_tokens;
        if (prompt_tokens >= context) {
            throw InvalidRequest("prompt exceeds the " + std::to_string(context) + " token context");
        }
        if (prompt_tokens + limit > context) {
            if (!req_obj.max_tokens_explicit) {
                limit = static_cast<std::size_t>(context - prompt_tokens);
            } else {
                throw InvalidRequest("prompt plus max_tokens exceeds the " + std::to_string(context) +
                                     " token context");
            }
        }
        state->id = id;
        state->created = std::time(nullptr);
        state->prompt = prompt;
        state->req = req_obj;
        state->limit = limit;
        state->prompt_tokens = prompt_tokens;
        state->images = resolved.images;
        state->image_ms = resolved.image_ms;
        state->model = make_model();
        state->generator = std::make_unique<GreedyGenerator>(*state->model, eog);
        state->parser = std::make_unique<gfx900::Qwen4OutputParser>(
            tok_think_start, tok_think_end, tok_tool_start, tok_tool_end, req_obj.reasoning_effort != "off",
            "call_" + id + "_", req_obj.tool_schemas);
        auto* fast = state->model->fast_state();
        state->spec_k = spec_k;
        state->use_mtp = (spec_k > 0 && fast && fast->has_mtp() && state->images.empty());
        if (state->use_mtp) fast->set_mtp_enabled(true);
        state->guard = std::make_unique<gfx900::Monitor::RequestGuard>(
            monitor, id, prompt_tokens, limit, true, state->use_mtp ? spec_k : 0, get_cache_snap());
        if (fast) {
            fast->set_prefill_progress([&](std::size_t n) { monitor.on_prefill_progress(n, get_cache_snap()); });
        }

        const auto format_event_sse = [](StreamState& s, const gfx900::OutputEvent& ev) {
            std::string out;
            auto push_chunk = [&](json delta) {
                if (!s.sent_role) {
                    delta["role"] = "assistant";
                    s.sent_role = true;
                }
                const json chunk = {
                    {"id", s.id}, {"object", "chat.completion.chunk"}, {"created", s.created},
                    {"model", model_id},
                    {"choices", json::array({json{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", json()}}})}};
                out += "data: " + dump_json(chunk) + "\n\n";
            };
            if (!ev.reasoning_delta.empty()) {
                push_chunk(json{{"reasoning_content", ev.reasoning_delta}});
            }
            if (!ev.content_delta.empty()) {
                push_chunk(json{{"content", ev.content_delta}});
            }
            for (const auto& tc : ev.tool_calls) {
                const std::size_t idx = s.emitted_tool_calls++;
                push_chunk(json{{"tool_calls", json::array({json{
                    {"index", idx},
                    {"id", tc.id},
                    {"type", "function"},
                    {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}}})}});
            }
            return out;
        };

        const auto finish = [get_cache_snap, &format_event_sse](StreamState& state, httplib::DataSink& sink,
                                                                 const char* reason) {
            std::string payload = format_event_sse(state, state.parser->finish());
            const char* final_reason = state.parser->has_tool_calls() ? "tool_calls" : reason;
            json delta = json::object();
            if (!state.sent_role) {
                delta["role"] = "assistant";
                state.sent_role = true;
            }
            const json chunk = {
                {"id", state.id}, {"object", "chat.completion.chunk"}, {"created", state.created},
                {"model", model_id},
                {"choices", json::array({json{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", final_reason}}})}};
            payload += "data: " + dump_json(chunk) + "\n\n";
            if (state.req.include_usage) {
                const json usage_chunk = {
                    {"id", state.id}, {"object", "chat.completion.chunk"}, {"created", state.created},
                    {"model", model_id},
                    {"choices", json::array()},
                    {"usage", {{"prompt_tokens", state.prompt_tokens},
                               {"completion_tokens", state.completion_tokens},
                               {"total_tokens", state.prompt_tokens + state.completion_tokens}}}};
                payload += "data: " + dump_json(usage_chunk) + "\n\n";
            }
            payload += "data: [DONE]\n\n";
            if (!sink.write(payload.data(), payload.size())) return false;
            std::cerr << std::fixed << std::setprecision(1)
                      << "image_ms=" << state.image_ms << " text_tokens=" << state.prompt.text_tokens
                      << " prefill_ms=" << state.generator->prefill_ms()
                      << " decode_ms=" << (state.use_mtp ? state.decode_ms : state.generator->decode_ms())
                      << " decode_steps=" << (state.use_mtp ? state.decode_steps : state.generator->decode_steps())
                      << " generated_tokens=" << state.completion_tokens;
            if (state.use_mtp) std::cerr << " spec_k=" << state.spec_k;
            std::cerr << '\n';
            if (state.guard) {
                auto* f = state.model ? state.model->fast_state() : nullptr;
                const auto sp = (state.use_mtp && f) ? to_spec_snapshot(f->spec_stats()) : gfx900::SpecSnapshot{};
                state.guard->complete(final_reason, state.completion_tokens, sp, get_cache_snap());
            }
            sink.done();
            state.generator.reset();
            state.model.reset();
            if (state.inference_lock.owns_lock()) state.inference_lock.unlock();
            return true;
        };

        // One SSE event per provider call (looping past control/tool-buffering tokens
        // so clients don't get flooded with empty delta chunks).
        set_cors(res);
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [state, finish, format_event_sse, &matches_stop, &tokenizer, get_cache_snap, spec_min_p,
             tok_think_end](std::size_t, httplib::DataSink& sink) {
                try {
                    std::size_t max_stop_len = 0;
                    for (const auto& s : state->req.stop) max_stop_len = std::max(max_stop_len, s.size());

                    while (true) {
                        if (state->completion_tokens == state->limit || state->done_eog || state->stopped_seq) {
                            return finish(*state, sink, (state->done_eog || state->stopped_seq) ? "stop" : "length");
                        }
                        const bool first = state->completion_tokens == 0;
                        std::uint32_t candidate = 0;
                        if (state->use_mtp) {
                            if (first) {
                                candidate = state->generator->prefill_resolved(state->prompt, state->images, sink.is_writable);
                                state->next_tok = candidate;
                                state->guard->on_prefill_done(state->generator->prefill_ms(),
                                                              !state->generator->is_eog(candidate), get_cache_snap());
                            } else {
                                if (state->q_pos >= state->queued.size()) {
                                    std::string budget_sse;
                                    if (state->req.reasoning_budget_tokens > 0 && state->parser->in_think() &&
                                        state->parser->reasoning_tokens() >= state->req.reasoning_budget_tokens) {
                                        budget_sse = format_event_sse(*state, state->parser->force_end_think());
                                        state->next_tok = tok_think_end;
                                    }
                                    auto* fast = state->model->fast_state();
                                    const auto t0 = std::chrono::steady_clock::now();
                                    state->queued = fast->step_spec(state->next_tok, state->spec_k, spec_min_p);
                                    const double step_ms = milliseconds(t0, std::chrono::steady_clock::now());
                                    state->decode_ms += step_ms;
                                    ++state->decode_steps;
                                    state->q_pos = 0;
                                    state->next_tok = state->queued.back();
                                    std::size_t step_emitted = 0;
                                    for (const auto tok : state->queued) {
                                        if (state->generator->is_eog(tok)) break;
                                        if (state->completion_tokens + step_emitted >= state->limit) break;
                                        ++step_emitted;
                                    }
                                    state->guard->on_decode_step(step_emitted, step_ms,
                                                                 to_spec_snapshot(fast->spec_stats()), get_cache_snap());
                                    if (!budget_sse.empty() && !sink.write(budget_sse.data(), budget_sse.size())) {
                                        return false;
                                    }
                                }
                                candidate = state->queued[state->q_pos++];
                            }
                        } else {
                            if (first) {
                                candidate = state->generator->prefill_resolved(state->prompt, state->images, sink.is_writable);
                                state->guard->on_prefill_done(state->generator->prefill_ms(),
                                                              !state->generator->is_eog(candidate), get_cache_snap());
                            } else {
                                std::string budget_sse;
                                const auto t0 = std::chrono::steady_clock::now();
                                if (state->req.reasoning_budget_tokens > 0 && state->parser->in_think() &&
                                    state->parser->reasoning_tokens() >= state->req.reasoning_budget_tokens) {
                                    budget_sse = format_event_sse(*state, state->parser->force_end_think());
                                    candidate = state->generator->step_forced(tok_think_end);
                                } else {
                                    candidate = state->generator->next();
                                }
                                const double step_ms = milliseconds(t0, std::chrono::steady_clock::now());
                                state->guard->on_decode_step(state->generator->is_eog(candidate) ? 0 : 1, step_ms, {},
                                                             get_cache_snap());
                                if (!budget_sse.empty() && !sink.write(budget_sse.data(), budget_sse.size())) {
                                    return false;
                                }
                            }
                        }
                        if (state->generator->is_eog(candidate)) {
                            state->done_eog = true;
                            return finish(*state, sink, "stop");
                        }
                        const std::array<std::uint32_t, 1> token{candidate};
                        auto ev = state->parser->feed(candidate, tokenizer.decode(token));
                        ++state->completion_tokens;
                        if (max_stop_len > 0 && !ev.content_delta.empty()) {
                            state->content_tail += ev.content_delta;
                            if (const auto len = matches_stop(state->content_tail, state->req.stop)) {
                                if (ev.content_delta.size() >= len) {
                                    ev.content_delta.resize(ev.content_delta.size() - len);
                                } else {
                                    ev.content_delta.clear();
                                }
                                state->stopped_seq = true;
                            }
                            if (state->content_tail.size() > max_stop_len) {
                                state->content_tail.erase(0, state->content_tail.size() - max_stop_len);
                            }
                        }
                        const std::string event = format_event_sse(*state, ev);
                        if (!event.empty()) {
                            return sink.write(event.data(), event.size());
                        }
                    }
                } catch (const std::exception& error) {
                    std::cerr << "gfx900-server: stream aborted: " << error.what() << '\n';
                    if (state->guard && sink.is_writable()) {
                        state->guard->fail(error.what(), {}, get_cache_snap());
                    }
                    state->generator.reset();
                    state->model.reset();
                    if (state->inference_lock.owns_lock()) state->inference_lock.unlock();
                    return false;
                }
            });
    };

    server.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json request;
        try {
            request = json::parse(req.body);
        } catch (const json::exception&) {
            monitor.record_rejected_request(400, "request body is not valid JSON");
            send_error(res, 400, "invalid_request_error", "request body is not valid JSON");
            return;
        }
        try {
            const auto parsed =
                gfx900::parse_openai_chat_request(request, model_id, default_tokens, max_tokens);
            if (parsed.has_images() && !vision) {
                throw InvalidRequest("vision projector not loaded");
            }
            const ChatPrompt prompt = gfx900::encode_qwen4_chat(tokenizer, parsed);
            if (prompt.text_tokens >= context) {
                throw InvalidRequest("prompt exceeds the " + std::to_string(context) + " token context");
            }
            std::size_t limit = parsed.max_tokens;
            if (prompt.text_tokens + limit > context) {
                if (!parsed.max_tokens_explicit) {
                    limit = static_cast<std::size_t>(context - prompt.text_tokens);
                } else {
                    throw InvalidRequest("prompt plus max_tokens exceeds the " + std::to_string(context) +
                                         " token context");
                }
            }
            const auto id = "chatcmpl-" + std::to_string(ids.fetch_add(1));
            if (parsed.stream) {
                stream(id, prompt, parsed, limit, res);
            } else {
                complete(id, prompt, parsed, limit, req, res);
            }
        } catch (const InvalidRequest& error) {
            monitor.record_rejected_request(400, error.what());
            send_error(res, 400, "invalid_request_error", error.what());
        } catch (const std::invalid_argument& error) {
            monitor.record_rejected_request(400, error.what());
            send_error(res, 400, "invalid_request_error", error.what());
        } catch (const std::exception& error) {
            if (!req.is_connection_closed()) {
                monitor.record_rejected_request(500, error.what());
                send_error(res, 500, "server_error", error.what());
            }
        }
    });

    return server.listen(options.host, options.port);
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
            std::cerr << "gfx900-server: cannot listen on " << options.host << ':' << options.port << '\n';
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
