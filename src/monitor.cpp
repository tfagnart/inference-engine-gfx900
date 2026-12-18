#include "monitor.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

namespace gfx900 {
namespace {

std::int64_t now_epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

double ms_since(std::chrono::steady_clock::time_point start,
                std::chrono::steady_clock::time_point end) {
    return std::max(0.0, std::chrono::duration<double, std::milli>(end - start).count());
}

// Truncates UTF-8 text safely without splitting a multi-byte codepoint, collapsing
// newlines/tabs to spaces so previews stay single-line.
std::string make_prompt_preview(std::string_view text, std::size_t max_bytes = 160) {
    std::string clean;
    clean.reserve(std::min(text.size(), max_bytes + 4));
    bool prev_space = false;
    for (unsigned char ch : text) {
        if (ch == '\r' || ch == '\n' || ch == '\t') {
            if (!prev_space && !clean.empty()) {
                clean.push_back(' ');
                prev_space = true;
            }
        } else if (ch < 0x20) {
            continue;
        } else {
            clean.push_back(static_cast<char>(ch));
            prev_space = (ch == ' ');
        }
        if (clean.size() >= max_bytes + 4) break;
    }
    while (!clean.empty() && clean.back() == ' ') clean.pop_back();
    if (clean.size() <= max_bytes) return clean;

    std::size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(clean[cut]) & 0xc0u) == 0x80u) {
        --cut;
    }
    clean.resize(cut);
    clean.append("...");
    return clean;
}

class JsonWriter {
public:
    void begin_obj() { out_.push_back('{'); need_comma_.push_back(false); }
    void end_obj() { out_.push_back('}'); need_comma_.pop_back(); }
    void begin_arr() { out_.push_back('['); need_comma_.push_back(false); }
    void end_arr() { out_.push_back(']'); need_comma_.pop_back(); }

    void key(std::string_view k) {
        comma();
        write_escaped(k);
        out_.push_back(':');
        skip_next_comma_ = true;
    }

    void val(std::string_view s) {
        comma();
        write_escaped(s);
    }

    void val(const char* s) { val(std::string_view(s ? s : "")); }

    void val(bool b) {
        comma();
        out_.append(b ? "true" : "false");
    }

    void val(int v) {
        comma();
        out_.append(std::to_string(v));
    }

    void val(std::uint64_t v) {
        comma();
        out_.append(std::to_string(v));
    }

    void val(std::int64_t v) {
        comma();
        out_.append(std::to_string(v));
    }

    void val(double v) {
        comma();
        if (!std::isfinite(v)) {
            out_.append("null");
            return;
        }
        char buf[64];
        const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed, 2);
        if (ec == std::errc()) {
            out_.append(buf, ptr);
        } else {
            std::ostringstream ss;
            ss << std::fixed << std::setprecision(2) << v;
            out_.append(ss.str());
        }
    }

    void null_val() {
        comma();
        out_.append("null");
    }

    template <typename T>
    void val(const std::optional<T>& opt) {
        if (opt.has_value()) val(*opt);
        else null_val();
    }

    void kv(std::string_view k, std::string_view v) { key(k); val(v); }
    void kv(std::string_view k, const char* v) { key(k); val(v); }
    void kv(std::string_view k, bool v) { key(k); val(v); }
    void kv(std::string_view k, int v) { key(k); val(v); }
    void kv(std::string_view k, std::uint64_t v) { key(k); val(v); }
    void kv(std::string_view k, std::int64_t v) { key(k); val(v); }
    void kv(std::string_view k, double v) { key(k); val(v); }
    template <typename T>
    void kv(std::string_view k, const std::optional<T>& v) { key(k); val(v); }

    std::string take() { return std::move(out_); }

private:
    void comma() {
        if (skip_next_comma_) {
            skip_next_comma_ = false;
            return;
        }
        if (!need_comma_.empty()) {
            if (need_comma_.back()) out_.push_back(',');
            need_comma_.back() = true;
        }
    }

    void write_escaped(std::string_view s) {
        out_.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out_.append("\\\""); break;
                case '\\': out_.append("\\\\"); break;
                case '\b': out_.append("\\b"); break;
                case '\f': out_.append("\\f"); break;
                case '\n': out_.append("\\n"); break;
                case '\r': out_.append("\\r"); break;
                case '\t': out_.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        char hex[7];
                        std::snprintf(hex, sizeof(hex), "\\u%04x", c);
                        out_.append(hex);
                    } else {
                        out_.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out_.push_back('"');
    }

    std::string out_;
    std::vector<bool> need_comma_;
    bool skip_next_comma_ = false;
};

void write_request_record(JsonWriter& j, const RequestRecord& r) {
    j.begin_obj();
    j.kv("id", r.id);
    j.kv("timestamp_ms", r.timestamp_ms);
    j.kv("status", r.status);
    j.kv("finish_reason", r.finish_reason);
    j.kv("stream", r.stream);
    j.kv("prompt_preview", r.prompt_preview);
    j.kv("prompt_tokens", static_cast<std::uint64_t>(r.prompt_tokens));
    j.kv("completion_tokens", static_cast<std::uint64_t>(r.completion_tokens));
    j.kv("max_tokens", static_cast<std::uint64_t>(r.max_tokens));
    j.kv("decode_steps", static_cast<std::uint64_t>(r.decode_steps));
    j.kv("ttft_ms", r.ttft_ms);
    j.kv("prefill_ms", r.prefill_ms);
    j.kv("decode_ms", r.decode_ms);
    j.kv("total_ms", r.total_ms);
    j.kv("pp_tps", r.pp_tps);
    j.kv("decode_tps", r.decode_tps);
    j.kv("spec_k", r.spec_k);
    j.kv("mtp_cycles", r.mtp_cycles);
    j.kv("mtp_drafted", r.mtp_drafted);
    j.kv("mtp_accepted", r.mtp_accepted);
    j.kv("mtp_emitted", r.mtp_emitted);
    j.kv("mtp_accept_pct", r.mtp_accept_pct);
    j.kv("mtp_tok_per_cycle", r.mtp_tok_per_cycle);
    j.kv("cache_decode_hit_pct", r.cache_decode_hit_pct);
    j.kv("error", r.error);
    j.end_obj();
}

std::optional<std::string> read_text_file(const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) return std::nullopt;
    std::string line;
    std::getline(in, line);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

std::optional<std::uint64_t> read_u64_file(const std::filesystem::path& p) {
    const auto txt = read_text_file(p);
    if (!txt || txt->empty() || *txt == "max") return std::nullopt;
    std::uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(txt->data(), txt->data() + txt->size(), v);
    if (ec != std::errc()) return std::nullopt;
    return v;
}

std::optional<double> read_sclk_or_mclk_mhz(const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) return std::nullopt;
    std::string line;
    while (std::getline(in, line)) {
        if (line.find('*') == std::string::npos) continue;
        // Format: "4: 1590Mhz *"
        for (std::size_t i = 0; i < line.size(); ++i) {
            if (line[i] == ':') {
                ++i;
                while (i < line.size() && line[i] == ' ') ++i;
                double mhz = 0.0;
                const auto [ptr, ec] = std::from_chars(line.data() + i, line.data() + line.size(), mhz);
                if (ec == std::errc()) return mhz;
            }
        }
    }
    return std::nullopt;
}

double percentile_sorted(std::vector<double>& vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

// Lightweight flat JSON object parser used only to reload --metrics-log JSONL lines.
bool parse_flat_json_line(std::string_view line, RequestRecord& out) {
    const auto skip_ws = [&](std::size_t& i) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) ++i;
    };
    const auto parse_str = [&](std::size_t& i, std::string& s) -> bool {
        if (i >= line.size() || line[i] != '"') return false;
        ++i;
        s.clear();
        while (i < line.size()) {
            char c = line[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= line.size()) return false;
                char e = line[i++];
                switch (e) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'b': s.push_back('\b'); break;
                    case 'f': s.push_back('\f'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    case 'u':
                        if (i + 4 > line.size()) return false;
                        i += 4;
                        s.push_back('?');
                        break;
                    default: s.push_back(e); break;
                }
            } else {
                s.push_back(c);
            }
        }
        return false;
    };

    std::size_t i = 0;
    skip_ws(i);
    if (i >= line.size() || line[i] != '{') return false;
    ++i;
    RequestRecord rec;
    bool has_id = false;
    while (i < line.size()) {
        skip_ws(i);
        if (i < line.size() && line[i] == '}') {
            if (!has_id) return false;
            out = std::move(rec);
            return true;
        }
        std::string key;
        if (!parse_str(i, key)) return false;
        skip_ws(i);
        if (i >= line.size() || line[i] != ':') return false;
        ++i;
        skip_ws(i);
        if (i >= line.size()) return false;

        if (line[i] == '"') {
            std::string v;
            if (!parse_str(i, v)) return false;
            if (key == "id") { rec.id = std::move(v); has_id = true; }
            else if (key == "status") rec.status = std::move(v);
            else if (key == "finish_reason") rec.finish_reason = std::move(v);
            else if (key == "prompt_preview") rec.prompt_preview = std::move(v);
            else if (key == "error") rec.error = std::move(v);
        } else if (line.substr(i, 4) == "true") {
            i += 4;
            if (key == "stream") rec.stream = true;
        } else if (line.substr(i, 5) == "false") {
            i += 5;
            if (key == "stream") rec.stream = false;
        } else if (line.substr(i, 4) == "null") {
            i += 4;
        } else {
            std::size_t start = i;
            while (i < line.size() && line[i] != ',' && line[i] != '}' && line[i] != ' ') ++i;
            std::string_view num = line.substr(start, i - start);
            double dv = 0.0;
            std::uint64_t uv = 0;
            std::int64_t iv = 0;
            if (key == "timestamp_ms") {
                if (std::from_chars(num.data(), num.data() + num.size(), iv).ec == std::errc()) rec.timestamp_ms = iv;
            } else if (key == "prompt_tokens") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.prompt_tokens = uv;
            } else if (key == "completion_tokens") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.completion_tokens = uv;
            } else if (key == "max_tokens") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.max_tokens = uv;
            } else if (key == "decode_steps") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.decode_steps = uv;
            } else if (key == "spec_k") {
                int sv = 0;
                if (std::from_chars(num.data(), num.data() + num.size(), sv).ec == std::errc()) rec.spec_k = sv;
            } else if (key == "mtp_cycles") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.mtp_cycles = uv;
            } else if (key == "mtp_drafted") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.mtp_drafted = uv;
            } else if (key == "mtp_accepted") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.mtp_accepted = uv;
            } else if (key == "mtp_emitted") {
                if (std::from_chars(num.data(), num.data() + num.size(), uv).ec == std::errc()) rec.mtp_emitted = uv;
            } else {
                if (std::from_chars(num.data(), num.data() + num.size(), dv).ec == std::errc()) {
                    if (key == "ttft_ms") rec.ttft_ms = dv;
                    else if (key == "prefill_ms") rec.prefill_ms = dv;
                    else if (key == "decode_ms") rec.decode_ms = dv;
                    else if (key == "total_ms") rec.total_ms = dv;
                    else if (key == "pp_tps") rec.pp_tps = dv;
                    else if (key == "decode_tps") rec.decode_tps = dv;
                    else if (key == "mtp_accept_pct") rec.mtp_accept_pct = dv;
                    else if (key == "mtp_tok_per_cycle") rec.mtp_tok_per_cycle = dv;
                    else if (key == "cache_decode_hit_pct") rec.cache_decode_hit_pct = dv;
                }
            }
        }
        skip_ws(i);
        if (i < line.size() && line[i] == ',') ++i;
    }
    return false;
}

} // namespace

Monitor::RequestGuard::RequestGuard(Monitor& monitor,
                                    std::string id,
                                    std::string_view prompt_text,
                                    std::size_t prompt_tokens,
                                    std::size_t max_tokens,
                                    bool stream,
                                    int spec_k,
                                    const CacheSnapshot& cache_snap)
    : monitor_(monitor), last_cache_(cache_snap) {
    monitor_.begin_request(std::move(id), prompt_text, prompt_tokens, max_tokens, stream, spec_k, cache_snap);
}

Monitor::RequestGuard::~RequestGuard() {
    if (!finished_) {
        monitor_.finish_request("aborted", "aborted", last_completion_tokens_, "", last_spec_, last_cache_);
    }
}

void Monitor::RequestGuard::on_prefill_progress(std::size_t delta_tokens, const CacheSnapshot& cache_snap) {
    last_cache_ = cache_snap;
    monitor_.on_prefill_progress(delta_tokens, cache_snap);
}

void Monitor::RequestGuard::on_prefill_done(double prefill_ms,
                                            bool first_token_emitted,
                                            const CacheSnapshot& cache_snap) {
    last_cache_ = cache_snap;
    if (first_token_emitted) last_completion_tokens_ = 1;
    monitor_.on_prefill_done(prefill_ms, first_token_emitted, cache_snap);
}

void Monitor::RequestGuard::on_decode_step(std::size_t tokens_emitted,
                                           double step_ms,
                                           const SpecSnapshot& spec_snap,
                                           const CacheSnapshot& cache_snap) {
    last_completion_tokens_ += tokens_emitted;
    last_spec_ = spec_snap;
    last_cache_ = cache_snap;
    monitor_.on_decode_step(tokens_emitted, step_ms, spec_snap, cache_snap);
}

void Monitor::RequestGuard::complete(std::string_view finish_reason,
                                     std::size_t final_completion_tokens,
                                     const SpecSnapshot& spec_snap,
                                     const CacheSnapshot& cache_snap) {
    if (finished_) return;
    finished_ = true;
    monitor_.finish_request("completed", finish_reason, final_completion_tokens, "", spec_snap, cache_snap);
}

void Monitor::RequestGuard::fail(std::string_view error_msg,
                                 const SpecSnapshot& spec_snap,
                                 const CacheSnapshot& cache_snap) {
    if (finished_) return;
    finished_ = true;
    monitor_.finish_request("error", "error", last_completion_tokens_, error_msg, spec_snap, cache_snap);
}

Monitor::Monitor(EngineInfo engine,
                 CacheSnapshot initial_cache,
                 std::filesystem::path metrics_log_path,
                 bool start_sampler)
    : engine_(std::move(engine)),
      metrics_log_path_(std::move(metrics_log_path)),
      engine_started_at_(std::chrono::steady_clock::now()),
      engine_started_epoch_ms_(now_epoch_ms()),
      cache_(initial_cache) {
    load_history_log();
    {
        std::lock_guard<std::mutex> lock(mu_);
        hardware_ = read_hardware_locked();
        append_series_locked(hardware_);
    }
    if (start_sampler) {
        sampler_thread_ = std::thread([this] { sampler_loop(); });
    }
}

Monitor::~Monitor() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_sampler_ = true;
    }
    cv_.notify_all();
    if (sampler_thread_.joinable()) {
        sampler_thread_.join();
    }
}

void Monitor::sampler_loop() {
    std::unique_lock<std::mutex> lock(mu_);
    while (!stop_sampler_) {
        cv_.wait_for(lock, std::chrono::seconds(1), [this] { return stop_sampler_; });
        if (stop_sampler_) break;
        hardware_ = read_hardware_locked();
        append_series_locked(hardware_);
    }
}

void Monitor::sample_now() {
    std::lock_guard<std::mutex> lock(mu_);
    hardware_ = read_hardware_locked();
    append_series_locked(hardware_);
}

void Monitor::begin_request(std::string id,
                            std::string_view prompt_text,
                            std::size_t prompt_tokens,
                            std::size_t max_tokens,
                            bool stream,
                            int spec_k,
                            const CacheSnapshot& cache_snap) {
    std::lock_guard<std::mutex> lock(mu_);
    cache_ = cache_snap;
    active_ = ActiveState{};
    active_.active = true;
    active_.state = "prefill";
    active_.id = std::move(id);
    active_.prompt_preview = make_prompt_preview(prompt_text);
    active_.stream = stream;
    active_.prompt_tokens = prompt_tokens;
    active_.max_tokens = max_tokens;
    active_.spec_k = spec_k;
    active_.started_at = std::chrono::steady_clock::now();
    active_.started_epoch_ms = now_epoch_ms();
    active_.cache_at_start = cache_snap;
    ++requests_total_;
}

void Monitor::on_prefill_progress(std::size_t delta_tokens, const CacheSnapshot& cache_snap) {
    std::lock_guard<std::mutex> lock(mu_);
    cache_ = cache_snap;
    if (!active_.active || active_.state != "prefill") return;
    active_.prefill_done_tokens = std::min(active_.prompt_tokens, active_.prefill_done_tokens + delta_tokens);
    const double elapsed_ms = ms_since(active_.started_at, std::chrono::steady_clock::now());
    if (elapsed_ms > 0.0) {
        active_.live_pp_tps = static_cast<double>(active_.prefill_done_tokens) / (elapsed_ms / 1000.0);
    }
}

void Monitor::on_prefill_done(double prefill_ms, bool first_token_emitted, const CacheSnapshot& cache_snap) {
    std::lock_guard<std::mutex> lock(mu_);
    cache_ = cache_snap;
    if (!active_.active) return;
    active_.prefill_done_tokens = active_.prompt_tokens;
    active_.prefill_ms = std::max(0.0, prefill_ms);
    active_.ttft_ms = active_.prefill_ms;
    if (active_.prefill_ms > 0.0 && active_.prompt_tokens > 0) {
        active_.live_pp_tps = static_cast<double>(active_.prompt_tokens) / (active_.prefill_ms / 1000.0);
        peak_pp_tps_ = std::max(peak_pp_tps_, active_.live_pp_tps);
    }
    if (first_token_emitted) {
        active_.completion_tokens = 1;
    }
    active_.state = "decode";
    if (!active_.prefill_accounted) {
        active_.prefill_accounted = true;
        total_prompt_tokens_ += active_.prompt_tokens;
        total_prefill_ms_ += active_.prefill_ms;
        if (active_.ttft_ms > 0.0) {
            ttft_sum_ms_ += active_.ttft_ms;
            ++ttft_count_;
        }
    }
}

void Monitor::on_decode_step(std::size_t tokens_emitted,
                            double step_ms,
                            const SpecSnapshot& spec_snap,
                            const CacheSnapshot& cache_snap) {
    std::lock_guard<std::mutex> lock(mu_);
    cache_ = cache_snap;
    if (!active_.active) return;
    const auto now = std::chrono::steady_clock::now();
    const double clamped_ms = std::max(0.0, step_ms);
    active_.completion_tokens += tokens_emitted;
    ++active_.decode_steps;
    active_.decode_ms += clamped_ms;
    active_.spec = spec_snap;

    active_.decode_window.push_back({now, tokens_emitted, clamped_ms});
    while (active_.decode_window.size() > 4 &&
           ms_since(active_.decode_window.front().t, now) > 1500.0) {
        active_.decode_window.pop_front();
    }

    double win_ms = 0.0;
    std::size_t win_toks = 0;
    for (const auto& s : active_.decode_window) {
        win_ms += s.step_ms;
        win_toks += s.tokens;
    }
    if (win_ms > 0.0) {
        active_.live_decode_tps = static_cast<double>(win_toks) / (win_ms / 1000.0);
    } else if (active_.decode_ms > 0.0) {
        active_.live_decode_tps = static_cast<double>(active_.completion_tokens) / (active_.decode_ms / 1000.0);
    }
}

void Monitor::finish_request(std::string_view status,
                             std::string_view finish_reason,
                             std::size_t final_completion_tokens,
                             std::string_view error_msg,
                             const SpecSnapshot& spec_snap,
                             const CacheSnapshot& cache_snap) {
    RequestRecord rec;
    {
        std::lock_guard<std::mutex> lock(mu_);
        cache_ = cache_snap;
        if (!active_.active) return;

        const double wall_ms = ms_since(active_.started_at, std::chrono::steady_clock::now());
        if (!active_.prefill_accounted && active_.prefill_ms > 0.0) {
            total_prompt_tokens_ += active_.prompt_tokens;
            total_prefill_ms_ += active_.prefill_ms;
            if (active_.ttft_ms > 0.0) {
                ttft_sum_ms_ += active_.ttft_ms;
                ++ttft_count_;
            }
            active_.prefill_accounted = true;
        }

        const std::size_t comp_toks = std::max(active_.completion_tokens, final_completion_tokens);
        total_completion_tokens_ += comp_toks;
        if (active_.decode_ms > 0.0) {
            total_decode_tokens_ += comp_toks;
            total_decode_ms_ += active_.decode_ms;
        }
        const double active_ms = std::max(wall_ms, active_.prefill_ms + active_.decode_ms);
        total_active_ms_ += active_ms;

        total_spec_.cycles += spec_snap.cycles;
        total_spec_.drafted += spec_snap.drafted;
        total_spec_.accepted += spec_snap.accepted;
        total_spec_.emitted += spec_snap.emitted;

        if (status == "completed") ++requests_completed_;
        else if (status == "aborted") ++requests_aborted_;
        else ++requests_errors_;

        const double pp_tps = (active_.prefill_ms > 0.0 && active_.prompt_tokens > 0)
                                  ? static_cast<double>(active_.prompt_tokens) / (active_.prefill_ms / 1000.0)
                                  : 0.0;
        const double dec_tps = (active_.decode_ms > 0.0 && comp_toks > 0)
                                   ? static_cast<double>(comp_toks) / (active_.decode_ms / 1000.0)
                                   : 0.0;
        if (pp_tps > 0.0) peak_pp_tps_ = std::max(peak_pp_tps_, pp_tps);
        if (dec_tps > 0.0) peak_decode_tps_ = std::max(peak_decode_tps_, dec_tps);

        const std::uint64_t dh =
            cache_snap.decode_hits >= active_.cache_at_start.decode_hits
                ? cache_snap.decode_hits - active_.cache_at_start.decode_hits
                : 0;
        const std::uint64_t dm =
            cache_snap.decode_misses >= active_.cache_at_start.decode_misses
                ? cache_snap.decode_misses - active_.cache_at_start.decode_misses
                : 0;
        std::optional<double> cache_hit_pct;
        if (dh + dm > 0) {
            cache_hit_pct = 100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm);
        }

        rec.id = std::move(active_.id);
        rec.timestamp_ms = active_.started_epoch_ms;
        rec.status = std::string(status);
        rec.finish_reason = std::string(finish_reason);
        rec.stream = active_.stream;
        rec.prompt_preview = std::move(active_.prompt_preview);
        rec.prompt_tokens = active_.prompt_tokens;
        rec.completion_tokens = comp_toks;
        rec.max_tokens = active_.max_tokens;
        rec.decode_steps = active_.decode_steps;
        rec.ttft_ms = active_.ttft_ms;
        rec.prefill_ms = active_.prefill_ms;
        rec.decode_ms = active_.decode_ms;
        rec.total_ms = wall_ms;
        rec.pp_tps = pp_tps;
        rec.decode_tps = dec_tps;
        rec.spec_k = active_.spec_k;
        rec.mtp_cycles = spec_snap.cycles;
        rec.mtp_drafted = spec_snap.drafted;
        rec.mtp_accepted = spec_snap.accepted;
        rec.mtp_emitted = spec_snap.emitted;
        rec.mtp_accept_pct =
            spec_snap.drafted ? (100.0 * static_cast<double>(spec_snap.accepted) / spec_snap.drafted) : 0.0;
        rec.mtp_tok_per_cycle =
            spec_snap.cycles ? (static_cast<double>(spec_snap.emitted) / spec_snap.cycles) : 0.0;
        rec.cache_decode_hit_pct = cache_hit_pct;
        rec.error = std::string(error_msg);

        history_.push_front(rec);
        while (history_.size() > kMaxHistory) {
            history_.pop_back();
        }
        active_ = ActiveState{};
    }
    append_history_log(rec);
}

void Monitor::record_rejected_request(int status_code, std::string_view error_msg) {
    RequestRecord rec;
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++requests_total_;
        ++requests_errors_;
        ++rejected_counter_;
        rec.id = "err-" + std::to_string(rejected_counter_);
        rec.timestamp_ms = now_epoch_ms();
        rec.status = "error";
        rec.finish_reason = "http_" + std::to_string(status_code);
        rec.error = std::string(error_msg);
        rec.prompt_preview = make_prompt_preview(error_msg);
        history_.push_front(rec);
        while (history_.size() > kMaxHistory) {
            history_.pop_back();
        }
    }
    append_history_log(rec);
}

void Monitor::update_cache(const CacheSnapshot& cache_snap) {
    std::lock_guard<std::mutex> lock(mu_);
    cache_ = cache_snap;
}

void Monitor::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    requests_total_ = active_.active ? 1 : 0;
    requests_completed_ = 0;
    requests_aborted_ = 0;
    requests_errors_ = 0;
    total_prompt_tokens_ = 0;
    total_completion_tokens_ = 0;
    total_decode_tokens_ = 0;
    total_prefill_ms_ = 0.0;
    total_decode_ms_ = 0.0;
    total_active_ms_ = 0.0;
    ttft_sum_ms_ = 0.0;
    ttft_count_ = 0;
    peak_pp_tps_ = 0.0;
    peak_decode_tps_ = 0.0;
    total_spec_ = SpecSnapshot{};
    history_.clear();
    series_.clear();
    append_series_locked(hardware_);
}

HardwareSnapshot Monitor::read_hardware_locked() {
    HardwareSnapshot hw;

    // 1. Auto-detect AMD GPU sysfs once
    if (!drm_probed_) {
        drm_probed_ = true;
        std::error_code ec;
        const std::filesystem::path drm_root("/sys/class/drm");
        if (std::filesystem::exists(drm_root, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(drm_root, ec)) {
                const auto name = entry.path().filename().string();
                if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
                const auto dev = entry.path() / "device";
                const auto vendor = read_text_file(dev / "vendor");
                if (vendor && *vendor == "0x1002") {
                    drm_device_path_ = dev.string();
                    const auto hwmon_root = dev / "hwmon";
                    if (std::filesystem::exists(hwmon_root, ec)) {
                        for (const auto& hm : std::filesystem::directory_iterator(hwmon_root, ec)) {
                            if (hm.is_directory(ec)) {
                                drm_hwmon_path_ = hm.path().string();
                                break;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    if (!drm_device_path_.empty()) {
        const std::filesystem::path dev(drm_device_path_);
        hw.gpu.available = true;
        hw.gpu.card = dev.parent_path().filename().string();
        hw.gpu.vram_used_bytes = read_u64_file(dev / "mem_info_vram_used");
        hw.gpu.vram_total_bytes = read_u64_file(dev / "mem_info_vram_total");
        if (const auto busy = read_u64_file(dev / "gpu_busy_percent")) {
            hw.gpu.busy_pct = static_cast<double>(*busy);
        }
        hw.gpu.sclk_mhz = read_sclk_or_mclk_mhz(dev / "pp_dpm_sclk");
        hw.gpu.mclk_mhz = read_sclk_or_mclk_mhz(dev / "pp_dpm_mclk");
        if (!drm_hwmon_path_.empty()) {
            const std::filesystem::path hm(drm_hwmon_path_);
            if (const auto t1 = read_u64_file(hm / "temp1_input")) hw.gpu.temp_edge_c = static_cast<double>(*t1) / 1000.0;
            if (const auto t2 = read_u64_file(hm / "temp2_input")) hw.gpu.temp_hotspot_c = static_cast<double>(*t2) / 1000.0;
            if (const auto pw = read_u64_file(hm / "power1_average")) {
                hw.gpu.power_w = static_cast<double>(*pw) / 1e6;
            } else if (const auto pi = read_u64_file(hm / "power1_input")) {
                hw.gpu.power_w = static_cast<double>(*pi) / 1e6;
            }
            if (const auto cap = read_u64_file(hm / "power1_cap")) hw.gpu.power_cap_w = static_cast<double>(*cap) / 1e6;
            hw.gpu.fan_rpm = read_u64_file(hm / "fan1_input");
        }
    }

    // 2. Process RSS from /proc/self/status
    {
        std::ifstream in("/proc/self/status");
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                std::size_t i = 6;
                while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
                std::uint64_t kb = 0;
                if (std::from_chars(line.data() + i, line.data() + line.size(), kb).ec == std::errc()) {
                    hw.host.process_rss_bytes = kb * 1024ULL;
                }
                break;
            }
        }
    }

    // 3. LXC cgroup v2 RAM limit + usage, fallback to /proc/meminfo
    const auto cg_max = read_u64_file("/sys/fs/cgroup/memory.max");
    const auto cg_cur = read_u64_file("/sys/fs/cgroup/memory.current");
    if (cg_max && cg_cur && *cg_max > 0) {
        hw.host.cgroup_limited = true;
        hw.host.ram_total_bytes = *cg_max;
        hw.host.ram_used_bytes = *cg_cur;
    } else {
        std::ifstream in("/proc/meminfo");
        std::string line;
        std::uint64_t total_kb = 0, avail_kb = 0;
        bool has_total = false, has_avail = false;
        while (std::getline(in, line)) {
            auto parse_kb = [&](std::string_view prefix, std::uint64_t& dst) -> bool {
                if (line.rfind(prefix, 0) != 0) return false;
                std::size_t i = prefix.size();
                while (i < line.size() && line[i] == ' ') ++i;
                return std::from_chars(line.data() + i, line.data() + line.size(), dst).ec == std::errc();
            };
            if (parse_kb("MemTotal:", total_kb)) has_total = true;
            else if (parse_kb("MemAvailable:", avail_kb)) has_avail = true;
            if (has_total && has_avail) break;
        }
        if (has_total) {
            hw.host.ram_total_bytes = total_kb * 1024ULL;
            if (has_avail && total_kb >= avail_kb) {
                hw.host.ram_used_bytes = (total_kb - avail_kb) * 1024ULL;
            }
        }
    }

    // 4. CPU usage delta from /proc/stat + loadavg
    {
        std::ifstream in("/proc/stat");
        std::string tag;
        std::array<std::uint64_t, 8> f{};
        if (in >> tag && tag == "cpu") {
            std::uint64_t total = 0;
            for (std::size_t i = 0; i < f.size(); ++i) {
                if (!(in >> f[i])) f[i] = 0;
                total += f[i];
            }
            const std::uint64_t idle = f[3] + f[4];
            if (cpu_prev_.valid && total > cpu_prev_.total) {
                const std::uint64_t dt = total - cpu_prev_.total;
                const std::uint64_t di = idle >= cpu_prev_.idle ? (idle - cpu_prev_.idle) : 0;
                hw.host.cpu_pct = std::clamp(100.0 * static_cast<double>(dt - di) / static_cast<double>(dt), 0.0, 100.0);
            }
            cpu_prev_ = {true, total, idle};
        }
    }
    {
        std::ifstream in("/proc/loadavg");
        double l1 = 0.0;
        if (in >> l1 && std::isfinite(l1)) hw.host.load_1m = l1;
    }

    return hw;
}

void Monitor::append_series_locked(const HardwareSnapshot& hw) {
    TimeSeriesPoint pt;
    pt.t_ms = now_epoch_ms();
    pt.state = active_.active ? active_.state : "idle";
    if (active_.active) {
        pt.pp_tps = active_.live_pp_tps;
        pt.decode_tps = active_.live_decode_tps;
    }
    pt.gpu_busy_pct = hw.gpu.busy_pct;
    if (hw.gpu.vram_used_bytes) pt.vram_mib = static_cast<double>(*hw.gpu.vram_used_bytes) / (1024.0 * 1024.0);
    pt.temp_c = hw.gpu.temp_hotspot_c ? hw.gpu.temp_hotspot_c : hw.gpu.temp_edge_c;
    pt.power_w = hw.gpu.power_w;
    if (cache_.decode_hits + cache_.decode_misses > 0) {
        pt.cache_hit_pct = 100.0 * static_cast<double>(cache_.decode_hits) /
                           static_cast<double>(cache_.decode_hits + cache_.decode_misses);
    }
    if (hw.host.ram_used_bytes) {
        pt.ram_gib = static_cast<double>(*hw.host.ram_used_bytes) / (1024.0 * 1024.0 * 1024.0);
    }
    series_.push_back(std::move(pt));
    while (series_.size() > kMaxSeries) {
        series_.pop_front();
    }
}

void Monitor::load_history_log() {
    if (metrics_log_path_.empty()) return;
    std::ifstream in(metrics_log_path_);
    if (!in) return;
    std::vector<RequestRecord> loaded;
    std::string line;
    while (std::getline(in, line)) {
        RequestRecord rec;
        if (parse_flat_json_line(line, rec)) {
            loaded.push_back(std::move(rec));
        }
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& rec : loaded) {
        history_.push_front(rec);
        while (history_.size() > kMaxHistory) {
            history_.pop_back();
        }
    }
}

void Monitor::append_history_log(const RequestRecord& rec) const {
    if (metrics_log_path_.empty()) return;
    std::error_code ec;
    if (metrics_log_path_.has_parent_path()) {
        std::filesystem::create_directories(metrics_log_path_.parent_path(), ec);
    }
    std::ofstream out(metrics_log_path_, std::ios::app);
    if (!out) return;
    JsonWriter j;
    write_request_record(j, rec);
    out << j.take() << '\n';
}

std::string Monitor::health_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    const double uptime_s = ms_since(engine_started_at_, std::chrono::steady_clock::now()) / 1000.0;
    JsonWriter j;
    j.begin_obj();
    j.kv("status", "ok");
    j.kv("state", active_.active ? active_.state : "idle");
    j.kv("uptime_s", uptime_s);
    j.end_obj();
    return j.take();
}

std::string Monitor::history_json(std::size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t count = std::min(limit, history_.size());
    JsonWriter j;
    j.begin_arr();
    for (std::size_t i = 0; i < count; ++i) {
        write_request_record(j, history_[i]);
    }
    j.end_arr();
    return j.take();
}

std::string Monitor::snapshot_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto now = std::chrono::steady_clock::now();
    const double uptime_s = ms_since(engine_started_at_, now) / 1000.0;

    const double avg_pp_tps = (total_prefill_ms_ > 0.0 && total_prompt_tokens_ > 0)
                                  ? static_cast<double>(total_prompt_tokens_) / (total_prefill_ms_ / 1000.0)
                                  : 0.0;
    const double avg_decode_tps = (total_decode_ms_ > 0.0 && total_decode_tokens_ > 0)
                                      ? static_cast<double>(total_decode_tokens_) / (total_decode_ms_ / 1000.0)
                                      : 0.0;
    const double avg_ttft_ms = ttft_count_ ? (ttft_sum_ms_ / static_cast<double>(ttft_count_)) : 0.0;
    const double duty_cycle_pct =
        uptime_s > 0.0 ? std::clamp(100.0 * total_active_ms_ / (uptime_s * 1000.0), 0.0, 100.0) : 0.0;

    std::vector<double> dec_vals;
    std::vector<double> ttft_vals;
    for (const auto& r : history_) {
        if (r.status == "completed") {
            if (r.decode_tps > 0.0) dec_vals.push_back(r.decode_tps);
            if (r.ttft_ms > 0.0) ttft_vals.push_back(r.ttft_ms);
        }
    }
    const double p50_decode = percentile_sorted(dec_vals, 0.50);
    const double p95_ttft = percentile_sorted(ttft_vals, 0.95);

    JsonWriter j;
    j.begin_obj();

    // engine
    j.key("engine");
    j.begin_obj();
    j.kv("model_id", engine_.model_id);
    j.kv("backend", engine_.backend);
    j.kv("host", engine_.host);
    j.kv("port", engine_.port);
    j.kv("spec_k", engine_.spec_k);
    j.kv("mtp_available", engine_.mtp_available);
    j.kv("context_limit", engine_.context_limit);
    j.kv("resident_bytes", static_cast<std::uint64_t>(engine_.resident_bytes));
    j.kv("resident_tensors", static_cast<std::uint64_t>(engine_.resident_tensors));
    j.kv("uptime_s", uptime_s);
    j.kv("started_at_ms", engine_started_epoch_ms_);
    j.end_obj();

    // active
    j.key("active");
    j.begin_obj();
    j.kv("state", active_.active ? active_.state : "idle");
    j.kv("id", active_.id);
    j.kv("prompt_preview", active_.prompt_preview);
    j.kv("stream", active_.stream);
    j.kv("prompt_tokens", static_cast<std::uint64_t>(active_.prompt_tokens));
    j.kv("prefill_done_tokens", static_cast<std::uint64_t>(active_.prefill_done_tokens));
    j.kv("completion_tokens", static_cast<std::uint64_t>(active_.completion_tokens));
    j.kv("max_tokens", static_cast<std::uint64_t>(active_.max_tokens));
    j.kv("decode_steps", static_cast<std::uint64_t>(active_.decode_steps));
    j.kv("elapsed_ms", active_.active ? ms_since(active_.started_at, now) : 0.0);
    j.kv("prefill_ms", active_.prefill_ms);
    j.kv("decode_ms", active_.decode_ms);
    j.kv("ttft_ms", active_.ttft_ms);
    j.kv("live_pp_tps", active_.live_pp_tps);
    j.kv("live_decode_tps", active_.live_decode_tps);
    const double req_dec = (active_.decode_ms > 0.0 && active_.completion_tokens > 0)
                               ? static_cast<double>(active_.completion_tokens) / (active_.decode_ms / 1000.0)
                               : 0.0;
    j.kv("request_decode_tps", req_dec);
    j.kv("spec_k", active_.spec_k);
    j.kv("mtp_cycles", active_.spec.cycles);
    j.kv("mtp_drafted", active_.spec.drafted);
    j.kv("mtp_accepted", active_.spec.accepted);
    j.kv("mtp_emitted", active_.spec.emitted);
    j.kv("mtp_accept_pct", active_.spec.drafted
                               ? 100.0 * static_cast<double>(active_.spec.accepted) / active_.spec.drafted
                               : 0.0);
    j.kv("mtp_tok_per_cycle",
         active_.spec.cycles ? static_cast<double>(active_.spec.emitted) / active_.spec.cycles : 0.0);
    j.end_obj();

    // averages
    j.key("averages");
    j.begin_obj();
    j.kv("avg_pp_tps", avg_pp_tps);
    j.kv("avg_decode_tps", avg_decode_tps);
    j.kv("peak_pp_tps", peak_pp_tps_);
    j.kv("peak_decode_tps", peak_decode_tps_);
    j.kv("avg_ttft_ms", avg_ttft_ms);
    j.kv("p50_decode_tps", p50_decode);
    j.kv("p95_ttft_ms", p95_ttft);
    j.kv("duty_cycle_pct", duty_cycle_pct);
    j.kv("requests_total", requests_total_);
    j.kv("requests_completed", requests_completed_);
    j.kv("requests_aborted", requests_aborted_);
    j.kv("requests_errors", requests_errors_);
    j.kv("total_prompt_tokens", total_prompt_tokens_);
    j.kv("total_completion_tokens", total_completion_tokens_);
    j.kv("total_tokens", total_prompt_tokens_ + total_completion_tokens_);
    j.kv("total_prefill_ms", total_prefill_ms_);
    j.kv("total_decode_ms", total_decode_ms_);
    j.key("mtp");
    j.begin_obj();
    j.kv("cycles", total_spec_.cycles);
    j.kv("drafted", total_spec_.drafted);
    j.kv("accepted", total_spec_.accepted);
    j.kv("emitted", total_spec_.emitted);
    j.kv("accept_pct",
         total_spec_.drafted ? 100.0 * static_cast<double>(total_spec_.accepted) / total_spec_.drafted : 0.0);
    j.kv("tok_per_cycle",
         total_spec_.cycles ? static_cast<double>(total_spec_.emitted) / total_spec_.cycles : 0.0);
    j.end_obj();
    j.end_obj();

    // cache
    const double d_tot = static_cast<double>(cache_.decode_hits + cache_.decode_misses);
    const double p_tot = static_cast<double>(cache_.prefill_hits + cache_.prefill_misses);
    const double m_tot = static_cast<double>(cache_.mtp_cache_hits + cache_.mtp_cache_misses);
    j.key("cache");
    j.begin_obj();
    j.kv("vram_alloc_bytes", static_cast<std::uint64_t>(cache_.vram_alloc_bytes));
    j.kv("arena_bytes", static_cast<std::uint64_t>(cache_.arena_bytes));
    j.kv("zero_copy", cache_.zero_copy);
    j.kv("cache_slots", cache_.cache_slots);
    j.kv("cache_filled", cache_.cache_filled);
    j.kv("cache_slot_bytes", static_cast<std::uint64_t>(cache_.cache_slot_bytes));
    j.kv("cache_fill_pct",
         cache_.cache_slots > 0 ? 100.0 * static_cast<double>(cache_.cache_filled) / cache_.cache_slots : 0.0);
    j.kv("cache_promotions", cache_.cache_promotions);
    j.kv("decode_hits", cache_.decode_hits);
    j.kv("decode_misses", cache_.decode_misses);
    j.kv("decode_hit_pct", d_tot > 0.0 ? 100.0 * static_cast<double>(cache_.decode_hits) / d_tot : 0.0);
    j.kv("prefill_hits", cache_.prefill_hits);
    j.kv("prefill_misses", cache_.prefill_misses);
    j.kv("prefill_hit_pct", p_tot > 0.0 ? 100.0 * static_cast<double>(cache_.prefill_hits) / p_tot : 0.0);
    j.kv("mtp_present", cache_.mtp_present);
    j.kv("mtp_cache_slots", cache_.mtp_cache_slots);
    j.kv("mtp_cache_filled", cache_.mtp_cache_filled);
    j.kv("mtp_cache_hits", cache_.mtp_cache_hits);
    j.kv("mtp_cache_misses", cache_.mtp_cache_misses);
    j.kv("mtp_cache_hit_pct", m_tot > 0.0 ? 100.0 * static_cast<double>(cache_.mtp_cache_hits) / m_tot : 0.0);
    j.kv("mtp_cache_promos", cache_.mtp_cache_promos);
    j.end_obj();

    // hardware
    j.key("hardware");
    j.begin_obj();
    j.key("gpu");
    j.begin_obj();
    j.kv("available", hardware_.gpu.available);
    j.kv("card", hardware_.gpu.card);
    j.kv("vram_used_bytes", hardware_.gpu.vram_used_bytes);
    j.kv("vram_total_bytes", hardware_.gpu.vram_total_bytes);
    j.kv("busy_pct", hardware_.gpu.busy_pct);
    j.kv("temp_edge_c", hardware_.gpu.temp_edge_c);
    j.kv("temp_hotspot_c", hardware_.gpu.temp_hotspot_c);
    j.kv("power_w", hardware_.gpu.power_w);
    j.kv("power_cap_w", hardware_.gpu.power_cap_w);
    j.kv("sclk_mhz", hardware_.gpu.sclk_mhz);
    j.kv("mclk_mhz", hardware_.gpu.mclk_mhz);
    j.kv("fan_rpm", hardware_.gpu.fan_rpm);
    j.end_obj();
    j.key("host");
    j.begin_obj();
    j.kv("process_rss_bytes", hardware_.host.process_rss_bytes);
    j.kv("ram_used_bytes", hardware_.host.ram_used_bytes);
    j.kv("ram_total_bytes", hardware_.host.ram_total_bytes);
    j.kv("cgroup_limited", hardware_.host.cgroup_limited);
    j.kv("cpu_pct", hardware_.host.cpu_pct);
    j.kv("load_1m", hardware_.host.load_1m);
    j.end_obj();
    j.end_obj();

    // series
    j.key("series");
    j.begin_arr();
    for (const auto& pt : series_) {
        j.begin_obj();
        j.kv("t_ms", pt.t_ms);
        j.kv("state", pt.state);
        j.kv("pp_tps", pt.pp_tps);
        j.kv("decode_tps", pt.decode_tps);
        j.kv("gpu_busy_pct", pt.gpu_busy_pct);
        j.kv("vram_mib", pt.vram_mib);
        j.kv("temp_c", pt.temp_c);
        j.kv("power_w", pt.power_w);
        j.kv("cache_hit_pct", pt.cache_hit_pct);
        j.kv("ram_gib", pt.ram_gib);
        j.end_obj();
    }
    j.end_arr();

    // history
    j.key("history");
    j.begin_arr();
    for (const auto& r : history_) {
        write_request_record(j, r);
    }
    j.end_arr();

    j.end_obj();
    return j.take();
}

} // namespace gfx900
