#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace gfx900 {

struct EngineInfo {
    std::string model_id;
    std::string backend = "cpu";
    std::string host = "127.0.0.1";
    int port = 8080;
    int spec_k = 0;
    bool mtp_available = false;
    std::uint64_t context_limit = 0;
    std::size_t resident_bytes = 0;
    std::size_t resident_tensors = 0;
};

struct CacheSnapshot {
    std::size_t vram_alloc_bytes = 0;
    std::size_t arena_bytes = 0;
    bool zero_copy = false;
    int cache_slots = 0;
    int cache_filled = 0;
    std::size_t cache_slot_bytes = 0;
    std::uint64_t cache_promotions = 0;
    std::uint64_t decode_hits = 0;
    std::uint64_t decode_misses = 0;
    std::uint64_t prefill_hits = 0;
    std::uint64_t prefill_misses = 0;
    bool mtp_present = false;
    int mtp_cache_slots = 0;
    int mtp_cache_filled = 0;
    std::uint64_t mtp_cache_hits = 0;
    std::uint64_t mtp_cache_misses = 0;
    std::uint64_t mtp_cache_promos = 0;
};

struct SpecSnapshot {
    std::uint64_t cycles = 0;
    std::uint64_t drafted = 0;
    std::uint64_t accepted = 0;
    std::uint64_t emitted = 0;
};

struct GpuSnapshot {
    bool available = false;
    std::string card;
    std::optional<std::uint64_t> vram_used_bytes;
    std::optional<std::uint64_t> vram_total_bytes;
    std::optional<double> busy_pct;
    std::optional<double> temp_edge_c;
    std::optional<double> temp_hotspot_c;
    std::optional<double> power_w;
    std::optional<double> power_cap_w;
    std::optional<double> sclk_mhz;
    std::optional<double> mclk_mhz;
    std::optional<std::uint64_t> fan_rpm;
};

struct HostSnapshot {
    std::optional<std::uint64_t> process_rss_bytes;
    std::optional<std::uint64_t> ram_used_bytes;
    std::optional<std::uint64_t> ram_total_bytes;
    bool cgroup_limited = false;
    std::optional<double> cpu_pct;
    std::optional<double> load_1m;
};

struct HardwareSnapshot {
    GpuSnapshot gpu;
    HostSnapshot host;
};

struct RequestRecord {
    std::string id;
    std::int64_t timestamp_ms = 0;
    std::string status = "completed"; // "completed" | "aborted" | "error"
    std::string finish_reason;
    bool stream = false;
    std::string prompt_preview;
    std::size_t prompt_tokens = 0;
    std::size_t completion_tokens = 0;
    std::size_t max_tokens = 0;
    std::size_t decode_steps = 0;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double pp_tps = 0.0;
    double decode_tps = 0.0;
    int spec_k = 0;
    std::uint64_t mtp_cycles = 0;
    std::uint64_t mtp_drafted = 0;
    std::uint64_t mtp_accepted = 0;
    std::uint64_t mtp_emitted = 0;
    double mtp_accept_pct = 0.0;
    double mtp_tok_per_cycle = 0.0;
    std::optional<double> cache_decode_hit_pct;
    std::string error;
};

struct TimeSeriesPoint {
    std::int64_t t_ms = 0;
    std::string state = "idle";
    double pp_tps = 0.0;
    double decode_tps = 0.0;
    std::optional<double> gpu_busy_pct;
    std::optional<double> vram_mib;
    std::optional<double> temp_c;
    std::optional<double> power_w;
    std::optional<double> cache_hit_pct;
    std::optional<double> ram_gib;
};

class Monitor {
public:
    static constexpr std::size_t kMaxHistory = 200;
    static constexpr std::size_t kMaxSeries = 180;

    explicit Monitor(EngineInfo engine,
                     CacheSnapshot initial_cache = {},
                     std::filesystem::path metrics_log_path = {},
                     bool start_sampler = true);
    ~Monitor();

    Monitor(const Monitor&) = delete;
    Monitor& operator=(const Monitor&) = delete;

    // RAII guard for a single inference request. Automatically marks the request
    // as "aborted" in its destructor unless complete() or fail() was called.
    class RequestGuard {
    public:
        RequestGuard(Monitor& monitor,
                     std::string id,
                     std::string_view prompt_text,
                     std::size_t prompt_tokens,
                     std::size_t max_tokens,
                     bool stream,
                     int spec_k,
                     const CacheSnapshot& cache_snap);
        ~RequestGuard();

        RequestGuard(const RequestGuard&) = delete;
        RequestGuard& operator=(const RequestGuard&) = delete;

        void on_prefill_progress(std::size_t delta_tokens, const CacheSnapshot& cache_snap);
        void on_prefill_done(double prefill_ms, bool first_token_emitted, const CacheSnapshot& cache_snap);
        void on_decode_step(std::size_t tokens_emitted,
                            double step_ms,
                            const SpecSnapshot& spec_snap,
                            const CacheSnapshot& cache_snap);
        void complete(std::string_view finish_reason,
                      std::size_t final_completion_tokens,
                      const SpecSnapshot& spec_snap,
                      const CacheSnapshot& cache_snap);
        void fail(std::string_view error_msg,
                  const SpecSnapshot& spec_snap = {},
                  const CacheSnapshot& cache_snap = {});

    private:
        Monitor& monitor_;
        bool finished_ = false;
        std::size_t last_completion_tokens_ = 0;
        SpecSnapshot last_spec_{};
        CacheSnapshot last_cache_{};
    };

    void begin_request(std::string id,
                       std::string_view prompt_text,
                       std::size_t prompt_tokens,
                       std::size_t max_tokens,
                       bool stream,
                       int spec_k,
                       const CacheSnapshot& cache_snap);
    void on_prefill_progress(std::size_t delta_tokens, const CacheSnapshot& cache_snap);
    void on_prefill_done(double prefill_ms, bool first_token_emitted, const CacheSnapshot& cache_snap);
    void on_decode_step(std::size_t tokens_emitted,
                        double step_ms,
                        const SpecSnapshot& spec_snap,
                        const CacheSnapshot& cache_snap);
    void finish_request(std::string_view status,
                        std::string_view finish_reason,
                        std::size_t final_completion_tokens,
                        std::string_view error_msg,
                        const SpecSnapshot& spec_snap,
                        const CacheSnapshot& cache_snap);

    void record_rejected_request(int status_code, std::string_view error_msg);
    void update_cache(const CacheSnapshot& cache_snap);
    void sample_now();
    void reset();

    std::string snapshot_json() const;
    std::string history_json(std::size_t limit = kMaxHistory) const;
    std::string health_json() const;

private:
    struct DecodeSample {
        std::chrono::steady_clock::time_point t;
        std::size_t tokens = 0;
        double step_ms = 0.0;
    };

    struct ActiveState {
        bool active = false;
        std::string state = "idle"; // "idle" | "prefill" | "decode"
        std::string id;
        std::string prompt_preview;
        bool stream = false;
        std::size_t prompt_tokens = 0;
        std::size_t prefill_done_tokens = 0;
        std::size_t completion_tokens = 0;
        std::size_t max_tokens = 0;
        std::size_t decode_steps = 0;
        int spec_k = 0;
        std::chrono::steady_clock::time_point started_at{};
        std::int64_t started_epoch_ms = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double ttft_ms = 0.0;
        double live_pp_tps = 0.0;
        double live_decode_tps = 0.0;
        bool prefill_accounted = false;
        SpecSnapshot spec{};
        CacheSnapshot cache_at_start{};
        std::deque<DecodeSample> decode_window;
    };

    struct CpuPrev {
        bool valid = false;
        std::uint64_t total = 0;
        std::uint64_t idle = 0;
    };

    void sampler_loop();
    HardwareSnapshot read_hardware_locked();
    void append_series_locked(const HardwareSnapshot& hw);
    void load_history_log();
    void append_history_log(const RequestRecord& rec) const;

    EngineInfo engine_;
    std::filesystem::path metrics_log_path_;
    std::chrono::steady_clock::time_point engine_started_at_;
    std::int64_t engine_started_epoch_ms_ = 0;

    mutable std::mutex mu_;
    ActiveState active_{};
    CacheSnapshot cache_{};
    HardwareSnapshot hardware_{};
    CpuPrev cpu_prev_{};
    std::string drm_device_path_;
    std::string drm_hwmon_path_;
    bool drm_probed_ = false;

    std::uint64_t requests_total_ = 0;
    std::uint64_t requests_completed_ = 0;
    std::uint64_t requests_aborted_ = 0;
    std::uint64_t requests_errors_ = 0;
    std::uint64_t rejected_counter_ = 0;

    std::uint64_t total_prompt_tokens_ = 0;
    std::uint64_t total_completion_tokens_ = 0;
    std::uint64_t total_decode_tokens_ = 0;
    double total_prefill_ms_ = 0.0;
    double total_decode_ms_ = 0.0;
    double total_active_ms_ = 0.0;
    double ttft_sum_ms_ = 0.0;
    std::uint64_t ttft_count_ = 0;
    double peak_pp_tps_ = 0.0;
    double peak_decode_tps_ = 0.0;
    SpecSnapshot total_spec_{};

    std::deque<RequestRecord> history_;
    std::deque<TimeSeriesPoint> series_;

    bool stop_sampler_ = false;
    std::condition_variable cv_;
    std::thread sampler_thread_;
};

} // namespace gfx900
