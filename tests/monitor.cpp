#include "monitor.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

namespace {

void assert_contains(const std::string& hay, const std::string& needle) {
    if (hay.find(needle) == std::string::npos) {
        std::cerr << "Expected substring not found: " << needle << "\nIn:\n" << hay << '\n';
        std::abort();
    }
}

} // namespace

int main() {
    using namespace gfx900;

    const auto log_path = std::filesystem::temp_directory_path() / "gfx900_monitor_test.jsonl";
    std::error_code ec;
    std::filesystem::remove(log_path, ec);

    EngineInfo info;
    info.model_id = "qwen4-35b-a3b-gsq-rco-iq3_xxs";
    info.backend = "hip-fast";
    info.host = "0.0.0.0";
    info.port = 8080;
    info.spec_k = 1;
    info.mtp_available = true;
    info.context_limit = 131072;

    CacheSnapshot cache;
    cache.cache_slots = 3296;
    cache.cache_filled = 1000;
    cache.decode_hits = 100;
    cache.decode_misses = 20;

    {
        Monitor mon(info, cache, log_path, false);

        // 1. Completed request with prefill progress + MTP decode steps + cache delta
        {
            Monitor::RequestGuard g(mon, "req-1", 1000, 100, true, 1, cache);
            g.on_prefill_progress(512, cache);
            const auto mid = mon.snapshot_json();
            assert_contains(mid, "\"state\":\"prefill\"");
            assert_contains(mid, "\"prefill_done_tokens\":512");

            cache.decode_hits += 90;
            cache.decode_misses += 10;
            g.on_prefill_done(2000.0, true, cache); // 500.0 PP tok/s
            const auto dec_snap = mon.snapshot_json();
            assert_contains(dec_snap, "\"state\":\"decode\"");
            assert_contains(dec_snap, "\"ttft_ms\":2000.00");

            // 9 more tokens in 180 ms -> +1 initial = 10 tokens total over 180ms
            SpecSnapshot sp{5, 5, 4, 9};
            for (int i = 0; i < 3; ++i) {
                cache.decode_hits += 10;
                g.on_decode_step(3, 60.0, sp, cache);
            }
            const auto live = mon.snapshot_json();
            assert_contains(live, "\"live_decode_tps\":50.00");

            g.complete("stop", 10, sp, cache);
        }

        const auto after1 = mon.snapshot_json();
        assert_contains(after1, "\"state\":\"idle\"");
        assert_contains(after1, "\"requests_completed\":1");
        assert_contains(after1, "\"avg_pp_tps\":500.00");
        assert_contains(after1, "\"cache_decode_hit_pct\":92.31"); // 120 / 130
        assert(after1.find("prompt_preview") == std::string::npos);

        // 2. Aborted request via RAII destructor
        {
            Monitor::RequestGuard g(mon, "req-abort", 500, 64, true, 1, cache);
            g.on_prefill_done(1000.0, true, cache);
        }
        const auto after2 = mon.snapshot_json();
        assert_contains(after2, "\"requests_aborted\":1");
        assert_contains(after2, "\"status\":\"aborted\"");

        // 3. Rejected error request
        mon.record_rejected_request(400, "bad json");
        const auto after3 = mon.snapshot_json();
        assert_contains(after3, "\"requests_errors\":1");

        // 4. Ring buffer cap (>200 requests)
        for (int i = 0; i < 210; ++i) {
            Monitor::RequestGuard g(mon, "bulk-" + std::to_string(i), 100, 10, false, 0, cache);
            g.on_prefill_done(200.0, true, cache);
            g.on_decode_step(9, 100.0, {}, cache);
            g.complete("length", 10, {}, cache);
        }
        const auto hist = mon.history_json(250);
        // req-1 was evicted when 213 total records pushed into 200-slot ring
        assert(hist.find("\"req-1\"") == std::string::npos);
        assert_contains(hist, "\"bulk-209\"");

        mon.sample_now();
        assert_contains(mon.health_json(), "\"status\":\"ok\"");

        // 5. Thread-safety check: concurrent writer + snapshot reader
        std::atomic<bool> stop{false};
        std::thread reader([&]() {
            while (!stop.load()) {
                const auto s = mon.snapshot_json();
                assert(!s.empty());
            }
        });
        for (int i = 0; i < 40; ++i) {
            Monitor::RequestGuard g(mon, "mt-" + std::to_string(i), 64, 8, false, 0, cache);
            g.on_prefill_done(100.0, true, cache);
            g.on_decode_step(7, 50.0, {}, cache);
            g.complete("stop", 8, {}, cache);
        }
        stop.store(true);
        reader.join();

        // 6. Reset clears counters & history
        mon.reset();
        const auto rst = mon.snapshot_json();
        assert_contains(rst, "\"requests_completed\":0");
        assert_contains(rst, "\"history\":[]");
    }

    // 7. JSONL reload into fresh Monitor instance
    {
        Monitor reloaded(info, cache, log_path, false);
        const auto hist = reloaded.history_json();
        assert_contains(hist, "\"mt-39\"");
        assert(hist.find("prompt_preview") == std::string::npos);
        // Fresh launch starts session averages at 0
        assert_contains(reloaded.snapshot_json(), "\"requests_completed\":0");
    }

    std::filesystem::remove(log_path, ec);
    std::cout << "monitor-test passed\n";
    return 0;
}
