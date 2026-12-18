#pragma once

#include "ggml-cpu.h"
#include "hip_fast_cache.hpp"
#include "hip_fast_kernels.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace gfx900 {

inline void hybrid_cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

class HybridCpuPool {
public:
    static constexpr int kLayers = 40;
    static constexpr int kExperts = 256;
    static constexpr int kMaxTokens = 5;
    static constexpr int kMaxMisses = kMaxTokens * 8;
    static constexpr std::size_t kMaxQRowBytes = 4096;

    explicit HybridCpuPool(int threads = 6) : num_threads_(std::clamp(threads, 1, 10)) {
        ggml_cpu_init();
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&h_mbox_), sizeof(HybridMailbox),
                                hipHostMallocCoherent | hipHostMallocMapped),
                  "hipHostMalloc HybridMailbox");
        std::memset(h_mbox_, 0, sizeof(HybridMailbox));
        void* dptr = nullptr;
        hip_check(hipHostGetDevicePointer(&dptr, h_mbox_, 0), "hipHostGetDevicePointer HybridMailbox");
        d_mbox_ = static_cast<HybridMailbox*>(dptr);

        workers_.reserve(static_cast<std::size_t>(num_threads_));
        for (int tid = 0; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    HybridCpuPool(const HybridCpuPool&) = delete;
    HybridCpuPool& operator=(const HybridCpuPool&) = delete;

    ~HybridCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            active_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        if (h_mbox_) {
            (void)hipHostFree(h_mbox_);
            h_mbox_ = nullptr;
            d_mbox_ = nullptr;
        }
    }

    HybridMailbox* dev_mailbox() const noexcept { return d_mbox_; }
    HybridMailbox* host_mailbox() const noexcept { return h_mbox_; }

    void begin_graph(std::uint64_t epoch, int n, const ExpertArena* arena,
                     const std::array<std::array<std::int16_t, kExperts>, kLayers>* slot_of) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            arena_ = arena;
            slot_of_ = slot_of;
            h_mbox_->cur_epoch = epoch;
            h_mbox_->req_n = n;
            work_gen_.store(0, std::memory_order_relaxed);
            active_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        while (active_workers_.load(std::memory_order_acquire) < num_threads_) {
            std::this_thread::yield();
        }
    }

    void end_graph() {
        active_.store(false, std::memory_order_release);
        while (active_workers_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

private:
    struct MissEntry {
        int id = -1;
        int cnt = 0;
        std::array<int, kMaxTokens> tok{};
        std::array<float, kMaxTokens> w{};
    };

    void run_phase1(int tid) {
        const int total_rows = n_misses_ * 512;
        const int r0 = (total_rows * tid) / num_threads_;
        const int r1 = (total_rows * (tid + 1)) / num_threads_;
        for (int idx = r0; idx < r1; ++idx) {
            const int m = idx / 512;
            const int row = idx - m * 512;
            const auto& me = misses_[m];
            const std::uint8_t* exp_ptr = arena_->ptr(cur_layer_, me.id);
            const std::uint8_t* wg = exp_ptr + static_cast<std::size_t>(row) * gate_row_bytes_;
            const std::uint8_t* wu = exp_ptr + cur_up_off_ + static_cast<std::size_t>(row) * up_row_bytes_;
            for (int c = 0; c < me.cnt; ++c) {
                const int t = me.tok[c];
                float g = 0.0f, u = 0.0f;
                gate_dot_(2048, &g, 0, wg, 0, qx_gate_[t].data(), 0, 1);
                up_dot_(2048, &u, 0, wu, 0, qx_up_[t].data(), 0, 1);
                hid_[m * kMaxTokens + t][row] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
    }

    void run_phase2(int tid) {
        const int n = req_n_;
        const int blk0 = (128 * tid) / num_threads_;
        const int blk1 = (128 * (tid + 1)) / num_threads_;
        const int r0 = blk0 * 16;
        const int r1 = blk1 * 16;
        for (int r = r0; r < r1; ++r) {
            float acc[kMaxTokens] = {};
            for (int m = 0; m < n_misses_; ++m) {
                const auto& me = misses_[m];
                const std::uint8_t* wd =
                    arena_->ptr(cur_layer_, me.id) + cur_down_off_ + static_cast<std::size_t>(r) * down_row_bytes_;
                for (int c = 0; c < me.cnt; ++c) {
                    const int t = me.tok[c];
                    float v = 0.0f;
                    down_dot_(512, &v, 0, wd, 0, qh_[m * kMaxTokens + t].data(), 0, 1);
                    acc[t] += me.w[c] * v;
                }
            }
            for (int t = 0; t < n; ++t) {
                h_mbox_->cpu_out[static_cast<std::size_t>(t) * 2048 + r] = acc[t];
            }
        }
    }

    void run_phase_qhid(int tid) {
        const int i0 = (n_qpairs_ * tid) / num_threads_;
        const int i1 = (n_qpairs_ * (tid + 1)) / num_threads_;
        for (int i = i0; i < i1; ++i) {
            const int m = qpairs_[i].first;
            const int t = qpairs_[i].second;
            down_qfn_(hid_[m * kMaxTokens + t].data(), qh_[m * kMaxTokens + t].data(), 512);
        }
    }

    void dispatch_workers(int phase_cmd) {
        if (num_threads_ == 1) {
            if (phase_cmd == 1) run_phase1(0);
            else if (phase_cmd == 2) run_phase2(0);
            else run_phase_qhid(0);
            return;
        }
        phase_cmd_ = phase_cmd;
        work_done_.store(0, std::memory_order_relaxed);
        work_gen_.fetch_add(1, std::memory_order_release);
        if (phase_cmd == 1) run_phase1(0);
        else if (phase_cmd == 2) run_phase2(0);
        else run_phase_qhid(0);
        while (work_done_.load(std::memory_order_acquire) < num_threads_ - 1) {
            hybrid_cpu_pause();
        }
    }

    void process_layer(int L) {
        const int n = h_mbox_->req_n;
        req_n_ = n;
        cur_layer_ = L;
        const auto& ly = arena_->layout(L);
        const auto& slots = (*slot_of_)[L];

        std::array<int, kExperts> miss_idx;
        miss_idx.fill(-1);
        n_misses_ = 0;
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < 8; ++k) {
                const int id = h_mbox_->chosen[t * 8 + k];
                if (id < 0 || id >= kExperts || slots[id] >= 0) continue;
                int m = miss_idx[id];
                if (m < 0) {
                    m = n_misses_++;
                    miss_idx[id] = m;
                    misses_[m].id = id;
                    misses_[m].cnt = 0;
                }
                const int c = misses_[m].cnt++;
                misses_[m].tok[c] = t;
                misses_[m].w[c] = h_mbox_->wts[t * 8 + k];
            }
        }

        if (n_misses_ == 0) {
            std::memset(h_mbox_->cpu_out, 0, static_cast<std::size_t>(n) * 2048 * sizeof(float));
            return;
        }

        const auto g_type = static_cast<ggml_type>(static_cast<std::uint32_t>(ly.gate_fmt));
        const auto u_type = static_cast<ggml_type>(static_cast<std::uint32_t>(ly.up_fmt));
        const auto d_type = static_cast<ggml_type>(static_cast<std::uint32_t>(ly.down_fmt));
        const auto* g_tr = ggml_get_type_traits_cpu(g_type);
        const auto* u_tr = ggml_get_type_traits_cpu(u_type);
        const auto* d_tr = ggml_get_type_traits_cpu(d_type);
        gate_dot_ = g_tr->vec_dot;
        up_dot_ = u_tr->vec_dot;
        down_dot_ = d_tr->vec_dot;
        gate_row_bytes_ = ggml_row_size(g_type, 2048);
        up_row_bytes_ = ggml_row_size(u_type, 2048);
        down_row_bytes_ = ggml_row_size(d_type, 512);
        cur_up_off_ = ly.up_off;
        cur_down_off_ = ly.down_off;

        const auto g_qfn = ggml_get_type_traits_cpu(g_tr->vec_dot_type)->from_float;
        const auto u_qfn = ggml_get_type_traits_cpu(u_tr->vec_dot_type)->from_float;
        const auto d_qfn = ggml_get_type_traits_cpu(d_tr->vec_dot_type)->from_float;
        const std::size_t q_bytes = ggml_row_size(g_tr->vec_dot_type, 2048);
        for (int t = 0; t < n; ++t) {
            const float* xp = h_mbox_->x_in + static_cast<std::size_t>(t) * 2048;
            g_qfn(xp, qx_gate_[t].data(), 2048);
            if (u_tr->vec_dot_type == g_tr->vec_dot_type) {
                std::memcpy(qx_up_[t].data(), qx_gate_[t].data(), q_bytes);
            } else {
                u_qfn(xp, qx_up_[t].data(), 2048);
            }
        }

        dispatch_workers(1);

        n_qpairs_ = 0;
        for (int m = 0; m < n_misses_; ++m) {
            for (int c = 0; c < misses_[m].cnt; ++c) {
                qpairs_[n_qpairs_++] = {m, misses_[m].tok[c]};
            }
        }
        down_qfn_ = d_qfn;
        if (n_qpairs_ >= 3 && num_threads_ > 1) {
            dispatch_workers(3);
        } else {
            for (int i = 0; i < n_qpairs_; ++i) {
                const int m = qpairs_[i].first;
                const int t = qpairs_[i].second;
                d_qfn(hid_[m * kMaxTokens + t].data(), qh_[m * kMaxTokens + t].data(), 512);
            }
        }

        dispatch_workers(2);
    }

    void worker_loop(int tid) {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || active_.load(std::memory_order_relaxed); });
                if (stop_) return;
            }
            active_workers_.fetch_add(1, std::memory_order_acq_rel);
            if (tid == 0) {
                while (active_.load(std::memory_order_acquire)) {
                    const std::uint64_t tag = __atomic_load_n(&h_mbox_->req_tag, __ATOMIC_ACQUIRE);
                    if (tag > last_tag_) {
                        last_tag_ = tag;
                        const int L = static_cast<int>((tag & 63ull) - 1ull);
                        process_layer(L);
                        __atomic_store_n(&h_mbox_->ack_tag, tag, __ATOMIC_RELEASE);
                    } else {
                        hybrid_cpu_pause();
                    }
                }
            } else {
                std::uint64_t seen_gen = 0;
                while (active_.load(std::memory_order_acquire)) {
                    const std::uint64_t gen = work_gen_.load(std::memory_order_acquire);
                    if (gen != seen_gen) {
                        seen_gen = gen;
                        if (phase_cmd_ == 1) run_phase1(tid);
                        else if (phase_cmd_ == 2) run_phase2(tid);
                        else run_phase_qhid(tid);
                        work_done_.fetch_add(1, std::memory_order_release);
                    } else {
                        hybrid_cpu_pause();
                    }
                }
            }
            active_workers_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    int num_threads_ = 10;
    HybridMailbox* h_mbox_ = nullptr;
    HybridMailbox* d_mbox_ = nullptr;
    const ExpertArena* arena_ = nullptr;
    const std::array<std::array<std::int16_t, kExperts>, kLayers>* slot_of_ = nullptr;

    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::atomic<bool> active_{false};
    std::atomic<int> active_workers_{0};
    std::atomic<std::uint64_t> work_gen_{0};
    std::atomic<int> work_done_{0};
    int phase_cmd_ = 0;
    std::uint64_t last_tag_ = 0;
    std::vector<std::thread> workers_;

    int req_n_ = 1;
    int cur_layer_ = 0;
    int n_misses_ = 0;
    int n_qpairs_ = 0;
    std::size_t gate_row_bytes_ = 0, up_row_bytes_ = 0, down_row_bytes_ = 0;
    std::size_t cur_up_off_ = 0, cur_down_off_ = 0;
    ggml_vec_dot_t gate_dot_ = nullptr, up_dot_ = nullptr, down_dot_ = nullptr;
    ggml_from_float_t down_qfn_ = nullptr;
    std::array<MissEntry, kMaxMisses> misses_{};
    std::array<std::pair<int, int>, kMaxMisses> qpairs_{};
    std::array<std::array<std::uint8_t, kMaxQRowBytes>, kMaxTokens> qx_gate_{};
    std::array<std::array<std::uint8_t, kMaxQRowBytes>, kMaxTokens> qx_up_{};
    std::array<std::array<float, 512>, kMaxMisses * kMaxTokens> hid_{};
    std::array<std::array<std::uint8_t, kMaxQRowBytes>, kMaxMisses * kMaxTokens> qh_{};
};

} // namespace gfx900
