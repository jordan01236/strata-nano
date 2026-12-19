#pragma once
// strata-nano: Persistent multi-threaded AVX-512 / AVX2 CPU MoE lane for IQ3_XXS cache misses.
// Reuses strata::ds4::gguf::gg_cpu_* (ggml-cpu / Strata AVX-512 VBMI / AVX2 kernels) so
// GPU cache hits execute on the 9070 XT concurrently with cache misses on the 9800X3D!

#include "../dsv41/ds4_gguf_cpu.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <string>
#include <thread>
#include <vector>

namespace strata::nano {

class NanoCpuLane {
public:
    bool available = false;
    int  n_threads = 0;
    strata::ds4::gguf::IqCpu fmt_up{};   // n_embd=768 -> n_ff=4096 (using gg_cpu_down with d_row=up_row, n_ff=768)
    strata::ds4::gguf::IqCpu fmt_down{}; // n_ff=4096 -> n_embd=768

    struct MissJob {
        const uint8_t* w_up;
        const uint8_t* w_down;
        float weight;
    };

    ~NanoCpuLane() { shutdown(); }

    bool init(int exp_up_type, int exp_down_type, int L, int F, int threads = 8) {
        std::string err;
        // gg_cpu_down computes out[r] = W_down[r] . act for r in [r0, r1) with row width = f.n_ff and row bytes = f.d_row.
        // So we configure fmt_up with (n_embd=F, n_ff=L) -> fmt_up.d_row = row_size(exp_up_type, L), fmt_up.d_act = act_type(L)!
        if (!strata::ds4::gguf::gg_cpu_fmt(exp_up_type, exp_up_type, F, L, fmt_up, err)) {
            fprintf(stderr, "strata-nano: CPU lane unavailable (%s)\n", err.c_str());
            return false;
        }
        if (!strata::ds4::gguf::gg_cpu_fmt(exp_down_type, exp_down_type, L, F, fmt_down, err)) {
            fprintf(stderr, "strata-nano: CPU lane unavailable (%s)\n", err.c_str());
            return false;
        }
        n_threads = std::max(1, std::min(threads, 16));
        x_q.resize(fmt_up.h_bytes);
        h_buf.resize(16 * (size_t)F);
        h_q.resize(16 * fmt_down.h_bytes);
        y_buf.resize(16 * (size_t)L);

        stop_flag = false;
        gen_id = 0;
        workers.reserve(n_threads - 1);
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() { worker_loop(t); });
        }
        available = true;
        fprintf(stderr, "strata-nano: AVX-512/AVX2 CPU MoE lane ready (%d threads, act_up=%zuB act_dn=%zuB)\n",
                n_threads, fmt_up.h_bytes, fmt_down.h_bytes);
        return true;
    }

    void shutdown() {
        if (!available) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_flag = true;
            gen_id++;
        }
        cv.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
        workers.clear();
        available = false;
    }

    // Run n_jobs routed IQ3_XXS experts on CPU in parallel, writing weighted sum into out_acc[L] (zero-initialized).
    void run_misses(const float* h_latent, const MissJob* jobs, int n_jobs,
                    int L, int F, float clamp_val, float* out_acc) {
        if (n_jobs <= 0) return;

        // Quantize latent[L] ONCE for all miss experts!
        strata::ds4::gguf::gg_cpu_quant(fmt_up.d_act, h_latent, L, x_q.data());

        cur_jobs = jobs;
        cur_n_jobs = n_jobs;
        cur_L = L;
        cur_F = F;
        cur_clamp = clamp_val;

        // Phase 1: Up projection + clamped ReLU^2 + quantize h_q across all (job, row) chunks
        // Phase 2: Down projection across all (job, row) chunks
        // Each job is independent; parallelize across n_threads by splitting rows of all jobs!
        run_parallel(1);
        run_parallel(2);

        // Weighted sum into out_acc[0..L-1]
        memset(out_acc, 0, (size_t)L * sizeof(float));
        for (int j = 0; j < n_jobs; ++j) {
            float w = jobs[j].weight;
            const float* yj = y_buf.data() + (size_t)j * L;
            for (int c = 0; c < L; ++c) out_acc[c] += w * yj[c];
        }
    }

private:
    std::vector<uint8_t> x_q;
    std::vector<float>   h_buf;
    std::vector<uint8_t> h_q;
    std::vector<float>   y_buf;

    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<int> done_cnt{0};
    uint64_t gen_id = 0;
    bool stop_flag = false;

    int cur_phase = 0;
    const MissJob* cur_jobs = nullptr;
    int cur_n_jobs = 0;
    int cur_L = 0, cur_F = 0;
    float cur_clamp = 16.0f;

    void do_work(int tid) {
        const int nt = n_threads;
        if (cur_phase == 1) {
            // Split (cur_n_jobs * cur_F) rows across threads (in blocks of 64 rows)
            const int total_rows = cur_n_jobs * cur_F;
            const int r_beg = (total_rows * tid) / nt;
            const int r_end = (total_rows * (tid + 1)) / nt;
            const void* xq_ptr = x_q.data();
            for (int j = 0; j < cur_n_jobs; ++j) {
                int j_beg = j * cur_F;
                int j_end = j_beg + cur_F;
                int lo = std::max(r_beg, j_beg) - j_beg;
                int hi = std::min(r_end, j_end) - j_beg;
                if (lo >= hi) continue;
                float* hj = h_buf.data() + (size_t)j * cur_F;
                float* out_ptrs[1] = { hj };
                strata::ds4::gguf::gg_cpu_down(fmt_up, cur_jobs[j].w_up, &xq_ptr, 1, out_ptrs, lo, hi);
                for (int r = lo; r < hi; ++r) {
                    float xi = hj[r];
                    float v = (xi > 0.0f) ? (cur_clamp * std::tanh(xi / cur_clamp)) : 0.0f;
                    hj[r] = v * v;
                }
            }
        } else if (cur_phase == 2) {
            // Quantize h_buf[j] -> h_q[j] (each thread quantizes its own jobs, fast!)
            for (int j = tid; j < cur_n_jobs; j += nt) {
                strata::ds4::gguf::gg_cpu_quant(fmt_down.d_act, h_buf.data() + (size_t)j * cur_F,
                                                cur_F, h_q.data() + (size_t)j * fmt_down.h_bytes);
            }
            // Wait for quantize barrier? Better: quantize h_buf[j] in phase 2a or right here per-job!
            // Actually each job's down rows can be split across threads only after h_q[j] is ready.
            // Since cur_n_jobs <= 10 and quantizing 4096 floats takes 1.5 us, quantize all jobs on main thread before phase 2!
        } else if (cur_phase == 3) {
            const int total_rows = cur_n_jobs * cur_L;
            const int r_beg = (total_rows * tid) / nt;
            const int r_end = (total_rows * (tid + 1)) / nt;
            for (int j = 0; j < cur_n_jobs; ++j) {
                int j_beg = j * cur_L;
                int j_end = j_beg + cur_L;
                int lo = std::max(r_beg, j_beg) - j_beg;
                int hi = std::min(r_end, j_end) - j_beg;
                if (lo >= hi) continue;
                const void* hq_ptr = h_q.data() + (size_t)j * fmt_down.h_bytes;
                float* yj = y_buf.data() + (size_t)j * cur_L;
                float* out_ptrs[1] = { yj };
                strata::ds4::gguf::gg_cpu_down(fmt_down, cur_jobs[j].w_down, &hq_ptr, 1, out_ptrs, lo, hi);
            }
        }
    }

    void run_parallel(int phase) {
        if (phase == 2) {
            // Quantize all n_jobs h_buf[j] -> h_q[j] (takes ~5 us total!) then run phase 3 (down)
            for (int j = 0; j < cur_n_jobs; ++j) {
                strata::ds4::gguf::gg_cpu_quant(fmt_down.d_act, h_buf.data() + (size_t)j * cur_F,
                                                cur_F, h_q.data() + (size_t)j * fmt_down.h_bytes);
            }
            phase = 3;
        }
        cur_phase = phase;
        if (n_threads <= 1) {
            do_work(0);
            return;
        }
        done_cnt.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx);
            gen_id++;
        }
        cv.notify_all();
        do_work(0);
        while (done_cnt.load(std::memory_order_acquire) < n_threads - 1) {
            #if defined(__x86_64__)
            __builtin_ia32_pause();
            #endif
        }
    }

    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return gen_id != my_gen; });
                if (stop_flag) return;
                my_gen = gen_id;
            }
            do_work(tid);
            done_cnt.fetch_add(1, std::memory_order_release);
        }
    }
};

} // namespace strata::nano
