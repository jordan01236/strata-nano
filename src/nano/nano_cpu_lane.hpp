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

    struct BatchMissJob {
        const uint8_t* w_up;
        const uint8_t* w_down;
        int m;
        int tok_idx[16];
        float weight[16];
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
        x_q.resize(16 * fmt_up.h_bytes);
        h_buf.resize(16 * (size_t)F);
        h_q.resize(16 * fmt_down.h_bytes);
        y_buf.resize(16 * (size_t)L);
        thr_h.resize((size_t)n_threads * 16 * (size_t)F);
        thr_hq.resize((size_t)n_threads * 16 * fmt_down.h_bytes);
        thr_y.resize((size_t)n_threads * 16 * (size_t)L);
        thr_acc.resize((size_t)n_threads * 16 * (size_t)L);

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

    // Batched multi-token (2 <= T <= 16) CPU MoE miss lane: evaluates each unique missed expert ONCE
    // across all m tokens that routed to it using Strata's multi-token AVX-512/AVX2 gg_cpu_down kernels!
    void run_misses_batch(const float* h_latent_batch, int T,
                          const BatchMissJob* jobs, int n_jobs,
                          int L, int F, float clamp_val, float* out_acc_batch) {
        memset(out_acc_batch, 0, (size_t)T * L * sizeof(float));
        if (n_jobs <= 0 || T <= 0) return;

        // Quantize all T token latents ONCE
        for (int t = 0; t < T; ++t) {
            strata::ds4::gguf::gg_cpu_quant(fmt_up.d_act, h_latent_batch + (size_t)t * L,
                                            L, x_q.data() + (size_t)t * fmt_up.h_bytes);
        }

        cur_batch_jobs = jobs;
        cur_n_jobs = n_jobs;
        cur_T = T;
        cur_L = L;
        cur_F = F;
        cur_clamp = clamp_val;
        batch_next.store(0, std::memory_order_relaxed);

        run_parallel(4);

        // Reduce per-thread accumulators into out_acc_batch[T, L]
        const size_t tl = (size_t)T * L;
        for (int tid = 0; tid < n_threads; ++tid) {
            const float* ta = thr_acc.data() + (size_t)tid * 16 * L;
            for (size_t i = 0; i < tl; ++i) out_acc_batch[i] += ta[i];
        }
    }

private:
    std::vector<uint8_t> x_q;
    std::vector<float>   h_buf;
    std::vector<uint8_t> h_q;
    std::vector<float>   y_buf;
    std::vector<float>   thr_h;
    std::vector<uint8_t> thr_hq;
    std::vector<float>   thr_y;
    std::vector<float>   thr_acc;

    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<int> done_cnt{0};
    std::atomic<int> batch_next{0};
    uint64_t gen_id = 0;
    bool stop_flag = false;

    int cur_phase = 0;
    const MissJob* cur_jobs = nullptr;
    const BatchMissJob* cur_batch_jobs = nullptr;
    int cur_n_jobs = 0;
    int cur_T = 1;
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
        } else if (cur_phase == 4) {
            // Dynamic work-stealing across unique missed experts (loads each expert's weights ONCE for all m tokens!)
            float* my_h   = thr_h.data()   + (size_t)tid * 16 * cur_F;
            uint8_t* my_hq = thr_hq.data() + (size_t)tid * 16 * fmt_down.h_bytes;
            float* my_y   = thr_y.data()   + (size_t)tid * 16 * cur_L;
            float* my_acc = thr_acc.data() + (size_t)tid * 16 * cur_L;
            memset(my_acc, 0, (size_t)cur_T * cur_L * sizeof(float));

            const void* xq_ptrs[16];
            float* h_ptrs[16];
            const void* hq_ptrs[16];
            float* y_ptrs[16];

            while (true) {
                int j = batch_next.fetch_add(1, std::memory_order_relaxed);
                if (j >= cur_n_jobs) break;
                const auto& job = cur_batch_jobs[j];
                const int m = job.m;
                for (int k = 0; k < m; ++k) {
                    xq_ptrs[k] = x_q.data() + (size_t)job.tok_idx[k] * fmt_up.h_bytes;
                    h_ptrs[k]  = my_h + (size_t)k * cur_F;
                    hq_ptrs[k] = my_hq + (size_t)k * fmt_down.h_bytes;
                    y_ptrs[k]  = my_y + (size_t)k * cur_L;
                }
                strata::ds4::gguf::gg_cpu_down(fmt_up, job.w_up, xq_ptrs, m, h_ptrs, 0, cur_F);
                for (int k = 0; k < m; ++k) {
                    float* hk = h_ptrs[k];
                    for (int r = 0; r < cur_F; ++r) {
                        float xi = hk[r];
                        float v = (xi > 0.0f) ? (cur_clamp * std::tanh(xi / cur_clamp)) : 0.0f;
                        hk[r] = v * v;
                    }
                    strata::ds4::gguf::gg_cpu_quant(fmt_down.d_act, hk, cur_F, my_hq + (size_t)k * fmt_down.h_bytes);
                }
                strata::ds4::gguf::gg_cpu_down(fmt_down, job.w_down, hq_ptrs, m, y_ptrs, 0, cur_L);
                for (int k = 0; k < m; ++k) {
                    float w = job.weight[k];
                    const float* yk = y_ptrs[k];
                    float* dst = my_acc + (size_t)job.tok_idx[k] * cur_L;
                    for (int c = 0; c < cur_L; ++c) dst[c] += w * yk[c];
                }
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
