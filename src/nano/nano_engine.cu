// strata-nano: High-throughput HIP engine for Mistral 5 Nano (nemochonk) on AMD RDNA3/RDNA4.
#include "nano_gguf.hpp"
#include "nano_kernels.cuh"
#include "nano_cpu_lane.hpp"
#include "nano_vision.hpp"
#include "nano_server.hpp"
#include "../dsv41/ds4_iq.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <unordered_map>
#include <vector>

namespace strata::nano {

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

#define BLAS_CHECK(expr) do { \
    hipblasStatus_t _s = (expr); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "hipBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

struct LayerWeights {
    bool is_attn = false;
    bool has_ffn = false;
    bool is_moe  = false;
    int  attn_idx = -1;
    int  ssm_idx  = -1;
    int  moe_idx  = -1;

    // Hyper-connections (F32 on GPU)
    float* hc_attn_read = nullptr;
    float* hc_attn_ret  = nullptr;
    float* hc_attn_write = nullptr;
    float* attn_norm    = nullptr;

    // Attention or SSM projections (Q8_0 on GPU)
    void* wq = nullptr;
    void* wk = nullptr;
    void* wv = nullptr;
    void* wo = nullptr; // attn_output or ssm_out
    void* wg = nullptr; // attn_gate (SSM)

    // SSM extras
    float*    ssm_conv1d = nullptr;
    uint16_t* ssm_alpha  = nullptr; // BF16
    uint16_t* ssm_beta   = nullptr; // BF16
    float*    ssm_a      = nullptr;
    float*    ssm_dt_b   = nullptr;
    float*    ssm_norm   = nullptr;

    // Lightning Indexer (attn layers)
    float*    idx_q_norm   = nullptr;
    float*    idx_q_norm_b = nullptr;
    uint16_t* idx_q_b      = nullptr; // BF16
    uint16_t* idx_k        = nullptr; // BF16
    float*    idx_k_norm   = nullptr;
    float*    idx_k_norm_b = nullptr;
    uint16_t* idx_proj     = nullptr; // BF16

    // FFN hyper-connections
    float* hc_ffn_read  = nullptr;
    float* hc_ffn_ret   = nullptr;
    float* hc_ffn_write = nullptr;
    float* ffn_norm     = nullptr;

    // Dense FFN (4 layers, Q8_0 on GPU)
    void* ffn_up   = nullptr;
    void* ffn_down = nullptr;

    // Latent MoE (28 layers)
    float* hc_shortcut_read = nullptr;
    float* shortcut_norm    = nullptr;
    float* gate_inp         = nullptr; // F32 [512, 3072] on GPU
    float* exp_probs_b      = nullptr; // F32 [512] on GPU
    void*  routed_down      = nullptr; // Q8_0 [768, 3072] on GPU
    float* routed_norm      = nullptr; // F32 [768] on GPU
    void*  routed_up        = nullptr; // Q8_0 [3072, 768] on GPU
    void*  up_shexp         = nullptr; // Q8_0 [4096, 3072] on GPU
    void*  down_shexp       = nullptr; // Q8_0 [3072, 4096] on GPU

    // Host-pinned IQ3_XXS / IQ2_S experts (stay in pinned RAM!)
    const uint8_t* h_up_exps   = nullptr;
    const uint8_t* h_down_exps = nullptr;
    int exp_up_type   = GGML_T_IQ3_XXS;
    int exp_down_type = GGML_T_IQ3_XXS;
    size_t exp_up_bytes   = 0; // per expert
    size_t exp_down_bytes = 0; // per expert
};

// Simple LRU/clock GPU MoE expert cache for T=1 decode
struct MoECache {
    int n_slots = 0;
    size_t slot_up_bytes = 0;
    size_t slot_down_bytes = 0;
    uint8_t* d_up   = nullptr; // [n_slots, slot_up_bytes]
    uint8_t* d_down = nullptr; // [n_slots, slot_down_bytes]
    std::vector<int64_t> slot_key;  // (layer << 16) | exp, or -1
    std::vector<uint64_t> slot_age;
    std::unordered_map<int64_t, int> map;
    uint64_t clock = 0;
    uint64_t hits = 0, misses = 0;

    void init(int slots, size_t up_b, size_t down_b) {
        n_slots = slots;
        slot_up_bytes = up_b;
        slot_down_bytes = down_b;
        if (slots <= 0) return;
        HIP_CHECK(hipMalloc(&d_up,   (size_t)slots * up_b));
        HIP_CHECK(hipMalloc(&d_down, (size_t)slots * down_b));
        slot_key.assign(slots, -1);
        slot_age.assign(slots, 0);
        map.reserve(slots * 2);
    }

    void destroy() {
        if (d_up) hipFree(d_up);
        if (d_down) hipFree(d_down);
        d_up = d_down = nullptr;
    }

    int lookup_or_alloc(int layer, int exp, bool& hit) {
        int64_t key = ((int64_t)layer << 16) | exp;
        auto it = map.find(key);
        if (it != map.end()) {
            hit = true;
            hits++;
            slot_age[it->second] = ++clock;
            return it->second;
        }
        hit = false;
        misses++;
        // Find LRU slot
        int victim = 0;
        uint64_t best_age = UINT64_MAX;
        for (int i = 0; i < n_slots; ++i) {
            if (slot_key[i] < 0) { victim = i; break; }
            if (slot_age[i] < best_age) { best_age = slot_age[i]; victim = i; }
        }
        if (slot_key[victim] >= 0) map.erase(slot_key[victim]);
        slot_key[victim] = key;
        slot_age[victim] = ++clock;
        map[key] = victim;
        return victim;
    }
};

class NanoEngine {
public:
    GGUFFile gguf;
    NanoHParams hp;
    std::vector<LayerWeights> layers;

    // Global weights on GPU
    void*  d_tok_embd   = nullptr; // Q8_0 [3072, 262144]
    void*  d_output     = nullptr; // Q8_0 [3072, 262144]
    float* d_output_norm = nullptr;
    float* d_hc_head_read = nullptr;

    // Streams & BLAS
    hipStream_t s_comp = nullptr;
    hipStream_t s_copy = nullptr;
    hipblasHandle_t blas = nullptr;
    hipEvent_t ev_copy[2] = {nullptr, nullptr};
    hipEvent_t ev_comp[2] = {nullptr, nullptr};
    hipEvent_t ev_route   = nullptr;

    // States
    int max_ctx = 32768;
    int max_batch = 4096;
    int cur_pos = 0;
    int n_attn_layers = 0;
    int n_ssm_layers  = 0;
    std::vector<uint16_t*> d_k_cache, d_v_cache, d_ik_cache; // per attn layer
    std::vector<float*>    d_conv_state, d_ssm_state;        // per ssm layer
    std::vector<float*>    d_conv_state_bak, d_ssm_state_bak; // GPU rollback backup for speculative verify

    static constexpr int MAX_VERIFY = 16;
    static constexpr size_t MAX_MID_SNAPS = 12;
    int spec_max = 8;               // max suffix-draft tokens per verify window (0 = disabled)
    int prompt_cache_every = 8192;  // mid-prompt checkpoint interval in tokens (0 = disabled)

    // Prefix-cache SSM snapshots on host (~30 MiB each for all 32 SSM layers)
    struct SsmSnapshot {
        std::string text;
        std::vector<int32_t> tokens;
        std::vector<std::vector<float>> conv;
        std::vector<std::vector<float>> ssm;
    };
    SsmSnapshot snap_turn;
    SsmSnapshot snap_sys;
    std::vector<SsmSnapshot> mid_snaps;

    // Scratch buffers (d_work0 & d_work1 alias non-overlapping layer buffers)
    float*    d_work0   = nullptr;    // [max_batch, 16896]
    float*    d_work1   = nullptr;    // [max_batch, 16896]
    float*    d_streams = nullptr;    // [max_batch, 3, 3072]
    float*    d_cur     = nullptr;    // [max_batch, 3072]
    float*    d_short   = nullptr;    // [max_batch, 3072]
    float*    d_qkv     = nullptr;    // alias d_work0
    float*    d_mixed   = nullptr;    // alias d_work1
    float*    d_gate    = nullptr;    // [max_batch, 1536]
    float*    d_beta_raw = nullptr, *d_beta = nullptr; // [max_batch, 72]
    float*    d_alpha_raw = nullptr, *d_g = nullptr;   // [max_batch, 24]
    float*    d_attn_out = nullptr;   // alias d_work0 + max_batch*512
    float*    d_attn_split = nullptr; // [16, 32, 258] for Split-K FlashDecoding
    float*    d_idx_scores = nullptr; // [max_ctx] for T=1 Lightning Indexer
    int32_t*  d_idx_top_idx = nullptr; // [256, 2048] for Lightning Indexer top-k
    int32_t*  d_idx_top_cnt = nullptr; // [256]
    float*    d_ffn_h    = nullptr;   // alias d_work1
    float*    d_ffn_out  = nullptr;   // [max_batch, 3072]
    float*    d_moe_logits = nullptr; // [max_batch, 512]
    int32_t*  d_top_ids  = nullptr;   // [max_batch, 10]
    float*    d_top_w    = nullptr;   // [max_batch, 10]
    float*    d_latent   = nullptr;   // [max_batch, 768]
    float*    d_latent_acc = nullptr; // [max_batch, 768]
    float*    d_logits   = nullptr;   // [262144]
    float*    d_verify_logits = nullptr; // [MAX_VERIFY, 262144] for speculative verify
    int32_t*  d_tokens   = nullptr;   // [max_batch]
    int32_t*  d_argmax   = nullptr;   // [1]

    // Q8_32 activation quant scratch for fast dp4a T=1 decode (dense + ds4_iq::mv)
    int8_t*   d_xq       = nullptr;   // [16384]
    float*    d_xd       = nullptr;   // [512]
    int8_t*   d_exp_hq   = nullptr;   // [10, 4096]
    float*    d_exp_hd   = nullptr;   // [10, 128]

    // FP16 scratch for hipBLAS GEMMs
    uint16_t* d_x_f16    = nullptr;   // [max_batch, 12288]
    uint16_t* d_y_f16    = nullptr;   // [max_batch, 12288] (gfx11 HH_SH fast path)
    uint16_t* d_w_f16    = nullptr;   // [12288 * 3072] = 72 MiB (largest dense matrix)
    bool      use_f16_gemm_out = false;

    // Double-buffered expert staging for async PCIe prefill
    uint8_t*  d_exp_up_raw[2]   = {nullptr, nullptr};
    uint8_t*  d_exp_down_raw[2] = {nullptr, nullptr};
    uint16_t* d_exp_up_f16      = nullptr; // [4096, 768] = 6 MiB
    uint16_t* d_exp_down_f16    = nullptr; // [768, 4096] = 6 MiB
    uint16_t* d_exp_x_f16       = nullptr; // alias d_work1
    float*    d_exp_h_f32       = nullptr; // alias d_work0
    uint16_t* d_exp_h_f16       = nullptr; // alias d_work1
    float*    d_exp_y_f32       = nullptr; // alias d_work0
    int32_t*  d_sorted_tok_idx  = nullptr; // [max_batch * 10]
    float*    d_sorted_tok_w    = nullptr; // [max_batch * 10]

    // Host pinned buffers for routing readback + single-DMA sorted MoE indices + CPU MoE lane
    int32_t* h_top_ids        = nullptr;
    float*   h_top_w          = nullptr;
    int32_t* h_sorted_tok_idx = nullptr;
    float*   h_sorted_tok_w   = nullptr;
    float*   h_latent         = nullptr; // [768] for CPU MoE lane
    float*   h_cpu_latent_acc = nullptr; // [768] for CPU MoE lane
    float*   h_hit_w          = nullptr; // [16]
    float*   d_cpu_latent_acc = nullptr; // [768]
    float*   d_hit_w          = nullptr; // [16]

    MoECache cache;
    NanoCpuLane cpu_lane;
    NanoVision vision;
    struct EmbdSpan { int start_pos; int n_tokens; const float* data; };
    bool use_cpu_misses = false;
    int  cpu_threads    = 8;
    std::vector<uint16_t> exp_seen; // [n_layer * n_expert] frequency counter for smart GPU cache promotion
    uint64_t cpu_miss_evals = 0;
    bool host_pinned = false;
    bool do_profile = false;
    double t_ssm_ms = 0, t_attn_ms = 0, t_ffn_ms = 0, t_moe_route_ms = 0, t_moe_exp_ms = 0, t_head_ms = 0;

    void reset_profile() { t_ssm_ms = t_attn_ms = t_ffn_ms = t_moe_route_ms = t_moe_exp_ms = t_head_ms = 0; }
    void print_profile(const char* tag) {
        if (!do_profile) return;
        double tot = t_ssm_ms + t_attn_ms + t_ffn_ms + t_moe_route_ms + t_moe_exp_ms + t_head_ms;
        fprintf(stderr, "PROFILE [%s] total=%.1fms | ssm=%.1fms attn=%.1fms dense_ffn=%.1fms moe_route+sh=%.1fms moe_exps=%.1fms lm_head=%.1fms\n",
                tag, tot, t_ssm_ms, t_attn_ms, t_ffn_ms, t_moe_route_ms, t_moe_exp_ms, t_head_ms);
    }

    ~NanoEngine() { destroy(); }

    void destroy() {
        cache.destroy();
        if (host_pinned && gguf.base) {
            (void)hipHostUnregister((void*)gguf.base);
            host_pinned = false;
        }
        if (blas) hipblasDestroy(blas);
        if (s_comp) hipStreamDestroy(s_comp);
        if (s_copy) hipStreamDestroy(s_copy);
    }

    template<typename T>
    T* upload(const std::string& name) {
        const auto& ti = gguf.req(name);
        T* p = nullptr;
        HIP_CHECK(hipMalloc(&p, ti.nbytes));
        HIP_CHECK(hipMemcpy(p, ti.data, ti.nbytes, hipMemcpyHostToDevice));
        return p;
    }

    bool load(const std::string& path, int ctx_len = 32768, int batch_cap = 4096, int cache_mib = 0) {
        auto t0 = std::chrono::steady_clock::now();
        if (!gguf.open(path)) { fprintf(stderr, "Failed to open GGUF: %s\n", path.c_str()); return false; }
        hp = gguf.hp;
        max_ctx = ctx_len;
        max_batch = batch_cap;

        HIP_CHECK(hipStreamCreate(&s_comp));
        HIP_CHECK(hipStreamCreate(&s_copy));
        HIP_CHECK(hipEventCreateWithFlags(&ev_copy[0], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_copy[1], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_comp[0], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_comp[1], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_route,   hipEventDisableTiming));
        BLAS_CHECK(hipblasCreate(&blas));
        BLAS_CHECK(hipblasSetStream(blas, s_comp));

        // Pin the mmap'd GGUF in place for full PCIe Gen5 x16 DMA!
        hipError_t pe = hipHostRegister((void*)gguf.base, gguf.file_size, hipHostRegisterPortable | hipHostRegisterReadOnly);
        if (pe == hipSuccess) {
            host_pinned = true;
            fprintf(stderr, "strata-nano: pinned %.1f GiB GGUF in place for async PCIe DMA\n", gguf.file_size / (1024.0*1024.0*1024.0));
        } else {
            (void)hipGetLastError();
            fprintf(stderr, "strata-nano: warn: hipHostRegister failed (%d), falling back to pageable DMA\n", (int)pe);
        }

        // Upload global tensors
        d_tok_embd     = upload<void>("token_embd.weight");
        d_output       = upload<void>("output.weight");
        d_output_norm  = upload<float>("output_norm.weight");
        d_hc_head_read = upload<float>("wide_res_readout.weight");

        layers.resize(hp.n_layer);
        size_t exp_up_b = 0, exp_down_b = 0;

        for (int il = 0; il < hp.n_layer; ++il) {
            auto& l = layers[il];
            std::string P = "blk." + std::to_string(il) + ".";
            l.hc_attn_read  = upload<float>(P + "attn_wide_res_read.weight");
            l.hc_attn_ret   = upload<float>(P + "attn_wide_res_retention.weight");
            l.hc_attn_write = upload<float>(P + "attn_wide_res_write.weight");
            l.attn_norm     = upload<float>(P + "attn_norm.weight");

            l.wq = upload<void>(P + "attn_q.weight");
            l.wk = upload<void>(P + "attn_k.weight");
            l.wv = upload<void>(P + "attn_v.weight");

            l.is_attn = (hp.head_count_kv[il] > 0);
            if (l.is_attn) {
                l.attn_idx   = n_attn_layers++;
                l.wo         = upload<void>(P + "attn_output.weight");
                l.idx_q_norm   = upload<float>(P + "indexer.q_norm.weight");
                l.idx_q_norm_b = upload<float>(P + "indexer.q_norm.bias");
                l.idx_q_b      = upload<uint16_t>(P + "indexer.attn_q_b.weight");
                l.idx_k        = upload<uint16_t>(P + "indexer.attn_k.weight");
                l.idx_k_norm   = upload<float>(P + "indexer.k_norm.weight");
                l.idx_k_norm_b = upload<float>(P + "indexer.k_norm.bias");
                l.idx_proj     = upload<uint16_t>(P + "indexer.proj.weight");
            } else {
                l.ssm_idx    = n_ssm_layers++;
                l.wo         = upload<void>(P + "ssm_out.weight");
                l.wg         = upload<void>(P + "attn_gate.weight");
                l.ssm_conv1d = upload<float>(P + "ssm_conv1d.weight");
                l.ssm_alpha  = upload<uint16_t>(P + "ssm_alpha.weight");
                l.ssm_beta   = upload<uint16_t>(P + "ssm_beta.weight");
                l.ssm_a      = upload<float>(P + "ssm_a");
                l.ssm_dt_b   = upload<float>(P + "ssm_dt.bias");
                l.ssm_norm   = upload<float>(P + "ssm_norm.weight");
            }

            if (gguf.find(P + "ffn_norm.weight")) {
                l.has_ffn      = true;
                l.hc_ffn_read  = upload<float>(P + "ffn_wide_res_read.weight");
                l.hc_ffn_ret   = upload<float>(P + "ffn_wide_res_retention.weight");
                l.hc_ffn_write = upload<float>(P + "ffn_wide_res_write.weight");
                l.ffn_norm     = upload<float>(P + "ffn_norm.weight");

                if (gguf.find(P + "ffn_up_exps.weight")) {
                    l.is_moe = true;
                    l.hc_shortcut_read = upload<float>(P + "ffn_shortcut_wide_res_read.weight");
                    l.shortcut_norm    = upload<float>(P + "ffn_shortcut_norm.weight");
                    l.gate_inp         = upload<float>(P + "ffn_gate_inp.weight");
                    l.exp_probs_b      = upload<float>(P + "exp_probs_b.bias");
                    l.routed_down      = upload<void>(P + "ffn_routed_down.weight");
                    l.routed_norm      = upload<float>(P + "ffn_routed_norm.weight");
                    l.routed_up        = upload<void>(P + "ffn_routed_up.weight");
                    l.up_shexp         = upload<void>(P + "ffn_up_shexp.weight");
                    l.down_shexp       = upload<void>(P + "ffn_down_shexp.weight");

                    const auto& tu = gguf.req(P + "ffn_up_exps.weight");
                    const auto& td = gguf.req(P + "ffn_down_exps.weight");
                    l.h_up_exps      = tu.data;
                    l.h_down_exps    = td.data;
                    l.exp_up_type    = tu.type;
                    l.exp_down_type  = td.type;
                    l.exp_up_bytes   = tu.nbytes / hp.n_expert;
                    l.exp_down_bytes = td.nbytes / hp.n_expert;
                    exp_up_b   = l.exp_up_bytes;
                    exp_down_b = l.exp_down_bytes;
                } else {
                    l.ffn_up   = upload<void>(P + "ffn_up.weight");
                    l.ffn_down = upload<void>(P + "ffn_down.weight");
                }
            }
        }

        // Allocate KV & SSM states
        d_k_cache.resize(n_attn_layers);
        d_v_cache.resize(n_attn_layers);
        d_ik_cache.resize(n_attn_layers);
        for (int i = 0; i < n_attn_layers; ++i) {
            HIP_CHECK(hipMalloc(&d_k_cache[i],  (size_t)max_ctx * hp.head_dim * 2));
            HIP_CHECK(hipMalloc(&d_v_cache[i],  (size_t)max_ctx * hp.head_dim * 2));
            HIP_CHECK(hipMalloc(&d_ik_cache[i], (size_t)max_ctx * hp.indexer_head_size * 2));
        }
        d_conv_state.resize(n_ssm_layers);
        d_ssm_state.resize(n_ssm_layers);
        if (spec_max > 0) {
            d_conv_state_bak.resize(n_ssm_layers);
            d_ssm_state_bak.resize(n_ssm_layers);
        }
        const int ssm_ch = hp.ssm_n_group * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + hp.ssm_d_inner / hp.ssm_n_group));
        const int ssm_v  = hp.ssm_d_inner / hp.ssm_n_group;
        for (int i = 0; i < n_ssm_layers; ++i) {
            HIP_CHECK(hipMalloc(&d_conv_state[i], (size_t)(hp.ssm_d_conv - 1) * ssm_ch * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_ssm_state[i],  (size_t)hp.ssm_n_group * ssm_v * hp.ssm_d_state * sizeof(float)));
            if (spec_max > 0) {
                HIP_CHECK(hipMalloc(&d_conv_state_bak[i], (size_t)(hp.ssm_d_conv - 1) * ssm_ch * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_ssm_state_bak[i],  (size_t)hp.ssm_n_group * ssm_v * hp.ssm_d_state * sizeof(float)));
            }
        }
        reset_state();

        // Allocate scratch buffers (d_work0 & d_work1 alias non-overlapping per-stage tensors)
        HIP_CHECK(hipMalloc(&d_work0,      (size_t)max_batch * ssm_ch * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_work1,      (size_t)max_batch * ssm_ch * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_streams,    (size_t)max_batch * hp.n_stream * hp.n_embd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_cur,        (size_t)max_batch * hp.n_embd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_short,      (size_t)max_batch * hp.n_embd * sizeof(float)));
        d_qkv      = d_work0;
        d_mixed    = d_work1;
        d_attn_out = d_work0 + (size_t)max_batch * 512;
        d_ffn_h    = d_work1;
        HIP_CHECK(hipMalloc(&d_gate,       (size_t)max_batch * hp.ssm_d_inner * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_beta_raw,   (size_t)max_batch * hp.ssm_n_group * hp.ssm_r * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_beta,       (size_t)max_batch * hp.ssm_n_group * hp.ssm_r * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_alpha_raw,  (size_t)max_batch * hp.ssm_n_group * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_g,          (size_t)max_batch * hp.ssm_n_group * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_attn_split,  (size_t)hp.n_head * 32 * (hp.head_dim + 2) * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_idx_scores,  (size_t)max_ctx * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_idx_top_idx, (size_t)256 * hp.indexer_top_k * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_idx_top_cnt, 256 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_ffn_out,    (size_t)max_batch * hp.n_embd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_moe_logits, (size_t)max_batch * hp.n_expert * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_top_ids,    (size_t)max_batch * hp.n_expert_used * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_top_w,      (size_t)max_batch * hp.n_expert_used * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_latent,     (size_t)max_batch * hp.moe_latent * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_latent_acc, (size_t)max_batch * hp.moe_latent * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_logits,     (size_t)hp.n_vocab * sizeof(float)));
        if (spec_max > 0) {
            HIP_CHECK(hipMalloc(&d_verify_logits, (size_t)MAX_VERIFY * hp.n_vocab * sizeof(float)));
        }
        HIP_CHECK(hipMalloc(&d_tokens,     (size_t)max_batch * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_argmax,     sizeof(int32_t)));

        HIP_CHECK(hipMalloc(&d_xq,         16384 * sizeof(int8_t)));
        HIP_CHECK(hipMalloc(&d_xd,         512 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_exp_hq,     (size_t)hp.n_expert_used * 4096 * sizeof(int8_t)));
        HIP_CHECK(hipMalloc(&d_exp_hd,     (size_t)hp.n_expert_used * 128 * sizeof(float)));

        HIP_CHECK(hipMalloc(&d_x_f16,      (size_t)max_batch * 12288 * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_w_f16,      (size_t)12288 * 3072 * sizeof(uint16_t)));

        // Auto-enable HH_SH (FP16 output, FP32 compute) on gfx11 (RDNA3) where hipBLASLt ships HH_SH instead of HH_SS
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            if (strncmp(prop.gcnArchName, "gfx11", 5) == 0) {
                use_f16_gemm_out = true;
                HIP_CHECK(hipMalloc(&d_y_f16, (size_t)max_batch * 12288 * sizeof(uint16_t)));
                fprintf(stderr, "strata-nano: detected %s -> enabling HH_SH (FP16-out, F32-accum) WMMA fast path\n", prop.gcnArchName);
            }
        }

        // Double-buffered expert staging
        for (int b = 0; b < 2; ++b) {
            HIP_CHECK(hipMalloc(&d_exp_up_raw[b],   exp_up_b));
            HIP_CHECK(hipMalloc(&d_exp_down_raw[b], exp_down_b));
        }
        HIP_CHECK(hipMalloc(&d_exp_up_f16,   (size_t)4096 * hp.moe_latent * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_exp_down_f16, (size_t)hp.moe_latent * 4096 * sizeof(uint16_t)));
        d_exp_h_f32 = d_work0;
        d_exp_y_f32 = d_work0 + (size_t)max_batch * 4096;
        d_exp_h_f16 = (uint16_t*)d_work1;
        d_exp_x_f16 = (uint16_t*)(d_work1 + (size_t)max_batch * 4096);
        HIP_CHECK(hipMalloc(&d_sorted_tok_idx, (size_t)max_batch * hp.n_expert_used * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_sorted_tok_w,   (size_t)max_batch * hp.n_expert_used * sizeof(float)));

        HIP_CHECK(hipHostMalloc(&h_top_ids,        (size_t)max_batch * hp.n_expert_used * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_top_w,          (size_t)max_batch * hp.n_expert_used * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_sorted_tok_idx, (size_t)max_batch * hp.n_expert_used * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_sorted_tok_w,   (size_t)max_batch * hp.n_expert_used * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_latent,         (size_t)MAX_VERIFY * hp.moe_latent * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_cpu_latent_acc, (size_t)MAX_VERIFY * hp.moe_latent * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_hit_w,          16 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_cpu_latent_acc,     (size_t)MAX_VERIFY * hp.moe_latent * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_hit_w,              16 * sizeof(float)));
        exp_seen.assign((size_t)hp.n_layer * hp.n_expert, 0);

        if (use_cpu_misses) {
            int up_t = GGML_T_IQ3_XXS, dn_t = GGML_T_IQ3_XXS;
            for (const auto& l : layers) {
                if (l.is_moe) { up_t = l.exp_up_type; dn_t = l.exp_down_type; break; }
            }
            cpu_lane.init(up_t, dn_t, hp.moe_latent, 4096, cpu_threads);
        }

        // Size GPU MoE expert cache from remaining free VRAM (leave 448 MiB headroom for hipBLAS/runtime)
        size_t vfree = 0, vtot = 0;
        HIP_CHECK(hipMemGetInfo(&vfree, &vtot));
        size_t reserve = 448ull * 1024 * 1024;
        size_t avail = (cache_mib > 0) ? (size_t)cache_mib * 1024 * 1024 : (vfree > reserve ? vfree - reserve : 0);
        size_t per_slot = exp_up_b + exp_down_b;
        int slots = (per_slot > 0) ? (int)(avail / per_slot) : 0;
        cache.init(slots, exp_up_b, exp_down_b);

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        HIP_CHECK(hipMemGetInfo(&vfree, &vtot));
        fprintf(stderr, "strata-nano: loaded in %.2fs | MoE cache: %d slots (%.1f MiB) | VRAM free: %.1f / %.1f MiB\n",
                dt, slots, (slots * per_slot) / (1024.0*1024.0), vfree/(1024.0*1024.0), vtot/(1024.0*1024.0));
        return true;
    }

    void reset_state() {
        cur_pos = 0;
        const int ssm_ch = hp.ssm_n_group * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + hp.ssm_d_inner / hp.ssm_n_group));
        const int ssm_v  = hp.ssm_d_inner / hp.ssm_n_group;
        for (int i = 0; i < n_ssm_layers; ++i) {
            HIP_CHECK(hipMemsetAsync(d_conv_state[i], 0, (size_t)(hp.ssm_d_conv - 1) * ssm_ch * sizeof(float), s_comp));
            HIP_CHECK(hipMemsetAsync(d_ssm_state[i],  0, (size_t)hp.ssm_n_group * ssm_v * hp.ssm_d_state * sizeof(float), s_comp));
        }
        HIP_CHECK(hipStreamSynchronize(s_comp));
    }

    void save_snapshot(SsmSnapshot& snap, const std::string& text, const std::vector<int32_t>& tokens) {
        const int ssm_ch = hp.ssm_n_group * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + hp.ssm_d_inner / hp.ssm_n_group));
        const int ssm_v  = hp.ssm_d_inner / hp.ssm_n_group;
        size_t conv_n = (size_t)(hp.ssm_d_conv - 1) * ssm_ch;
        size_t ssm_n  = (size_t)hp.ssm_n_group * ssm_v * hp.ssm_d_state;
        snap.text   = text;
        snap.tokens = tokens;
        snap.conv.resize(n_ssm_layers);
        snap.ssm.resize(n_ssm_layers);
        for (int i = 0; i < n_ssm_layers; ++i) {
            snap.conv[i].resize(conv_n);
            snap.ssm[i].resize(ssm_n);
            HIP_CHECK(hipMemcpyAsync(snap.conv[i].data(), d_conv_state[i], conv_n * sizeof(float), hipMemcpyDeviceToHost, s_comp));
            HIP_CHECK(hipMemcpyAsync(snap.ssm[i].data(),  d_ssm_state[i],  ssm_n  * sizeof(float), hipMemcpyDeviceToHost, s_comp));
        }
        HIP_CHECK(hipStreamSynchronize(s_comp));
    }

    void restore_snapshot(const SsmSnapshot& snap) {
        const int ssm_ch = hp.ssm_n_group * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + hp.ssm_d_inner / hp.ssm_n_group));
        const int ssm_v  = hp.ssm_d_inner / hp.ssm_n_group;
        size_t conv_n = (size_t)(hp.ssm_d_conv - 1) * ssm_ch;
        size_t ssm_n  = (size_t)hp.ssm_n_group * ssm_v * hp.ssm_d_state;
        cur_pos = (int)snap.tokens.size();
        for (int i = 0; i < n_ssm_layers; ++i) {
            HIP_CHECK(hipMemcpyAsync(d_conv_state[i], snap.conv[i].data(), conv_n * sizeof(float), hipMemcpyHostToDevice, s_comp));
            HIP_CHECK(hipMemcpyAsync(d_ssm_state[i],  snap.ssm[i].data(),  ssm_n  * sizeof(float), hipMemcpyHostToDevice, s_comp));
        }
        HIP_CHECK(hipStreamSynchronize(s_comp));
    }

    void save_mid_snapshot(const std::vector<int32_t>& tokens) {
        if (tokens.empty()) return;
        for (const auto& s : mid_snaps) {
            if (s.tokens.size() == tokens.size() &&
                std::memcmp(s.tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0) {
                return;
            }
        }
        if (mid_snaps.size() >= MAX_MID_SNAPS) {
            mid_snaps.erase(mid_snaps.begin());
        }
        mid_snaps.emplace_back();
        save_snapshot(mid_snaps.back(), "", tokens);
    }

    // Fast GPU-to-GPU SSM state backup/restore (~0.04 ms) for speculative verify rollback
    void save_ssm_gpu() {
        const int ssm_ch = hp.ssm_n_group * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + hp.ssm_d_inner / hp.ssm_n_group));
        const int ssm_v  = hp.ssm_d_inner / hp.ssm_n_group;
        size_t conv_b = (size_t)(hp.ssm_d_conv - 1) * ssm_ch * sizeof(float);
        size_t ssm_b  = (size_t)hp.ssm_n_group * ssm_v * hp.ssm_d_state * sizeof(float);
        for (int i = 0; i < n_ssm_layers; ++i) {
            HIP_CHECK(hipMemcpyAsync(d_conv_state_bak[i], d_conv_state[i], conv_b, hipMemcpyDeviceToDevice, s_comp));
            HIP_CHECK(hipMemcpyAsync(d_ssm_state_bak[i],  d_ssm_state[i],  ssm_b,  hipMemcpyDeviceToDevice, s_comp));
        }
    }

    void restore_ssm_gpu(int target_pos) {
        const int ssm_ch = hp.ssm_n_group * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + hp.ssm_d_inner / hp.ssm_n_group));
        const int ssm_v  = hp.ssm_d_inner / hp.ssm_n_group;
        size_t conv_b = (size_t)(hp.ssm_d_conv - 1) * ssm_ch * sizeof(float);
        size_t ssm_b  = (size_t)hp.ssm_n_group * ssm_v * hp.ssm_d_state * sizeof(float);
        cur_pos = target_pos;
        for (int i = 0; i < n_ssm_layers; ++i) {
            HIP_CHECK(hipMemcpyAsync(d_conv_state[i], d_conv_state_bak[i], conv_b, hipMemcpyDeviceToDevice, s_comp));
            HIP_CHECK(hipMemcpyAsync(d_ssm_state[i],  d_ssm_state_bak[i],  ssm_b,  hipMemcpyDeviceToDevice, s_comp));
        }
    }

    // Speculative verification forward pass: evaluates T tokens (2 <= T <= MAX_VERIFY) and copies all T logit rows to host.
    void forward_verify(const int32_t* h_tokens, int T, float* h_logits_out) {
        (void)forward_chunk(h_tokens, T, false);
        k::hc_read_rmsnorm(d_streams, d_hc_head_read, d_output_norm, d_cur, T, hp.n_embd, hp.n_stream, hp.rms_eps, s_comp);
        for (int t = 0; t < T; ++t) {
            k::q8_quant_32(d_cur + (size_t)t * hp.n_embd, d_xq, d_xd, 1, hp.n_embd, s_comp);
            k::q8_0_gemv_dp4a(d_output, d_xq, d_xd, d_verify_logits + (size_t)t * hp.n_vocab, hp.n_vocab, hp.n_embd, s_comp);
        }
        HIP_CHECK(hipMemcpyAsync(h_logits_out, d_verify_logits, (size_t)T * hp.n_vocab * sizeof(float), hipMemcpyDeviceToHost, s_comp));
        HIP_CHECK(hipStreamSynchronize(s_comp));
    }

    void prefill_no_logits(const std::vector<int32_t>& tokens) {
        int n = (int)tokens.size();
        for (int off = 0; off < n; off += max_batch) {
            int chunk = std::min(max_batch, n - off);
            if (chunk <= 24) {
                for (int i = 0; i < chunk; ++i) (void)forward_chunk(&tokens[off + i], 1, false);
            } else {
                (void)forward_chunk(tokens.data() + off, chunk, false);
            }
        }
    }

    void copy_logits_to_host(float* dst) {
        HIP_CHECK(hipMemcpyAsync(dst, d_logits, (size_t)hp.n_vocab * sizeof(float), hipMemcpyDeviceToHost, s_comp));
        HIP_CHECK(hipStreamSynchronize(s_comp));
    }

    void forward_logits(const int32_t* h_tokens, int T) {
        (void)forward_chunk(h_tokens, T, true);
    }

    void prefill_logits(const std::vector<int32_t>& tokens, const std::vector<EmbdSpan>* embd_spans = nullptr) {
        int n = (int)tokens.size();
        for (int off = 0; off < n; off += max_batch) {
            int chunk = std::min(max_batch, n - off);
            bool last = (off + chunk == n);
            bool has_img = false;
            if (embd_spans && !embd_spans->empty()) {
                for (const auto& sp : *embd_spans) {
                    if (sp.start_pos < off + chunk && sp.start_pos + sp.n_tokens > off) { has_img = true; break; }
                }
            }
            if (chunk <= 24 && !has_img) {
                for (int i = 0; i < chunk; ++i) (void)forward_chunk(&tokens[off + i], 1, last && (i + 1 == chunk));
            } else {
                (void)forward_chunk(tokens.data() + off, chunk, last, embd_spans, off);
            }
        }
    }

    // Y[T, N] (row-major F32) = X[T, K] (row-major F16) @ W[N, K]^T (row-major F16)
    // In column-major hipBLAS: Y^T [N, T] = W [K, N]^T @ X^T [K, T] => C(N, T) = A(K, N)^T * B(K, T)
    void gemm_f16_to_f32(const uint16_t* d_w, const uint16_t* d_x, float* d_y, int T, int N, int K, int ldy = 0) {
        if (ldy == 0) ldy = N;
        float alpha = 1.0f, beta = 0.0f;
        if (use_f16_gemm_out && d_y_f16 != nullptr && (size_t)T * N <= (size_t)max_batch * 12288) {
            BLAS_CHECK(hipblasGemmEx(blas,
                HIPBLAS_OP_T, HIPBLAS_OP_N,
                N, T, K,
                &alpha,
                d_w, HIP_R_16F, K,
                d_x, HIP_R_16F, K,
                &beta,
                d_y_f16, HIP_R_16F, N,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            k::f16_to_f32_strided(d_y_f16, d_y, T, N, ldy, s_comp);
        } else {
            BLAS_CHECK(hipblasGemmEx(blas,
                HIPBLAS_OP_T, HIPBLAS_OP_N,
                N, T, K,
                &alpha,
                d_w, HIP_R_16F, K,
                d_x, HIP_R_16F, K,
                &beta,
                d_y, HIP_R_32F, ldy,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        }
    }

    // Dense Q8_0 matmul: Y[T, N] = X[T, K] @ W_q8[N, K]^T (with optional strided ldy)
    void mm_q8(const void* w_q8, const float* x_f32, float* y_f32, int T, int N, int K, int ldy = 0) {
        if (T == 1 && ldy == 0) {
            k::q8_quant_32(x_f32, d_xq, d_xd, 1, K, s_comp);
            k::q8_0_gemv_dp4a(w_q8, d_xq, d_xd, y_f32, N, K, s_comp);
        } else {
            k::q8_0_dequant_f16(w_q8, d_w_f16, N, K, s_comp);
            k::f32_to_f16(x_f32, d_x_f16, (size_t)T * K, s_comp);
            gemm_f16_to_f32(d_w_f16, d_x_f16, y_f32, T, N, K, ldy);
        }
    }

    void mm_bf16(const uint16_t* w_bf16, const float* x_f32, float* y_f32, int T, int N, int K) {
        if (T == 1) {
            k::bf16_gemv_f32(w_bf16, x_f32, y_f32, N, K, s_comp);
        } else {
            k::bf16_to_f16(w_bf16, d_w_f16, (size_t)N * K, s_comp);
            k::f32_to_f16(x_f32, d_x_f16, (size_t)T * K, s_comp);
            gemm_f16_to_f32(d_w_f16, d_x_f16, y_f32, T, N, K);
        }
    }

    void mm_f32(const float* w_f32, const float* x_f32, float* y_f32, int T, int N, int K) {
        if (T == 1) {
            k::f32_gemv(w_f32, x_f32, y_f32, N, K, s_comp);
        } else {
            k::f32_to_f16(w_f32, d_w_f16, (size_t)N * K, s_comp);
            k::f32_to_f16(x_f32, d_x_f16, (size_t)T * K, s_comp);
            gemm_f16_to_f32(d_w_f16, d_x_f16, y_f32, T, N, K);
        }
    }

    // Lightning Indexer top-2048 sparse MQA prefill (exact to Mistral 5 Nano training, O(T * 2048) up to 262K!)
    void run_mqa_prefill_sparse(int il, int ai, int T) {
        const auto& l = layers[il];
        const int H_idx = hp.indexer_n_head;    // 32
        const int D_idx = hp.indexer_head_size; // 128
        const int top_k = hp.indexer_top_k;     // 2048
        const float iw_scale = 1.0f / std::sqrt((float)(H_idx * D_idx));
        const float one = 1.0f, zero = 0.0f;

        // Scratch slices:
        // d_work1: [0 .. max_batch*4096) is d_ffn_h (output O); [max_batch*4096 .. max_batch*16896) holds dots!
        // d_work0: [max_batch*512 .. max_batch*4608) is d_attn_out (Q); [max_batch*4608 .. max_batch*16896) holds iq + scores!
        float* d_dots   = d_work1 + (size_t)max_batch * 4096;
        size_t max_dots = (size_t)max_batch * 12800;
        float* d_iq_buf = d_work0 + (size_t)max_batch * 4608; // up to 256 * 4096 floats (4 MiB)
        float* d_sc_buf = d_iq_buf + (size_t)256 * H_idx * D_idx;
        size_t max_sc   = (size_t)max_batch * 12288 - (size_t)256 * H_idx * D_idx;

        for (int q0 = 0; q0 < T; ) {
            int kv_est = cur_pos + q0 + std::min(128, T - q0);
            int bq = std::min(128, T - q0);
            while (bq > 1 && ((size_t)bq * H_idx * kv_est > max_dots || (size_t)bq * kv_est > max_sc)) bq >>= 1;
            int kv_len = cur_pos + q0 + bq;

            // If every token in this chunk has kv_len <= top_k, exact dense hipBLAS MQA is faster!
            if (kv_len <= top_k) {
                // Run dense hipBLAS MQA on [q0 .. q0+bq)
                const int H = hp.n_head, D = hp.head_dim;
                const float scale = 1.0f / std::sqrt((float)D);
                int M = bq * H;
                const float* q_src = d_attn_out + (size_t)q0 * H * D;
                float*       o_dst = d_ffn_h    + (size_t)q0 * H * D;
                k::f32_to_f16(q_src, d_x_f16, (size_t)M * D, s_comp);
                BLAS_CHECK(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    kv_len, M, D, &scale, d_k_cache[ai], HIP_R_16F, D, d_x_f16, HIP_R_16F, D,
                    &zero, d_dots, HIP_R_32F, kv_len, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                uint16_t* d_P_f16 = (uint16_t*)d_iq_buf;
                k::mqa_causal_softmax_f32_to_f16(d_dots, d_P_f16, bq, H, kv_len, cur_pos + q0, s_comp);
                BLAS_CHECK(hipblasGemmEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    D, M, kv_len, &one, d_v_cache[ai], HIP_R_16F, D, d_P_f16, HIP_R_16F, kv_len,
                    &zero, o_dst, HIP_R_32F, D, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                q0 += bq;
                continue;
            }

            // Lightning Indexer: iq = idx_q_b(LN(x)), iw = idx_proj(x)
            const float* x_chunk = d_cur + (size_t)q0 * hp.n_embd;
            k::layernorm_f32(x_chunk, l.idx_q_norm, l.idx_q_norm_b, d_ffn_out, bq, hp.n_embd, hp.ln_eps, s_comp);
            mm_bf16(l.idx_q_b, d_ffn_out, d_iq_buf, bq, H_idx * D_idx, hp.n_embd);
            mm_bf16(l.idx_proj, x_chunk, d_beta_raw, bq, H_idx, hp.n_embd);

            // dots [bq * 32, kv_len] = iq_f16 @ ik_cache^T
            int M_idx = bq * H_idx;
            k::f32_to_f16(d_iq_buf, d_x_f16, (size_t)M_idx * D_idx, s_comp);
            BLAS_CHECK(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                kv_len, M_idx, D_idx, &one,
                d_ik_cache[ai], HIP_R_16F, D_idx,
                d_x_f16,        HIP_R_16F, D_idx,
                &zero,
                d_dots,         HIP_R_32F, kv_len,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

            k::indexer_reduce_relu(d_dots, d_beta_raw, d_sc_buf, bq, H_idx, kv_len, iw_scale, s_comp);
            k::indexer_select_topk(d_sc_buf, d_idx_top_idx, d_idx_top_cnt, bq, kv_len, cur_pos + q0, top_k, s_comp);
            k::dsa_mqa_sparse_attn(d_attn_out + (size_t)q0 * hp.n_head * hp.head_dim,
                                   d_k_cache[ai], d_v_cache[ai],
                                   d_idx_top_idx, d_idx_top_cnt,
                                   d_ffn_h + (size_t)q0 * hp.n_head * hp.head_dim,
                                   nullptr, bq, hp.n_head, hp.head_dim, top_k, s_comp);
            q0 += bq;
        }
    }

    // hipBLAS Tensor-Core chunked MQA prefill attention (T > 1):
    // Q [T, 16*256] F32 in d_attn_out, K/V [pos0+T, 256] FP16 in d_k_cache/d_v_cache -> O [T, 16*256] F32 in d_ffn_h
    void run_mqa_prefill_blas(int ai, int T) {
        const int H = hp.n_head;   // 16
        const int D = hp.head_dim; // 256
        const float scale = 1.0f / std::sqrt((float)D);
        const float one = 1.0f, zero = 0.0f;

        // Free scratch slices:
        // d_work1 has max_batch*16896 floats; d_ffn_h uses [0 .. max_batch*4096)
        // So S_f32 sits at d_work1 + max_batch*4096 with capacity max_batch*12800 floats!
        // d_work0 has max_batch*16896 floats; d_attn_out uses [max_batch*512 .. max_batch*4608)
        // So P_f16 sits at d_work0 + max_batch*4608 with capacity max_batch*12288 floats = max_batch*24576 halfs!
        float*    d_S_f32 = d_work1 + (size_t)max_batch * 4096;
        uint16_t* d_P_f16 = (uint16_t*)(d_work0 + (size_t)max_batch * 4608);
        size_t max_s_elems = (size_t)max_batch * 12288; // fits both S_f32 and P_f16

        for (int q0 = 0; q0 < T; ) {
            int kv_len_est = pos0_plus(q0, std::min(256, T - q0));
            int bq = std::min(256, T - q0);
            while (bq > 1 && (size_t)bq * H * kv_len_est > max_s_elems) bq >>= 1;
            int kv_len = cur_pos + q0 + bq;
            int M = bq * H;

            const float* q_src = d_attn_out + (size_t)q0 * H * D;
            float*       o_dst = d_ffn_h    + (size_t)q0 * H * D;

            k::f32_to_f16(q_src, d_x_f16, (size_t)M * D, s_comp);
            // S^T [kv_len, M] = K [D, kv_len]^T @ Q [D, M]
            BLAS_CHECK(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                kv_len, M, D, &scale,
                d_k_cache[ai], HIP_R_16F, D,
                d_x_f16,       HIP_R_16F, D,
                &zero,
                d_S_f32,       HIP_R_32F, kv_len,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

            k::mqa_causal_softmax_f32_to_f16(d_S_f32, d_P_f16, bq, H, kv_len, cur_pos + q0, s_comp);

            // O^T [D, M] = V [D, kv_len] @ P [kv_len, M]
            BLAS_CHECK(hipblasGemmEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                D, M, kv_len, &one,
                d_v_cache[ai], HIP_R_16F, D,
                d_P_f16,       HIP_R_16F, kv_len,
                &zero,
                o_dst,         HIP_R_32F, D,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

            q0 += bq;
        }
    }
    int pos0_plus(int q0, int bq) const { return cur_pos + q0 + bq; }

    // Run one MoE layer (async double-buffered PCIe streaming for T>1; GPU cache + async PCIe for T=1)
    void run_moe(int il, int T) {
        const auto& l = layers[il];
        const int E = hp.n_expert;
        const int K = hp.n_expert_used;
        const int L = hp.moe_latent; // 768
        const int F = 4096;

        // 1. Router logits + latent down + copy routing (and 3KB latent if CPU lane) to host pinned memory IMMEDIATELY
        mm_f32(l.gate_inp, d_short, d_moe_logits, T, E, hp.n_embd);
        k::moe_route_sigmoid_topk(d_moe_logits, l.exp_probs_b, d_top_ids, d_top_w, T, E, K, hp.expert_weights_scale, s_comp);
        mm_q8(l.routed_down, d_short, d_latent, T, L, hp.n_embd);
        HIP_CHECK(hipMemcpyAsync(h_top_ids, d_top_ids, (size_t)T * K * sizeof(int32_t), hipMemcpyDeviceToHost, s_comp));
        HIP_CHECK(hipMemcpyAsync(h_top_w,   d_top_w,   (size_t)T * K * sizeof(float),   hipMemcpyDeviceToHost, s_comp));
        if (T <= MAX_VERIFY && use_cpu_misses && cpu_lane.available) {
            HIP_CHECK(hipMemcpyAsync(h_latent, d_latent, (size_t)T * L * sizeof(float), hipMemcpyDeviceToHost, s_comp));
        }
        HIP_CHECK(hipEventRecord(ev_route, s_comp));

        // 2. Shared expert on GPU (runs on s_comp WHILE CPU waits only on ev_route and starts s_copy DMAs or CPU AVX-512 misses!)
        if (T > 1) {
            HIP_CHECK(hipMemsetAsync(d_latent_acc, 0, (size_t)T * L * sizeof(float), s_comp));
        }
        mm_q8(l.up_shexp, d_cur, d_ffn_h, T, F, hp.n_embd);
        k::relu_sqr_clamp_inplace(d_ffn_h, (size_t)T * F, hp.relu_sqr_clamp, s_comp);
        mm_q8(l.down_shexp, d_ffn_h, d_ffn_out, T, hp.n_embd, F);

        // Wait ONLY for routing readback (not shared expert!) so CPU cache lookup & s_copy DMA / CPU lane overlap with shared expert!
        HIP_CHECK(hipEventSynchronize(ev_route));
        auto tp_exp0 = do_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        if (T == 1 && use_cpu_misses && cpu_lane.available) {
            // Concurrent GPU cache hits + 9800X3D AVX-512 CPU lane for misses!
            // Zero PCIe miss stalls and frequency-filtered GPU cache promotion (seen >= 2)!
            k::q8_quant_32(d_latent, d_xq, d_xd, 1, L, s_comp);
            const size_t up_rb   = strata::ds4::gguf::iq::row_bytes(l.exp_up_type, L);
            const size_t down_rb = strata::ds4::gguf::iq::row_bytes(l.exp_down_type, F);

            strata::ds4::gguf::iq::MvJob hit_up[16], hit_dn[16];
            NanoCpuLane::MissJob cpu_jobs[16];
            int n_hit = 0, n_cpu = 0;
            int promote_exps[16];
            int n_promote = 0;

            for (int j = 0; j < K; ++j) {
                int e = h_top_ids[j];
                float w = h_top_w[j];
                int64_t key = ((int64_t)il << 16) | e;
                auto it = (cache.n_slots > 0) ? cache.map.find(key) : cache.map.end();
                if (it != cache.map.end()) {
                    int slot = it->second;
                    cache.hits++;
                    cache.slot_age[slot] = ++cache.clock;
                    const uint8_t* su = cache.d_up   + (size_t)slot * l.exp_up_bytes;
                    const uint8_t* sd = cache.d_down + (size_t)slot * l.exp_down_bytes;

                    strata::ds4::gguf::iq::MvJob ju{};
                    ju.w = su; ju.ld = up_rb; ju.type = l.exp_up_type;
                    ju.k = L; ju.n = F; ju.ncol = 1;
                    ju.xq = d_xq; ju.xd = d_xd;
                    ju.y = d_exp_h_f32 + (size_t)n_hit * F; ju.ycs = F;

                    strata::ds4::gguf::iq::MvJob jd{};
                    jd.w = sd; jd.ld = down_rb; jd.type = l.exp_down_type;
                    jd.k = F; jd.n = L; jd.ncol = 1;
                    jd.xq = d_exp_hq + (size_t)n_hit * F; jd.xd = d_exp_hd + (size_t)n_hit * (F >> 5);
                    jd.y = d_exp_y_f32 + (size_t)n_hit * L; jd.ycs = L;

                    hit_up[n_hit] = ju;
                    hit_dn[n_hit] = jd;
                    h_hit_w[n_hit] = w;
                    n_hit++;
                } else {
                    cache.misses++;
                    cpu_miss_evals++;
                    cpu_jobs[n_cpu].w_up   = l.h_up_exps   + (size_t)e * l.exp_up_bytes;
                    cpu_jobs[n_cpu].w_down = l.h_down_exps + (size_t)e * l.exp_down_bytes;
                    cpu_jobs[n_cpu].weight = w;
                    n_cpu++;
                    uint16_t& sc = exp_seen[(size_t)il * E + e];
                    if (sc < 65535) sc++;
                    // Promote into GPU cache if cache still has empty slots OR expert is genuinely hot (seen >= 2)
                    if (cache.n_slots > 0 && ((int)cache.map.size() < cache.n_slots || sc >= 2)) {
                        promote_exps[n_promote++] = e;
                    }
                }
            }

            // 1. Enqueue ALL GPU cache hits on s_comp IMMEDIATELY (runs concurrently with CPU AVX-512 misses!)
            if (n_hit > 0) {
                HIP_CHECK(hipStreamWaitEvent(s_comp, ev_copy[1], 0)); // ensure any prior bg promotion completed
                HIP_CHECK(hipMemcpyAsync(d_hit_w, h_hit_w, (size_t)n_hit * sizeof(float), hipMemcpyHostToDevice, s_comp));
                strata::ds4::gguf::iq::mv(hit_up, n_hit, s_comp);
                k::relu_sqr_clamp_q8_quant_32(d_exp_h_f32, d_exp_hq, d_exp_hd, n_hit, F, hp.relu_sqr_clamp, s_comp);
                strata::ds4::gguf::iq::mv(hit_dn, n_hit, s_comp);
                k::reduce_weighted_rows(d_exp_y_f32, d_hit_w, d_latent_acc, n_hit, L, s_comp);
            }

            // 2. Run CPU AVX-512 misses on 9800X3D concurrently while GPU executes shared expert + hit experts!
            if (n_cpu > 0) {
                cpu_lane.run_misses(h_latent, cpu_jobs, n_cpu, L, F, hp.relu_sqr_clamp, h_cpu_latent_acc);
                if (n_hit == 0) {
                    HIP_CHECK(hipMemcpyAsync(d_latent_acc, h_cpu_latent_acc, (size_t)L * sizeof(float), hipMemcpyHostToDevice, s_comp));
                } else {
                    HIP_CHECK(hipMemcpyAsync(d_cpu_latent_acc, h_cpu_latent_acc, (size_t)L * sizeof(float), hipMemcpyHostToDevice, s_comp));
                    k::add_inplace_f32(d_latent_acc, d_cpu_latent_acc, L, s_comp);
                }
            }

            // 3. Background-promote hot missed experts into GPU cache on s_copy (after s_comp finishes reading current cache!)
            // Wait: to avoid overwriting a slot currently read by s_comp on this layer, only promote up to 2 hot experts
            // and wait for s_comp only if cache is full (evicting); if empty slots exist, zero wait!
            if (n_promote > 0) {
                int cap = std::min(n_promote, 2);
                bool need_evict = ((int)cache.map.size() + cap > cache.n_slots);
                if (need_evict) {
                    HIP_CHECK(hipEventRecord(ev_comp[0], s_comp));
                    HIP_CHECK(hipStreamWaitEvent(s_copy, ev_comp[0], 0));
                }
                for (int pi = 0; pi < cap; ++pi) {
                    int e = promote_exps[pi];
                    bool hit = false;
                    int slot = cache.lookup_or_alloc(il, e, hit);
                    if (!hit) {
                        uint8_t* su = cache.d_up   + (size_t)slot * l.exp_up_bytes;
                        uint8_t* sd = cache.d_down + (size_t)slot * l.exp_down_bytes;
                        HIP_CHECK(hipMemcpyAsync(su, l.h_up_exps   + (size_t)e * l.exp_up_bytes,   l.exp_up_bytes,   hipMemcpyHostToDevice, s_copy));
                        HIP_CHECK(hipMemcpyAsync(sd, l.h_down_exps + (size_t)e * l.exp_down_bytes, l.exp_down_bytes, hipMemcpyHostToDevice, s_copy));
                    }
                }
                HIP_CHECK(hipEventRecord(ev_copy[1], s_copy));
            }
        } else if (T == 1) {
            // Decode: batched ds4_iq::mv (dp4a int8 GEMV directly on IQ3_XXS, zero FP16 dequant!)
            // Overlap async PCIe DMA of cache misses on s_copy with shared expert + GPU cache hits on s_comp!
            // Note: d_xq/d_xd was already quantized on s_comp above! Wait: up_shexp/down_shexp also use d_xq/d_xd,
            // so quantize d_latent AFTER down_shexp on s_comp!
            k::q8_quant_32(d_latent, d_xq, d_xd, 1, L, s_comp);
            const size_t up_rb   = strata::ds4::gguf::iq::row_bytes(l.exp_up_type, L);
            const size_t down_rb = strata::ds4::gguf::iq::row_bytes(l.exp_down_type, F);

            strata::ds4::gguf::iq::MvJob hit_up[16], hit_dn[16];
            strata::ds4::gguf::iq::MvJob miss_up[16], miss_dn[16];
            int n_hit = 0, n_miss = 0;

            for (int j = 0; j < K; ++j) {
                int e = h_top_ids[j];
                const uint8_t* d_u = nullptr;
                const uint8_t* d_d = nullptr;
                bool hit = false;
                if (cache.n_slots > 0) {
                    int slot = cache.lookup_or_alloc(il, e, hit);
                    uint8_t* su = cache.d_up   + (size_t)slot * l.exp_up_bytes;
                    uint8_t* sd = cache.d_down + (size_t)slot * l.exp_down_bytes;
                    if (!hit) {
                        HIP_CHECK(hipMemcpyAsync(su, l.h_up_exps   + (size_t)e * l.exp_up_bytes,   l.exp_up_bytes,   hipMemcpyHostToDevice, s_copy));
                        HIP_CHECK(hipMemcpyAsync(sd, l.h_down_exps + (size_t)e * l.exp_down_bytes, l.exp_down_bytes, hipMemcpyHostToDevice, s_copy));
                    }
                    d_u = su; d_d = sd;
                } else {
                    // No cache: fallback copy into staging buffer 0 synchronously
                    HIP_CHECK(hipMemcpyAsync(d_exp_up_raw[0],   l.h_up_exps   + (size_t)e * l.exp_up_bytes,   l.exp_up_bytes,   hipMemcpyHostToDevice, s_copy));
                    HIP_CHECK(hipMemcpyAsync(d_exp_down_raw[0], l.h_down_exps + (size_t)e * l.exp_down_bytes, l.exp_down_bytes, hipMemcpyHostToDevice, s_copy));
                    d_u = d_exp_up_raw[0]; d_d = d_exp_down_raw[0];
                }

                strata::ds4::gguf::iq::MvJob ju{};
                ju.w = d_u; ju.ld = up_rb; ju.type = l.exp_up_type;
                ju.k = L; ju.n = F; ju.ncol = 1;
                ju.xq = d_xq; ju.xd = d_xd;
                ju.y = d_exp_h_f32 + (size_t)j * F; ju.ycs = F;

                strata::ds4::gguf::iq::MvJob jd{};
                jd.w = d_d; jd.ld = down_rb; jd.type = l.exp_down_type;
                jd.k = F; jd.n = L; jd.ncol = 1;
                jd.xq = d_exp_hq + (size_t)j * F; jd.xd = d_exp_hd + (size_t)j * (F >> 5);
                jd.y = d_exp_y_f32 + (size_t)j * L; jd.ycs = L;

                if (hit) {
                    hit_up[n_hit] = ju; hit_dn[n_hit] = jd; n_hit++;
                } else {
                    miss_up[n_miss] = ju; miss_dn[n_miss] = jd; n_miss++;
                }
            }
            if (n_miss > 0) HIP_CHECK(hipEventRecord(ev_copy[0], s_copy));

            // Compute GPU cache hits while misses DMA over PCIe!
            if (n_hit > 0) {
                strata::ds4::gguf::iq::mv(hit_up, n_hit, s_comp);
                // ReLU^2 + Q8_32 quant on all K slots (cheap, only 10*4096 elems, wait: only do after misses too if needed)
            }
            if (n_miss > 0) {
                HIP_CHECK(hipStreamWaitEvent(s_comp, ev_copy[0], 0));
                strata::ds4::gguf::iq::mv(miss_up, n_miss, s_comp);
            }
            // One fused ReLU^2 + Q8_32 quant across all K=10 experts!
            k::relu_sqr_clamp_q8_quant_32(d_exp_h_f32, d_exp_hq, d_exp_hd, K, F, hp.relu_sqr_clamp, s_comp);
            // One batched ds4_iq::mv for all K=10 down projections!
            strata::ds4::gguf::iq::MvJob all_dn[16];
            for (int i = 0; i < n_hit; ++i)  all_dn[i] = hit_dn[i];
            for (int i = 0; i < n_miss; ++i) all_dn[n_hit + i] = miss_dn[i];
            strata::ds4::gguf::iq::mv(all_dn, K, s_comp);
            k::reduce_weighted_rows(d_exp_y_f32, d_top_w, d_latent_acc, K, L, s_comp);
        } else {
            // Prefill: counting-sort all T*K assignments by expert e in 0..511 (zero heap allocs!),
            // copy sorted indices/weights in 2 single DMAs, and stream experts via double-buffered async PCIe!
            int counts[512] = {};
            const int total_pairs = T * K;
            for (int i = 0; i < total_pairs; ++i) counts[h_top_ids[i]]++;

            int offsets[513];
            offsets[0] = 0;
            int active[512];
            int n_act = 0;
            for (int e = 0; e < E; ++e) {
                offsets[e + 1] = offsets[e] + counts[e];
                if (counts[e] > 0) active[n_act++] = e;
            }
            int cursor[512];
            memcpy(cursor, offsets, (size_t)E * sizeof(int));
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < K; ++j) {
                    int e = h_top_ids[t * K + j];
                    int p = cursor[e]++;
                    h_sorted_tok_idx[p] = t;
                    h_sorted_tok_w[p]   = h_top_w[t * K + j];
                }
            }

            if (n_act > 0) {
                // Single H2D copy for ALL sorted indices & weights of this layer!
                HIP_CHECK(hipMemcpyAsync(d_sorted_tok_idx, h_sorted_tok_idx, (size_t)total_pairs * sizeof(int32_t), hipMemcpyHostToDevice, s_comp));
                HIP_CHECK(hipMemcpyAsync(d_sorted_tok_w,   h_sorted_tok_w,   (size_t)total_pairs * sizeof(float),   hipMemcpyHostToDevice, s_comp));

                // Check which active experts are ALREADY resident in the GPU MoE cache (zero PCIe DMA!)
                const uint8_t* cached_u[512] = {};
                const uint8_t* cached_d[512] = {};
                int miss_list[512];
                int n_miss = 0;
                for (int idx = 0; idx < n_act; ++idx) {
                    int e = active[idx];
                    if (cache.n_slots > 0) {
                        int64_t key = ((int64_t)il << 16) | e;
                        auto it = cache.map.find(key);
                        if (it != cache.map.end()) {
                            int slot = it->second;
                            cache.slot_age[slot] = ++cache.clock;
                            cached_u[idx] = cache.d_up   + (size_t)slot * l.exp_up_bytes;
                            cached_d[idx] = cache.d_down + (size_t)slot * l.exp_down_bytes;
                            continue;
                        }
                    }
                    miss_list[n_miss++] = idx;
                }

                // Helper lambda to run one expert (already on GPU at d_u/d_d) for m tokens at offset off
                auto run_one_prefill_exp = [&](const uint8_t* d_u, const uint8_t* d_d, int off, int m, bool record_buf, int buf_id) {
                    const int32_t* tok_idx_ptr = d_sorted_tok_idx + off;
                    const float*   tok_w_ptr   = d_sorted_tok_w + off;
                    k::gather_f32_to_f16(d_latent, tok_idx_ptr, d_exp_x_f16, m, L, s_comp);
                    strata::ds4::gguf::iq::f16_rows(l.exp_up_type, d_u, L, F, d_exp_up_f16, L, s_comp);
                    gemm_f16_to_f32(d_exp_up_f16, d_exp_x_f16, d_exp_h_f32, m, F, L);
                    k::relu_sqr_clamp_f32_to_f16(d_exp_h_f32, d_exp_h_f16, (size_t)m * F, hp.relu_sqr_clamp, s_comp);
                    strata::ds4::gguf::iq::f16_rows(l.exp_down_type, d_d, F, L, d_exp_down_f16, F, s_comp);
                    if (record_buf) HIP_CHECK(hipEventRecord(ev_comp[buf_id], s_comp));
                    gemm_f16_to_f32(d_exp_down_f16, d_exp_h_f16, d_exp_y_f32, m, L, F);
                    k::scatter_add_weighted(d_exp_y_f32, tok_idx_ptr, tok_w_ptr, d_latent_acc, m, L, s_comp);
                };

                if (T <= MAX_VERIFY && use_cpu_misses && cpu_lane.available) {
                    // Hybrid small-batch (speculative verify) path: GPU-cached experts on s_comp
                    // concurrently with multi-token AVX-512/AVX2 CPU MoE lane for uncached misses (zero PCIe DMA!)
                    HIP_CHECK(hipStreamWaitEvent(s_comp, ev_copy[1], 0));
                    for (int idx = 0; idx < n_act; ++idx) {
                        if (!cached_u[idx]) continue;
                        int e = active[idx];
                        run_one_prefill_exp(cached_u[idx], cached_d[idx], offsets[e], counts[e], false, 0);
                    }

                    if (n_miss > 0) {
                        NanoCpuLane::BatchMissJob bjobs[160];
                        int n_bjobs = 0;
                        int promote_exps[16];
                        int n_promote = 0;
                        for (int mi = 0; mi < n_miss && n_bjobs < 160; ++mi) {
                            int e = active[miss_list[mi]];
                            auto& bj = bjobs[n_bjobs++];
                            bj.w_up   = l.h_up_exps   + (size_t)e * l.exp_up_bytes;
                            bj.w_down = l.h_down_exps + (size_t)e * l.exp_down_bytes;
                            int off = offsets[e];
                            int m   = std::min(counts[e], MAX_VERIFY);
                            bj.m = m;
                            for (int k = 0; k < m; ++k) {
                                bj.tok_idx[k] = h_sorted_tok_idx[off + k];
                                bj.weight[k]  = h_sorted_tok_w[off + k];
                            }
                            uint16_t& sc = exp_seen[(size_t)il * E + e];
                            if (sc < 65535) sc++;
                            if (n_promote < 2 && cache.n_slots > 0 && ((int)cache.map.size() < cache.n_slots || sc >= 2)) {
                                promote_exps[n_promote++] = e;
                            }
                        }
                        cpu_lane.run_misses_batch(h_latent, T, bjobs, n_bjobs, L, F, hp.relu_sqr_clamp, h_cpu_latent_acc);
                        HIP_CHECK(hipMemcpyAsync(d_cpu_latent_acc, h_cpu_latent_acc, (size_t)T * L * sizeof(float), hipMemcpyHostToDevice, s_comp));
                        k::add_inplace_f32(d_latent_acc, d_cpu_latent_acc, (size_t)T * L, s_comp);

                        if (n_promote > 0) {
                            bool need_evict = ((int)cache.map.size() + n_promote > cache.n_slots);
                            if (need_evict) {
                                HIP_CHECK(hipEventRecord(ev_comp[0], s_comp));
                                HIP_CHECK(hipStreamWaitEvent(s_copy, ev_comp[0], 0));
                            }
                            for (int pi = 0; pi < n_promote; ++pi) {
                                int e = promote_exps[pi];
                                bool hit = false;
                                int slot = cache.lookup_or_alloc(il, e, hit);
                                if (!hit) {
                                    uint8_t* su = cache.d_up   + (size_t)slot * l.exp_up_bytes;
                                    uint8_t* sd = cache.d_down + (size_t)slot * l.exp_down_bytes;
                                    HIP_CHECK(hipMemcpyAsync(su, l.h_up_exps   + (size_t)e * l.exp_up_bytes,   l.exp_up_bytes,   hipMemcpyHostToDevice, s_copy));
                                    HIP_CHECK(hipMemcpyAsync(sd, l.h_down_exps + (size_t)e * l.exp_down_bytes, l.exp_down_bytes, hipMemcpyHostToDevice, s_copy));
                                }
                            }
                            HIP_CHECK(hipEventRecord(ev_copy[1], s_copy));
                        }
                    }
                } else {
                    // Prime miss 0 on s_copy IMMEDIATELY so it overlaps with all GPU-cached expert hits!
                    if (n_miss > 0) {
                        int e0 = active[miss_list[0]];
                        HIP_CHECK(hipMemcpyAsync(d_exp_up_raw[0],   l.h_up_exps   + (size_t)e0 * l.exp_up_bytes,   l.exp_up_bytes,   hipMemcpyHostToDevice, s_copy));
                        HIP_CHECK(hipMemcpyAsync(d_exp_down_raw[0], l.h_down_exps + (size_t)e0 * l.exp_down_bytes, l.exp_down_bytes, hipMemcpyHostToDevice, s_copy));
                        HIP_CHECK(hipEventRecord(ev_copy[0], s_copy));
                    }

                    // 1. Run all GPU-cached experts first (zero PCIe wait, overlaps with miss 0 DMA!)
                    for (int idx = 0; idx < n_act; ++idx) {
                        if (!cached_u[idx]) continue;
                        int e = active[idx];
                        run_one_prefill_exp(cached_u[idx], cached_d[idx], offsets[e], counts[e], false, 0);
                    }

                    // 2. Stream remaining uncached experts via double-buffered async PCIe
                    for (int mi = 0; mi < n_miss; ++mi) {
                        int cur_b = mi & 1;
                        int nxt_b = 1 - cur_b;
                        int idx = miss_list[mi];
                        int e = active[idx];

                        if (mi + 1 < n_miss) {
                            int en = active[miss_list[mi + 1]];
                            if (mi >= 1) HIP_CHECK(hipStreamWaitEvent(s_copy, ev_comp[nxt_b], 0));
                            HIP_CHECK(hipMemcpyAsync(d_exp_up_raw[nxt_b],   l.h_up_exps   + (size_t)en * l.exp_up_bytes,   l.exp_up_bytes,   hipMemcpyHostToDevice, s_copy));
                            HIP_CHECK(hipMemcpyAsync(d_exp_down_raw[nxt_b], l.h_down_exps + (size_t)en * l.exp_down_bytes, l.exp_down_bytes, hipMemcpyHostToDevice, s_copy));
                            HIP_CHECK(hipEventRecord(ev_copy[nxt_b], s_copy));
                        }

                        HIP_CHECK(hipStreamWaitEvent(s_comp, ev_copy[cur_b], 0));
                        run_one_prefill_exp(d_exp_up_raw[cur_b], d_exp_down_raw[cur_b], offsets[e], counts[e], true, cur_b);
                    }
                }
            }
        }

        // 3. Routed norm + latent up + add to shared expert
        if (do_profile) {
            HIP_CHECK(hipStreamSynchronize(s_comp));
            t_moe_exp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_exp0).count();
        }
        k::rmsnorm_f32(d_latent_acc, l.routed_norm, d_latent, T, L, hp.rms_eps, s_comp);
        mm_q8(l.routed_up, d_latent, d_cur, T, hp.n_embd, L);
        k::add_inplace_f32(d_ffn_out, d_cur, (size_t)T * hp.n_embd, s_comp);
    }

    // Forward pass for a chunk of T tokens (T <= max_batch). Returns argmax token for last token.
    int32_t forward_chunk(const int32_t* h_tokens, int T, bool compute_logits = true,
                          const std::vector<EmbdSpan>* embd_spans = nullptr, int chunk_off = 0) {
        HIP_CHECK(hipMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, s_comp));
        k::embed_q8_0_to_streams(d_tok_embd, d_tokens, d_streams, T, hp.n_embd, hp.n_stream, s_comp);
        if (embd_spans && !embd_spans->empty()) {
            for (const auto& sp : *embd_spans) {
                int lo = std::max(chunk_off, sp.start_pos);
                int hi = std::min(chunk_off + T, sp.start_pos + sp.n_tokens);
                if (lo < hi) {
                    int cnt = hi - lo;
                    const float* src = sp.data + (size_t)(lo - sp.start_pos) * hp.n_embd;
                    HIP_CHECK(hipMemcpyAsync(d_work0, src, (size_t)cnt * hp.n_embd * sizeof(float), hipMemcpyHostToDevice, s_comp));
                    k::inject_embd_to_streams(d_work0, d_streams, lo - chunk_off, cnt, hp.n_embd, hp.n_stream, s_comp);
                }
            }
        }

        const int ssm_ch = hp.ssm_n_group * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + hp.ssm_d_inner / hp.ssm_n_group));
        const int ssm_v  = hp.ssm_d_inner / hp.ssm_n_group;
        const int q_dim  = hp.ssm_n_group * hp.ssm_d_state;           // 3072
        const int k_dim  = hp.ssm_n_group * hp.ssm_r * hp.ssm_d_state; // 9216
        const int v_dim  = hp.ssm_n_group * hp.ssm_r * ssm_v;          // 4608

        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& l = layers[il];
            auto tp0 = do_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            k::hc_read_rmsnorm(d_streams, l.hc_attn_read, l.attn_norm, d_cur, T, hp.n_embd, hp.n_stream, hp.rms_eps, s_comp);
            if (l.is_moe) {
                k::hc_read_rmsnorm(d_streams, l.hc_shortcut_read, l.shortcut_norm, d_short, T, hp.n_embd, hp.n_stream, hp.rms_eps, s_comp);
            }

            if (l.is_attn) {
                // MQA + Lightning Indexer
                mm_q8(l.wq, d_cur, d_attn_out, T, hp.n_head * hp.head_dim, hp.n_embd);
                mm_q8(l.wk, d_cur, d_qkv,      T, hp.head_dim, hp.n_embd);
                mm_q8(l.wv, d_cur, d_qkv + (size_t)T * hp.head_dim, T, hp.head_dim, hp.n_embd);
                // Indexer K -> LayerNorm -> FP16 cache
                mm_bf16(l.idx_k, d_cur, d_mixed, T, hp.indexer_head_size, hp.n_embd);
                k::layernorm_f32(d_mixed, l.idx_k_norm, l.idx_k_norm_b, d_mixed, T, hp.indexer_head_size, hp.ln_eps, s_comp);

                int ai = l.attn_idx;
                k::kv_append_f16(d_qkv, d_qkv + (size_t)T * hp.head_dim, d_mixed,
                                 d_k_cache[ai], d_v_cache[ai], d_ik_cache[ai],
                                 cur_pos, T, hp.head_dim, hp.indexer_head_size, s_comp);

                int kv_end = cur_pos + T;
                if (kv_end <= hp.indexer_top_k) {
                    if (T > 1) {
                        run_mqa_prefill_blas(ai, T);
                    } else {
                        k::dsa_mqa_attn(d_attn_out, d_k_cache[ai], d_v_cache[ai],
                                        nullptr, d_ik_cache[ai], nullptr,
                                        d_ffn_h, d_attn_split, cur_pos, T, hp.n_head, hp.head_dim,
                                        hp.indexer_n_head, hp.indexer_head_size, hp.indexer_top_k, s_comp);
                    }
                } else if (T == 1) {
                    // T=1 Lightning Indexer top-2048 sparse Split-K FlashDecoding!
                    const int H_idx = hp.indexer_n_head, D_idx = hp.indexer_head_size;
                    const float iw_scale = 1.0f / std::sqrt((float)(H_idx * D_idx));
                    k::layernorm_f32(d_cur, l.idx_q_norm, l.idx_q_norm_b, d_ffn_out, 1, hp.n_embd, hp.ln_eps, s_comp);
                    mm_bf16(l.idx_q_b, d_ffn_out, d_mixed, 1, H_idx * D_idx, hp.n_embd);
                    mm_bf16(l.idx_proj, d_cur, d_beta_raw, 1, H_idx, hp.n_embd);
                    k::indexer_score_t1(d_mixed, d_ik_cache[ai], d_beta_raw, d_idx_scores, kv_end, H_idx, D_idx, iw_scale, s_comp);
                    k::indexer_select_topk(d_idx_scores, d_idx_top_idx, d_idx_top_cnt, 1, kv_end, cur_pos, hp.indexer_top_k, s_comp);
                    k::dsa_mqa_sparse_attn(d_attn_out, d_k_cache[ai], d_v_cache[ai],
                                           d_idx_top_idx, d_idx_top_cnt,
                                           d_ffn_h, d_attn_split, 1, hp.n_head, hp.head_dim, hp.indexer_top_k, s_comp);
                } else {
                    run_mqa_prefill_sparse(il, ai, T);
                }
                mm_q8(l.wo, d_ffn_h, d_ffn_out, T, hp.n_embd, hp.n_head * hp.head_dim);
            } else {
                // Householder-3 GDP SSM
                if (T == 1) {
                    k::q8_quant_32(d_cur, d_xq, d_xd, 1, hp.n_embd, s_comp);
                    k::q8_0_gemv_dp4a(l.wq, d_xq, d_xd, d_qkv,                q_dim, hp.n_embd, s_comp);
                    k::q8_0_gemv_dp4a(l.wk, d_xq, d_xd, d_qkv + q_dim,        k_dim, hp.n_embd, s_comp);
                    k::q8_0_gemv_dp4a(l.wv, d_xq, d_xd, d_qkv + q_dim + k_dim, v_dim, hp.n_embd, s_comp);
                } else {
                    mm_q8(l.wq, d_cur, d_qkv,                 T, q_dim, hp.n_embd, ssm_ch);
                    mm_q8(l.wk, d_cur, d_qkv + q_dim,         T, k_dim, hp.n_embd, ssm_ch);
                    mm_q8(l.wv, d_cur, d_qkv + q_dim + k_dim, T, v_dim, hp.n_embd, ssm_ch);
                }
                int si = l.ssm_idx;
                k::ssm_conv1d_silu(d_qkv, d_conv_state[si], l.ssm_conv1d, d_mixed, T, ssm_ch, s_comp);
                mm_bf16(l.ssm_beta,  d_cur, d_beta_raw,  T, hp.ssm_n_group * hp.ssm_r, hp.n_embd);
                mm_bf16(l.ssm_alpha, d_cur, d_alpha_raw, T, hp.ssm_n_group, hp.n_embd);
                k::ssm_beta_g(d_beta_raw, d_alpha_raw, l.ssm_dt_b, l.ssm_a, d_beta, d_g, T, hp.ssm_n_group, hp.ssm_r, s_comp);

                k::gdp_householder3(d_mixed, d_beta, d_g, d_ssm_state[si], d_attn_out,
                                    T, hp.ssm_n_group, hp.ssm_d_state, ssm_v, hp.ssm_r, s_comp);
                mm_q8(l.wg, d_cur, d_gate, T, hp.ssm_d_inner, hp.n_embd);
                k::ssm_gate_rmsnorm(d_attn_out, d_gate, l.ssm_norm, T, hp.ssm_n_group, ssm_v, hp.rms_eps, s_comp);
                mm_q8(l.wo, d_attn_out, d_ffn_out, T, hp.n_embd, hp.ssm_d_inner);
            }

            k::hc_write(d_streams, l.hc_attn_ret, l.hc_attn_write, d_ffn_out, T, hp.n_embd, hp.n_stream, hp.max_forget, s_comp);
            if (do_profile) {
                HIP_CHECK(hipStreamSynchronize(s_comp));
                double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                if (l.is_attn) t_attn_ms += dt; else t_ssm_ms += dt;
                tp0 = std::chrono::steady_clock::now();
            }

            if (l.has_ffn) {
                k::hc_read_rmsnorm(d_streams, l.hc_ffn_read, l.ffn_norm, d_cur, T, hp.n_embd, hp.n_stream, hp.rms_eps, s_comp);
                if (l.is_moe) {
                    double exp_before = t_moe_exp_ms;
                    run_moe(il, T);
                    k::hc_write(d_streams, l.hc_ffn_ret, l.hc_ffn_write, d_ffn_out, T, hp.n_embd, hp.n_stream, hp.max_forget, s_comp);
                    if (do_profile) {
                        HIP_CHECK(hipStreamSynchronize(s_comp));
                        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                        t_moe_route_ms += dt - (t_moe_exp_ms - exp_before);
                    }
                } else {
                    int ff = hp.feed_forward_length[il];
                    mm_q8(l.ffn_up, d_cur, d_ffn_h, T, ff, hp.n_embd);
                    k::relu_sqr_clamp_inplace(d_ffn_h, (size_t)T * ff, hp.relu_sqr_clamp, s_comp);
                    mm_q8(l.ffn_down, d_ffn_h, d_ffn_out, T, hp.n_embd, ff);
                    k::hc_write(d_streams, l.hc_ffn_ret, l.hc_ffn_write, d_ffn_out, T, hp.n_embd, hp.n_stream, hp.max_forget, s_comp);
                    if (do_profile) {
                        HIP_CHECK(hipStreamSynchronize(s_comp));
                        t_ffn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                    }
                }
            }
        }

        cur_pos += T;
        if (!compute_logits) {
            HIP_CHECK(hipStreamSynchronize(s_comp));
            return -1;
        }

        // Readout on last token only!
        auto tp_hd = do_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const float* last_stream = d_streams + (size_t)(T - 1) * hp.n_stream * hp.n_embd;
        k::hc_read_rmsnorm(last_stream, d_hc_head_read, d_output_norm, d_cur, 1, hp.n_embd, hp.n_stream, hp.rms_eps, s_comp);
        k::q8_quant_32(d_cur, d_xq, d_xd, 1, hp.n_embd, s_comp);
        k::q8_0_gemv_dp4a(d_output, d_xq, d_xd, d_logits, hp.n_vocab, hp.n_embd, s_comp);
        k::argmax_f32(d_logits, d_argmax, hp.n_vocab, s_comp);
        int32_t tok = 0;
        HIP_CHECK(hipMemcpyAsync(&tok, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, s_comp));
        HIP_CHECK(hipStreamSynchronize(s_comp));
        if (do_profile) {
            t_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_hd).count();
        }
        return tok;
    }

    int32_t prefill(const std::vector<int32_t>& tokens) {
        int n = (int)tokens.size();
        int32_t next_tok = -1;
        for (int off = 0; off < n; off += max_batch) {
            int chunk = std::min(max_batch, n - off);
            bool last = (off + chunk == n);
            next_tok = forward_chunk(tokens.data() + off, chunk, last);
        }
        return next_tok;
    }
};

} // namespace strata::nano

// C entry point for nano_main.cpp
extern "C" int strata_nano_cli_main(int argc, char** argv) {
    std::string model_path;
    std::string mmproj_path;
    int n_prompt = 0;
    int n_gen = 32;
    int max_ctx = 16384;
    int max_batch = 4096;
    int cache_mib = 0;
    int port = 0;
    bool use_cpu_misses = false;
    int cpu_threads = 8;
    int spec_max = -1; // auto: 8 when --cpu-misses is enabled, 0 otherwise
    int prompt_cache_every = 8192;
    std::string host = "0.0.0.0";
    std::string alias = "nano-iq3";
    std::vector<int32_t> custom_tokens;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "-p" && i + 1 < argc) n_prompt = std::atoi(argv[++i]);
        else if (a == "-n" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (a == "-c" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "-b" && i + 1 < argc) max_batch = std::atoi(argv[++i]);
        else if (a == "--cache-mib" && i + 1 < argc) cache_mib = std::atoi(argv[++i]);
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--alias" && i + 1 < argc) alias = argv[++i];
        else if (a == "--cpu-misses") use_cpu_misses = true;
        else if (a == "--cpu-threads" && i + 1 < argc) cpu_threads = std::atoi(argv[++i]);
        else if (a == "--spec-max" && i + 1 < argc) spec_max = std::max(0, std::min(15, std::atoi(argv[++i])));
        else if (a == "--no-spec") spec_max = 0;
        else if (a == "--prompt-cache-every" && i + 1 < argc) prompt_cache_every = std::max(0, std::atoi(argv[++i]));
        else if (a == "--tokens" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                custom_tokens.push_back(std::atoi(s.substr(pos, c - pos).c_str()));
                pos = c + 1;
            }
        }
    }

    if (model_path.empty()) {
        fprintf(stderr, "Usage: strata-nano -m <model.gguf> [-c 262144] [-b 8192] [--cpu-misses --cpu-threads 8] [--host 0.0.0.0 --port 8098 --alias nano-iq3]\n");
        return 1;
    }

    strata::nano::NanoEngine eng;
    eng.do_profile = (std::getenv("STRATA_NANO_PROFILE") != nullptr);
    eng.use_cpu_misses = use_cpu_misses;
    eng.cpu_threads = cpu_threads;
    eng.spec_max = (spec_max >= 0) ? spec_max : (use_cpu_misses ? 12 : 0);
    eng.prompt_cache_every = prompt_cache_every;
    if (!eng.load(model_path, max_ctx, max_batch, cache_mib)) return 1;
    if (!mmproj_path.empty()) {
        if (!eng.vision.load(mmproj_path)) return 1;
    }

    if (port > 0) {
        auto tt0 = std::chrono::steady_clock::now();
        strata::nano::NanoTokenizer tok;
        tok.init(eng.gguf);
        double tt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        fprintf(stderr, "strata-nano: initialized Tekken-262k tokenizer (%zu tokens, %zu merges) in %.2fs\n",
                tok.id_to_piece.size(), eng.gguf.merges.size(), tt_s);
        return strata::nano::run_http_server(eng, tok, host, port, alias, model_path);
    }

    if (!custom_tokens.empty()) {
        auto t0 = std::chrono::steady_clock::now();
        int32_t tok = eng.prefill(custom_tokens);
        auto t1 = std::chrono::steady_clock::now();
        double pp_s = std::chrono::duration<double>(t1 - t0).count();
        printf("PREFILL: %zu tokens in %.3fs (%.1f tok/s)\n", custom_tokens.size(), pp_s, custom_tokens.size() / pp_s);
        printf("GEN TOKENS: %d", tok);
        std::string text;
        if (tok >= 0 && tok < (int)eng.gguf.vocab.size()) text += eng.gguf.vocab[tok];
        auto tg0 = std::chrono::steady_clock::now();
        for (int g = 1; g < n_gen; ++g) {
            tok = eng.forward_chunk(&tok, 1, true);
            printf(",%d", tok);
            if (tok >= 0 && tok < (int)eng.gguf.vocab.size()) text += eng.gguf.vocab[tok];
        }
        auto tg1 = std::chrono::steady_clock::now();
        double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
        printf("\nDECODE: %d tokens in %.3fs (%.2f tok/s) | cache hits=%llu misses=%llu\n",
               n_gen - 1, tg_s, (n_gen - 1) / tg_s, (unsigned long long)eng.cache.hits, (unsigned long long)eng.cache.misses);
        printf("TEXT: %s\n", text.c_str());
        return 0;
    }

    // Synthetic prefill + decode benchmark
    if (n_prompt <= 0) n_prompt = 9665;
    std::vector<int32_t> prompt(n_prompt);
    prompt[0] = eng.hp.bos_id;
    for (int i = 1; i < n_prompt; ++i) prompt[i] = 1000 + (i * 37) % 50000;

    eng.reset_profile();
    auto t0 = std::chrono::steady_clock::now();
    int32_t tok = eng.prefill(prompt);
    auto t1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t1 - t0).count();
    printf("BENCH PREFILL: %d tokens in %.3fs (%.1f tok/s)\n", n_prompt, pp_s, n_prompt / pp_s);
    eng.print_profile("PREFILL");

    eng.reset_profile();
    auto tg0 = std::chrono::steady_clock::now();
    for (int g = 1; g < n_gen; ++g) {
        tok = eng.forward_chunk(&tok, 1, true);
    }
    auto tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
    printf("BENCH DECODE: %d tokens in %.3fs (%.2f tok/s) | cache hits=%llu misses=%llu\n",
           n_gen - 1, tg_s, (n_gen - 1) / tg_s, (unsigned long long)eng.cache.hits, (unsigned long long)eng.cache.misses);
    eng.print_profile("DECODE_63");
    return 0;
}
