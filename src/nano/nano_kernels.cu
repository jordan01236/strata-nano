// strata-nano: HIP/CUDA kernels for Mistral 5 Nano (nemochonk).
#include "nano_kernels.cuh"

#include <cmath>
#include <cfloat>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

namespace strata::nano::k {

namespace {

__device__ __forceinline__ float f16_to_f32_bits(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float f) {
    __half hv = __float2half(f);
    uint16_t h;
    memcpy(&h, &hv, 2);
    return h;
}

__device__ __forceinline__ float bf16_to_f32_bits(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

__device__ __forceinline__ float warp_sum32(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}

__device__ __forceinline__ float sigmoidf_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ---------------------------------------------------------------------------
// 1. Q8_0 embedding -> 3 streams [T, n_stream, n_embd]
// ---------------------------------------------------------------------------
__global__ void k_embed_q8_0_to_streams(const uint8_t* __restrict__ tok_q8,
                                        const int32_t* __restrict__ tokens,
                                        float* __restrict__ streams,
                                        int T, int n_embd, int n_stream) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= n_embd) return;
    int tid = tokens[t];
    int nb = n_embd / 32;
    int b  = c >> 5;
    int j  = c & 31;
    const uint8_t* blk = tok_q8 + ((size_t)tid * nb + b) * 34;
    uint16_t dh;
    memcpy(&dh, blk, 2);
    float d = f16_to_f32_bits(dh);
    int8_t q = (int8_t)blk[2 + j];
    float v = d * (float)q;
    for (int s = 0; s < n_stream; ++s) {
        streams[((size_t)t * n_stream + s) * n_embd + c] = v;
    }
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections read + RMSNorm and write
// ---------------------------------------------------------------------------
__global__ void k_hc_read_rmsnorm(const float* __restrict__ streams,
                                  const float* __restrict__ w_read,
                                  const float* __restrict__ norm_w,
                                  float* __restrict__ out,
                                  int T, int n_embd, int n_stream, float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    float w[4];
    for (int s = 0; s < n_stream; ++s) w[s] = sigmoidf_dev(w_read[s]);

    const float* st = streams + (size_t)t * n_stream * n_embd;
    float* dst = out + (size_t)t * n_embd;

    float ss = 0.0f;
    for (int c = threadIdx.x; c < n_embd; c += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_stream; ++s) acc += w[s] * st[(size_t)s * n_embd + c];
        dst[c] = acc;
        ss += acc * acc;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    ss = warp_sum32(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int c = threadIdx.x; c < n_embd; c += blockDim.x) {
        dst[c] = dst[c] * inv * norm_w[c];
    }
}

__global__ void k_hc_write(float* __restrict__ streams,
                           const float* __restrict__ w_mix,
                           const float* __restrict__ w_write,
                           const float* __restrict__ update,
                           int T, int n_embd, int n_stream, float max_forget) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= n_embd) return;
    float u = update[(size_t)t * n_embd + c];
    float* st = streams + (size_t)t * n_stream * n_embd;
    for (int s = 0; s < n_stream; ++s) {
        float gamma = 1.0f - max_forget * sigmoidf_dev(-w_mix[s]);
        float ws    = 2.0f * sigmoidf_dev(w_write[s]);
        st[(size_t)s * n_embd + c] = st[(size_t)s * n_embd + c] * gamma + ws * u;
    }
}

// ---------------------------------------------------------------------------
// 3. Q8_0 GEMV (T=1) and Q8_0 -> FP16 dequant (prefill)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
    return __dp4a(a, b, c);
}

// Quantize F32 [n_rows, k] -> int8 xq [n_rows, k] + F32 scales xd [n_rows, k/32]
// 1 warp (32 lanes) per 32-value block!
__global__ void k_q8_quant_32(const float* __restrict__ x,
                              int8_t* __restrict__ xq,
                              float* __restrict__ xd,
                              int n_rows, int k) {
    int nb = k >> 5;
    int blk_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int tot_blks = n_rows * nb;
    if (blk_id >= tot_blks) return;
    int lane = threadIdx.x & 31;
    size_t off = (size_t)blk_id * 32 + lane;
    float v = x[off];
    float amax = warp_max32(fabsf(v));
    float sc = amax * (1.0f / 127.0f);
    float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    xq[off] = (int8_t)q;
    if (lane == 0) xd[blk_id] = sc;
}

// Fused clamped ReLU^2 + Q8_32 quant: src [n_rows, k] -> hq [n_rows, k], hd [n_rows, k/32]
__global__ void k_relu_sqr_clamp_q8_quant_32(const float* __restrict__ src,
                                             int8_t* __restrict__ hq,
                                             float* __restrict__ hd,
                                             int n_rows, int k, float clamp_val) {
    int nb = k >> 5;
    int blk_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int tot_blks = n_rows * nb;
    if (blk_id >= tot_blks) return;
    int lane = threadIdx.x & 31;
    size_t off = (size_t)blk_id * 32 + lane;
    float x = src[off];
    float r = (x > 0.0f) ? (clamp_val * tanhf(x / clamp_val)) : 0.0f;
    float v = r * r;
    float amax = warp_max32(v); // v >= 0
    float sc = amax * (1.0f / 127.0f);
    float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(0, min(127, q));
    hq[off] = (int8_t)q;
    if (lane == 0) hd[blk_id] = sc;
}

// Fast dp4a Q8_0 GEMV: 1 warp (32 lanes) per output row, 8x sdot4 per 32-elem block!
__global__ void k_q8_0_gemv_dp4a(const uint8_t* __restrict__ w_q8,
                                 const int8_t* __restrict__ xq,
                                 const float* __restrict__ xd,
                                 float* __restrict__ y,
                                 int n, int k) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    int nb = k >> 5;
    const uint8_t* rptr = w_q8 + (size_t)row * nb * 34;
    const int32_t* xq32 = (const int32_t*)xq;
    float sum = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = rptr + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float d = f16_to_f32_bits(dh) * xd[b];
        const uint8_t* qs = blk + 2;
        const int32_t* xb = xq32 + (b << 3);
        int acc = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int w4;
            memcpy(&w4, qs + j * 4, 4);
            acc = dp4a_i8(w4, xb[j], acc);
        }
        sum += d * (float)acc;
    }
    sum = warp_sum32(sum);
    if (lane == 0) y[row] = sum;
}

__global__ void k_reduce_weighted_rows(const float* __restrict__ exp_y,
                                       const float* __restrict__ top_w,
                                       float* __restrict__ acc,
                                       int K, int dim) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    float s = 0.0f;
    for (int j = 0; j < K; ++j) {
        s += top_w[j] * exp_y[(size_t)j * dim + c];
    }
    acc[c] = s;
}

// 1 warp (32 threads) per output row (legacy F32 fallback)
__global__ void k_q8_0_gemv(const uint8_t* __restrict__ w_q8,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            int n, int k) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    int nb = k >> 5;
    const uint8_t* rptr = w_q8 + (size_t)row * nb * 34;
    float sum = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = rptr + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float d = f16_to_f32_bits(dh);
        const int8_t* qs = (const int8_t*)(blk + 2);
        const float* xb = x + (b << 5);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j += 4) {
            s += (float)qs[j+0] * xb[j+0]
               + (float)qs[j+1] * xb[j+1]
               + (float)qs[j+2] * xb[j+2]
               + (float)qs[j+3] * xb[j+3];
        }
        sum += d * s;
    }
    sum = warp_sum32(sum);
    if (lane == 0) y[row] = sum;
}

__global__ void k_q8_0_dequant_f16(const uint8_t* __restrict__ w_q8,
                                   uint16_t* __restrict__ dst,
                                   int n, int k) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n * (size_t)k;
    if (idx >= tot) return;
    size_t b = idx >> 5;
    int j = (int)(idx & 31);
    const uint8_t* blk = w_q8 + b * 34;
    uint16_t dh;
    memcpy(&dh, blk, 2);
    float d = f16_to_f32_bits(dh);
    int8_t q = (int8_t)blk[2 + j];
    dst[idx] = f32_to_f16_bits(d * (float)q);
}

__global__ void k_bf16_gemv(const uint16_t* __restrict__ w,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            int n, int k) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    const uint16_t* rptr = w + (size_t)row * k;
    float sum = 0.0f;
    for (int i = lane; i < k; i += 32) {
        sum += bf16_to_f32_bits(rptr[i]) * x[i];
    }
    sum = warp_sum32(sum);
    if (lane == 0) y[row] = sum;
}

// Vectorized float4 F32 GEMV (1 warp per row, k % 4 == 0)
__global__ void k_f32_gemv(const float* __restrict__ w,
                           const float* __restrict__ x,
                           float* __restrict__ y,
                           int n, int k) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    int k4 = k >> 2;
    const float4* rptr = (const float4*)(w + (size_t)row * k);
    const float4* x4   = (const float4*)x;
    float sum = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 a = rptr[i];
        float4 b = x4[i];
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    sum = warp_sum32(sum);
    if (lane == 0) y[row] = sum;
}

// Causal softmax F32 -> FP16 for hipBLAS chunked MQA prefill:
// 1 block (256 threads) per row r = qt * n_head + h
__global__ void k_mqa_causal_softmax_f32_to_f16(const float* __restrict__ scores,
                                                uint16_t* __restrict__ probs_f16,
                                                int n_head, int kv_len, int base_pos) {
    int r = blockIdx.x;
    int qt = r / n_head;
    int valid_len = min(kv_len, base_pos + qt + 1);
    const float* srow = scores + (size_t)r * kv_len;
    uint16_t*    prow = probs_f16 + (size_t)r * kv_len;

    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    __shared__ float sm[32];

    // 1. Max over [0, valid_len)
    float local_max = -FLT_MAX;
    for (int s = tid; s < valid_len; s += blockDim.x) {
        local_max = fmaxf(local_max, srow[s]);
    }
    local_max = warp_max32(local_max);
    if (lane == 0) sm[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < (blockDim.x >> 5)) ? sm[lane] : -FLT_MAX;
        m = warp_max32(m);
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    float m_max = sm[0];

    // 2. Sum exp
    float local_sum = 0.0f;
    for (int s = tid; s < valid_len; s += blockDim.x) {
        local_sum += expf(srow[s] - m_max);
    }
    local_sum = warp_sum32(local_sum);
    if (lane == 0) sm[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) sm[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    float inv_sum = sm[0];

    // 3. Write normalized FP16 probs (and 0 for masked future positions)
    for (int s = tid; s < kv_len; s += blockDim.x) {
        float p = (s < valid_len) ? (expf(srow[s] - m_max) * inv_sum) : 0.0f;
        prow[s] = f32_to_f16_bits(p);
    }
}

__global__ void k_bf16_to_f16(const uint16_t* src, uint16_t* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_f16_bits(bf16_to_f32_bits(src[i]));
}

__global__ void k_f32_to_f16(const float* src, uint16_t* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_f16_bits(src[i]);
}

__global__ void k_f16_to_f32(const uint16_t* src, float* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f16_to_f32_bits(src[i]);
}

__global__ void k_f16_to_f32_strided(const uint16_t* src, float* dst, int T, int N, int ldy) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t < T && c < N) dst[(size_t)t * ldy + c] = f16_to_f32_bits(src[(size_t)t * N + c]);
}

__global__ void k_relu_sqr_clamp(float* x, size_t n, float clamp_val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xi = x[i];
        float v = (xi > 0.0f) ? (clamp_val * tanhf(xi / clamp_val)) : 0.0f;
        x[i] = v * v;
    }
}

__global__ void k_relu_sqr_clamp_f16(const float* src, uint16_t* dst, size_t n, float clamp_val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xi = src[i];
        float v = (xi > 0.0f) ? (clamp_val * tanhf(xi / clamp_val)) : 0.0f;
        dst[i] = f32_to_f16_bits(v * v);
    }
}

__global__ void k_add_inplace(float* dst, const float* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ---------------------------------------------------------------------------
// 4. RMSNorm & LayerNorm
// ---------------------------------------------------------------------------
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ out, int T, int dim, float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + (size_t)t * dim;
    float* yr = out + (size_t)t * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_sum32(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                            const float* __restrict__ b, float* __restrict__ out,
                            int T, int dim, float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + (size_t)t * dim;
    float* yr = out + (size_t)t * dim;
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        s1 += v; s2 += v * v;
    }
    __shared__ float sm1[32], sm2[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    s1 = warp_sum32(s1); s2 = warp_sum32(s2);
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (wid == 0) {
        float t1 = (lane < (blockDim.x >> 5)) ? sm1[lane] : 0.0f;
        float t2 = (lane < (blockDim.x >> 5)) ? sm2[lane] : 0.0f;
        t1 = warp_sum32(t1); t2 = warp_sum32(t2);
        if (lane == 0) {
            float mu = t1 / (float)dim;
            float var = fmaxf(t2 / (float)dim - mu * mu, 0.0f);
            sm1[0] = mu;
            sm2[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mu = sm1[0], inv = sm2[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = (xr[i] - mu) * inv * w[i] + b[i];
}

// ---------------------------------------------------------------------------
// 5. SSM Conv1D (k=4) + SiLU, beta/g, and Fused Householder-3 GDP
// ---------------------------------------------------------------------------
// conv_w: [C, 4] (ggml shape [4, C]), conv_state: [3, C] (oldest at 0, newest at 2)
__global__ void k_ssm_conv1d_silu_t1(const float* __restrict__ qkv,
                                     float* __restrict__ conv_state,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ mixed,
                                     int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = conv_w[(size_t)c * 4 + 0];
    float w1 = conv_w[(size_t)c * 4 + 1];
    float w2 = conv_w[(size_t)c * 4 + 2];
    float w3 = conv_w[(size_t)c * 4 + 3];
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    float x  = qkv[c];
    float y  = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    mixed[c] = siluf_dev(y);
    conv_state[0 * C + c] = s1;
    conv_state[1 * C + c] = s2;
    conv_state[2 * C + c] = x;
}

// 2D-parallel causal conv1d (k=4) + SiLU for prefill (T > 1)
__global__ void k_ssm_conv1d_silu_prefill(const float* __restrict__ qkv,
                                          const float* __restrict__ conv_state,
                                          const float* __restrict__ conv_w,
                                          float* __restrict__ mixed,
                                          int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= C || t >= T) return;
    float x0 = (t >= 3) ? qkv[(size_t)(t - 3) * C + c] : conv_state[(size_t)(t + 0) * C + c];
    float x1 = (t >= 2) ? qkv[(size_t)(t - 2) * C + c] : conv_state[(size_t)(t + 1) * C + c];
    float x2 = (t >= 1) ? qkv[(size_t)(t - 1) * C + c] : conv_state[(size_t)(t + 2) * C + c];
    float x3 = qkv[(size_t)t * C + c];
    float w0 = conv_w[(size_t)c * 4 + 0];
    float w1 = conv_w[(size_t)c * 4 + 1];
    float w2 = conv_w[(size_t)c * 4 + 2];
    float w3 = conv_w[(size_t)c * 4 + 3];
    mixed[(size_t)t * C + c] = siluf_dev(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
}

__global__ void k_ssm_conv1d_save_state(const float* __restrict__ qkv,
                                        float* __restrict__ conv_state,
                                        int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    if (T >= 3) {
        conv_state[0 * C + c] = qkv[(size_t)(T - 3) * C + c];
        conv_state[1 * C + c] = qkv[(size_t)(T - 2) * C + c];
        conv_state[2 * C + c] = qkv[(size_t)(T - 1) * C + c];
    } else if (T == 2) {
        conv_state[0 * C + c] = s2;
        conv_state[1 * C + c] = qkv[0 * C + c];
        conv_state[2 * C + c] = qkv[1 * C + c];
    } else if (T == 1) {
        conv_state[0 * C + c] = s1;
        conv_state[1 * C + c] = s2;
        conv_state[2 * C + c] = qkv[0 * C + c];
    }
}

__global__ void k_ssm_beta_g(const float* __restrict__ beta_raw,
                             const float* __restrict__ alpha_raw,
                             const float* __restrict__ dt_b,
                             const float* __restrict__ ssm_a,
                             float* __restrict__ beta_out,
                             float* __restrict__ g_out,
                             int T, int H, int r) {
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (t >= T) return;
    if (i < H * r) {
        beta_out[(size_t)t * (H * r) + i] = sigmoidf_dev(beta_raw[(size_t)t * (H * r) + i]);
    }
    if (i < H) {
        float g = softplusf_dev(alpha_raw[(size_t)t * H + i] + dt_b[i]) * ssm_a[i];
        g_out[(size_t)t * H + i] = fminf(g, 0.0f);
    }
}

// Fused Householder-3 (r=3) GDP kernel:
// Grid: (H=24, V_blocks=8), Block: (32, 8) -> each warp owns 1 v-row of state S[h][v][0..127] in 4 registers!
// All 128 d-elements of S[h][v][*] stay in registers across all T tokens!
__global__ void k_gdp_householder3(const float* __restrict__ mixed,
                                   const float* __restrict__ beta,
                                   const float* __restrict__ g,
                                   float* __restrict__ state,
                                   float* __restrict__ out,
                                   int T, int H, int D, int V, int r) {
    int h = blockIdx.x;
    int v_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int lane = threadIdx.x; // 0..31, owns d = lane, lane+32, lane+64, lane+96
    if (h >= H || v_idx >= V) return;

    const int channels = H * (D + r * (D + V));
    float* s_row = state + ((size_t)h * V + v_idx) * D;
    float s0 = s_row[lane + 0];
    float s1 = s_row[lane + 32];
    float s2 = s_row[lane + 64];
    float s3 = s_row[lane + 96];

    const float q_scale = rsqrtf((float)D);

    for (int t = 0; t < T; ++t) {
        const float* mt = mixed + (size_t)t * channels;
        const float* qt = mt + (size_t)h * D;
        const float* kt_base = mt + (size_t)H * D + (size_t)h * r * D;
        const float* vt_base = mt + (size_t)H * D * (1 + r) + (size_t)h * r * V;
        const float* bt = beta + (size_t)t * H * r + (size_t)h * r;
        float decay = expf(g[(size_t)t * H + h]);

        // Step 0: apply decay
        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;

        // r=3 Householder rank-1 delta updates
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float* kj = kt_base + j * D;
            float k0 = kj[lane + 0], k1 = kj[lane + 32], k2 = kj[lane + 64], k3 = kj[lane + 96];
            // L2 norm: build_gdn_l2_norm = x * rsqrt(sum(x^2)/D + 1e-6) / sqrt(D) = x * rsqrt(sum(x^2) + D*1e-6)
            float kn2 = warp_sum32(k0*k0 + k1*k1 + k2*k2 + k3*k3);
            float kinv = rsqrtf(kn2 + 128.0f * 1e-6f);
            k0 *= kinv; k1 *= kinv; k2 *= kinv; k3 *= kinv;

            float sk = warp_sum32(s0*k0 + s1*k1 + s2*k2 + s3*k3);
            float vj = vt_base[j * V + v_idx];
            float delta = bt[j] * (vj - sk);
            s0 += delta * k0;
            s1 += delta * k1;
            s2 += delta * k2;
            s3 += delta * k3;
        }

        // Readout with L2-normalized q * (1/sqrt(D))
        float q0 = qt[lane + 0], q1 = qt[lane + 32], q2 = qt[lane + 64], q3 = qt[lane + 96];
        float qn2 = warp_sum32(q0*q0 + q1*q1 + q2*q2 + q3*q3);
        float qinv = rsqrtf(qn2 + 128.0f * 1e-6f) * q_scale;
        float sq = warp_sum32(s0*(q0*qinv) + s1*(q1*qinv) + s2*(q2*qinv) + s3*(q3*qinv));
        if (lane == 0) {
            out[(size_t)t * (H * V) + h * V + v_idx] = sq;
        }
    }

    s_row[lane + 0]  = s0;
    s_row[lane + 32] = s1;
    s_row[lane + 64] = s2;
    s_row[lane + 96] = s3;
}

__global__ void k_ssm_gate_rmsnorm(float* __restrict__ out,
                                   const float* __restrict__ gate,
                                   const float* __restrict__ ssm_norm,
                                   int T, int H, int V, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x; // 0..31, V=64 -> 2 elems per thread
    if (t >= T || h >= H) return;
    size_t off = (size_t)t * (H * V) + (size_t)h * V;
    float v0 = out[off + lane] * siluf_dev(gate[off + lane]);
    float v1 = out[off + lane + 32] * siluf_dev(gate[off + lane + 32]);
    float ss = warp_sum32(v0*v0 + v1*v1);
    float inv = rsqrtf(ss / (float)V + eps);
    out[off + lane]      = v0 * inv * ssm_norm[h * V + lane];
    out[off + lane + 32] = v1 * inv * ssm_norm[h * V + lane + 32];
}

// ---------------------------------------------------------------------------
// 6. KV Cache Append & MQA + Lightning Indexer Attention
// ---------------------------------------------------------------------------
__global__ void k_kv_append_f16(const float* k_in, const float* v_in, const float* ik_in,
                                uint16_t* k_cache, uint16_t* v_cache, uint16_t* ik_cache,
                                int pos0, int T, int kv_dim, int ik_dim) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int pos = pos0 + t;
    if (i < kv_dim) {
        k_cache[(size_t)pos * kv_dim + i] = f32_to_f16_bits(k_in[(size_t)t * kv_dim + i]);
        v_cache[(size_t)pos * kv_dim + i] = f32_to_f16_bits(v_in[(size_t)t * kv_dim + i]);
    }
    if (ik_cache != nullptr && ik_in != nullptr && i < ik_dim) {
        ik_cache[(size_t)pos * ik_dim + i] = f32_to_f16_bits(ik_in[(size_t)t * ik_dim + i]);
    }
}

// MQA-tiled Prefill Attention (16 Q heads share 1 KV head, D=256):
// 1 block per query token t, blockDim = (32, 16) = 512 threads (1 warp per Q head).
// All 16 Q heads cooperatively load a tile of 8 K and 8 V rows ONCE into LDS (8 KB),
// cutting KV VRAM bandwidth by 16x!
__global__ void k_mqa_prefill_tiled(const float* __restrict__ q,
                                    const uint16_t* __restrict__ k_cache,
                                    const uint16_t* __restrict__ v_cache,
                                    float* __restrict__ out,
                                    int pos0, int T, int n_head, int D) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x; // 0..31
    int h    = threadIdx.y; // 0..15
    int tid  = h * 32 + lane; // 0..511

    const int kv_len = pos0 + t + 1;
    const float scale = rsqrtf((float)D);
    const float* qr = q + ((size_t)t * n_head + h) * D;
    float qv[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = qr[j * 32 + lane] * scale;
        acc[j] = 0.0f;
    }

    constexpr int TILE = 8;
    __shared__ uint16_t sm_k[TILE][256];
    __shared__ uint16_t sm_v[TILE][256];

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int s0 = 0; s0 < kv_len; s0 += TILE) {
        int n_s = min(TILE, kv_len - s0);
        // 512 threads cooperatively load n_s * 256 uint16s (up to 4 elems/thread)
        for (int idx = tid; idx < n_s * 256; idx += 512) {
            int ds = idx >> 8;
            int d  = idx & 255;
            sm_k[ds][d] = k_cache[(size_t)(s0 + ds) * 256 + d];
            sm_v[ds][d] = v_cache[(size_t)(s0 + ds) * 256 + d];
        }
        __syncthreads();

        for (int ds = 0; ds < n_s; ++ds) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot += qv[j] * f16_to_f32_bits(sm_k[ds][j * 32 + lane]);
            dot = warp_sum32(dot);

            float m_new = fmaxf(m_max, dot);
            float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
            float p = expf(dot - m_new);
            l_sum = l_sum * exp_old + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = acc[j] * exp_old + p * f16_to_f32_bits(sm_v[ds][j * 32 + lane]);
            }
            m_max = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* orow = out + ((size_t)t * n_head + h) * D;
    #pragma unroll
    for (int j = 0; j < 8; ++j) orow[j * 32 + lane] = acc[j] * inv_l;
}

// MQA Attention (16 heads, 1 KV head, D=256): 1 warp (32 threads) per (t, head), 8 dims/lane (short T=1 fallback)
__global__ void k_mqa_dense_attn(const float* __restrict__ q,
                                 const uint16_t* __restrict__ k_cache,
                                 const uint16_t* __restrict__ v_cache,
                                 float* __restrict__ out,
                                 int pos0, int T, int n_head, int D) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x; // 0..31, D=256 -> 8 elems per lane
    if (t >= T || h >= n_head) return;

    const int kv_len = pos0 + t + 1;
    const float scale = rsqrtf((float)D);
    const float* qr = q + ((size_t)t * n_head + h) * D;
    float qv[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = qr[j * 32 + lane] * scale;
        acc[j] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int s = 0; s < kv_len; ++s) {
        const uint16_t* kr = k_cache + (size_t)s * D;
        const uint16_t* vr = v_cache + (size_t)s * D;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot += qv[j] * f16_to_f32_bits(kr[j * 32 + lane]);
        dot = warp_sum32(dot);

        float m_new = fmaxf(m_max, dot);
        float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float p = expf(dot - m_new);
        l_sum = l_sum * exp_old + p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = acc[j] * exp_old + p * f16_to_f32_bits(vr[j * 32 + lane]);
        }
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* orow = out + ((size_t)t * n_head + h) * D;
    #pragma unroll
    for (int j = 0; j < 8; ++j) orow[j * 32 + lane] = acc[j] * inv_l;
}

// Split-K FlashDecoding for T=1 MQA when kv_len > 256:
// Grid: (n_splits, n_head), Block: (32). Writes unnormalized acc[D], m_max, l_sum to split_buf.
__global__ void k_mqa_splitk_part(const float* __restrict__ q,
                                  const uint16_t* __restrict__ k_cache,
                                  const uint16_t* __restrict__ v_cache,
                                  float* __restrict__ split_buf,
                                  int kv_len, int n_splits, int n_head, int D) {
    int sp = blockIdx.x;
    int h  = blockIdx.y;
    int lane = threadIdx.x; // 0..31, D=256 -> 8 elems per lane
    if (sp >= n_splits || h >= n_head) return;

    int s_beg = (kv_len * sp) / n_splits;
    int s_end = (kv_len * (sp + 1)) / n_splits;

    const float scale = rsqrtf((float)D);
    const float* qr = q + (size_t)h * D;
    float qv[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = qr[j * 32 + lane] * scale;
        acc[j] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int s = s_beg; s < s_end; ++s) {
        const uint16_t* kr = k_cache + (size_t)s * D;
        const uint16_t* vr = v_cache + (size_t)s * D;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot += qv[j] * f16_to_f32_bits(kr[j * 32 + lane]);
        dot = warp_sum32(dot);

        float m_new = fmaxf(m_max, dot);
        float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float p = expf(dot - m_new);
        l_sum = l_sum * exp_old + p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = acc[j] * exp_old + p * f16_to_f32_bits(vr[j * 32 + lane]);
        }
        m_max = m_new;
    }

    float* sb = split_buf + ((size_t)h * n_splits + sp) * (D + 2);
    #pragma unroll
    for (int j = 0; j < 8; ++j) sb[j * 32 + lane] = acc[j];
    if (lane == 0) {
        sb[D]     = m_max;
        sb[D + 1] = l_sum;
    }
}

__global__ void k_mqa_splitk_merge(const float* __restrict__ split_buf,
                                   float* __restrict__ out,
                                   int n_splits, int n_head, int D) {
    int h = blockIdx.x;
    int lane = threadIdx.x; // 0..31
    if (h >= n_head) return;

    const float* hb = split_buf + (size_t)h * n_splits * (D + 2);
    float m_glob = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float mp = hb[(size_t)sp * (D + 2) + D];
        if (mp > m_glob) m_glob = mp;
    }

    float l_glob = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int sp = 0; sp < n_splits; ++sp) {
        const float* sb = hb + (size_t)sp * (D + 2);
        float mp = sb[D];
        float lp = sb[D + 1];
        if (lp <= 0.0f) continue;
        float w = expf(mp - m_glob);
        l_glob += lp * w;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += sb[j * 32 + lane] * w;
    }

    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    float* orow = out + (size_t)h * D;
    #pragma unroll
    for (int j = 0; j < 8; ++j) orow[j * 32 + lane] = acc[j] * inv_l;
}

// ---------------------------------------------------------------------------
// 6b. Lightning Indexer (top-2048 sparse selection) + Sparse MQA Attention
// ---------------------------------------------------------------------------
// Order-preserving float -> uint32 mapping for exact radix/histogram top-k
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    return u ^ mask;
}

// T=1 Lightning Indexer score: 1 warp per KV position s (lane 0..31 holds 4 dims of ik[s, 0..127])
__global__ void k_indexer_score_t1(const float* __restrict__ iq,
                                   const uint16_t* __restrict__ ik_cache,
                                   const float* __restrict__ iw,
                                   float* __restrict__ idx_scores,
                                   int kv_len, int idx_h, int idx_d, float iw_scale) {
    int s = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (s >= kv_len) return;
    int lane = threadIdx.x & 31; // 0..31, idx_d=128 -> 4 dims per lane
    const uint16_t* ikr = ik_cache + (size_t)s * idx_d;
    float k0 = f16_to_f32_bits(ikr[lane + 0]);
    float k1 = f16_to_f32_bits(ikr[lane + 32]);
    float k2 = f16_to_f32_bits(ikr[lane + 64]);
    float k3 = f16_to_f32_bits(ikr[lane + 96]);

    float total = 0.0f;
    for (int h = 0; h < idx_h; ++h) {
        const float* iqh = iq + (size_t)h * idx_d;
        float dot = iqh[lane + 0]*k0 + iqh[lane + 32]*k1 + iqh[lane + 64]*k2 + iqh[lane + 96]*k3;
        dot = warp_sum32(dot);
        if (lane == 0 && dot > 0.0f) {
            total += (iw[h] * iw_scale) * dot;
        }
    }
    if (lane == 0) idx_scores[s] = total;
}

// Prefill Lightning Indexer reduce: dots [B_q, idx_h, kv_len] -> idx_scores [B_q, kv_len]
__global__ void k_indexer_reduce_relu(const float* __restrict__ dots,
                                      const float* __restrict__ iw,
                                      float* __restrict__ idx_scores,
                                      int B_q, int idx_h, int kv_len, float iw_scale) {
    int s  = blockIdx.x * blockDim.x + threadIdx.x;
    int qt = blockIdx.y;
    if (qt >= B_q || s >= kv_len) return;
    const float* w = iw + (size_t)qt * idx_h;
    const float* dbase = dots + (size_t)qt * idx_h * kv_len + s;
    float acc = 0.0f;
    for (int h = 0; h < idx_h; ++h) {
        float v = dbase[(size_t)h * kv_len];
        if (v > 0.0f) acc += (w[h] * iw_scale) * v;
    }
    idx_scores[(size_t)qt * kv_len + s] = acc;
}

// Exact 2-pass 11-bit radix histogram top-K selection (1 block of 256 threads per query token qt):
// Finds the exact top_k highest-scoring causal positions in [0, valid_len) in O(valid_len) with 8 KB LDS!
__global__ void k_indexer_select_topk(const float* __restrict__ idx_scores,
                                      int32_t* __restrict__ top_idx,
                                      int32_t* __restrict__ top_cnt,
                                      int B_q, int kv_len, int base_pos, int top_k) {
    int qt = blockIdx.x;
    if (qt >= B_q) return;
    int tid = threadIdx.x; // 0..255
    int valid_len = min(kv_len, base_pos + qt + 1);
    int32_t* out = top_idx + (size_t)qt * top_k;

    if (valid_len <= top_k) {
        for (int s = tid; s < valid_len; s += blockDim.x) out[s] = s;
        if (tid == 0) top_cnt[qt] = valid_len;
        return;
    }

    const float* sc = idx_scores + (size_t)qt * kv_len;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t sm_thresh_hi;
    __shared__ uint32_t sm_need_lo;
    __shared__ uint32_t sm_thresh_lo;
    __shared__ uint32_t sm_write_pos;

    // Pass 1: top 11 bits (bits 21..31)
    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int s = tid; s < valid_len; s += 256) {
        uint32_t u = float_to_ordered_u32(sc[s]);
        atomicAdd(&hist[u >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0;
        uint32_t hi_bin = 0;
        for (int b = 2047; b >= 0; --b) {
            if (acc + hist[b] >= (uint32_t)top_k) {
                hi_bin = (uint32_t)b;
                sm_need_lo = (uint32_t)top_k - acc;
                break;
            }
            acc += hist[b];
        }
        sm_thresh_hi = hi_bin;
    }
    __syncthreads();
    uint32_t hi_bin = sm_thresh_hi;
    uint32_t need_lo = sm_need_lo;

    // Pass 2: next 11 bits (bits 10..20) within hi_bin
    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int s = tid; s < valid_len; s += 256) {
        uint32_t u = float_to_ordered_u32(sc[s]);
        if ((u >> 21) == hi_bin) {
            atomicAdd(&hist[(u >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0;
        uint32_t lo_bin = 0;
        for (int b = 2047; b >= 0; --b) {
            if (acc + hist[b] >= need_lo) {
                lo_bin = (uint32_t)b;
                break;
            }
            acc += hist[b];
        }
        sm_thresh_lo = (hi_bin << 21) | (lo_bin << 10);
        sm_write_pos = 0;
    }
    __syncthreads();
    uint32_t thresh = sm_thresh_lo;

    // Gather strictly greater than thresh first
    for (int s = tid; s < valid_len; s += 256) {
        uint32_t u = float_to_ordered_u32(sc[s]);
        if ((u & ~1023u) > thresh) {
            uint32_t p = atomicAdd(&sm_write_pos, 1u);
            if (p < (uint32_t)top_k) out[p] = s;
        }
    }
    __syncthreads();
    // Fill remaining ties in the boundary bucket
    for (int s = tid; s < valid_len; s += 256) {
        uint32_t u = float_to_ordered_u32(sc[s]);
        if ((u & ~1023u) == thresh) {
            uint32_t p = atomicAdd(&sm_write_pos, 1u);
            if (p < (uint32_t)top_k) out[p] = s;
        }
    }
    __syncthreads();
    if (tid == 0) top_cnt[qt] = min(top_k, (int)sm_write_pos);
}

// Sparse Split-K FlashDecoding for T=1 over top_idx[0..cnt-1] (at most 2048 entries!)
__global__ void k_mqa_sparse_splitk_part(const float* __restrict__ q,
                                         const uint16_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ v_cache,
                                         const int32_t* __restrict__ top_idx,
                                         const int32_t* __restrict__ top_cnt,
                                         float* __restrict__ split_buf,
                                         int n_splits, int n_head, int D) {
    int sp = blockIdx.x;
    int h  = blockIdx.y;
    int lane = threadIdx.x;
    if (sp >= n_splits || h >= n_head) return;

    int cnt = top_cnt[0];
    int i_beg = (cnt * sp) / n_splits;
    int i_end = (cnt * (sp + 1)) / n_splits;

    const float scale = rsqrtf((float)D);
    const float* qr = q + (size_t)h * D;
    float qv[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = qr[j * 32 + lane] * scale;
        acc[j] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int idx = i_beg; idx < i_end; ++idx) {
        int s = top_idx[idx];
        const uint16_t* kr = k_cache + (size_t)s * D;
        const uint16_t* vr = v_cache + (size_t)s * D;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot += qv[j] * f16_to_f32_bits(kr[j * 32 + lane]);
        dot = warp_sum32(dot);

        float m_new = fmaxf(m_max, dot);
        float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float p = expf(dot - m_new);
        l_sum = l_sum * exp_old + p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = acc[j] * exp_old + p * f16_to_f32_bits(vr[j * 32 + lane]);
        }
        m_max = m_new;
    }

    float* sb = split_buf + ((size_t)h * n_splits + sp) * (D + 2);
    #pragma unroll
    for (int j = 0; j < 8; ++j) sb[j * 32 + lane] = acc[j];
    if (lane == 0) {
        sb[D]     = m_max;
        sb[D + 1] = l_sum;
    }
}

// Sparse LDS-tiled MQA Prefill over top_idx[qt, 0..cnt-1] (O(T * 2048) all the way to 262K!)
__global__ void k_mqa_sparse_prefill_tiled(const float* __restrict__ q,
                                           const uint16_t* __restrict__ k_cache,
                                           const uint16_t* __restrict__ v_cache,
                                           const int32_t* __restrict__ top_idx,
                                           const int32_t* __restrict__ top_cnt,
                                           float* __restrict__ out,
                                           int T, int n_head, int D, int top_k) {
    int qt = blockIdx.x;
    if (qt >= T) return;
    int lane = threadIdx.x; // 0..31
    int h    = threadIdx.y; // 0..15
    int tid  = h * 32 + lane;

    int cnt = top_cnt[qt];
    const int32_t* tidx = top_idx + (size_t)qt * top_k;
    const float scale = rsqrtf((float)D);
    const float* qr = q + ((size_t)qt * n_head + h) * D;
    float qv[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = qr[j * 32 + lane] * scale;
        acc[j] = 0.0f;
    }

    constexpr int TILE = 8;
    __shared__ uint16_t sm_k[TILE][256];
    __shared__ uint16_t sm_v[TILE][256];

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int i0 = 0; i0 < cnt; i0 += TILE) {
        int n_s = min(TILE, cnt - i0);
        for (int idx = tid; idx < n_s * 256; idx += 512) {
            int ds = idx >> 8;
            int d  = idx & 255;
            int s  = tidx[i0 + ds];
            sm_k[ds][d] = k_cache[(size_t)s * 256 + d];
            sm_v[ds][d] = v_cache[(size_t)s * 256 + d];
        }
        __syncthreads();

        for (int ds = 0; ds < n_s; ++ds) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot += qv[j] * f16_to_f32_bits(sm_k[ds][j * 32 + lane]);
            dot = warp_sum32(dot);

            float m_new = fmaxf(m_max, dot);
            float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
            float p = expf(dot - m_new);
            l_sum = l_sum * exp_old + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = acc[j] * exp_old + p * f16_to_f32_bits(sm_v[ds][j * 32 + lane]);
            }
            m_max = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* orow = out + ((size_t)qt * n_head + h) * D;
    #pragma unroll
    for (int j = 0; j < 8; ++j) orow[j * 32 + lane] = acc[j] * inv_l;
}

// ---------------------------------------------------------------------------
// 7. MoE Sigmoid Top-K Router + Gather / Scatter-Add + Argmax
// ---------------------------------------------------------------------------
// Fast LDS-based Sigmoid Top-K router (256 threads/token, zero local memory spill!)
__global__ void k_moe_route_sigmoid_topk(const float* __restrict__ logits,
                                         const float* __restrict__ bias,
                                         int32_t* __restrict__ top_ids,
                                         float* __restrict__ top_w,
                                         int T, int n_exp, int K, float scale) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255

    __shared__ float sm_probs[512];
    __shared__ float sm_scores[512];
    __shared__ float sm_bval[256];
    __shared__ int32_t sm_bidx[256];

    const float* lg = logits + (size_t)t * n_exp;
    for (int i = tid; i < n_exp; i += 256) {
        float p = sigmoidf_dev(lg[i]);
        sm_probs[i]  = p;
        sm_scores[i] = p + bias[i];
    }
    __syncthreads();

    int32_t* out_id = top_ids + (size_t)t * K;
    float*   out_w  = top_w   + (size_t)t * K;
    __shared__ float sm_wsum;
    if (tid == 0) sm_wsum = 0.0f;

    for (int k = 0; k < K; ++k) {
        // Each of 256 threads checks 2 entries in sm_scores[0..511]
        float v0 = (tid < n_exp) ? sm_scores[tid] : -FLT_MAX;
        int   i0 = tid;
        if (tid + 256 < n_exp) {
            float v1 = sm_scores[tid + 256];
            if (v1 > v0) { v0 = v1; i0 = tid + 256; }
        }
        sm_bval[tid] = v0;
        sm_bidx[tid] = i0;
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = sm_bval[tid + s];
                int   oi = sm_bidx[tid + s];
                if (ov > sm_bval[tid] || (ov == sm_bval[tid] && oi < sm_bidx[tid])) {
                    sm_bval[tid] = ov;
                    sm_bidx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int best = sm_bidx[0];
            float p  = sm_probs[best];
            out_id[k] = best;
            out_w[k]  = p;
            sm_wsum  += p;
            sm_scores[best] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (tid < K) {
        float inv = (sm_wsum > 1e-20f) ? (scale / sm_wsum) : scale;
        out_w[tid] *= inv;
    }
}

__global__ void k_scatter_add_weighted(const float* __restrict__ exp_out,
                                       const int32_t* __restrict__ tok_idx,
                                       const float* __restrict__ tok_w,
                                       float* __restrict__ acc,
                                       int n_rows, int dim) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || c >= dim) return;
    int t = tok_idx[r];
    float w = tok_w[r];
    atomicAdd(&acc[(size_t)t * dim + c], w * exp_out[(size_t)r * dim + c]);
}

__global__ void k_gather_f32_to_f16(const float* __restrict__ src,
                                    const int32_t* __restrict__ tok_idx,
                                    uint16_t* __restrict__ dst,
                                    int n_rows, int dim) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || c >= dim) return;
    int t = tok_idx[r];
    dst[(size_t)r * dim + c] = f32_to_f16_bits(src[(size_t)t * dim + c]);
}

__global__ void k_argmax_f32(const float* __restrict__ logits, int32_t* out_id, int n_vocab) {
    __shared__ float sm_val[256];
    __shared__ int32_t sm_idx[256];
    int tid = threadIdx.x;
    float best = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best) { best = v; bi = i; }
    }
    sm_val[tid] = best;
    sm_idx[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && sm_val[tid + s] > sm_val[tid]) {
            sm_val[tid] = sm_val[tid + s];
            sm_idx[tid] = sm_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = sm_idx[0];
}

// ---------------------------------------------------------------------------
// 8. Pixtral Vision Encoder Kernels
// ---------------------------------------------------------------------------
// 2D interleaved RoPE for Pixtral ViT: qk [N, n_head, head_dim=128]
__global__ void k_pixtral_rope_2d(float* __restrict__ qk, int N, int n_head, int D, int nw, float freq_base) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x; // 0..D/2-1 (0..63), each thread rotates 1 pair (2*i, 2*i+1)
    if (p >= N || h >= n_head || i >= (D >> 1)) return;

    int py = p / nw;
    int px = p % nw;
    int half_pairs = D >> 2; // 32
    float pos, freq;
    if (i < half_pairs) {
        pos  = (float)py;
        freq = powf(freq_base, -2.0f * (float)(2 * i) / (float)D);
    } else {
        int j = i - half_pairs;
        pos  = (float)px;
        freq = powf(freq_base, -2.0f * (float)(2 * j + 1) / (float)D);
    }
    float ang = pos * freq;
    float cs = cosf(ang), sn = sinf(ang);
    float* ptr = qk + ((size_t)p * n_head + h) * D;
    float x0 = ptr[2 * i];
    float x1 = ptr[2 * i + 1];
    ptr[2 * i]     = x0 * cs - x1 * sn;
    ptr[2 * i + 1] = x0 * sn + x1 * cs;
}

// Bidirectional softmax F32 -> FP16: scores [rows, cols] -> probs [rows, cols]
__global__ void k_pixtral_softmax_f32_to_f16(const float* __restrict__ scores,
                                             uint16_t* __restrict__ probs,
                                             int cols) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    const float* srow = scores + (size_t)r * cols;
    uint16_t*    prow = probs  + (size_t)r * cols;
    __shared__ float sm[32];

    float lmax = -FLT_MAX;
    for (int c = tid; c < cols; c += blockDim.x) lmax = fmaxf(lmax, srow[c]);
    lmax = warp_max32(lmax);
    if (lane == 0) sm[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < (blockDim.x >> 5)) ? sm[lane] : -FLT_MAX;
        m = warp_max32(m);
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    float m_max = sm[0];

    float lsum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) lsum += expf(srow[c] - m_max);
    lsum = warp_sum32(lsum);
    if (lane == 0) sm[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        t = warp_sum32(t);
        if (lane == 0) sm[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
    }
    __syncthreads();
    float inv = sm[0];

    for (int c = tid; c < cols; c += blockDim.x) {
        prow[c] = f32_to_f16_bits(expf(srow[c] - m_max) * inv);
    }
}

__global__ void k_pixtral_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                                 float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf_dev(gate[i]) * up[i];
}

__global__ void k_pixtral_gelu(float* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

// 2x2 spatial patch merge matching ggml_im2col on [x, y, dim]:
// dst[(by*(nw/2)+bx), c*4 + dy*2 + dx] = src[(2*by+dy)*nw + (2*bx+dx), c]
__global__ void k_pixtral_patch_merge_2x2(const float* __restrict__ src, float* __restrict__ dst,
                                          int nh, int nw, int dim) {
    int out_w = nw >> 1;
    int out_h = nh >> 1;
    int b = blockIdx.y; // 0 .. out_h*out_w - 1
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= out_h * out_w || c >= dim) return;
    int by = b / out_w;
    int bx = b % out_w;
    float* drow = dst + (size_t)b * (dim * 4) + c * 4;
    drow[0] = src[((size_t)(2 * by + 0) * nw + (2 * bx + 0)) * dim + c];
    drow[1] = src[((size_t)(2 * by + 0) * nw + (2 * bx + 1)) * dim + c];
    drow[2] = src[((size_t)(2 * by + 1) * nw + (2 * bx + 0)) * dim + c];
    drow[3] = src[((size_t)(2 * by + 1) * nw + (2 * bx + 1)) * dim + c];
}

__global__ void k_inject_embd_to_streams(const float* __restrict__ embd, float* __restrict__ streams,
                                         int start_t, int n_toks, int n_embd, int n_stream) {
    int i = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_toks || c >= n_embd) return;
    float v = embd[(size_t)i * n_embd + c];
    size_t t = (size_t)(start_t + i);
    for (int s = 0; s < n_stream; ++s) {
        streams[(t * n_stream + s) * n_embd + c] = v;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public wrappers
// ---------------------------------------------------------------------------
void embed_q8_0_to_streams(const void* tok_embd_q8, const int32_t* d_tokens, float* d_streams,
                           int T, int n_embd, int n_stream, cudaStream_t s) {
    dim3 blk(256), grd((n_embd + 255) / 256, T);
    k_embed_q8_0_to_streams<<<grd, blk, 0, s>>>((const uint8_t*)tok_embd_q8, d_tokens, d_streams, T, n_embd, n_stream);
}

void hc_read_rmsnorm(const float* streams, const float* w_read, const float* norm_w,
                     float* out, int T, int n_embd, int n_stream, float eps, cudaStream_t s) {
    k_hc_read_rmsnorm<<<T, 256, 0, s>>>(streams, w_read, norm_w, out, T, n_embd, n_stream, eps);
}

void hc_write(float* streams, const float* w_mix, const float* w_write, const float* update,
              int T, int n_embd, int n_stream, float max_forget, cudaStream_t s) {
    dim3 blk(256), grd((n_embd + 255) / 256, T);
    k_hc_write<<<grd, blk, 0, s>>>(streams, w_mix, w_write, update, T, n_embd, n_stream, max_forget);
}

void q8_0_gemv_f32(const void* w_q8, const float* x, float* y, int n, int k, cudaStream_t s) {
    int warps_per_blk = 4;
    int grd = (n + warps_per_blk - 1) / warps_per_blk;
    k_q8_0_gemv<<<grd, warps_per_blk * 32, 0, s>>>((const uint8_t*)w_q8, x, y, n, k);
}

void q8_quant_32(const float* x, int8_t* xq, float* xd, int n_rows, int k, cudaStream_t s) {
    int tot_blks = n_rows * (k >> 5);
    int warps_per_blk = 4;
    int grd = (tot_blks + warps_per_blk - 1) / warps_per_blk;
    k_q8_quant_32<<<grd, warps_per_blk * 32, 0, s>>>(x, xq, xd, n_rows, k);
}

void relu_sqr_clamp_q8_quant_32(const float* src, int8_t* hq, float* hd, int n_rows, int k, float clamp_val, cudaStream_t s) {
    int tot_blks = n_rows * (k >> 5);
    int warps_per_blk = 4;
    int grd = (tot_blks + warps_per_blk - 1) / warps_per_blk;
    k_relu_sqr_clamp_q8_quant_32<<<grd, warps_per_blk * 32, 0, s>>>(src, hq, hd, n_rows, k, clamp_val);
}

void q8_0_gemv_dp4a(const void* w_q8, const int8_t* xq, const float* xd, float* y, int n, int k, cudaStream_t s) {
    int warps_per_blk = 4;
    int grd = (n + warps_per_blk - 1) / warps_per_blk;
    k_q8_0_gemv_dp4a<<<grd, warps_per_blk * 32, 0, s>>>((const uint8_t*)w_q8, xq, xd, y, n, k);
}

void reduce_weighted_rows(const float* exp_y, const float* top_w, float* acc, int K, int dim, cudaStream_t s) {
    k_reduce_weighted_rows<<<(dim + 255) / 256, 256, 0, s>>>(exp_y, top_w, acc, K, dim);
}

void q8_0_dequant_f16(const void* w_q8, uint16_t* dst_f16, int n, int k, cudaStream_t s) {
    size_t tot = (size_t)n * (size_t)k;
    k_q8_0_dequant_f16<<<(tot + 255) / 256, 256, 0, s>>>((const uint8_t*)w_q8, dst_f16, n, k);
}

void bf16_gemv_f32(const uint16_t* w_bf16, const float* x, float* y, int n, int k, cudaStream_t s) {
    int warps_per_blk = 4;
    int grd = (n + warps_per_blk - 1) / warps_per_blk;
    k_bf16_gemv<<<grd, warps_per_blk * 32, 0, s>>>(w_bf16, x, y, n, k);
}

void f32_gemv(const float* w_f32, const float* x, float* y, int n, int k, cudaStream_t s) {
    int warps_per_blk = 4;
    int grd = (n + warps_per_blk - 1) / warps_per_blk;
    k_f32_gemv<<<grd, warps_per_blk * 32, 0, s>>>(w_f32, x, y, n, k);
}

void mqa_causal_softmax_f32_to_f16(const float* scores, uint16_t* probs_f16,
                                   int B_q, int n_head, int kv_len, int base_pos, cudaStream_t s) {
    k_mqa_causal_softmax_f32_to_f16<<<B_q * n_head, 256, 0, s>>>(scores, probs_f16, n_head, kv_len, base_pos);
}

void indexer_score_t1(const float* iq, const uint16_t* ik_cache, const float* iw,
                      float* idx_scores, int kv_len, int idx_h, int idx_d, float iw_scale, cudaStream_t s) {
    int warps_per_blk = 4;
    int grd = (kv_len + warps_per_blk - 1) / warps_per_blk;
    k_indexer_score_t1<<<grd, warps_per_blk * 32, 0, s>>>(iq, ik_cache, iw, idx_scores, kv_len, idx_h, idx_d, iw_scale);
}

void indexer_reduce_relu(const float* dots, const float* iw, float* idx_scores,
                         int B_q, int idx_h, int kv_len, float iw_scale, cudaStream_t s) {
    dim3 blk(256), grd((kv_len + 255) / 256, B_q);
    k_indexer_reduce_relu<<<grd, blk, 0, s>>>(dots, iw, idx_scores, B_q, idx_h, kv_len, iw_scale);
}

void indexer_select_topk(const float* idx_scores, int32_t* top_idx, int32_t* top_cnt,
                         int B_q, int kv_len, int base_pos, int top_k, cudaStream_t s) {
    k_indexer_select_topk<<<B_q, 256, 0, s>>>(idx_scores, top_idx, top_cnt, B_q, kv_len, base_pos, top_k);
}

void dsa_mqa_sparse_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                         const int32_t* top_idx, const int32_t* top_cnt,
                         float* out, float* split_buf, int T, int n_head, int head_dim, int top_k, cudaStream_t s) {
    if (T == 1 && split_buf != nullptr) {
        const int n_splits = 32;
        dim3 grd(n_splits, n_head);
        k_mqa_sparse_splitk_part<<<grd, 32, 0, s>>>(q, k_cache, v_cache, top_idx, top_cnt, split_buf, n_splits, n_head, head_dim);
        k_mqa_splitk_merge<<<n_head, 32, 0, s>>>(split_buf, out, n_splits, n_head, head_dim);
    } else {
        dim3 blk(32, 16);
        k_mqa_sparse_prefill_tiled<<<T, blk, 0, s>>>(q, k_cache, v_cache, top_idx, top_cnt, out, T, n_head, head_dim, top_k);
    }
}

void bf16_to_f16(const uint16_t* src, uint16_t* dst, size_t n_elem, cudaStream_t s) {
    k_bf16_to_f16<<<(n_elem + 255) / 256, 256, 0, s>>>(src, dst, n_elem);
}

void f32_to_f16(const float* src, uint16_t* dst, size_t n_elem, cudaStream_t s) {
    k_f32_to_f16<<<(n_elem + 255) / 256, 256, 0, s>>>(src, dst, n_elem);
}

void f16_to_f32(const uint16_t* src, float* dst, size_t n_elem, cudaStream_t s) {
    k_f16_to_f32<<<(n_elem + 255) / 256, 256, 0, s>>>(src, dst, n_elem);
}

void f16_to_f32_strided(const uint16_t* src, float* dst, int T, int N, int ldy, cudaStream_t s) {
    if (ldy == N) {
        f16_to_f32(src, dst, (size_t)T * N, s);
    } else {
        dim3 blk(256), grd((N + 255) / 256, T);
        k_f16_to_f32_strided<<<grd, blk, 0, s>>>(src, dst, T, N, ldy);
    }
}

void relu_sqr_clamp_inplace(float* x, size_t n_elem, float clamp_val, cudaStream_t s) {
    k_relu_sqr_clamp<<<(n_elem + 255) / 256, 256, 0, s>>>(x, n_elem, clamp_val);
}

void relu_sqr_clamp_f32_to_f16(const float* src, uint16_t* dst, size_t n_elem, float clamp_val, cudaStream_t s) {
    k_relu_sqr_clamp_f16<<<(n_elem + 255) / 256, 256, 0, s>>>(src, dst, n_elem, clamp_val);
}

void rmsnorm_f32(const float* x, const float* w, float* out, int T, int dim, float eps, cudaStream_t s) {
    k_rmsnorm<<<T, 256, 0, s>>>(x, w, out, T, dim, eps);
}

void layernorm_f32(const float* x, const float* w, const float* b, float* out, int T, int dim, float eps, cudaStream_t s) {
    k_layernorm<<<T, 256, 0, s>>>(x, w, b, out, T, dim, eps);
}

void add_inplace_f32(float* dst, const float* src, size_t n_elem, cudaStream_t s) {
    k_add_inplace<<<(n_elem + 255) / 256, 256, 0, s>>>(dst, src, n_elem);
}

void ssm_conv1d_silu(const float* qkv_in, float* conv_state, const float* conv_w,
                     float* mixed_out, int T, int C, cudaStream_t s) {
    if (T == 1) {
        k_ssm_conv1d_silu_t1<<<(C + 255) / 256, 256, 0, s>>>(qkv_in, conv_state, conv_w, mixed_out, C);
    } else {
        dim3 grd((C + 255) / 256, T);
        k_ssm_conv1d_silu_prefill<<<grd, 256, 0, s>>>(qkv_in, conv_state, conv_w, mixed_out, T, C);
        k_ssm_conv1d_save_state<<<(C + 255) / 256, 256, 0, s>>>(qkv_in, conv_state, T, C);
    }
}

void ssm_beta_g(const float* beta_raw, const float* alpha_raw, const float* dt_b, const float* ssm_a,
                float* beta_out, float* g_out, int T, int H, int r, cudaStream_t s) {
    k_ssm_beta_g<<<T, 128, 0, s>>>(beta_raw, alpha_raw, dt_b, ssm_a, beta_out, g_out, T, H, r);
}

void gdp_householder3(const float* mixed, const float* beta, const float* g,
                      float* state, float* out, int T, int H, int D, int V, int r, cudaStream_t s) {
    dim3 blk(32, 8);
    dim3 grd(H, (V + 7) / 8);
    k_gdp_householder3<<<grd, blk, 0, s>>>(mixed, beta, g, state, out, T, H, D, V, r);
}

void ssm_gate_rmsnorm(float* out, const float* gate, const float* ssm_norm,
                      int T, int H, int V, float eps, cudaStream_t s) {
    dim3 grd(T, H);
    k_ssm_gate_rmsnorm<<<grd, 32, 0, s>>>(out, gate, ssm_norm, T, H, V, eps);
}

void kv_append_f16(const float* k_in, const float* v_in, const float* ik_in,
                   uint16_t* k_cache, uint16_t* v_cache, uint16_t* ik_cache,
                   int pos0, int T, int kv_dim, int ik_dim, cudaStream_t s) {
    int m = (kv_dim > ik_dim) ? kv_dim : ik_dim;
    dim3 blk(256), grd((m + 255) / 256, T);
    k_kv_append_f16<<<grd, blk, 0, s>>>(k_in, v_in, ik_in, k_cache, v_cache, ik_cache, pos0, T, kv_dim, ik_dim);
}

void dsa_mqa_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                  const float* iq, const uint16_t* ik_cache, const float* iw,
                  float* out, float* split_buf, int pos0, int T, int n_head, int head_dim,
                  int idx_h, int idx_d, int top_k, cudaStream_t s) {
    (void)iq; (void)ik_cache; (void)iw; (void)idx_h; (void)idx_d; (void)top_k;
    int kv_len = pos0 + T;
    if (T == 1 && kv_len > 256 && split_buf != nullptr) {
        const int n_splits = 32;
        dim3 grd(n_splits, n_head);
        k_mqa_splitk_part<<<grd, 32, 0, s>>>(q, k_cache, v_cache, split_buf, kv_len, n_splits, n_head, head_dim);
        k_mqa_splitk_merge<<<n_head, 32, 0, s>>>(split_buf, out, n_splits, n_head, head_dim);
    } else if (T > 1 && n_head == 16 && head_dim == 256) {
        dim3 blk(32, 16);
        k_mqa_prefill_tiled<<<T, blk, 0, s>>>(q, k_cache, v_cache, out, pos0, T, n_head, head_dim);
    } else {
        dim3 grd(T, n_head);
        k_mqa_dense_attn<<<grd, 32, 0, s>>>(q, k_cache, v_cache, out, pos0, T, n_head, head_dim);
    }
}

void moe_route_sigmoid_topk(const float* logits, const float* bias,
                            int32_t* top_ids, float* top_weights,
                            int T, int n_exp, int K, float scale, cudaStream_t s) {
    k_moe_route_sigmoid_topk<<<T, 256, 0, s>>>(logits, bias, top_ids, top_weights, T, n_exp, K, scale);
}

void scatter_add_weighted(const float* exp_out, const int32_t* tok_idx, const float* tok_w,
                          float* acc, int n_rows, int dim, cudaStream_t s) {
    dim3 blk(256), grd((dim + 255) / 256, n_rows);
    k_scatter_add_weighted<<<grd, blk, 0, s>>>(exp_out, tok_idx, tok_w, acc, n_rows, dim);
}

void gather_f32_to_f16(const float* src, const int32_t* tok_idx, uint16_t* dst,
                       int n_rows, int dim, cudaStream_t s) {
    dim3 blk(256), grd((dim + 255) / 256, n_rows);
    k_gather_f32_to_f16<<<grd, blk, 0, s>>>(src, tok_idx, dst, n_rows, dim);
}

void argmax_f32(const float* logits, int32_t* d_out_id, int n_vocab, cudaStream_t s) {
    k_argmax_f32<<<1, 256, 0, s>>>(logits, d_out_id, n_vocab);
}

void pixtral_rope_2d(float* qk, int N, int n_head, int head_dim, int nw, float freq_base, cudaStream_t s) {
    dim3 grd(N, n_head);
    k_pixtral_rope_2d<<<grd, head_dim >> 1, 0, s>>>(qk, N, n_head, head_dim, nw, freq_base);
}

void pixtral_softmax_f32_to_f16(const float* scores, uint16_t* probs, int rows, int cols, cudaStream_t s) {
    k_pixtral_softmax_f32_to_f16<<<rows, 256, 0, s>>>(scores, probs, cols);
}

void pixtral_swiglu(const float* gate, const float* up, float* out, size_t n, cudaStream_t s) {
    k_pixtral_swiglu<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, n);
}

void pixtral_gelu_inplace(float* x, size_t n, cudaStream_t s) {
    k_pixtral_gelu<<<(n + 255) / 256, 256, 0, s>>>(x, n);
}

void pixtral_patch_merge_2x2(const float* src, float* dst, int nh, int nw, int dim, cudaStream_t s) {
    int n_out = (nh >> 1) * (nw >> 1);
    dim3 blk(256), grd((dim + 255) / 256, n_out);
    k_pixtral_patch_merge_2x2<<<grd, blk, 0, s>>>(src, dst, nh, nw, dim);
}

void inject_embd_to_streams(const float* embd, float* streams, int start_t, int n_toks, int n_embd, int n_stream, cudaStream_t s) {
    dim3 blk(256), grd((n_embd + 255) / 256, n_toks);
    k_inject_embd_to_streams<<<grd, blk, 0, s>>>(embd, streams, start_t, n_toks, n_embd, n_stream);
}

} // namespace strata::nano::k
