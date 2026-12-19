#pragma once
// strata-nano: HIP/CUDA kernels for Mistral 5 Nano (nemochonk) forward pass.

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::nano::k {

// Token embedding lookup from Q8_0 [n_embd, n_vocab] -> F32 [T, n_embd], replicated into 3 streams [T, 3, n_embd]
void embed_q8_0_to_streams(const void* tok_embd_q8, const int32_t* d_tokens, float* d_streams,
                           int T, int n_embd, int n_stream, cudaStream_t s);

// Static mistral5_layout Hyper-Connection read + RMSNorm:
// out[t, c] = rms_norm(sum_s sigmoid(w[s]) * streams[t, s, c]) * norm_w[c]
void hc_read_rmsnorm(const float* streams, const float* w_read, const float* norm_w,
                     float* out, int T, int n_embd, int n_stream, float eps, cudaStream_t s);

// Static mistral5_layout Hyper-Connection write:
// gamma[s] = 1 - max_forget * sigmoid(-w_mix[s])
// streams[t, s, c] = streams[t, s, c] * gamma[s] + 2 * sigmoid(w_write[s]) * update[t, c]
void hc_write(float* streams, const float* w_mix, const float* w_write, const float* update,
              int T, int n_embd, int n_stream, float max_forget, cudaStream_t s);

// Q8_0 GEMV for T=1 decode: y[n] = W_q8[n, k] @ x[k]
void q8_0_gemv_f32(const void* w_q8, const float* x, float* y, int n, int k, cudaStream_t s);

// Quantize F32 rows [n_rows, k] -> int8 xq [n_rows, k] + F32 scales xd [n_rows, k/32] (ds4_iq::mv / dp4a format)
void q8_quant_32(const float* x, int8_t* xq, float* xd, int n_rows, int k, cudaStream_t s);

// Fused clamped ReLU^2 + Q8_32 quant: src [n_rows, k] -> hq [n_rows, k], hd [n_rows, k/32]
void relu_sqr_clamp_q8_quant_32(const float* src, int8_t* hq, float* hd, int n_rows, int k, float clamp_val, cudaStream_t s);

// Fast dp4a Q8_0 GEMV for T=1 decode using pre-quantized xq/xd: y[n] = W_q8[n, k] @ (xq, xd)
void q8_0_gemv_dp4a(const void* w_q8, const int8_t* xq, const float* xd, float* y, int n, int k, cudaStream_t s);

// Reduce K weighted expert output rows [K, dim] into acc [dim]: acc[c] = sum_j top_w[j] * exp_y[j, c]
void reduce_weighted_rows(const float* exp_y, const float* top_w, float* acc, int K, int dim, cudaStream_t s);

// Q8_0 dequantize [n, k] -> FP16 [n, k] for hipBLAS FP16 GEMM prefill
void q8_0_dequant_f16(const void* w_q8, uint16_t* dst_f16, int n, int k, cudaStream_t s);

// BF16 GEMV for T=1 decode: y[n] = W_bf16[n, k] @ x[k]
void bf16_gemv_f32(const uint16_t* w_bf16, const float* x, float* y, int n, int k, cudaStream_t s);

// BF16 -> FP16 cast [n_elem]
void bf16_to_f16(const uint16_t* src, uint16_t* dst, size_t n_elem, cudaStream_t s);

// Causal softmax F32 -> FP16 for hipBLAS chunked MQA prefill (optional Lightning Indexer score mask):
// scores [B_q * n_head, kv_len] F32 -> probs_f16 [B_q * n_head, kv_len] FP16
// If idx_scores != nullptr and valid_len > top_k, masks out positions below the top_k-th indexer score!
void mqa_causal_softmax_f32_to_f16(const float* scores, uint16_t* probs_f16,
                                   int B_q, int n_head, int kv_len, int base_pos, cudaStream_t s);

// Lightning Indexer T=1 score kernel:
// iq [32, 128] F32, ik_cache [kv_len, 128] FP16, iw [32] F32 (pre-scaled by 1/sqrt(32*128))
// -> idx_scores [kv_len] F32
void indexer_score_t1(const float* iq, const uint16_t* ik_cache, const float* iw,
                      float* idx_scores, int kv_len, int idx_h, int idx_d, float iw_scale, cudaStream_t s);

// Reduce batched indexer dots [B_q, idx_h, kv_len] with ReLU and iw [B_q, idx_h] -> idx_scores [B_q, kv_len]
void indexer_reduce_relu(const float* dots, const float* iw, float* idx_scores,
                         int B_q, int idx_h, int kv_len, float iw_scale, cudaStream_t s);

// Select top-K indices from idx_scores [B_q, kv_len] for each query qt (causal valid_len = base_pos + qt + 1)
// Writes top_idx [B_q, top_k] (int32) and top_cnt [B_q] (int32, min(valid_len, top_k))
void indexer_select_topk(const float* idx_scores, int32_t* top_idx, int32_t* top_cnt,
                         int B_q, int kv_len, int base_pos, int top_k, cudaStream_t s);

// Sparse MQA attention over selected top_idx [B_q, top_k] (T==1 uses Split-K FlashDecoding, T>1 uses LDS-tiled MQA)
void dsa_mqa_sparse_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                         const int32_t* top_idx, const int32_t* top_cnt,
                         float* out, float* split_buf, int T, int n_head, int head_dim, int top_k, cudaStream_t s);

// F32 -> FP16 cast for weight matrix (e.g. gate_inp in prefill)
void f32_to_f16(const float* src, uint16_t* dst, size_t n_elem, cudaStream_t s);
// F32 <-> FP16 cast
void f16_to_f32(const uint16_t* src, float* dst, size_t n_elem, cudaStream_t s);
void f16_to_f32_strided(const uint16_t* src, float* dst, int T, int N, int ldy, cudaStream_t s);

// F32 GEMV for T=1 decode (e.g. ffn_gate_inp [512, 3072]): y[n] = W_f32[n, k] @ x[k]
void f32_gemv(const float* w_f32, const float* x, float* y, int n, int k, cudaStream_t s);

// Clamped ReLU^2 in-place on F32: y = (clamp(x, 0, clamp_val))^2
void relu_sqr_clamp_inplace(float* x, size_t n_elem, float clamp_val, cudaStream_t s);

// Clamped ReLU^2 F32 -> FP16
void relu_sqr_clamp_f32_to_f16(const float* src, uint16_t* dst, size_t n_elem, float clamp_val, cudaStream_t s);

// Standard RMSNorm: out[t, c] = rms_norm(x[t, c], eps) * w[c]
void rmsnorm_f32(const float* x, const float* w, float* out, int T, int dim, float eps, cudaStream_t s);

// LayerNorm (mean-subtracted + bias) for Lightning Indexer: out[t, c] = ln(x[t, c], eps) * w[c] + b[c]
void layernorm_f32(const float* x, const float* w, const float* b, float* out, int T, int dim, float eps, cudaStream_t s);

// Elementwise add: dst[i] += src[i]
void add_inplace_f32(float* dst, const float* src, size_t n_elem, cudaStream_t s);

// Causal depthwise conv1d (k=4) + SiLU on qkv [T, C], updating rolling state [3, C]
void ssm_conv1d_silu(const float* qkv_in, float* conv_state, const float* conv_w,
                     float* mixed_out, int T, int C, cudaStream_t s);

// Compute beta = sigmoid(beta_raw) [T, 72] and g = min(0, softplus(alpha_raw + dt_b) * ssm_a) [T, 24]
void ssm_beta_g(const float* beta_raw, const float* alpha_raw, const float* dt_b, const float* ssm_a,
                float* beta_out, float* g_out, int T, int H, int r, cudaStream_t s);

// Fused Householder-3 (r=3) Gated Delta Product (mistral5_layout: head-major K/V/beta):
// mixed [T, 16896], beta [T, 24*3], g [T, 24], state [24, 64, 128] (updated in-place), out [T, 1536]
void gdp_householder3(const float* mixed, const float* beta, const float* g,
                      float* state, float* out, int T, int H, int D, int V, int r, cudaStream_t s);

// SSM post-gate + per-head RMSNorm (V=64) * ssm_norm [1536]:
// out[t, h*V+v] = rmsnorm_V(out[t, h*V+v] * silu(gate[t, h*V+v])) * ssm_norm[h*V+v]
void ssm_gate_rmsnorm(float* out, const float* gate, const float* ssm_norm,
                      int T, int H, int V, float eps, cudaStream_t s);

// Append K/V/IK [T, dim] F32 -> FP16 caches at positions [pos0 .. pos0+T-1]
void kv_append_f16(const float* k_in, const float* v_in, const float* ik_in,
                   uint16_t* k_cache, uint16_t* v_cache, uint16_t* ik_cache,
                   int pos0, int T, int kv_dim, int ik_dim, cudaStream_t s);

// MQA Attention (16 Q heads, 1 KV head, D=256, NoPE, Split-K FlashDecoding for T=1 when kv_len > 256)
void dsa_mqa_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                  const float* iq, const uint16_t* ik_cache, const float* iw,
                  float* out, float* split_buf, int pos0, int T, int n_head, int head_dim,
                  int idx_h, int idx_d, int top_k, cudaStream_t s);

// Sigmoid top-k router for 512 experts (expert_bias_in_logits = false, norm = true, scale = 3.16):
// logits [T, 512], bias [512] -> top_ids [T, K], top_weights [T, K]
void moe_route_sigmoid_topk(const float* logits, const float* bias,
                            int32_t* top_ids, float* top_weights,
                            int T, int n_exp, int K, float scale, cudaStream_t s);

// Scatter-add weighted expert output rows back to token latent accumulator:
// acc[tok_idx[r], c] += tok_w[r] * exp_out[r, c]
void scatter_add_weighted(const float* exp_out, const int32_t* tok_idx, const float* tok_w,
                          float* acc, int n_rows, int dim, cudaStream_t s);

// Gather F32 rows -> FP16 rows: dst[r, c] = fp16(src[tok_idx[r], c])
void gather_f32_to_f16(const float* src, const int32_t* tok_idx, uint16_t* dst,
                       int n_rows, int dim, cudaStream_t s);

// Argmax over [n_vocab] F32 logits -> d_out_id
void argmax_f32(const float* logits, int32_t* d_out_id, int n_vocab, cudaStream_t s);

// Pixtral Vision Encoder kernels (zero extra persistent VRAM)
void pixtral_rope_2d(float* qk, int N, int n_head, int head_dim, int nw, float freq_base, cudaStream_t s);
void pixtral_softmax_f32_to_f16(const float* scores, uint16_t* probs, int rows, int cols, cudaStream_t s);
void pixtral_swiglu(const float* gate, const float* up, float* out, size_t n, cudaStream_t s);
void pixtral_gelu_inplace(float* x, size_t n, cudaStream_t s);
void pixtral_patch_merge_2x2(const float* src, float* dst, int nh, int nw, int dim, cudaStream_t s);
void inject_embd_to_streams(const float* embd, float* streams, int start_t, int n_toks, int n_embd, int n_stream, cudaStream_t s);

} // namespace strata::nano::k
