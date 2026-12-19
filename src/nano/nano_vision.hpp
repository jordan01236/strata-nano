#pragma once
// strata-nano: Zero-persistent-VRAM Pixtral Vision Encoder for Mistral 5 Nano (mmproj-F16.gguf).
// Keeps all 1.7B vision weights mmap'd in host RAM (0 MiB GPU VRAM when idle) and streams
// layer-by-layer into NanoEngine's existing scratch buffers when an image arrives!

#include "nano_gguf.hpp"
#include "nano_kernels.cuh"
#include "../../third_party/stb/stb_image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <string>
#include <vector>

namespace strata::nano {

struct EncodedImage {
    int n_tokens = 0;          // p_x * p_y + p_y - 1 (with [IMG_BREAK] interleaved)
    std::vector<float> embd;   // [n_tokens * 3072] F32
};

class NanoVision {
public:
    GGUFFile gguf;
    bool loaded = false;
    bool host_pinned = false;

    int   n_layer      = 30;
    int   n_embd       = 2048;
    int   n_ff         = 6144;
    int   n_head       = 16;
    int   head_dim     = 128;
    int   patch_size   = 14;
    int   merge_size   = 2;
    int   proj_dim     = 3072;
    int   max_img_size = 1008; // multiple of 28 (<= 5184 raw patches -> <= 1296 merged tokens, fits scratch!)
    float rms_eps      = 1e-5f;
    float rope_theta   = 10000.0f;
    float img_mean[3]  = {0.48145467f, 0.45782751f, 0.40821072f};
    float img_std[3]   = {0.26862955f, 0.26130259f, 0.27577710f};

    ~NanoVision() {
        if (host_pinned && gguf.base) {
            (void)hipHostUnregister((void*)gguf.base);
            host_pinned = false;
        }
    }

    bool load(const std::string& path) {
        if (!gguf.open(path)) {
            fprintf(stderr, "strata-nano: failed to open mmproj GGUF: %s\n", path.c_str());
            return false;
        }
        // Verify key Pixtral tensors exist
        if (!gguf.find("v.patch_embd.weight") || !gguf.find("mm.patch_merger.weight") || !gguf.find("mm.2.weight")) {
            fprintf(stderr, "strata-nano: mmproj missing expected Pixtral tensors\n");
            return false;
        }
        if (hipHostRegister((void*)gguf.base, gguf.file_size, hipHostRegisterPortable | hipHostRegisterReadOnly) == hipSuccess) {
            host_pinned = true;
        } else {
            (void)hipGetLastError();
        }
        loaded = true;
        fprintf(stderr, "strata-nano: Pixtral vision ready (%s, %.2f GiB host-mapped, 0 MiB persistent VRAM)\n",
                path.c_str(), gguf.file_size / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    static std::vector<uint8_t> decode_base64(const std::string& b64) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::vector<uint8_t> out;
        out.reserve(b64.size() * 3 / 4);
        int val = 0, valb = -8;
        for (unsigned char c : b64) {
            int8_t d = T[c];
            if (d == -1) continue;
            val = (val << 6) + d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    // Encode raw image bytes (PNG/JPEG/BMP/etc.) using NanoEngine's existing scratch buffers (0 extra VRAM!)
    template<typename EngineT>
    bool encode_image_bytes(EngineT& eng, const uint8_t* img_bytes, size_t img_len, EncodedImage& out) const {
        if (!loaded || !img_bytes || img_len == 0) return false;
        auto t0 = std::chrono::steady_clock::now();

        int src_w = 0, src_h = 0, src_c = 0;
        unsigned char* rgb = stbi_load_from_memory(img_bytes, (int)img_len, &src_w, &src_h, &src_c, 3);
        if (!rgb || src_w <= 0 || src_h <= 0) {
            if (rgb) stbi_image_free(rgb);
            fprintf(stderr, "strata-nano: vision failed to decode image (%zu bytes)\n", img_len);
            return false;
        }

        // Resize preserving aspect ratio, snapping to multiples of 28 (patch_size * merge_size), max side <= max_img_size
        const int unit = patch_size * merge_size; // 28
        double scale = 1.0;
        if (src_w > max_img_size || src_h > max_img_size) {
            scale = std::min((double)max_img_size / src_w, (double)max_img_size / src_h);
        }
        int dst_w = std::max(unit, ((int)std::round(src_w * scale) + unit / 2) / unit * unit);
        int dst_h = std::max(unit, ((int)std::round(src_h * scale) + unit / 2) / unit * unit);
        dst_w = std::min(dst_w, max_img_size);
        dst_h = std::min(dst_h, max_img_size);

        // Bilinear resize + normalize into float RGB [dst_h, dst_w, 3]
        std::vector<float> img_f((size_t)dst_h * dst_w * 3);
        for (int y = 0; y < dst_h; ++y) {
            float fy = ((y + 0.5f) * src_h / dst_h) - 0.5f;
            int y0 = std::max(0, std::min(src_h - 1, (int)std::floor(fy)));
            int y1 = std::min(src_h - 1, y0 + 1);
            float wy = fy - std::floor(fy);
            if (fy < 0.0f) wy = 0.0f;
            for (int x = 0; x < dst_w; ++x) {
                float fx = ((x + 0.5f) * src_w / dst_w) - 0.5f;
                int x0 = std::max(0, std::min(src_w - 1, (int)std::floor(fx)));
                int x1 = std::min(src_w - 1, x0 + 1);
                float wx = fx - std::floor(fx);
                if (fx < 0.0f) wx = 0.0f;
                const unsigned char* p00 = rgb + ((size_t)y0 * src_w + x0) * 3;
                const unsigned char* p01 = rgb + ((size_t)y0 * src_w + x1) * 3;
                const unsigned char* p10 = rgb + ((size_t)y1 * src_w + x0) * 3;
                const unsigned char* p11 = rgb + ((size_t)y1 * src_w + x1) * 3;
                float* dst = img_f.data() + ((size_t)y * dst_w + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    float v = (1.0f - wy) * ((1.0f - wx) * p00[c] + wx * p01[c])
                            + wy * ((1.0f - wx) * p10[c] + wx * p11[c]);
                    dst[c] = (v * (1.0f / 255.0f) - img_mean[c]) / img_std[c];
                }
            }
        }
        stbi_image_free(rgb);

        const int nw = dst_w / patch_size;
        const int nh = dst_h / patch_size;
        const int N  = nh * nw; // <= 72*72 = 5184
        const int pdim = 3 * patch_size * patch_size; // 588

        // Pack patches in GGUF conv2d order [c, dy, dx] -> [N, 588]
        std::vector<float> h_patches((size_t)N * pdim);
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = h_patches.data() + (size_t)(py * nw + px) * pdim;
                for (int c = 0; c < 3; ++c) {
                    for (int dy = 0; dy < patch_size; ++dy) {
                        int y = py * patch_size + dy;
                        for (int dx = 0; dx < patch_size; ++dx) {
                            int x = px * patch_size + dx;
                            dst[(c * patch_size + dy) * patch_size + dx] = img_f[((size_t)y * dst_w + x) * 3 + c];
                        }
                    }
                }
            }
        }

        // Reuse NanoEngine's existing scratch arenas (d_work0, d_work1, d_w_f16, d_x_f16)!
        // d_work0 size >= 8192 * 16896 floats (~528 MiB):
        //   d_vx   [N, 2048]          (up to 10.6M floats = 42 MiB)
        //   d_vn   [N, 2048]          (42 MiB)
        //   d_vq   [N, 2048]          (42 MiB)
        //   d_vk   [N, 2048]          (42 MiB)
        //   d_vv   [N, 2048]          (42 MiB)
        //   d_vo   [N, 2048]          (42 MiB)
        //   d_vnorm [2048]            (8 KB)
        //   d_vgate [N, 6144]         (aliases d_vq..d_vo! 126 MiB)
        //   d_vup   [N, 6144]         (in d_work1! 126 MiB)
        // d_work1 size >= 8192 * 16896 floats (~528 MiB):
        //   d_S [N, N] F32            (up to 26.8M floats = 107 MiB)
        //   d_P [N, N] FP16           (54 MiB)
        //   d_qf16/kf16/vf16 [3*N*2048] FP16 (63 MiB)
        float* d_vx    = eng.d_work0;
        float* d_vn    = d_vx + (size_t)N * n_embd;
        float* d_vq    = d_vn + (size_t)N * n_embd;
        float* d_vk    = d_vq + (size_t)N * n_embd;
        float* d_vv    = d_vk + (size_t)N * n_embd;
        float* d_vo    = d_vv + (size_t)N * n_embd;
        float* d_vnorm = d_vo + (size_t)N * n_embd;

        float*    d_S_f32 = eng.d_work1;
        uint16_t* d_P_f16 = (uint16_t*)(d_S_f32 + (size_t)N * N);
        uint16_t* d_qf16  = d_P_f16 + (size_t)N * N;
        uint16_t* d_kf16  = d_qf16  + (size_t)N * n_embd;
        uint16_t* d_vf16  = d_kf16  + (size_t)N * n_embd;

        auto s = eng.s_comp;

        // Helper: upload FP16 tensor from host mmap into eng.d_w_f16 and run Y[M, N_out] = X[M, K_in] @ W^T
        // Always output F32 (never FP16 HH_SH) in Pixtral ViT to prevent FP16 overflow on gfx1100!
        auto mm_host_f16 = [&](const std::string& tname, const float* x_f32, float* y_f32, int M, int N_out, int K_in) {
            const auto& ti = gguf.req(tname);
            (void)hipMemcpyAsync(eng.d_w_f16, ti.data, ti.nbytes, hipMemcpyHostToDevice, s);
            k::f32_to_f16(x_f32, eng.d_x_f16, (size_t)M * K_in, s);
            float alpha = 1.0f, beta = 0.0f;
            (void)hipblasGemmEx(eng.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                N_out, M, K_in, &alpha,
                eng.d_w_f16, HIP_R_16F, K_in,
                eng.d_x_f16, HIP_R_16F, K_in,
                &beta,
                y_f32, HIP_R_32F, N_out,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        };
        auto upload_norm = [&](const std::string& tname) {
            const auto& ti = gguf.req(tname);
            (void)hipMemcpyAsync(d_vnorm, ti.data, ti.nbytes, hipMemcpyHostToDevice, s);
        };

        // 1. Patch embedding + pre_ln
        (void)hipMemcpyAsync(d_vn, h_patches.data(), h_patches.size() * sizeof(float), hipMemcpyHostToDevice, s);
        mm_host_f16("v.patch_embd.weight", d_vn, d_vx, N, n_embd, pdim);
        upload_norm("v.pre_ln.weight");
        k::rmsnorm_f32(d_vx, d_vnorm, d_vx, N, n_embd, rms_eps, s);

        const float attn_scale = 1.0f / std::sqrt((float)head_dim);
        const float one = 1.0f, zero = 0.0f;

        // 2. 30 Pixtral ViT blocks
        for (int il = 0; il < n_layer; ++il) {
            std::string P = "v.blk." + std::to_string(il) + ".";

            upload_norm(P + "ln1.weight");
            k::rmsnorm_f32(d_vx, d_vnorm, d_vn, N, n_embd, rms_eps, s);

            mm_host_f16(P + "attn_q.weight", d_vn, d_vq, N, n_embd, n_embd);
            mm_host_f16(P + "attn_k.weight", d_vn, d_vk, N, n_embd, n_embd);
            mm_host_f16(P + "attn_v.weight", d_vn, d_vv, N, n_embd, n_embd);

            k::pixtral_rope_2d(d_vq, N, n_head, head_dim, nw, rope_theta, s);
            k::pixtral_rope_2d(d_vk, N, n_head, head_dim, nw, rope_theta, s);

            k::f32_to_f16(d_vq, d_qf16, (size_t)N * n_embd, s);
            k::f32_to_f16(d_vk, d_kf16, (size_t)N * n_embd, s);
            k::f32_to_f16(d_vv, d_vf16, (size_t)N * n_embd, s);

            // Bidirectional MHA per head (16 heads, D=128) via hipBLAS
            for (int h = 0; h < n_head; ++h) {
                const uint16_t* qh = d_qf16 + h * head_dim;
                const uint16_t* kh = d_kf16 + h * head_dim;
                const uint16_t* vh = d_vf16 + h * head_dim;
                float*          oh = d_vo   + h * head_dim;

                (void)hipblasGemmEx(eng.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    N, N, head_dim, &attn_scale,
                    kh, HIP_R_16F, n_embd,
                    qh, HIP_R_16F, n_embd,
                    &zero,
                    d_S_f32, HIP_R_32F, N,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);

                k::pixtral_softmax_f32_to_f16(d_S_f32, d_P_f16, N, N, s);

                (void)hipblasGemmEx(eng.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    head_dim, N, N, &one,
                    vh, HIP_R_16F, n_embd,
                    d_P_f16, HIP_R_16F, N,
                    &zero,
                    oh, HIP_R_32F, n_embd,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            }

            mm_host_f16(P + "attn_out.weight", d_vo, d_vn, N, n_embd, n_embd);
            k::add_inplace_f32(d_vx, d_vn, (size_t)N * n_embd, s);

            // SwiGLU FFN (reuse d_vq as gate [N, 6144], d_S_f32 as up [N, 6144])
            upload_norm(P + "ln2.weight");
            k::rmsnorm_f32(d_vx, d_vnorm, d_vn, N, n_embd, rms_eps, s);

            float* d_vgate = d_vq;      // has 4 * N * 2048 = N * 8192 floats free!
            float* d_vup   = eng.d_work1;
            mm_host_f16(P + "ffn_gate.weight", d_vn, d_vgate, N, n_ff, n_embd);
            mm_host_f16(P + "ffn_up.weight",   d_vn, d_vup,   N, n_ff, n_embd);
            k::pixtral_swiglu(d_vgate, d_vup, d_vgate, (size_t)N * n_ff, s);
            mm_host_f16(P + "ffn_down.weight", d_vgate, d_vn, N, n_embd, n_ff);
            k::add_inplace_f32(d_vx, d_vn, (size_t)N * n_embd, s);
        }

        // 3. Patch Merger (2x2) + LlavaMultiModalProjector (GELU)
        upload_norm("mm.input_norm.weight");
        k::rmsnorm_f32(d_vx, d_vnorm, d_vn, N, n_embd, rms_eps, s);

        const int py_m = nh / merge_size;
        const int px_m = nw / merge_size;
        const int N_m  = py_m * px_m;

        float* d_merged = eng.d_work1; // [N_m, 8192]
        k::pixtral_patch_merge_2x2(d_vn, d_merged, nh, nw, n_embd, s);
        mm_host_f16("mm.patch_merger.weight", d_merged, d_vx, N_m, n_embd, n_embd * 4);
        mm_host_f16("mm.1.weight", d_vx, d_merged, N_m, proj_dim, n_embd);
        k::pixtral_gelu_inplace(d_merged, (size_t)N_m * proj_dim, s);
        mm_host_f16("mm.2.weight", d_merged, d_vx, N_m, proj_dim, proj_dim);

        std::vector<float> h_merged((size_t)N_m * proj_dim);
        (void)hipMemcpyAsync(h_merged.data(), d_vx, h_merged.size() * sizeof(float), hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);

        // 4. Interleave [IMG_BREAK] after every merged row except the last row
        const auto& ti_brk = gguf.req("v.token_embd.img_break");
        const float* img_brk = (const float*)ti_brk.data;
        out.n_tokens = N_m + py_m - 1;
        out.embd.resize((size_t)out.n_tokens * proj_dim);
        int dst_idx = 0;
        for (int r = 0; r < py_m; ++r) {
            memcpy(out.embd.data() + (size_t)dst_idx * proj_dim,
                   h_merged.data() + (size_t)(r * px_m) * proj_dim,
                   (size_t)px_m * proj_dim * sizeof(float));
            dst_idx += px_m;
            if (r + 1 < py_m) {
                memcpy(out.embd.data() + (size_t)dst_idx * proj_dim,
                       img_brk, (size_t)proj_dim * sizeof(float));
                dst_idx += 1;
            }
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "strata-nano: vision encoded %dx%d -> %dx%d (%d raw -> %d img tokens) in %.2fs\n",
                src_w, src_h, dst_w, dst_h, N, out.n_tokens, dt);
        return true;
    }
};

} // namespace strata::nano
