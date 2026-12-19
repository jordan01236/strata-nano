# strata-nano

High-throughput custom HIP inference engine for **Mistral 5 Nano (`nemochonk` / `mistral5` 95B-A7B)** on AMD RDNA3 & RDNA4 GPUs — built as an isolated fork on top of Strata's `ds4_iq` dp4a quantized GEMV kernels and `strata_kernels_cpu` AVX-512/AVX2 primitives.

Includes a self-contained **OpenAI-compatible HTTP/SSE server** (`/v1/chat/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, `/props`), bit-exact **`tekken-num3` BPE tokenizer**, Mistral v15 chat template (`reasoning_effort` + tool calls), official sampling (`temp=1.0, top_p=1.0, min_p=0.005, top_k=0`), `thinking_budget_tokens` control, **Lightning Indexer top-2048 sparse attention** up to 262K context, and **dual-snapshot multi-turn prefix caching**.

---

## Performance: `llama.cpp` HIP (`nemochonk`) vs `strata-nano`

All measurements use **Mistral 5 Nano `IQ3_XXS`** (`37.3 GiB` GGUF) at full **`262,144` context** unless noted:

| Hardware | Metric | `llama.cpp` HIP (`nemochonk`) | **`strata-nano`** | Speedup |
|---|---|---|---|---|
| **RX 9070 XT** (16 GiB, `gfx1201`) + Ryzen 7 9800X3D (DDR5, AVX-512) | 9.7k Prefill (`-b 10240`) | 829.5 – 868.7 tok/s | **2,377.3 tok/s** (4.07 s) | **~2.8× faster** |
| | 11.8k Live HTTP Prefill (`-c 262k -b 8192`, Lightning Indexer) | ~850 tok/s | **1,938.6 tok/s** (6.08 s) | **~2.3× faster** |
| | Decode (live coding @ 262k / warm 9.7k) | 37.3 tok/s | **44.2 tok/s** (coding) / **50.3 tok/s** (warm) | **+18% to +35%** |
| | Multi-turn Turn 2 TTFT (prefix cache) | — | **329 ms** (1,037 cached tok) | Instant |
| | Cold model load | ~8–10 s | **1.67 s** (2,324 GPU MoE slots / 5.34 GiB) | **~5× faster** |
| **RX 7900 XT** (20 GiB, `gfx1100`) + Ryzen 7 5700X (DDR4) | 9.7k Prefill (`-b 10240`) | 982.5 – 991.4 tok/s | **2,078.0 tok/s** (4.65 s) | **~2.1× faster** |
| | 11.8k Live HTTP Prefill (`-c 262k -b 8192`, Lightning Indexer) | ~985 tok/s | **1,805.7 tok/s** (6.53 s) | **~1.8× faster** |
| | Decode (live coding @ 262k / warm 9.7k) | 42.1 tok/s | **46.7 tok/s** (coding) / **55.4 tok/s** (warm) | **+11% to +32%** |
| | Multi-turn Turn 2 TTFT (prefix cache) | — | **299 ms** (700 cached tok) | Instant |
| | Warm model load | ~10 s | **3.39 s** (4,064 GPU MoE slots / 9.33 GiB) | **~3× faster** |

### Quality Verification (HumanEval 164-Problem Python Eval, Low Effort, `BUDGET=6144`)
- Verified against `llama.cpp` HIP (`IQ3_XXS`) with exact `tekken-num3` tokenization and soft-`tanh` `relu_sqr_clamp` (`16.0 * tanh(x / 16.0)` before squaring):
  - **163 / 164 (`99.4%`)** projected pass rate after fixing the pre-tokenizer and soft-`tanh` clamp (the only remaining fail is `HumanEval/145`, whose docstring contradicts its hidden test suite).
  - Sustained **`45.3 tok/s`** median decode across all 164 problems; only 3 / 164 (`1.8%`) hit the 6,144 Low thinking cap.

---

## Key Optimizations in `strata-nano`

1. **Zero-copy `mmap` + `hipHostRegister` Expert Streaming:** Pins the full `37.3 GiB` GGUF in place in ~1.7s for full-speed async PCIe DMA on `s_copy` overlapped with compute on `s_comp`.
2. **Batched `ds4_iq::mv` dp4a Decode:** Evaluates all GPU-cached `IQ3_XXS` experts directly from quantized blocks using int8 `dp4a` without FP16 dequantization, overlapped with shared-expert compute.
3. **Concurrent AVX-512 / AVX2 CPU MoE Lane (`--cpu-misses`):** On fast DDR5 / AVX-512 CPUs (e.g. 9800X3D), evaluates GPU cache misses on 8 persistent CPU threads concurrently while the GPU executes the shared expert and cached routed experts, with frequency-filtered (`seen >= 2`) background cache promotion.
4. **RDNA3 (`gfx11*`) `HH_SH` WMMA Fast Path:** Auto-detects `gfx11*` GPUs where `hipBLASLt` ships `TensileLibrary_HH_SH` (FP16 output, FP32 accumulation) instead of `HH_SS`, boosting RX 7900 XT prefill from 848 → **2,078 tok/s**.
5. **Fused Register-Resident Householder-3 GDP SSM:** Keeps all 128 state dimensions per `(head, v)` row in warp registers across the entire prompt chunk.
6. **Exact Lightning Indexer Top-2048 Sparse Attention:** 2-pass 11-bit LDS radix top-2048 selection + Split-K FlashDecoding (`T=1`) and $O(T \cdot 2048)$ LDS-tiled sparse prefill for >2K–262K context.
7. **Dual-Snapshot Prefix Caching:** Saves both the previous full turn (`snap_turn`, text-prefix matched) and system prompt + tools header (`snap_sys`, ~21 MiB SSM state each) for ~300 ms multi-turn TTFT.

---

## Files Needed to Build `strata-nano`

Everything required is already in this repository:

### Core `strata-nano` Engine (`src/nano/`)
- `src/nano/nano_main.cpp` — Entry point + vendored `cpp-httplib` implementation
- `src/nano/nano_engine.cu` — Forward pass, GPU MoE cache, double-buffered async PCIe streaming, `hipBLAS` MQA/Indexer orchestration, and CLI
- `src/nano/nano_kernels.cuh` / `src/nano/nano_kernels.cu` — HIP/CUDA kernels (Householder-3 GDP SSM, 3-stream Hyper-Connections, `__dp4a` `Q8_0` GEMV, Split-K FlashDecoding, Lightning Indexer radix top-2048, soft-`tanh` `relu_sqr_clamp`)
- `src/nano/nano_gguf.hpp` — Zero-copy GGUF v3 reader for `mistral5` architecture
- `src/nano/nano_cpu_lane.hpp` — Persistent multi-threaded AVX-512/AVX2 CPU MoE miss lane
- `src/nano/nano_tokenizer.hpp` — Exact `tekken-num3` GPT-2 byte-level BPE tokenizer
- `src/nano/nano_sampler.hpp` — Official Mistral 5 Nano sampler (`temp`, `top_p`, `min_p`, `top_k`) + `thinking_budget_tokens`
- `src/nano/nano_server.hpp` — OpenAI-compatible HTTP/SSE server + Mistral v15 chat formatter + dual prefix cache
- `src/nano/vendor/httplib.h`, `src/nano/vendor/httplib.cpp`, `src/nano/vendor/json.hpp` — Header/single-TU HTTP + JSON dependencies

### Reused Strata Primitives (included in this repo)
- `src/dsv41/ds4_iq.cu`, `src/dsv41/ds4_iq.cuh`, `src/dsv41/ds4_iq_hip*.inc` — Low-bit IQ/K-quant GPU `mv` & `f16_rows` kernels
- `src/dsv41/ds4_tq.cu`, `src/dsv41/ds4_gguf.cu`, `src/dsv41/ds4_gg_cpu.cpp` — Quantized block helpers + CPU `ggml-cpu` row dots
- `src/quant/`, `third_party/ggml/`, `include/strata/hip_compat/`, `include/strata/dsv41/hip_extra.h` — CPU quant kernels & HIP/CUDA compatibility layer
- `cmake/strata_gpu_engine.cmake` — Registers the `strata-nano` build target

### External Requirements
- **ROCm 6.3+ / 7.x** (or TheRock ROCm SDK) with `hipcc`, `hipblas`, `rocblas`, and `hipblaslt`
- **CMake 3.24+** and Clang/GCC with C++20
- A **Mistral 5 Nano (`mistral5`) GGUF** (e.g., `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `Q4_K` — routed experts in any IQ/K-quant supported by `ds4_iq`, dense trunk in `Q8_0`/`BF16`)

---

## Building for AMD GPUs (RDNA3 / RDNA4)

### 1. RX 9070 XT (`gfx1201`)
```bash
ROCM_PATH=/opt/rocm   # or path to your TheRock _rocm_sdk_devel directory

cmake -S . -B build-gfx1201 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_BUILD_DSV41=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_BUILD_SPLIT=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DCMAKE_C_COMPILER="$ROCM_PATH/lib/llvm/bin/clang" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++"

cmake --build build-gfx1201 --target strata-nano -j$(nproc)
```

### 2. RX 7900 XT / XTX (`gfx1100`, or cross-compile for Zen 3)
Change `-DCMAKE_HIP_ARCHITECTURES=gfx1100` (and add `-DCMAKE_CXX_FLAGS="-O3 -march=znver3" -DCMAKE_C_FLAGS="-O3 -march=znver3"` if cross-compiling from an AVX-512 host to a Zen 3 host).

> **Tip (Multi-GPU Fat Binary):** Pass `-DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1101;gfx1201"` to produce a single binary that runs across RDNA3 and RDNA4 cards.

---

## Running `strata-nano`

### HTTP Server Mode (OpenAI / DSH Mobile Compatible)
**RX 9070 XT (16 GiB + fast DDR5 AVX-512 CPU):**
```bash
./build-gfx1201/strata-nano \
  -m /path/to/NemoChonk-Nano-IQ3XXS-exps.gguf \
  -c 262144 -b 8192 \
  --cpu-misses --cpu-threads 8 \
  --host 0.0.0.0 --port 8098 --alias nano-iq3
```

**RX 7900 XT (20 GiB, pure GPU + 9.3 GiB MoE cache):**
```bash
ROCBLAS_USE_HIPBLASLT=1 \
./build-gfx1100/strata-nano \
  -m /path/to/NemoChonk-Nano-IQ3XXS-exps.gguf \
  -c 262144 -b 8192 \
  --host 0.0.0.0 --port 8098 --alias nano-iq3
```

### CLI Benchmark Mode
```bash
./build-gfx1201/strata-nano \
  -m /path/to/NemoChonk-Nano-IQ3XXS-exps.gguf \
  -p 9665 -n 128 -c 16384 -b 10240
```
Set `STRATA_NANO_PROFILE=1` for a per-stage millisecond breakdown (`ssm`, `attn`, `dense_ffn`, `moe_route+sh`, `moe_exps`, `lm_head`).

### Example Request
```bash
curl http://127.0.0.1:8098/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nano-iq3",
    "messages": [{"role": "user", "content": "Write a thread-safe LRU cache in Python."}],
    "reasoning_effort": "low",
    "thinking_budget_tokens": 6144,
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "max_tokens": 2048
  }'
```
*(Pass `"thinking_budget_tokens": 0` for instant no-thinking responses.)*

---

## Porting / Suggested Fix for NVIDIA CUDA GPUs

`nano_kernels.cu` and `ds4_iq.cu` **already compile natively under NVCC/CUDA** (they use standard `cuda_runtime.h`, `__dp4a`, and `__shfl_xor_sync`). Only **`src/nano/nano_engine.cu`** calls `hip*` / `hipblas*` APIs directly.

To build on NVIDIA RTX 30/40/50 / Hopper / Blackwell GPUs:

### 1. Add a ~20-line CUDA/HIP portability header block at the top of `src/nano/nano_engine.cu`
Replace lines 12–33 of `src/nano/nano_engine.cu` with:
```cpp
#if defined(STRATA_ENABLE_HIP) || defined(__HIP_PLATFORM_AMD__)
  #include <hip/hip_runtime.h>
  #include <hipblas/hipblas.h>
  #define NANO_R_16F HIP_R_16F
  #define NANO_R_32F HIP_R_32F
  #define NANO_COMPUTE_32F HIPBLAS_COMPUTE_32F
  #define NANO_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#else
  #include <cuda_runtime.h>
  #include <cublas_v2.h>
  using hipError_t            = cudaError_t;
  using hipStream_t           = cudaStream_t;
  using hipEvent_t            = cudaEvent_t;
  using hipDeviceProp_t       = cudaDeviceProp;
  using hipblasHandle_t       = cublasHandle_t;
  using hipblasStatus_t       = cublasStatus_t;
  constexpr auto hipSuccess               = cudaSuccess;
  constexpr auto HIPBLAS_STATUS_SUCCESS   = CUBLAS_STATUS_SUCCESS;
  constexpr auto HIPBLAS_OP_N             = CUBLAS_OP_N;
  constexpr auto HIPBLAS_OP_T             = CUBLAS_OP_T;
  constexpr auto hipMemcpyHostToDevice    = cudaMemcpyHostToDevice;
  constexpr auto hipMemcpyDeviceToHost    = cudaMemcpyDeviceToHost;
  constexpr auto hipEventDisableTiming    = cudaEventDisableTiming;
  constexpr auto hipHostRegisterPortable  = cudaHostRegisterPortable;
  constexpr auto hipHostRegisterReadOnly  = cudaHostRegisterReadOnly;
  #define hipGetErrorString     cudaGetErrorString
  #define hipGetLastError       cudaGetLastError
  #define hipMalloc             cudaMalloc
  #define hipFree               cudaFree
  #define hipHostMalloc         cudaMallocHost
  #define hipHostRegister       cudaHostRegister
  #define hipHostUnregister     cudaHostUnregister
  #define hipMemcpy             cudaMemcpy
  #define hipMemcpyAsync        cudaMemcpyAsync
  #define hipMemsetAsync        cudaMemsetAsync
  #define hipMemGetInfo         cudaMemGetInfo
  #define hipStreamCreate       cudaStreamCreate
  #define hipStreamDestroy      cudaStreamDestroy
  #define hipStreamSynchronize  cudaStreamSynchronize
  #define hipStreamWaitEvent    cudaStreamWaitEvent
  #define hipEventCreateWithFlags cudaEventCreateWithFlags
  #define hipEventRecord        cudaEventRecord
  #define hipEventSynchronize   cudaEventSynchronize
  #define hipGetDeviceProperties cudaGetDeviceProperties
  #define hipblasCreate         cublasCreate
  #define hipblasDestroy        cublasDestroy
  #define hipblasSetStream      cublasSetStream
  #define hipblasGemmEx         cublasGemmEx
  #define NANO_R_16F            CUDA_R_16F
  #define NANO_R_32F            CUDA_R_32F
  #define NANO_COMPUTE_32F      CUBLAS_COMPUTE_32F
  #define NANO_GEMM_DEFAULT     CUBLAS_GEMM_DEFAULT_TENSOR_OP
#endif
```
And guard the `gcnArchName` check in `NanoEngine::load` with `#if defined(STRATA_ENABLE_HIP)` (NVIDIA GPUs always support `CUDA_R_32F` output on Tensor Cores via `CUBLAS_GEMM_DEFAULT_TENSOR_OP`, so `use_f16_gemm_out` stays `false`).

### 2. In `src/nano/nano_kernels.cu`
Guard the two HIP fp16 headers on lines 6–7:
```cpp
#if defined(__HIP_PLATFORM_AMD__)
  #include <hip/hip_fp16.h>
  #include <hip/hip_bfloat16.h>
#else
  #include <cuda_fp16.h>
  #include <cuda_bf16.h>
#endif
```

### 3. Build with CUDA
```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_ENABLE_HIP=OFF \
  -DSTRATA_BUILD_DSV41=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_BUILD_SPLIT=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;90;120"

cmake --build build-cuda --target strata-nano -j$(nproc)
```

---

## License & Credits
- Built on top of **Strata** (`LICENSE`) and **Project Maya** (`third_party/project-maya/NOTICE.md`, MIT) `ds4_iq` / `ds4_gg_cpu` quantized kernels.
- HTTP/JSON server uses vendored `cpp-httplib` (MIT) and `nlohmann/json` (MIT).
