#pragma once
// strata-nano: zero-copy mmap + hipHostRegister GGUF v3 loader for Mistral 5 Nano (mistral5 / nemochonk).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace strata::nano {

// ggml_type ids
constexpr int GGML_T_F32     = 0;
constexpr int GGML_T_F16     = 1;
constexpr int GGML_T_Q8_0    = 8;
constexpr int GGML_T_IQ2_XS  = 17;
constexpr int GGML_T_IQ3_XXS = 18;
constexpr int GGML_T_IQ3_S   = 21;
constexpr int GGML_T_IQ2_S   = 22;
constexpr int GGML_T_BF16    = 30;

inline size_t ggml_type_block_size(int t) {
    switch (t) {
        case GGML_T_F32:     return 1;
        case GGML_T_F16:     return 1;
        case GGML_T_BF16:    return 1;
        case GGML_T_Q8_0:    return 32;
        case GGML_T_IQ2_XS:  return 256;
        case GGML_T_IQ3_XXS: return 256;
        case GGML_T_IQ3_S:   return 256;
        case GGML_T_IQ2_S:   return 256;
        default:             return 0;
    }
}

inline size_t ggml_type_byte_size(int t) {
    switch (t) {
        case GGML_T_F32:     return 4;
        case GGML_T_F16:     return 2;
        case GGML_T_BF16:    return 2;
        case GGML_T_Q8_0:    return 34;
        case GGML_T_IQ2_XS:  return 74;
        case GGML_T_IQ3_XXS: return 98;
        case GGML_T_IQ3_S:   return 110;
        case GGML_T_IQ2_S:   return 82;
        default:             return 0;
    }
}

struct TensorInfo {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    ne[4]  = {1, 1, 1, 1};
    int         type   = 0;
    uint64_t    offset = 0; // relative to tensor data base
    const uint8_t* data = nullptr;
    size_t      nbytes = 0;
};

struct NanoHParams {
    int   n_layer             = 40;
    int   n_embd              = 3072;
    int   n_vocab             = 262144;
    int   n_head              = 16;
    int   head_dim            = 256;
    int   ssm_d_conv          = 4;
    int   ssm_d_inner         = 1536;
    int   ssm_d_state         = 128;
    int   ssm_n_group         = 24;
    int   ssm_r               = 3;
    int   n_stream            = 3;
    float max_forget          = 0.1f;
    float relu_sqr_clamp      = 16.0f;
    float rms_eps             = 1e-5f;
    float ln_eps              = 1e-6f;
    int   indexer_n_head      = 4;
    int   indexer_head_size   = 128;
    int   indexer_top_k       = 2048;
    int   n_expert            = 512;
    int   n_expert_used       = 10;
    int   moe_latent          = 768;
    int   shexp_ff            = 4096;
    float expert_weights_scale = 3.16f;
    bool  expert_weights_norm  = true;
    int   bos_id              = 1;
    int   eos_id              = 2;

    std::vector<int> head_count_kv;
    std::vector<int> feed_forward_length;
    std::vector<int> expert_ff_length;
};

class GGUFFile {
public:
    NanoHParams hp;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::string> vocab;
    std::vector<std::string> merges;
    std::vector<int32_t>     token_type;
    const uint8_t* base = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;

    ~GGUFFile() { close_file(); }

    void close_file() {
        if (base && base != MAP_FAILED) {
            munmap((void*)base, file_size);
            base = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0) return false;
        file_size = (size_t)st.st_size;
        void* p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) return false;
        base = (const uint8_t*)p;

        size_t pos = 0;
        auto read_u32 = [&]() -> uint32_t { uint32_t v; memcpy(&v, base + pos, 4); pos += 4; return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v; memcpy(&v, base + pos, 8); pos += 8; return v; };
        auto read_i32 = [&]() -> int32_t  { int32_t v;  memcpy(&v, base + pos, 4); pos += 4; return v; };
        auto read_f32 = [&]() -> float    { float v;    memcpy(&v, base + pos, 4); pos += 4; return v; };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_u64();
            std::string s((const char*)(base + pos), (size_t)len);
            pos += (size_t)len;
            return s;
        };

        if (memcmp(base, "GGUF", 4) != 0) return false;
        pos = 4;
        uint32_t version = read_u32();
        if (version < 2 || version > 3) return false;
        uint64_t n_tensors = read_u64();
        uint64_t n_kv      = read_u64();

        auto skip_val = [&](uint32_t vt, auto& self) -> void {
            switch (vt) {
                case 0: case 1: case 7: pos += 1; break;
                case 2: case 3: pos += 2; break;
                case 4: case 5: case 6: pos += 4; break;
                case 10: case 11: case 12: pos += 8; break;
                case 8: { uint64_t len = read_u64(); pos += (size_t)len; break; }
                case 9: {
                    uint32_t et = read_u32();
                    uint64_t n  = read_u64();
                    for (uint64_t i = 0; i < n; ++i) self(et, self);
                    break;
                }
                default: throw std::runtime_error("unknown gguf kv type");
            }
        };

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = read_u32();
            if (k == "general.alignment" && vt == 4) { alignment = read_u32(); continue; }
            if (k == "mistral5.block_count" && vt == 4) { hp.n_layer = (int)read_u32(); continue; }
            if (k == "mistral5.embedding_length" && vt == 4) { hp.n_embd = (int)read_u32(); continue; }
            if (k == "mistral5.vocab_size" && vt == 4) { hp.n_vocab = (int)read_u32(); continue; }
            if (k == "mistral5.attention.head_count" && vt == 4) { hp.n_head = (int)read_u32(); continue; }
            if (k == "mistral5.attention.key_length" && vt == 4) { hp.head_dim = (int)read_u32(); continue; }
            if (k == "mistral5.attention.layer_norm_rms_epsilon" && vt == 6) { hp.rms_eps = read_f32(); continue; }
            if (k == "mistral5.attention.layer_norm_epsilon" && vt == 6) { hp.ln_eps = read_f32(); continue; }
            if (k == "mistral5.ssm.conv_kernel" && vt == 4) { hp.ssm_d_conv = (int)read_u32(); continue; }
            if (k == "mistral5.ssm.inner_size" && vt == 4) { hp.ssm_d_inner = (int)read_u32(); continue; }
            if (k == "mistral5.ssm.state_size" && vt == 4) { hp.ssm_d_state = (int)read_u32(); continue; }
            if (k == "mistral5.ssm.group_count" && vt == 4) { hp.ssm_n_group = (int)read_u32(); continue; }
            if (k == "mistral5.gdp.householder_count" && vt == 4) { hp.ssm_r = (int)read_u32(); continue; }
            if (k == "mistral5.wide_residual.stream_count" && vt == 4) { hp.n_stream = (int)read_u32(); continue; }
            if (k == "mistral5.wide_residual.max_forget" && vt == 6) { hp.max_forget = read_f32(); continue; }
            if (k == "mistral5.activation.relu_sqr_clamp" && vt == 6) { hp.relu_sqr_clamp = read_f32(); continue; }
            if (k == "mistral5.attention.indexer.head_count" && vt == 4) { hp.indexer_n_head = (int)read_u32(); continue; }
            if (k == "mistral5.attention.indexer.key_length" && vt == 4) { hp.indexer_head_size = (int)read_u32(); continue; }
            if (k == "mistral5.attention.indexer.top_k" && vt == 4) { hp.indexer_top_k = (int)read_u32(); continue; }
            if (k == "mistral5.expert_count" && vt == 4) { hp.n_expert = (int)read_u32(); continue; }
            if (k == "mistral5.expert_used_count" && vt == 4) { hp.n_expert_used = (int)read_u32(); continue; }
            if (k == "mistral5.expert_latent_length" && vt == 4) { hp.moe_latent = (int)read_u32(); continue; }
            if (k == "mistral5.expert_shared_feed_forward_length" && vt == 4) { hp.shexp_ff = (int)read_u32(); continue; }
            if (k == "mistral5.expert_weights_scale" && vt == 6) { hp.expert_weights_scale = read_f32(); continue; }
            if (k == "tokenizer.ggml.bos_token_id" && vt == 4) { hp.bos_id = (int)read_u32(); continue; }
            if (k == "tokenizer.ggml.eos_token_id" && vt == 4) { hp.eos_id = (int)read_u32(); continue; }
            if ((k == "mistral5.attention.head_count_kv" || k == "mistral5.feed_forward_length" || k == "mistral5.expert_feed_forward_length") && vt == 9) {
                uint32_t et = read_u32();
                uint64_t n  = read_u64();
                std::vector<int> arr(n);
                for (uint64_t j = 0; j < n; ++j) arr[j] = (et == 4) ? (int)read_u32() : read_i32();
                if (k == "mistral5.attention.head_count_kv") hp.head_count_kv = std::move(arr);
                else if (k == "mistral5.feed_forward_length") hp.feed_forward_length = std::move(arr);
                else hp.expert_ff_length = std::move(arr);
                continue;
            }
            if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = read_u32();
                uint64_t n  = read_u64();
                if (et == 8) {
                    vocab.resize((size_t)n);
                    for (uint64_t j = 0; j < n; ++j) vocab[j] = read_str();
                    continue;
                }
            }
            if (k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = read_u32();
                uint64_t n  = read_u64();
                if (et == 8) {
                    merges.resize((size_t)n);
                    for (uint64_t j = 0; j < n; ++j) merges[j] = read_str();
                    continue;
                }
            }
            if (k == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = read_u32();
                uint64_t n  = read_u64();
                if (et == 4 || et == 5) {
                    token_type.resize((size_t)n);
                    for (uint64_t j = 0; j < n; ++j) token_type[j] = (et == 4) ? (int32_t)read_u32() : read_i32();
                    continue;
                }
            }
            skip_val(vt, skip_val);
        }

        std::vector<TensorInfo> list;
        list.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_u32();
            for (uint32_t d = 0; d < ti.n_dims; ++d) ti.ne[d] = read_u64();
            ti.type = (int)read_u32();
            ti.offset = read_u64();
            uint64_t nelem = ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3];
            size_t bs = ggml_type_block_size(ti.type);
            size_t bb = ggml_type_byte_size(ti.type);
            ti.nbytes = (bs > 0) ? (size_t)((nelem / bs) * bb) : 0;
            list.push_back(std::move(ti));
        }

        data_offset = (pos + alignment - 1) & ~(alignment - 1);
        for (auto& ti : list) {
            ti.data = base + data_offset + ti.offset;
            tensors.emplace(ti.name, std::move(ti));
        }
        return true;
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const TensorInfo& req(const std::string& name) const {
        const TensorInfo* t = find(name);
        if (!t) throw std::runtime_error("missing tensor: " + name);
        return *t;
    }

private:
    int fd = -1;
};

} // namespace strata::nano
