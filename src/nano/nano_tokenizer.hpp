#pragma once
// strata-nano: Fast GPT-2 byte-level BPE tokenizer for Mistral 5 Nano (Tekken-262k / tekken-num3).

#include "nano_gguf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nano {

class NanoTokenizer {
public:
    static constexpr int32_t TOK_UNK         = 0;
    static constexpr int32_t TOK_BOS         = 1;
    static constexpr int32_t TOK_EOS         = 2;
    static constexpr int32_t TOK_INST        = 3;
    static constexpr int32_t TOK_INST_END    = 4;
    static constexpr int32_t TOK_TOOLS       = 5;
    static constexpr int32_t TOK_TOOLS_END   = 6;
    static constexpr int32_t TOK_TRES        = 7;
    static constexpr int32_t TOK_TRES_END    = 8;
    static constexpr int32_t TOK_TCALLS      = 9;
    static constexpr int32_t TOK_IMG         = 10;
    static constexpr int32_t TOK_IMG_BREAK   = 12;
    static constexpr int32_t TOK_IMG_END     = 13;
    static constexpr int32_t TOK_SYS         = 17;
    static constexpr int32_t TOK_SYS_END     = 18;
    static constexpr int32_t TOK_TCONTENT    = 19;
    static constexpr int32_t TOK_ARGS        = 32;
    static constexpr int32_t TOK_CALL_ID     = 33;
    static constexpr int32_t TOK_THINK       = 34;
    static constexpr int32_t TOK_THINK_END   = 35;
    static constexpr int32_t TOK_SETTINGS    = 36;
    static constexpr int32_t TOK_SETTINGS_END = 37;

    std::vector<std::string> id_to_piece;
    std::vector<std::string> id_to_bytes; // decoded raw bytes per token (empty for control tokens)
    std::vector<bool>        is_special;
    std::unordered_map<std::string, int32_t> piece_to_id;
    std::unordered_map<std::string, int32_t> special_to_id;
    std::vector<std::pair<std::string, int32_t>> specials_sorted; // longest first
    std::unordered_map<uint64_t, int32_t> merge_rank; // (left_id << 32) | right_id -> rank

    std::string byte_to_utf8[256];
    int32_t     byte_to_tok[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    void init(const GGUFFile& gguf) {
        build_byte_tables();
        size_t n = gguf.vocab.size();
        id_to_piece = gguf.vocab;
        id_to_bytes.resize(n);
        is_special.assign(n, false);
        piece_to_id.reserve(n * 2);

        for (size_t i = 0; i < n; ++i) {
            const std::string& p = id_to_piece[i];
            piece_to_id[p] = (int32_t)i;
            bool ctrl = (i < gguf.token_type.size() && gguf.token_type[i] == 3) || (i < 1000 && !p.empty() && (p[0] == '[' || p[0] == '<'));
            if (ctrl) {
                is_special[i] = true;
                special_to_id[p] = (int32_t)i;
                id_to_bytes[i].clear();
            } else {
                id_to_bytes[i] = decode_gpt2_piece(p);
            }
        }
        // Only register known active control tokens for text-splitting (faster than 1000 <SPECIAL_xxx>)
        specials_sorted.clear();
        for (const auto& kv : special_to_id) {
            if (kv.first.rfind("<SPECIAL_", 0) == 0) continue;
            specials_sorted.push_back(kv);
        }
        std::sort(specials_sorted.begin(), specials_sorted.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        for (int b = 0; b < 256; ++b) {
            auto it = piece_to_id.find(byte_to_utf8[b]);
            byte_to_tok[b] = (it != piece_to_id.end()) ? it->second : TOK_UNK;
        }

        merge_rank.reserve(gguf.merges.size() * 2);
        for (size_t r = 0; r < gguf.merges.size(); ++r) {
            const std::string& m = gguf.merges[r];
            size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            auto it_l = piece_to_id.find(m.substr(0, sp));
            auto it_r = piece_to_id.find(m.substr(sp + 1));
            if (it_l != piece_to_id.end() && it_r != piece_to_id.end()) {
                uint64_t key = ((uint64_t)(uint32_t)it_l->second << 32) | (uint32_t)it_r->second;
                merge_rank.emplace(key, (int32_t)r);
            }
        }
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= id_to_bytes.size()) return "";
        return id_to_bytes[id];
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (add_bos) out.push_back(TOK_BOS);
        if (text.empty()) return out;

        size_t pos = 0;
        while (pos < text.size()) {
            if (parse_special) {
                int32_t sp_id = -1;
                size_t sp_len = 0;
                // Quick check: special tokens start with '[' or '<'
                char c = text[pos];
                if (c == '[' || c == '<') {
                    for (const auto& kv : specials_sorted) {
                        if (pos + kv.first.size() <= text.size() &&
                            memcmp(text.data() + pos, kv.first.data(), kv.first.size()) == 0) {
                            sp_id = kv.second;
                            sp_len = kv.first.size();
                            break;
                        }
                    }
                }
                if (sp_id >= 0) {
                    out.push_back(sp_id);
                    pos += sp_len;
                    continue;
                }
            }

            // Scan until next potential special token
            size_t seg_end = pos + 1;
            if (parse_special) {
                while (seg_end < text.size() && text[seg_end] != '[' && text[seg_end] != '<') seg_end++;
            } else {
                seg_end = text.size();
            }
            encode_segment(text.data() + pos, seg_end - pos, out);
            pos = seg_end;
        }
        return out;
    }

private:
    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) { s.push_back((char)cp); }
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void build_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_to_utf8[b] = cp_to_utf8(cp);
            cp_to_byte[cp] = (uint8_t)b;
        }
    }

    std::string decode_gpt2_piece(const std::string& piece) const {
        std::string out;
        out.reserve(piece.size());
        size_t i = 0;
        while (i < piece.size()) {
            uint8_t c = (uint8_t)piece[i];
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0x80) == 0) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < piece.size()) {
                cp = ((uint32_t)(c & 0x1F) << 6) | ((uint8_t)piece[i+1] & 0x3F); len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < piece.size()) {
                cp = ((uint32_t)(c & 0x0F) << 12) | (((uint8_t)piece[i+1] & 0x3F) << 6) | ((uint8_t)piece[i+2] & 0x3F); len = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < piece.size()) {
                cp = ((uint32_t)(c & 0x07) << 18) | (((uint8_t)piece[i+1] & 0x3F) << 12) | (((uint8_t)piece[i+2] & 0x3F) << 6) | ((uint8_t)piece[i+3] & 0x3F); len = 4;
            }
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) out.push_back((char)it->second);
            else out.append(piece, i, len);
            i += len;
        }
        return out;
    }

    static bool is_upper_ascii(unsigned char c) { return c >= 'A' && c <= 'Z'; }
    static bool is_lower_ascii(unsigned char c) { return c >= 'a' && c <= 'z'; }
    static bool is_letter_byte(unsigned char c) { return is_upper_ascii(c) || is_lower_ascii(c) || c >= 0x80; }
    static bool is_digit_ascii(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool is_space_ascii(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; }
    static bool is_nl(unsigned char c)          { return c == '\r' || c == '\n'; }

    // Exact LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 pre-tokenizer:
    // 1. [^\r\n\p{L}\p{N}]?[\p{Lu}]*[\p{Ll}\p{Lo}]+
    // 2. [^\r\n\p{L}\p{N}]?[\p{Lu}]+[\p{Ll}\p{Lo}]*
    // 3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))  (right-aligned 3-digit groups)
    // 4. ' '?[^\s\p{L}\p{N}]+[\r\n/]*
    // 5. \s*[\r\n]+
    // 6. \s+(?!\S)
    // 7. \s+
    void encode_segment(const char* data, size_t len, std::vector<int32_t>& out) const {
        auto u = [&](size_t idx) -> unsigned char { return (unsigned char)data[idx]; };
        size_t i = 0;
        while (i < len) {
            size_t start = i;
            unsigned char c = u(i);

            // Alt 1 & 2: optional [^\r\n\p{L}\p{N}] followed by letters
            // Check if c can start Alt 1 or Alt 2
            auto match_word = [&](size_t pos) -> size_t {
                size_t p = pos;
                if (p < len && !is_nl(u(p)) && !is_letter_byte(u(p)) && !is_digit_ascii(u(p))) {
                    // Optional prefix char; only consume if followed by a letter!
                    if (p + 1 < len && is_letter_byte(u(p + 1))) {
                        p++;
                    } else {
                        return pos;
                    }
                }
                if (p >= len || !is_letter_byte(u(p))) return pos;

                // Match Alt 1: [A-Z]*[a-z\x80-\xff]+  vs  Alt 2: [A-Z]+[a-z\x80-\xff]*
                size_t u_end = p;
                while (u_end < len && is_upper_ascii(u(u_end))) u_end++;
                size_t l_end = u_end;
                while (l_end < len && (is_lower_ascii(u(l_end)) || u(l_end) >= 0x80)) l_end++;
                // Alt 1 succeeds if l_end > u_end; Alt 2 succeeds if u_end > p
                if (l_end > u_end || u_end > p) return l_end;
                return pos;
            };

            size_t w_end = match_word(i);
            if (w_end > i) {
                bpe_word(data + start, w_end - start, out);
                i = w_end;
                continue;
            }

            // Alt 3: right-aligned 3-digit groups: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
            if (is_digit_ascii(c)) {
                size_t d_end = i;
                while (d_end < len && is_digit_ascii(u(d_end))) d_end++;
                size_t rem = d_end - i;
                size_t take = rem % 3;
                if (take == 0) take = 3;
                bpe_word(data + start, take, out);
                i += take;
                continue;
            }

            // Alt 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
            {
                size_t p = i;
                if (p < len && u(p) == ' ' && p + 1 < len &&
                    !is_space_ascii(u(p + 1)) && !is_letter_byte(u(p + 1)) && !is_digit_ascii(u(p + 1))) {
                    p++;
                }
                size_t p0 = p;
                while (p < len && !is_space_ascii(u(p)) && !is_letter_byte(u(p)) && !is_digit_ascii(u(p))) p++;
                if (p > p0) {
                    while (p < len && (is_nl(u(p)) || u(p) == '/')) p++;
                    bpe_word(data + start, p - start, out);
                    i = p;
                    continue;
                }
            }

            // Alt 5: \s*[\r\n]+
            if (is_space_ascii(c)) {
                size_t p = i;
                size_t last_nl = 0;
                bool has_nl = false;
                while (p < len && is_space_ascii(u(p))) {
                    if (is_nl(u(p))) { has_nl = true; last_nl = p + 1; }
                    p++;
                }
                if (has_nl) {
                    bpe_word(data + start, last_nl - start, out);
                    i = last_nl;
                    continue;
                }
                // Alt 6: \s+(?!\S) — leave last space if followed by non-space
                if (p < len && p - start > 1) {
                    bpe_word(data + start, (p - 1) - start, out);
                    i = p - 1;
                    continue;
                }
                // Alt 7: \s+
                bpe_word(data + start, p - start, out);
                i = p;
                continue;
            }

            // Fallback single byte
            bpe_word(data + start, 1, out);
            i++;
        }
    }

    void bpe_word(const char* data, size_t len, std::vector<int32_t>& out) const {
        if (len == 0) return;
        // Fast path: check if entire GPT-2 encoded word is a single vocab token!
        if (len <= 64) {
            std::string enc;
            enc.reserve(len * 2);
            for (size_t k = 0; k < len; ++k) enc += byte_to_utf8[(uint8_t)data[k]];
            auto it = piece_to_id.find(enc);
            if (it != piece_to_id.end()) {
                out.push_back(it->second);
                return;
            }
        }

        // Initialize symbol list from individual bytes
        std::vector<int32_t> syms(len);
        for (size_t k = 0; k < len; ++k) syms[k] = byte_to_tok[(uint8_t)data[k]];

        while (syms.size() >= 2) {
            int32_t best_rank = INT32_MAX;
            size_t  best_idx  = 0;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                uint64_t key = ((uint64_t)(uint32_t)syms[k] << 32) | (uint32_t)syms[k + 1];
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = k;
                }
            }
            if (best_rank == INT32_MAX) break;
            // Merge syms[best_idx] + syms[best_idx + 1]
            std::string merged = id_to_piece[syms[best_idx]] + id_to_piece[syms[best_idx + 1]];
            auto it = piece_to_id.find(merged);
            if (it == piece_to_id.end()) break;
            syms[best_idx] = it->second;
            syms.erase(syms.begin() + best_idx + 1);
        }
        for (int32_t id : syms) out.push_back(id);
    }
};

} // namespace strata::nano
