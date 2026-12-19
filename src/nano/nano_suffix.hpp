#pragma once
// strata-nano: Prompt-lookup / suffix speculative drafter (adapted from anaelith/Basalt SuffixDrafter, MIT).
// Indexes the active conversation's token history with dual trigram + 8-gram open-addressing tables
// and proposes up to max_k continuation tokens whenever the current tail matches an earlier span.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::nano {

class SuffixDrafter {
public:
    static constexpr int    WAYS       = 4;
    static constexpr int    LONG_ORDER = 8;
    static constexpr size_t kFirstCap  = 16384;
    static constexpr uint32_t kLongBit = 0x80000000u;

    struct Slot {
        uint64_t key = 0;
        uint32_t pos[WAYS] = {};
        uint8_t  n = 0;
    };

    explicit SuffixDrafter(int min_match = 4, int max_match = 32, size_t capacity_tokens = 262144)
        : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
        max_cap_ = kFirstCap;
        while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;
        size_t cap = std::min(max_cap_, kFirstCap);
        table_.assign(cap, Slot{});
        long_.assign(cap, Slot{});
        mask_ = cap - 1;
    }

    void reset() {
        hist_.clear();
        for (const uint32_t d : dirty_) {
            (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};
        }
        dirty_.clear();
        used_[0] = used_[1] = 0;
        last_match_ = 0;
        cooldown_ = 0;
    }

    bool is_prefix_of(const int32_t* tokens, size_t n) const {
        const size_t h = hist_.size();
        return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
    }

    void sync(const int32_t* tokens, size_t n) {
        if (!is_prefix_of(tokens, n)) reset();
        last_match_ = 0;
        cooldown_ = 0;
        const size_t h = hist_.size();
        if (n > h) append(tokens + h, n - h);
    }

    void append(int32_t tok) { append(&tok, 1); }

    void append(const int32_t* tokens, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            hist_.push_back(tokens[i]);
            const size_t end = hist_.size() - 1;
            if (end < 2) continue;
            if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();
            push(find_slot(table_, key_at(end), true), end);
            if (end >= (size_t)LONG_ORDER - 1) {
                push(find_slot(long_, long_key_at(end), true), end);
            }
        }
    }

    // Propose up to max_k continuation tokens after the current history tail.
    int propose(int max_k, int32_t* out) {
        last_match_ = 0;
        if (cooldown_ > 0) {
            --cooldown_;
            return 0;
        }
        const size_t n = hist_.size();
        if (n < (size_t)min_match_ + 1 || max_k <= 0) return 0;
        const size_t cur = n - 1;

        const Slot* slots[2] = {
            n >= (size_t)LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
            find_slot(table_, key_at(cur), false)
        };
        size_t best_end = 0;
        int best_len = 0;
        for (const Slot* s : slots) {
            if (!s) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= cur) continue;
                int len = 0;
                while (len < max_match_ && len <= (int)p && hist_[p - (size_t)len] == hist_[cur - (size_t)len]) {
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if (best_len < min_match_) return 0;
        last_match_ = best_len;
        int k = 0;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) {
            out[k++] = hist_[q];
        }
        return k;
    }

    void on_verify_result(int accepted) {
        if (accepted == 0) {
            cooldown_ = 2; // Avoid thrashing on spurious short matches in novel prose/thinking
        } else {
            cooldown_ = 0;
        }
    }

    int last_match_len() const { return last_match_; }
    size_t size() const { return hist_.size(); }

private:
    static uint64_t mix(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }

    uint64_t key_at(size_t end) const {
        const uint64_t a = (uint32_t)hist_[end - 2];
        const uint64_t b = (uint32_t)hist_[end - 1];
        const uint64_t c = (uint32_t)hist_[end];
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }

    uint64_t long_key_at(size_t end) const {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < LONG_ORDER; ++i) {
            h = mix(h ^ (uint32_t)hist_[end - (size_t)i]) + (uint64_t)i;
        }
        return h | 1ull;
    }

    Slot* find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
        for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            Slot& s = table[i];
            if (s.key == key) return &s;
            if (s.key == 0) {
                if (!insert) return nullptr;
                s.key = key;
                dirty_.push_back((uint32_t)i | (&table == &long_ ? kLongBit : 0u));
                ++used_[&table == &long_ ? 1 : 0];
                return &s;
            }
        }
        return nullptr;
    }

    void grow() {
        const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
        if (cap == mask_ + 1) return;
        std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
        table_.assign(cap, Slot{});
        long_.assign(cap, Slot{});
        mask_ = cap - 1;
        std::vector<uint32_t> was = std::move(dirty_);
        dirty_.clear();
        used_[0] = used_[1] = 0;
        for (const uint32_t d : was) {
            const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
            Slot* dst = find_slot(d & kLongBit ? long_ : table_, s.key, true);
            if (dst) *dst = s;
        }
    }

    static void push(Slot* s, size_t end) {
        if (!s) return;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t)end;
        if (s->n < WAYS) ++s->n;
    }

    int min_match_ = 4;
    int max_match_ = 32;
    size_t max_cap_ = kFirstCap;
    size_t mask_ = 0;
    size_t used_[2] = {0, 0};
    int last_match_ = 0;
    int cooldown_ = 0;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    std::vector<Slot> long_;
    std::vector<uint32_t> dirty_;
};

} // namespace strata::nano
