#pragma once
// strata-nano: Official Mistral 5 Nano sampler (temp=1.0, top_p=1.0, min_p=0.005, top_k=0) + thinking budget controller.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::nano {

struct SampleParams {
    float temperature = 1.0f;
    float top_p       = 1.0f;
    float min_p       = 0.005f;
    int   top_k       = 0;
    int   thinking_budget_tokens = -1; // -1 = unlimited, 0 = off, >0 = hard cap
    uint64_t seed     = 0;
};

class NanoSampler {
public:
    std::mt19937_64 rng;
    std::vector<std::pair<float, int32_t>> cand;

    explicit NanoSampler(uint64_t seed = 0) {
        if (seed == 0) {
            std::random_device rd;
            seed = ((uint64_t)rd() << 32) ^ rd();
        }
        rng.seed(seed);
    }

    int32_t sample(const float* logits, int n_vocab, const SampleParams& sp) {
        // Greedy shortcut
        if (sp.temperature <= 0.0f) {
            int32_t best = 0;
            float bv = logits[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = i; }
            }
            return best;
        }

        // 1. Find max logit for numerical stability
        float max_l = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }

        // 2. Apply temperature + min_p pre-filter BEFORE sorting (huge speedup over 262k vocab!)
        // min_p keeps tokens with exp((l - max_l)/T) >= min_p  <=>  l >= max_l + T * log(min_p)
        const float inv_t = 1.0f / sp.temperature;
        const float min_p_thresh = (sp.min_p > 0.0f) ? (max_l + sp.temperature * std::log(sp.min_p)) : -1e30f;

        cand.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (logits[i] >= min_p_thresh) {
                cand.emplace_back(logits[i], i);
            }
        }
        if (cand.empty()) {
            // Fallback: argmax
            int32_t best = 0;
            for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
            return best;
        }

        // 3. Sort candidates descending (usually only 5-50 tokens survive min_p=0.005!)
        if (sp.top_k > 0 && (int)cand.size() > sp.top_k) {
            std::nth_element(cand.begin(), cand.begin() + sp.top_k, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(sp.top_k);
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        // 4. Softmax over surviving candidates
        double sum = 0.0;
        for (auto& c : cand) {
            c.first = std::exp((c.first - max_l) * inv_t);
            sum += c.first;
        }
        if (sum <= 0.0) return cand[0].second;
        double inv_sum = 1.0 / sum;
        for (auto& c : cand) c.first = (float)(c.first * inv_sum);

        // 5. Optional top_p truncation
        size_t keep = cand.size();
        if (sp.top_p < 1.0f && sp.top_p > 0.0f) {
            double cum = 0.0;
            keep = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += cand[i].first;
                keep = i + 1;
                if (cum >= sp.top_p) break;
            }
            sum = cum;
        } else {
            sum = 1.0;
        }

        // 6. Categorical draw
        std::uniform_real_distribution<double> dist(0.0, sum);
        double r = dist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += cand[i].first;
            if (r <= acc) return cand[i].second;
        }
        return cand[keep - 1].second;
    }

    // Exact lossless speculative verification for a deterministic draft token `draft_tok` (q(draft_tok) = 1).
    // Returns true if `draft_tok` is accepted (`out_tok = draft_tok`), or false if rejected (`out_tok` drawn
    // from the exact residual target distribution p(x | x != draft_tok)).
    bool verify_draft(const float* logits, int n_vocab, int32_t draft_tok, const SampleParams& sp, int32_t& out_tok) {
        if (sp.temperature <= 0.0f) {
            int32_t best = 0;
            float bv = logits[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = i; }
            }
            out_tok = best;
            return (best == draft_tok);
        }

        float max_l = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }

        const float inv_t = 1.0f / sp.temperature;
        const float min_p_thresh = (sp.min_p > 0.0f) ? (max_l + sp.temperature * std::log(sp.min_p)) : -1e30f;

        cand.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (logits[i] >= min_p_thresh) {
                cand.emplace_back(logits[i], i);
            }
        }
        if (cand.empty()) {
            int32_t best = 0;
            for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
            out_tok = best;
            return (best == draft_tok);
        }

        if (sp.top_k > 0 && (int)cand.size() > sp.top_k) {
            std::nth_element(cand.begin(), cand.begin() + sp.top_k, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(sp.top_k);
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        double sum = 0.0;
        for (auto& c : cand) {
            c.first = std::exp((c.first - max_l) * inv_t);
            sum += c.first;
        }
        if (sum <= 0.0) {
            out_tok = cand[0].second;
            return (out_tok == draft_tok);
        }
        double inv_sum = 1.0 / sum;
        for (auto& c : cand) c.first = (float)(c.first * inv_sum);

        size_t keep = cand.size();
        double norm = 1.0;
        if (sp.top_p < 1.0f && sp.top_p > 0.0f) {
            double cum = 0.0;
            keep = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += cand[i].first;
                keep = i + 1;
                if (cum >= sp.top_p) break;
            }
            norm = (cum > 0.0) ? cum : 1.0;
        }

        double p_draft = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (cand[i].second == draft_tok) {
                p_draft = cand[i].first / norm;
                break;
            }
        }

        std::uniform_real_distribution<double> u01(0.0, 1.0);
        if (u01(rng) < p_draft) {
            out_tok = draft_tok;
            return true;
        }

        double rem = norm - p_draft * norm;
        if (rem <= 1e-12) {
            out_tok = draft_tok;
            return true;
        }
        std::uniform_real_distribution<double> dist(0.0, rem);
        double r = dist(rng);
        double acc = 0.0;
        int32_t fallback = cand[0].second;
        for (size_t i = 0; i < keep; ++i) {
            if (cand[i].second == draft_tok) continue;
            fallback = cand[i].second;
            acc += cand[i].first;
            if (r <= acc) {
                out_tok = cand[i].second;
                return false;
            }
        }
        out_tok = fallback;
        return false;
    }
};

} // namespace strata::nano
