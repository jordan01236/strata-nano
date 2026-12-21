#pragma once
// strata-nano: OpenAI-compatible HTTP server for DSH Mobile & local benchmarking.

#include "nano_tokenizer.hpp"
#include "nano_sampler.hpp"
#include "nano_suffix.hpp"
#include "vendor/httplib.h"
#include "vendor/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace strata::nano {

using json = nlohmann::json;

// Format messages + tools + reasoning_effort into the exact Mistral v15 prompt string,
// and optionally extract decoded image byte buffers (for image_url / image blocks).
// Images older than this many assistant messages are replaced by a fixed text note, so a long agent
// run with read_image doesn't keep the whole history uncacheable (any image in the prompt blocks
// prefix reuse past it). STRATA_NANO_IMAGE_KEEP=0 keeps every image forever (old behaviour).
inline int image_keep_steps() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NANO_IMAGE_KEEP");
        return e && *e ? std::max(0, std::atoi(e)) : 3;
    }();
    return v;
}
inline constexpr const char* kImageOmitted = "[image omitted: already viewed earlier]";

inline std::string format_mistral5_chat(const json& body, std::vector<std::vector<uint8_t>>* out_images = nullptr) {
    std::string out = "<s>";
    const auto& messages = body.at("messages");
    size_t start_idx = 0;
    // asst_after[i] = number of assistant messages after message i
    std::vector<int> asst_after(messages.size() + 1, 0);
    for (size_t k = messages.size(); k-- > 0;)
        asst_after[k] = asst_after[k + 1] + (messages[k].value("role", "") == "assistant" ? 1 : 0);
    const int keep = image_keep_steps();

    if (!messages.empty() && messages[0].value("role", "") == "system") {
        out += "[SYSTEM_PROMPT]";
        const auto& c = messages[0]["content"];
        if (c.is_string()) {
            out += c.get<std::string>();
        } else if (c.is_array()) {
            for (const auto& blk : c) {
                std::string bt = blk.value("type", "");
                if (bt == "text") out += blk.value("text", "");
                else if (bt == "thinking") out += "[THINK]" + blk.value("thinking", "") + "[/THINK]";
            }
        }
        out += "[/SYSTEM_PROMPT]";
        start_idx = 1;
    }

    if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
        out += "[AVAILABLE_TOOLS]" + body["tools"].dump() + "[/AVAILABLE_TOOLS]";
    }

    std::string effort = "high";
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        std::string e = body["reasoning_effort"].get<std::string>();
        if (!e.empty()) effort = e;
    }
    if (effort == "off" || effort == "none") effort = "low";
    out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort + "\"}[/MODEL_SETTINGS]";

    auto extract_image_url = [&](const json& blk) {
        if (!out_images) return;
        std::string url;
        if (blk.contains("image_url")) {
            const auto& iu = blk["image_url"];
            if (iu.is_string()) url = iu.get<std::string>();
            else if (iu.is_object()) url = iu.value("url", "");
        } else if (blk.contains("source") && blk["source"].is_object()) {
            std::string b64 = blk["source"].value("data", "");
            if (!b64.empty()) {
                out_images->push_back(NanoVision::decode_base64(b64));
                return;
            }
        }
        size_t comma = url.find("base64,");
        if (comma != std::string::npos) {
            out_images->push_back(NanoVision::decode_base64(url.substr(comma + 7)));
        } else {
            out_images->emplace_back(); // empty placeholder to preserve index alignment
        }
    };

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        std::string role = m.value("role", "");
        if (role == "user") {
            out += "[INST]";
            if (m.contains("content")) {
                const auto& c = m["content"];
                if (c.is_string()) out += c.get<std::string>();
                else if (c.is_array()) {
                    for (const auto& blk : c) {
                        std::string bt = blk.value("type", "");
                        if (bt == "text") out += blk.value("text", "");
                        else if (bt == "image" || bt == "image_url") {
                            if (keep > 0 && asst_after[i] >= keep) {
                                out += kImageOmitted;
                            } else {
                                out += "[IMG]";
                                extract_image_url(blk);
                            }
                        }
                    }
                }
            }
            out += "[/INST]";
        } else if (role == "assistant") {
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                std::string rc = m["reasoning_content"].get<std::string>();
                if (!rc.empty()) out += "[THINK]" + rc + "[/THINK]";
            }
            if (m.contains("content")) {
                const auto& c = m["content"];
                if (c.is_string()) out += c.get<std::string>();
                else if (c.is_array()) {
                    for (const auto& blk : c) {
                        std::string bt = blk.value("type", "");
                        if (bt == "thinking") out += "[THINK]" + blk.value("thinking", "") + "[/THINK]";
                        else if (bt == "text") out += blk.value("text", "");
                    }
                }
            }
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    out += "[TOOL_CALLS]";
                    if (tc.contains("function")) {
                        out += tc["function"].value("name", "");
                        std::string args = "{}";
                        if (tc["function"].contains("arguments")) {
                            const auto& a = tc["function"]["arguments"];
                            if (a.is_string()) args = a.get<std::string>();
                            else args = a.dump();
                            if (args.empty()) args = "{}";
                        }
                        out += "[ARGS]" + args;
                    }
                }
            }
            out += "</s>";
        } else if (role == "tool") {
            out += "[TOOL_RESULTS]";
            if (m.contains("content")) {
                const auto& c = m["content"];
                out += c.is_string() ? c.get<std::string>() : c.dump();
            }
            out += "[/TOOL_RESULTS]";
        }
    }
    return out;
}

// Quoted-markup-safe Mistral v15 tool-call collector driven directly by special token IDs.
// Literal "[TOOL_CALLS]", "[CALL_ID]", or "[ARGS]" text inside JSON string arguments never splits a call.
struct ToolCallCollector {
    struct Call {
        std::string name;
        std::string call_id;
        std::string args;
    };
    enum class Field { NAME, CALL_ID, ARGS };
    std::vector<Call> calls;
    Field field = Field::NAME;
    bool active = false;

    void on_tcalls() {
        active = true;
        calls.emplace_back();
        field = Field::NAME;
    }
    void on_call_id() {
        if (!active) on_tcalls();
        field = Field::CALL_ID;
    }
    void on_args() {
        if (!active) on_tcalls();
        field = Field::ARGS;
    }
    void on_text(const std::string& s) {
        if (!active) return;
        if (calls.empty()) calls.emplace_back();
        auto& c = calls.back();
        if (field == Field::NAME)         c.name    += s;
        else if (field == Field::CALL_ID) c.call_id += s;
        else                              c.args    += s;
    }
    bool has_calls() const { return active && !calls.empty(); }
    json to_json() const {
        json arr = json::array();
        int idx = 0;
        for (const auto& c : calls) {
            if (c.name.empty() && c.args.empty()) continue;
            std::string cid  = c.call_id.empty() ? ("call_" + std::to_string(idx)) : c.call_id;
            std::string args = c.args.empty() ? "{}" : c.args;
            arr.push_back({
                {"index", idx++},
                {"id", cid},
                {"type", "function"},
                {"function", {{"name", c.name}, {"arguments", args}}}
            });
        }
        return arr;
    }
};

// Fallback string-based Mistral v15 tool-call parser (JSON-string-quote-aware so "[TOOL_CALLS]" /
// "[CALL_ID]" / "[ARGS]" inside quoted JSON arguments do not split a tool call).
inline json parse_mistral5_tool_calls(const std::string& raw) {
    auto find_outside_quotes = [](const std::string& s, const char* needle, size_t from) -> size_t {
        const size_t nlen = std::strlen(needle);
        bool in_str = false, esc = false;
        for (size_t i = from; i + nlen <= s.size(); ++i) {
            char ch = s[i];
            if (in_str) {
                if (esc) esc = false;
                else if (ch == '\\') esc = true;
                else if (ch == '"') in_str = false;
                continue;
            }
            if (ch == '"') { in_str = true; continue; }
            if (s.compare(i, nlen, needle) == 0) return i;
        }
        return std::string::npos;
    };
    json arr = json::array();
    size_t pos = 0;
    int idx = 0;
    while (pos < raw.size()) {
        size_t next = find_outside_quotes(raw, "[TOOL_CALLS]", pos);
        std::string part = (next == std::string::npos) ? raw.substr(pos) : raw.substr(pos, next - pos);
        pos = (next == std::string::npos) ? raw.size() : next + 12;
        if (part.empty()) continue;

        std::string name, call_id, args = "{}";
        size_t p_cid  = find_outside_quotes(part, "[CALL_ID]", 0);
        size_t p_args = find_outside_quotes(part, "[ARGS]", 0);
        if (p_cid != std::string::npos && (p_args == std::string::npos || p_cid < p_args)) {
            name = part.substr(0, p_cid);
            if (p_args != std::string::npos) {
                call_id = part.substr(p_cid + 9, p_args - (p_cid + 9));
                args    = part.substr(p_args + 6);
            } else {
                call_id = part.substr(p_cid + 9);
            }
        } else if (p_args != std::string::npos) {
            name = part.substr(0, p_args);
            args = part.substr(p_args + 6);
        } else {
            name = part;
        }
        if (call_id.empty()) call_id = "call_" + std::to_string(idx);
        arr.push_back({
            {"index", idx++},
            {"id", call_id},
            {"type", "function"},
            {"function", {{"name", name}, {"arguments", args}}}
        });
    }
    return arr;
}

template<typename EngineT>
int run_http_server(EngineT& eng, const NanoTokenizer& tok,
                    const std::string& host, int port,
                    const std::string& alias, const std::string& model_path) {
    httplib::Server svr;
    std::mutex eng_mtx;
    std::vector<float> h_logits((size_t)eng.hp.n_vocab);
    std::vector<float> h_verify_logits((size_t)EngineT::MAX_VERIFY * eng.hp.n_vocab);
    SuffixDrafter drafter(4, 32, (size_t)eng.max_ctx);

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    svr.Get("/props", [&](const httplib::Request&, httplib::Response& res) {
        json j = {
            {"default_generation_settings", {{"n_ctx", eng.max_ctx}}},
            {"model_path", model_path},
            {"model_alias", alias},
            {"total_slots", 1}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json j = {
            {"object", "list"},
            {"data", json::array({{{"id", alias}, {"object", "model"}, {"owned_by", "strata-nano"}}})}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/tokenize", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = json::parse(req.body);
            std::string content = body.value("content", "");
            bool add_special = body.value("add_special", false);
            bool parse_special = body.value("parse_special", true);
            auto ids = tok.encode(content, add_special, parse_special);
            res.set_content(json({{"tokens", ids}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/detokenize", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = json::parse(req.body);
            auto ids = body.at("tokens").get<std::vector<int32_t>>();
            res.set_content(json({{"content", tok.decode(ids)}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    // Helper: text-prefix-aware prefill (reuses snap_turn for multi-turn chats or snap_sys for system+tools!)
    // Also encodes any attached images via Pixtral vision encoder and injects their embeddings at [IMG] slots.
    // Tokens whose attention KV is currently valid on the GPU. A host SSM snapshot is only usable if its
    // tokens are a prefix of this (another conversation may have overwritten the KV since it was saved).
    std::vector<int32_t> kv_seq;
    auto kv_holds = [&](const std::vector<int32_t>& t) {
        return !t.empty() && t.size() <= kv_seq.size() &&
               std::memcmp(t.data(), kv_seq.data(), t.size() * sizeof(int32_t)) == 0;
    };

    auto prefill_with_cache = [&](const std::string& prompt_str,
                                  const std::vector<std::vector<uint8_t>>& raw_images,
                                  bool inject_empty_think,
                                  std::vector<int32_t>& out_prompt_ids, int& cached_n, double& pp_ms) -> bool {
        auto t0 = std::chrono::steady_clock::now();

        auto starts_with = [](const std::string& s, const std::string& pref) {
            return !pref.empty() && s.size() > pref.size() && s.compare(0, pref.size(), pref) == 0;
        };

        const bool has_images = !raw_images.empty() && eng.vision.loaded;
        std::vector<EncodedImage> enc_imgs;
        if (has_images) {
            enc_imgs.resize(raw_images.size());
            for (size_t k = 0; k < raw_images.size(); ++k) {
                if (!raw_images[k].empty()) {
                    eng.vision.encode_image_bytes(eng, raw_images[k].data(), raw_images[k].size(), enc_imgs[k]);
                }
            }
        }

        std::vector<int32_t> suffix;
        if (!has_images && starts_with(prompt_str, eng.snap_turn.text) && kv_holds(eng.snap_turn.tokens)) {
            eng.restore_snapshot(eng.snap_turn);
            out_prompt_ids = eng.snap_turn.tokens;
            cached_n = (int)out_prompt_ids.size();
            suffix = tok.encode(prompt_str.substr(eng.snap_turn.text.size()), false, true);
        } else {
            // Check snap_sys AND any mid-prompt checkpoints (mid_snaps) to pick the longest matching prefix!
            bool matched_sys = starts_with(prompt_str, eng.snap_sys.text) && kv_holds(eng.snap_sys.tokens);
            std::vector<int32_t> full_toks;
            if (!eng.mid_snaps.empty()) {
                if (matched_sys) {
                    full_toks = eng.snap_sys.tokens;
                    auto tail = tok.encode(prompt_str.substr(eng.snap_sys.text.size()), false, true);
                    full_toks.insert(full_toks.end(), tail.begin(), tail.end());
                } else {
                    full_toks = tok.encode(prompt_str, false, true);
                }
            }

            const typename EngineT::SsmSnapshot* best_mid = nullptr;
            if (!full_toks.empty()) {
                size_t min_len = matched_sys ? eng.snap_sys.tokens.size() : 0;
                for (const auto& ms : eng.mid_snaps) {
                    if (ms.tokens.size() > min_len && ms.tokens.size() < full_toks.size() && kv_holds(ms.tokens) &&
                        (!has_images || std::find(ms.tokens.begin(), ms.tokens.end(), NanoTokenizer::TOK_IMG) == ms.tokens.end()) &&
                        std::memcmp(ms.tokens.data(), full_toks.data(), ms.tokens.size() * sizeof(int32_t)) == 0) {
                        min_len = ms.tokens.size();
                        best_mid = &ms;
                    }
                }
            }

            if (best_mid) {
                eng.restore_snapshot(*best_mid);
                out_prompt_ids = best_mid->tokens;
                cached_n = (int)out_prompt_ids.size();
                suffix.assign(full_toks.begin() + best_mid->tokens.size(), full_toks.end());
            } else if (matched_sys) {
                eng.restore_snapshot(eng.snap_sys);
                out_prompt_ids = eng.snap_sys.tokens;
                cached_n = (int)out_prompt_ids.size();
                if (!full_toks.empty()) {
                    suffix.assign(full_toks.begin() + eng.snap_sys.tokens.size(), full_toks.end());
                } else {
                    suffix = tok.encode(prompt_str.substr(eng.snap_sys.text.size()), false, true);
                }
            } else {
                eng.reset_state();
                eng.snap_turn.text.clear();
                eng.snap_turn.tokens.clear();
                cached_n = 0;

                const std::string ms_end = "[/MODEL_SETTINGS]";
                size_t p_hdr = prompt_str.find(ms_end);
                if (p_hdr != std::string::npos && p_hdr + ms_end.size() >= 128 && p_hdr + ms_end.size() < prompt_str.size()) {
                    std::string hdr_str = prompt_str.substr(0, p_hdr + ms_end.size());
                    std::vector<int32_t> hdr_ids = tok.encode(hdr_str, false, true);
                    if ((int)hdr_ids.size() < eng.max_ctx - 64) {
                        eng.prefill_no_logits(hdr_ids);
                        eng.save_snapshot(eng.snap_sys, hdr_str, hdr_ids);
                        out_prompt_ids = std::move(hdr_ids);
                        suffix = tok.encode(prompt_str.substr(hdr_str.size()), false, true);
                    } else {
                        out_prompt_ids.clear();
                        suffix = tok.encode(prompt_str, false, true);
                    }
                } else {
                    out_prompt_ids.clear();
                    suffix = tok.encode(prompt_str, false, true);
                }
            }
        }

        // Expand each TOK_IMG in suffix into its Pixtral image embedding span + TOK_IMG_END
        std::vector<typename EngineT::EmbdSpan> embd_spans;
        if (has_images) {
            std::vector<int32_t> expanded;
            expanded.reserve(suffix.size() + enc_imgs.size() * 512);
            size_t img_i = 0;
            for (int32_t id : suffix) {
                if (id == NanoTokenizer::TOK_IMG && img_i < enc_imgs.size() && enc_imgs[img_i].n_tokens > 0) {
                    int start_pos = (int)expanded.size();
                    int nt = enc_imgs[img_i].n_tokens;
                    embd_spans.push_back({start_pos, nt, enc_imgs[img_i].embd.data()});
                    for (int k = 0; k < nt; ++k) expanded.push_back(NanoTokenizer::TOK_IMG);
                    expanded.push_back(NanoTokenizer::TOK_IMG_END);
                    img_i++;
                } else {
                    expanded.push_back(id);
                }
            }
            suffix = std::move(expanded);
        }

        if (inject_empty_think) {
            suffix.push_back(NanoTokenizer::TOK_THINK);
            suffix.push_back(NanoTokenizer::TOK_THINK_END);
        }
        if ((int)(out_prompt_ids.size() + suffix.size()) >= eng.max_ctx - 16) {
            return false;
        }

        // Prefill with optional mid-prompt checkpoints every eng.prompt_cache_every tokens
        const int ckpt_every = (!has_images && embd_spans.empty()) ? eng.prompt_cache_every : 0;
        if (ckpt_every > 0 && (int)suffix.size() > ckpt_every) {
            int s_off = 0;
            const int s_n = (int)suffix.size();
            while (s_off < s_n) {
                int cur_total = (int)out_prompt_ids.size();
                int next_ckpt = ((cur_total / ckpt_every) + 1) * ckpt_every;
                int to_ckpt = next_ckpt - cur_total;
                int rem = s_n - s_off;
                if (to_ckpt > 0 && to_ckpt < rem) {
                    std::vector<int32_t> seg(suffix.begin() + s_off, suffix.begin() + s_off + to_ckpt);
                    eng.prefill_no_logits(seg);
                    out_prompt_ids.insert(out_prompt_ids.end(), seg.begin(), seg.end());
                    eng.save_mid_snapshot(out_prompt_ids);
                    s_off += to_ckpt;
                } else {
                    std::vector<int32_t> tail(suffix.begin() + s_off, suffix.end());
                    eng.prefill_logits(tail, nullptr);
                    out_prompt_ids.insert(out_prompt_ids.end(), tail.begin(), tail.end());
                    s_off = s_n;
                }
            }
        } else {
            eng.prefill_logits(suffix, embd_spans.empty() ? nullptr : &embd_spans);
            out_prompt_ids.insert(out_prompt_ids.end(), suffix.begin(), suffix.end());
        }
        kv_seq = out_prompt_ids;
        // Prompt-end checkpoint: the next agent step usually re-sends exactly this prompt plus the
        // new assistant tool call and tool result, so it only has to prefill those. Never saved
        // when images are present (image token ids are identical for different pictures).
        if (embd_spans.empty() && !inject_empty_think &&
            std::find(out_prompt_ids.begin(), out_prompt_ids.end(), NanoTokenizer::TOK_IMG) == out_prompt_ids.end()) {
            eng.save_mid_snapshot(out_prompt_ids);
        }
        auto t1 = std::chrono::steady_clock::now();
        pp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    };

    struct DecodeResult {
        std::vector<int32_t> full_seq;
        std::string reasoning, content, raw_gen;
        ToolCallCollector tools;
        bool hit_eos = false;
        int gen_toks = 0;
        int spec_rounds = 0, spec_drafted = 0, spec_accepted = 0;
        double tg_ms = 0.0;
        std::string finish_reason = "length";
    };

    // Unified lossless decode loop with suffix speculative decoding + quoted-markup-safe tool-call collection.
    auto run_decode = [&](const std::vector<int32_t>& prompt_ids,
                          int max_tokens, const SampleParams& sp,
                          const std::vector<std::string>& stop_seqs,
                          std::function<void(bool is_think, const std::string& piece)> on_stream_text,
                          std::function<void()> on_stream_boundary,
                          std::function<bool()> is_aborted = nullptr) -> DecodeResult {
        DecodeResult dr;
        dr.full_seq = prompt_ids;
        const size_t prompt_len = prompt_ids.size();
        NanoSampler sampler(sp.seed);
        const int n_vocab = eng.hp.n_vocab;
        bool in_think = false;
        int think_toks = 0;
        int next_loop_check = 48;

        drafter.sync(prompt_ids.data(), prompt_ids.size());

        // Detect degenerate exact repetition loops (e.g. same 1..64-token span repeating 12+ consecutive times)
        auto is_degenerate_loop = [&]() -> bool {
            const size_t gn = dr.full_seq.size() - prompt_len;
            if (gn < 48) return false;
            const int32_t* g = dr.full_seq.data() + prompt_len;
            for (size_t p = 1; p <= 64; ++p) {
                const size_t reps = (p == 1) ? 48 : 12;
                if (gn < p * reps) continue;
                bool match = true;
                const int32_t* tail = g + gn - p;
                for (size_t r = 1; r < reps; ++r) {
                    if (std::memcmp(tail, g + gn - (r + 1) * p, p * sizeof(int32_t)) != 0) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    fprintf(stderr, "strata-nano: broke degenerate repetition loop (period=%zu, gen_toks=%zu)\n", p, gn);
                    dr.finish_reason = "length";
                    dr.hit_eos = false;
                    return true;
                }
            }
            return false;
        };

        auto emit_token = [&](int32_t tok_id, bool feed_eos_immediately) -> bool {
            dr.full_seq.push_back(tok_id);
            drafter.append(tok_id);
            dr.gen_toks++;

            if (tok_id == NanoTokenizer::TOK_EOS) {
                if (feed_eos_immediately && eng.cur_pos < eng.max_ctx - 1) {
                    eng.forward_logits(&tok_id, 1);
                }
                dr.raw_gen += "</s>";
                dr.hit_eos = true;
                dr.finish_reason = dr.tools.has_calls() ? "tool_calls" : "stop";
                return true;
            }
            if (tok_id == NanoTokenizer::TOK_THINK) {
                in_think = true;
                dr.raw_gen += "[THINK]";
                if (on_stream_boundary) on_stream_boundary();
            } else if (tok_id == NanoTokenizer::TOK_THINK_END) {
                in_think = false;
                dr.raw_gen += "[/THINK]";
                if (on_stream_boundary) on_stream_boundary();
            } else if (tok_id == NanoTokenizer::TOK_TCALLS) {
                if (dr.tools.calls.size() >= 32) {
                    fprintf(stderr, "strata-nano: broke runaway tool-call loop (%zu calls)\n", dr.tools.calls.size());
                    dr.finish_reason = "length";
                    dr.hit_eos = false;
                    return true;
                }
                dr.tools.on_tcalls();
                dr.raw_gen += "[TOOL_CALLS]";
            } else if (dr.tools.active) {
                if (tok_id == NanoTokenizer::TOK_CALL_ID) {
                    dr.tools.on_call_id();
                    dr.raw_gen += "[CALL_ID]";
                } else if (tok_id == NanoTokenizer::TOK_ARGS) {
                    dr.tools.on_args();
                    dr.raw_gen += "[ARGS]";
                } else {
                    std::string s = tok.decode_token(tok_id);
                    dr.tools.on_text(s);
                    dr.raw_gen += s;
                }
            } else if (in_think) {
                think_toks++;
                std::string s = tok.decode_token(tok_id);
                dr.reasoning += s;
                dr.raw_gen += s;
                if (on_stream_text) on_stream_text(true, s);
            } else {
                std::string s = tok.decode_token(tok_id);
                dr.content += s;
                dr.raw_gen += s;
                if (on_stream_text) on_stream_text(false, s);
                for (const auto& st : stop_seqs) {
                    if (!st.empty() && dr.content.size() >= st.size() &&
                        dr.content.compare(dr.content.size() - st.size(), st.size(), st) == 0) {
                        dr.content.resize(dr.content.size() - st.size());
                        dr.finish_reason = "stop";
                        return true;
                    }
                }
            }
            return false;
        };

        auto tg0 = std::chrono::steady_clock::now();
        if (max_tokens > 0 && eng.cur_pos < eng.max_ctx - 1) {
            eng.copy_logits_to_host(h_logits.data());
            int32_t pending_tok = sampler.sample(h_logits.data(), n_vocab, sp);

            int32_t draft_buf[EngineT::MAX_VERIFY];
            int32_t verify_toks[EngineT::MAX_VERIFY];

            while (dr.gen_toks < max_tokens && eng.cur_pos < eng.max_ctx - 1) {
                if (is_aborted && is_aborted()) {
                    dr.finish_reason = "stop";
                    dr.hit_eos = false;
                    break;
                }
                if (in_think && sp.thinking_budget_tokens > 0 && think_toks >= sp.thinking_budget_tokens &&
                    pending_tok != NanoTokenizer::TOK_THINK_END) {
                    pending_tok = NanoTokenizer::TOK_THINK_END;
                }

                bool stop = emit_token(pending_tok, /*feed_eos_immediately=*/true);
                if (stop || dr.gen_toks >= max_tokens || eng.cur_pos >= eng.max_ctx - 1) break;
                if (dr.gen_toks >= next_loop_check) {
                    next_loop_check = dr.gen_toks + 16;
                    if (is_degenerate_loop()) break;
                }

                // Propose suffix draft tokens if speculative decoding is enabled
                int max_k = std::min({eng.spec_max, EngineT::MAX_VERIFY - 1,
                                      max_tokens - dr.gen_toks - 1,
                                      eng.max_ctx - 2 - eng.cur_pos});
                if (in_think && sp.thinking_budget_tokens > 0) {
                    max_k = std::min(max_k, std::max(0, sp.thinking_budget_tokens - think_toks - 1));
                }
                int k = (max_k > 0) ? drafter.propose(max_k, draft_buf) : 0;

                if (k <= 0) {
                    eng.forward_logits(&pending_tok, 1);
                    eng.copy_logits_to_host(h_logits.data());
                    pending_tok = sampler.sample(h_logits.data(), n_vocab, sp);
                } else {
                    verify_toks[0] = pending_tok;
                    std::memcpy(verify_toks + 1, draft_buf, (size_t)k * sizeof(int32_t));
                    const int saved_pos = eng.cur_pos;
                    eng.save_ssm_gpu();
                    eng.forward_verify(verify_toks, k + 1, h_verify_logits.data());
                    dr.spec_rounds++;
                    dr.spec_drafted += k;

                    int accepted = 0;
                    int32_t next_tok = -1;
                    bool stopped_mid = false;
                    for (int i = 0; i < k; ++i) {
                        int32_t cand_tok = -1;
                        const float* row_logits = h_verify_logits.data() + (size_t)i * n_vocab;
                        bool ok = sampler.verify_draft(row_logits, n_vocab, draft_buf[i], sp, cand_tok);
                        if (ok) {
                            accepted++;
                            dr.spec_accepted++;
                            bool s = emit_token(draft_buf[i], /*feed_eos_immediately=*/false);
                            if (s || dr.gen_toks >= max_tokens) {
                                stopped_mid = true;
                                break;
                            }
                        } else {
                            next_tok = cand_tok;
                            break;
                        }
                    }
                    drafter.on_verify_result(accepted);

                    if (stopped_mid) {
                        if (dr.hit_eos && accepted < k) {
                            eng.restore_ssm_gpu(saved_pos);
                            eng.forward_chunk(verify_toks, accepted + 1, false);
                        }
                        break;
                    }

                    if (accepted == k) {
                        pending_tok = sampler.sample(h_verify_logits.data() + (size_t)k * n_vocab, n_vocab, sp);
                    } else {
                        eng.restore_ssm_gpu(saved_pos);
                        eng.forward_chunk(verify_toks, accepted + 1, false);
                        pending_tok = next_tok;
                    }
                }
            }
        }
        auto tg1 = std::chrono::steady_clock::now();
        dr.tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        return dr;
    };

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
            return;
        }

        const bool stream = body.value("stream", false);
        const int max_tokens = body.value("max_tokens", body.value("n_predict", 4096));
        SampleParams sp;
        sp.temperature = body.value("temperature", 1.0f);
        sp.top_p       = body.value("top_p", 1.0f);
        sp.min_p       = body.value("min_p", 0.005f);
        sp.top_k       = body.value("top_k", 0);
        sp.seed        = body.value("seed", (uint64_t)0);
        sp.thinking_budget_tokens = body.value("thinking_budget_tokens", -1);

        std::vector<std::vector<uint8_t>> raw_images;
        std::string prompt_str = format_mistral5_chat(body, &raw_images);
        const bool inject_empty_think = (sp.thinking_budget_tokens == 0);
        const std::string prompt_str_with_think = inject_empty_think ? (prompt_str + "[THINK][/THINK]") : prompt_str;

        std::vector<std::string> stop_seqs;
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stop_seqs.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) {
                for (const auto& s : body["stop"]) if (s.is_string()) stop_seqs.push_back(s.get<std::string>());
            }
        }

        const std::string req_id = "chatcmpl-nano-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        if (!stream) {
            std::lock_guard<std::mutex> lk(eng_mtx);
            std::vector<int32_t> prompt_ids;
            int cached_n = 0;
            double pp_ms = 0.0;
            if (!prefill_with_cache(prompt_str, raw_images, inject_empty_think, prompt_ids, cached_n, pp_ms)) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", "Prompt exceeds max_ctx"}}}}).dump(), "application/json");
                return;
            }
            int pp_eval = (int)prompt_ids.size() - cached_n;

            DecodeResult dr = run_decode(prompt_ids, max_tokens, sp, stop_seqs, nullptr, nullptr);
            if (dr.full_seq.size() >= prompt_ids.size()) kv_seq = dr.full_seq;

            // Save SSM snapshot for instant multi-turn prefix reuse!
            if (dr.hit_eos && raw_images.empty()) {
                eng.save_snapshot(eng.snap_turn, prompt_str + dr.raw_gen, dr.full_seq);
            }

            json msg = {{"role", "assistant"}, {"content", dr.content}};
            if (!dr.reasoning.empty()) msg["reasoning_content"] = dr.reasoning;
            if (dr.tools.has_calls()) {
                msg["tool_calls"] = dr.tools.to_json();
                dr.finish_reason = "tool_calls";
            }

            json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", created},
                {"model", alias},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", msg},
                    {"finish_reason", dr.finish_reason}
                }})},
                {"usage", {
                    {"prompt_tokens", (int)prompt_ids.size()},
                    {"completion_tokens", dr.gen_toks},
                    {"total_tokens", (int)prompt_ids.size() + dr.gen_toks}
                }},
                {"timings", {
                    {"cache_n", cached_n},
                    {"prompt_n", pp_eval},
                    {"prompt_ms", pp_ms},
                    {"prompt_per_second", pp_ms > 0 ? (pp_eval * 1000.0 / pp_ms) : 0.0},
                    {"predicted_n", dr.gen_toks},
                    {"predicted_ms", dr.tg_ms},
                    {"predicted_per_second", dr.tg_ms > 0 ? (dr.gen_toks * 1000.0 / dr.tg_ms) : 0.0},
                    {"spec_rounds", dr.spec_rounds},
                    {"spec_drafted", dr.spec_drafted},
                    {"spec_accepted", dr.spec_accepted}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE mode
        res.set_chunked_content_provider("text/event-stream",
            [&, prompt_str, raw_images, prompt_str_with_think, inject_empty_think, max_tokens, sp, stop_seqs, req_id, created](size_t, httplib::DataSink& sink) -> bool {
                std::lock_guard<std::mutex> lk(eng_mtx);
                std::vector<int32_t> prompt_ids;
                int cached_n = 0;
                double pp_ms = 0.0;
                if (!prefill_with_cache(prompt_str, raw_images, inject_empty_think, prompt_ids, cached_n, pp_ms)) {
                    const char* err = "data: {\"error\":{\"message\":\"Prompt exceeds max_ctx\"}}\n\ndata: [DONE]\n\n";
                    sink.write(err, strlen(err));
                    sink.done();
                    return false;
                }
                int pp_eval = (int)prompt_ids.size() - cached_n;

                auto send_chunk = [&](const json& delta, const json& finish_reason, const json* usage = nullptr, const json* timings = nullptr) {
                    json c = {
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created},
                        {"model", alias},
                        {"choices", json::array({{
                            {"index", 0},
                            {"delta", delta},
                            {"finish_reason", finish_reason}
                        }})}
                    };
                    if (usage)   c["usage"]   = *usage;
                    if (timings) c["timings"] = *timings;
                    std::string line = "data: " + c.dump() + "\n\n";
                    sink.write(line.data(), line.size());
                };

                send_chunk(json({{"role", "assistant"}}), nullptr);

                std::string utf8_buf;
                auto on_stream_text = [&](bool is_think, const std::string& s) {
                    utf8_buf += s;
                    size_t valid_len = utf8_buf.size();
                    while (valid_len > 0) {
                        unsigned char b = (unsigned char)utf8_buf[valid_len - 1];
                        if ((b & 0x80) == 0) break;
                        size_t start = valid_len - 1;
                        while (start > 0 && ((unsigned char)utf8_buf[start] & 0xC0) == 0x80) start--;
                        unsigned char lead = (unsigned char)utf8_buf[start];
                        size_t expected = ((lead & 0xE0) == 0xC0) ? 2 : ((lead & 0xF0) == 0xE0) ? 3 : ((lead & 0xF8) == 0xF0) ? 4 : 1;
                        if (valid_len - start >= expected) break;
                        valid_len = start;
                    }
                    if (valid_len > 0) {
                        std::string piece = utf8_buf.substr(0, valid_len);
                        utf8_buf.erase(0, valid_len);
                        if (is_think) send_chunk(json({{"reasoning_content", piece}}), nullptr);
                        else          send_chunk(json({{"content", piece}}), nullptr);
                    }
                };
                auto on_stream_boundary = [&]() { utf8_buf.clear(); };

                auto is_aborted = [&]() -> bool { return !sink.is_writable(); };
                DecodeResult dr = run_decode(prompt_ids, max_tokens, sp, stop_seqs, on_stream_text, on_stream_boundary, is_aborted);
                if (dr.full_seq.size() >= prompt_ids.size()) kv_seq = dr.full_seq;

                if (dr.hit_eos && raw_images.empty()) {
                    eng.save_snapshot(eng.snap_turn, prompt_str + dr.raw_gen, dr.full_seq);
                }

                if (dr.tools.has_calls()) {
                    send_chunk(json({{"tool_calls", dr.tools.to_json()}}), nullptr);
                    dr.finish_reason = "tool_calls";
                }
                json usage = {
                    {"prompt_tokens", (int)prompt_ids.size()},
                    {"completion_tokens", dr.gen_toks},
                    {"total_tokens", (int)prompt_ids.size() + dr.gen_toks}
                };
                json timings = {
                    {"cache_n", cached_n},
                    {"prompt_n", pp_eval},
                    {"prompt_ms", pp_ms},
                    {"prompt_per_second", pp_ms > 0 ? (pp_eval * 1000.0 / pp_ms) : 0.0},
                    {"predicted_n", dr.gen_toks},
                    {"predicted_ms", dr.tg_ms},
                    {"predicted_per_second", dr.tg_ms > 0 ? (dr.gen_toks * 1000.0 / dr.tg_ms) : 0.0},
                    {"spec_rounds", dr.spec_rounds},
                    {"spec_drafted", dr.spec_drafted},
                    {"spec_accepted", dr.spec_accepted}
                };
                send_chunk(json::object(), dr.finish_reason, &usage, &timings);
                const char* done = "data: [DONE]\n\n";
                sink.write(done, strlen(done));
                sink.done();
                return false;
            });
    });

    fprintf(stderr, "strata-nano HTTP server listening on http://%s:%d (alias=%s, max_ctx=%d, max_batch=%d, spec_max=%d, prompt_cache_every=%d)\n",
            host.c_str(), port, alias.c_str(), eng.max_ctx, eng.max_batch, eng.spec_max, eng.prompt_cache_every);
    svr.listen(host, port);
    return 0;
}

} // namespace strata::nano
