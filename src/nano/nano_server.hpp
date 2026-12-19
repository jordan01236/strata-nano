#pragma once
// strata-nano: OpenAI-compatible HTTP server for DSH Mobile & local benchmarking.

#include "nano_tokenizer.hpp"
#include "nano_sampler.hpp"
#include "vendor/httplib.h"
#include "vendor/json.hpp"

#include <chrono>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace strata::nano {

using json = nlohmann::json;

// Format messages + tools + reasoning_effort into the exact Mistral v15 prompt string
inline std::string format_mistral5_chat(const json& body) {
    std::string out = "<s>";
    const auto& messages = body.at("messages");
    size_t start_idx = 0;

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
                        else if (bt == "image" || bt == "image_url") out += "[IMG]";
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
                        if (tc.contains("id") && tc["id"].is_string()) {
                            out += "[CALL_ID]" + tc["id"].get<std::string>();
                        }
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
            if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                out += "[CALL_ID]" + m["tool_call_id"].get<std::string>() + "[TOOL_CONTENT]";
            }
            if (m.contains("content")) {
                const auto& c = m["content"];
                out += c.is_string() ? c.get<std::string>() : c.dump();
            }
            out += "[/TOOL_RESULTS]";
        }
    }
    return out;
}

// Parse Mistral v15 tool calls from raw post-[TOOL_CALLS] buffer:
// "<name>[CALL_ID]<id>[ARGS]<json>" (possibly repeated with [TOOL_CALLS])
inline json parse_mistral5_tool_calls(const std::string& raw) {
    json arr = json::array();
    size_t pos = 0;
    int idx = 0;
    while (pos < raw.size()) {
        size_t next = raw.find("[TOOL_CALLS]", pos);
        std::string part = (next == std::string::npos) ? raw.substr(pos) : raw.substr(pos, next - pos);
        pos = (next == std::string::npos) ? raw.size() : next + 12;
        if (part.empty()) continue;

        std::string name, call_id, args = "{}";
        size_t p_cid  = part.find("[CALL_ID]");
        size_t p_args = part.find("[ARGS]");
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
    auto prefill_with_cache = [&](const std::string& prompt_str, bool inject_empty_think,
                                  std::vector<int32_t>& out_prompt_ids, int& cached_n, double& pp_ms) -> bool {
        auto t0 = std::chrono::steady_clock::now();

        auto starts_with = [](const std::string& s, const std::string& pref) {
            return !pref.empty() && s.size() > pref.size() && s.compare(0, pref.size(), pref) == 0;
        };

        std::vector<int32_t> suffix;
        if (starts_with(prompt_str, eng.snap_turn.text)) {
            eng.restore_snapshot(eng.snap_turn);
            out_prompt_ids = eng.snap_turn.tokens;
            cached_n = (int)out_prompt_ids.size();
            suffix = tok.encode(prompt_str.substr(eng.snap_turn.text.size()), false, true);
        } else if (starts_with(prompt_str, eng.snap_sys.text)) {
            eng.restore_snapshot(eng.snap_sys);
            out_prompt_ids = eng.snap_sys.tokens;
            cached_n = (int)out_prompt_ids.size();
            suffix = tok.encode(prompt_str.substr(eng.snap_sys.text.size()), false, true);
        } else {
            eng.reset_state();
            eng.snap_turn.text.clear();
            eng.snap_turn.tokens.clear();
            cached_n = 0;

            // If prompt has a substantial system+tools header ending at [/MODEL_SETTINGS], checkpoint it as snap_sys!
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

        if (inject_empty_think) {
            suffix.push_back(NanoTokenizer::TOK_THINK);
            suffix.push_back(NanoTokenizer::TOK_THINK_END);
        }
        if ((int)(out_prompt_ids.size() + suffix.size()) >= eng.max_ctx - 16) {
            return false;
        }
        eng.prefill_logits(suffix);
        out_prompt_ids.insert(out_prompt_ids.end(), suffix.begin(), suffix.end());
        auto t1 = std::chrono::steady_clock::now();
        pp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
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

        std::string prompt_str = format_mistral5_chat(body);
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
            if (!prefill_with_cache(prompt_str, inject_empty_think, prompt_ids, cached_n, pp_ms)) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", "Prompt exceeds max_ctx"}}}}).dump(), "application/json");
                return;
            }
            int pp_eval = (int)prompt_ids.size() - cached_n;

            NanoSampler sampler(sp.seed);
            std::vector<int32_t> full_seq = prompt_ids;
            std::string reasoning, content, tool_raw, raw_gen;
            bool in_think = false, in_tools = false, hit_eos = false;
            int think_toks = 0, gen_toks = 0;
            std::string finish_reason = "length";

            auto tg0 = std::chrono::steady_clock::now();
            for (int g = 0; g < max_tokens && eng.cur_pos < eng.max_ctx - 1; ++g) {
                eng.copy_logits_to_host(h_logits.data());
                int32_t next_tok = sampler.sample(h_logits.data(), eng.hp.n_vocab, sp);

                // Enforce thinking_budget_tokens
                if (in_think && sp.thinking_budget_tokens > 0 && think_toks >= sp.thinking_budget_tokens &&
                    next_tok != NanoTokenizer::TOK_THINK_END) {
                    next_tok = NanoTokenizer::TOK_THINK_END;
                }

                full_seq.push_back(next_tok);
                gen_toks++;

                if (next_tok == NanoTokenizer::TOK_EOS) {
                    if (eng.cur_pos < eng.max_ctx - 1) eng.forward_logits(&next_tok, 1);
                    raw_gen += "</s>";
                    hit_eos = true;
                    finish_reason = in_tools ? "tool_calls" : "stop";
                    break;
                }
                if (next_tok == NanoTokenizer::TOK_THINK) {
                    in_think = true;
                    raw_gen += "[THINK]";
                } else if (next_tok == NanoTokenizer::TOK_THINK_END) {
                    in_think = false;
                    raw_gen += "[/THINK]";
                } else if (next_tok == NanoTokenizer::TOK_TCALLS) {
                    in_tools = true;
                    raw_gen += "[TOOL_CALLS]";
                    if (!tool_raw.empty()) tool_raw += "[TOOL_CALLS]";
                } else if (in_tools) {
                    if (next_tok == NanoTokenizer::TOK_CALL_ID) { tool_raw += "[CALL_ID]"; raw_gen += "[CALL_ID]"; }
                    else if (next_tok == NanoTokenizer::TOK_ARGS) { tool_raw += "[ARGS]"; raw_gen += "[ARGS]"; }
                    else { std::string s = tok.decode_token(next_tok); tool_raw += s; raw_gen += s; }
                } else if (in_think) {
                    think_toks++;
                    std::string s = tok.decode_token(next_tok);
                    reasoning += s;
                    raw_gen += s;
                } else {
                    std::string s = tok.decode_token(next_tok);
                    content += s;
                    raw_gen += s;
                }

                bool hit_stop = false;
                for (const auto& s : stop_seqs) {
                    if (!s.empty() && content.size() >= s.size() &&
                        content.compare(content.size() - s.size(), s.size(), s) == 0) {
                        content.resize(content.size() - s.size());
                        finish_reason = "stop";
                        hit_stop = true;
                        break;
                    }
                }
                if (hit_stop) break;

                if (g + 1 < max_tokens && eng.cur_pos < eng.max_ctx - 1) {
                    eng.forward_logits(&next_tok, 1);
                }
            }
            auto tg1 = std::chrono::steady_clock::now();
            double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

            // Save SSM snapshot for instant multi-turn prefix reuse!
            if (hit_eos) {
                eng.save_snapshot(eng.snap_turn, prompt_str + raw_gen, full_seq);
            }

            json msg = {{"role", "assistant"}, {"content", content}};
            if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
            if (in_tools && !tool_raw.empty()) {
                msg["tool_calls"] = parse_mistral5_tool_calls(tool_raw);
                finish_reason = "tool_calls";
            }

            json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", created},
                {"model", alias},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", msg},
                    {"finish_reason", finish_reason}
                }})},
                {"usage", {
                    {"prompt_tokens", (int)prompt_ids.size()},
                    {"completion_tokens", gen_toks},
                    {"total_tokens", (int)prompt_ids.size() + gen_toks}
                }},
                {"timings", {
                    {"cache_n", cached_n},
                    {"prompt_n", pp_eval},
                    {"prompt_ms", pp_ms},
                    {"prompt_per_second", pp_ms > 0 ? (pp_eval * 1000.0 / pp_ms) : 0.0},
                    {"predicted_n", gen_toks},
                    {"predicted_ms", tg_ms},
                    {"predicted_per_second", tg_ms > 0 ? (gen_toks * 1000.0 / tg_ms) : 0.0}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE mode
        res.set_chunked_content_provider("text/event-stream",
            [&, prompt_str, prompt_str_with_think, inject_empty_think, max_tokens, sp, stop_seqs, req_id, created](size_t, httplib::DataSink& sink) -> bool {
                std::lock_guard<std::mutex> lk(eng_mtx);
                std::vector<int32_t> prompt_ids;
                int cached_n = 0;
                double pp_ms = 0.0;
                if (!prefill_with_cache(prompt_str, inject_empty_think, prompt_ids, cached_n, pp_ms)) {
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

                NanoSampler sampler(sp.seed);
                std::vector<int32_t> full_seq = prompt_ids;
                std::string tool_raw, utf8_buf, raw_gen;
                bool in_think = false, in_tools = false, hit_eos = false;
                int think_toks = 0, gen_toks = 0;
                std::string finish_reason = "length";

                auto tg0 = std::chrono::steady_clock::now();
                for (int g = 0; g < max_tokens && eng.cur_pos < eng.max_ctx - 1; ++g) {
                    eng.copy_logits_to_host(h_logits.data());
                    int32_t next_tok = sampler.sample(h_logits.data(), eng.hp.n_vocab, sp);

                    if (in_think && sp.thinking_budget_tokens > 0 && think_toks >= sp.thinking_budget_tokens &&
                        next_tok != NanoTokenizer::TOK_THINK_END) {
                        next_tok = NanoTokenizer::TOK_THINK_END;
                    }

                    full_seq.push_back(next_tok);
                    gen_toks++;

                    if (next_tok == NanoTokenizer::TOK_EOS) {
                        if (eng.cur_pos < eng.max_ctx - 1) eng.forward_logits(&next_tok, 1);
                        raw_gen += "</s>";
                        hit_eos = true;
                        finish_reason = in_tools ? "tool_calls" : "stop";
                        break;
                    }
                    if (next_tok == NanoTokenizer::TOK_THINK) {
                        in_think = true;
                        raw_gen += "[THINK]";
                        utf8_buf.clear();
                    } else if (next_tok == NanoTokenizer::TOK_THINK_END) {
                        in_think = false;
                        raw_gen += "[/THINK]";
                        utf8_buf.clear();
                    } else if (next_tok == NanoTokenizer::TOK_TCALLS) {
                        in_tools = true;
                        raw_gen += "[TOOL_CALLS]";
                        if (!tool_raw.empty()) tool_raw += "[TOOL_CALLS]";
                    } else if (in_tools) {
                        if (next_tok == NanoTokenizer::TOK_CALL_ID) { tool_raw += "[CALL_ID]"; raw_gen += "[CALL_ID]"; }
                        else if (next_tok == NanoTokenizer::TOK_ARGS) { tool_raw += "[ARGS]"; raw_gen += "[ARGS]"; }
                        else { std::string s = tok.decode_token(next_tok); tool_raw += s; raw_gen += s; }
                    } else {
                        if (in_think) think_toks++;
                        std::string s = tok.decode_token(next_tok);
                        raw_gen += s;
                        utf8_buf += s;
                        // Flush complete UTF-8 sequences only (never split multi-byte emojis/UTF-8 across SSE chunks)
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
                            if (in_think) send_chunk(json({{"reasoning_content", piece}}), nullptr);
                            else          send_chunk(json({{"content", piece}}), nullptr);
                        }
                    }

                    if (g + 1 < max_tokens && eng.cur_pos < eng.max_ctx - 1) {
                        eng.forward_logits(&next_tok, 1);
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

                if (hit_eos) {
                    eng.save_snapshot(eng.snap_turn, prompt_str + raw_gen, full_seq);
                }

                if (in_tools && !tool_raw.empty()) {
                    send_chunk(json({{"tool_calls", parse_mistral5_tool_calls(tool_raw)}}), nullptr);
                    finish_reason = "tool_calls";
                }
                json usage = {
                    {"prompt_tokens", (int)prompt_ids.size()},
                    {"completion_tokens", gen_toks},
                    {"total_tokens", (int)prompt_ids.size() + gen_toks}
                };
                json timings = {
                    {"cache_n", cached_n},
                    {"prompt_n", pp_eval},
                    {"prompt_ms", pp_ms},
                    {"prompt_per_second", pp_ms > 0 ? (pp_eval * 1000.0 / pp_ms) : 0.0},
                    {"predicted_n", gen_toks},
                    {"predicted_ms", tg_ms},
                    {"predicted_per_second", tg_ms > 0 ? (gen_toks * 1000.0 / tg_ms) : 0.0}
                };
                send_chunk(json::object(), finish_reason, &usage, &timings);
                const char* done = "data: [DONE]\n\n";
                sink.write(done, strlen(done));
                sink.done();
                return false;
            });
    });

    fprintf(stderr, "strata-nano HTTP server listening on http://%s:%d (alias=%s, max_ctx=%d, max_batch=%d)\n",
            host.c_str(), port, alias.c_str(), eng.max_ctx, eng.max_batch);
    svr.listen(host, port);
    return 0;
}

} // namespace strata::nano
