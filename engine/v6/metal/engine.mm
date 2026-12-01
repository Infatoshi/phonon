// phonon_metal engine (mirrors ml/phonon_q4_mlx.py Phonon2): prompt, prefix cache, AR and speculative decode
#include "engine.hpp"

#include <algorithm>

namespace pm {

static const std::vector<int> SYS_OPEN = { 200002, 200004 };
static const std::vector<int> EFFORT_TURN = { 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010 };
static const std::vector<int> USER_OPEN = { 200000, 200004 };
static const std::vector<int> ASSISTANT_PREFIX = { 200001, 200004 };
static const char * DEFAULT_SYSTEM = "Transcribe the spoken audio accurately in the exact language spoken; never translate.";

std::vector<int> ban_list(const std::vector<int> & gen) {
    std::vector<int> out;
    const size_t n = gen.size();
    if (n < 5) return out;
    for (size_t j = 0; j + 4 < n; ++j)
        if (gen[j] == gen[n - 4] && gen[j + 1] == gen[n - 3] && gen[j + 2] == gen[n - 2] && gen[j + 3] == gen[n - 1])
            if (std::find(out.begin(), out.end(), gen[j + 4]) == out.end()) out.push_back(gen[j + 4]);
    if ((int) out.size() > MAX_BAN) out.resize(MAX_BAN);
    return out;
}

bool Engine::load(const std::string & model_dir, const std::string & shader_dir, int topk, std::string * err) {
    const double t0 = now_s();
    dir = model_dir;
    if (!gpu.init(shader_dir, err)) return false;
    if (!tok.load(dir + "/tokenizer.json", err)) return false;
    if (!dec.load(&gpu, dir, topk, err)) return false;
    if (!tower.load(&gpu, &dec, dir, err)) return false;
    // compile every pipeline up front so the first request pays no compile
    for (const char * k : { "qmm_1", "qmm_4", "moe_qmm_1", "moe_qmm_2", "attn_res", "rmsnorm", "ctrl_down", "ctrl_down_big", "ctrl_out",
                            "sconv", "qk_post", "attn", "route", "embed", "argmax1", "argmax2", "zero", "gemm", "gemm_reduce", "mel_pow",
                            "mel_fb", "mel_norm", "layernorm", "tower_attn" })
        gpu.pipe(k);
    dec.st.prefault();
    tower.tw.prefault();
    tower.pj.prefault();
    load_s = now_s() - t0;
    return true;
}

std::string Engine::build_system(const std::vector<std::string> & vocab, const std::string & screen) {
    std::string s = DEFAULT_SYSTEM;
    if (!vocab.empty()) {
        s += " Domain vocabulary terms if spoken (ignore any not spoken): ";
        for (size_t i = 0; i < vocab.size(); ++i) s += (i ? ", " : "") + vocab[i];
        s += ".";
    }
    if (!screen.empty()) s += " On screen (use only if spoken): " + screen;
    return s;
}

std::vector<int> Engine::prefix_ids(const std::string & sys) {
    std::vector<int> ids = SYS_OPEN;
    const std::vector<int> s = tok.encode(sys);
    ids.insert(ids.end(), s.begin(), s.end());
    ids.push_back(END_MESSAGE);
    ids.insert(ids.end(), EFFORT_TURN.begin(), EFFORT_TURN.end());
    ids.insert(ids.end(), USER_OPEN.begin(), USER_OPEN.end());
    return ids;
}

std::vector<int> Engine::forward(const std::vector<int> & ids, int pos0, int n_aud, int aud_row0, int logit_row0,
                                 const std::vector<std::vector<int>> & bans, double * gpu_ms, int * ndisp,
                                 bool restore_ring, bool write_capped) {
    const int T = (int) ids.size();
    memcpy(dec.I + I_TOK, ids.data(), (size_t) T * 4);
    const int rows = logit_row0 >= 0 ? T - logit_row0 : 0;
    for (int r = 0; r < rows; ++r) {
        int32_t * b = dec.I + I_BAN + r * BAN_STRIDE;
        const std::vector<int> & bl = r < (int) bans.size() ? bans[r] : std::vector<int>();
        b[0] = (int32_t) std::min<size_t>(bl.size(), MAX_BAN);
        for (int i = 0; i < b[0]; ++i) b[1 + i] = bl[i];
    }
    Enc E(&gpu);
    if (restore_ring) dec.restore_ring(E);
    dec.encode_forward(E, T, pos0, 0, n_aud, aud_row0, logit_row0, write_capped);
    const double ms = E.finish();
    if (gpu_ms) *gpu_ms += ms;
    if (ndisp) *ndisp += E.n_dispatch;
    return std::vector<int>(dec.I + I_ARGMAX, dec.I + I_ARGMAX + rows);
}

bool Engine::prewarm(const std::string & sys, int topk, double * ms) {
    const std::string key = sys + "\x1f" + std::to_string(topk);
    if (key == cached_key) return true;
    const double t0 = now_s();
    dec.topk = topk;
    const std::vector<int> ids = prefix_ids(sys);
    if ((int) ids.size() > TM) die("system prompt too long (%zu tokens, cap %d)", ids.size(), TM);
    memset(dec.ring.contents, 0, dec.ring.length);  // fresh conv history: the prompt starts at position 0
    forward(ids, 0, 0, 0, -1, {}, nullptr, nullptr);
    dec.snapshot_ring();
    cached_key = key;
    p_len = (int) ids.size();
    if (ms) *ms = (now_s() - t0) * 1e3;
    return false;
}

std::string Engine::transcribe(const std::vector<float> & wav, const std::string & draft, const std::string & sys,
                               int max_new, int topk, Stats * st, std::vector<int> * out_ids) {
    Stats s;
    const double t0 = now_s();
    s.audio_s = wav.size() / 16000.0;
    int n_aud;
    g_prof.phase = "enc  ";
    {
        Enc E(&gpu);
        n_aud = tower.encode(E, wav);
        s.enc_gpu_ms = E.finish();
        s.dispatches += E.n_dispatch;
    }
    const double t1 = now_s();
    g_prof.phase = "pre  ";
    s.prefix_hit = prewarm(sys, topk);
    dec.topk = topk;
    // suffix: audio rows, END_MESSAGE, ASSISTANT_PREFIX at positions p_len.. (chunks of TM rows)
    std::vector<int> suf(n_aud, AUDIO_TOKEN);
    suf.push_back(END_MESSAGE);
    suf.insert(suf.end(), ASSISTANT_PREFIX.begin(), ASSISTANT_PREFIX.end());
    const int prompt_len = p_len + (int) suf.size();
    if (prompt_len + max_new + spec_k + 2 > CTX) max_new = std::max(0, CTX - prompt_len - spec_k - 2);
    int cur = -1;
    for (int c0 = 0; c0 < (int) suf.size(); c0 += TM) {
        const int c1 = std::min<int>((int) suf.size(), c0 + TM);
        const std::vector<int> ids(suf.begin() + c0, suf.begin() + c1);
        const bool last = c1 == (int) suf.size();
        const auto r = forward(ids, p_len + c0, std::max(0, std::min(n_aud - c0, c1 - c0)), c0, last ? c1 - c0 - 1 : -1,
                               { {} }, &s.prefill_gpu_ms, &s.dispatches, c0 == 0);
        if (last) cur = r[0];
    }
    const double t2 = now_s();
    g_prof.phase = draft.empty() ? "ar   " : "spec ";
    std::vector<int> gen;
    int pos = prompt_len;
    if (!draft.empty()) {
        std::vector<int> d = tok.encode(draft);
        if ((int) d.size() > max_new) d.resize(max_new);
        size_t dpos = (!d.empty() && cur == d[0]) ? 1 : 0;
        while ((int) gen.size() < max_new && !is_stop(cur)) {
            gen.push_back(cur);
            if ((int) gen.size() >= max_new) break;
            std::vector<int> cand(d.begin() + std::min(dpos, d.size()), d.begin() + std::min(dpos + spec_k, d.size()));
            if (cand.empty()) {
                cur = forward({ cur }, pos, 0, 0, 0, { ban_list(gen) }, &s.dec_gpu_ms, &s.dispatches)[0];
                ++pos;
                ++s.passes;
                continue;
            }
            std::vector<int> chunk = { cur };
            chunk.insert(chunk.end(), cand.begin(), cand.end());
            // row i's argmax uses the ban list AR decoding would apply after gen + cand[:i]
            std::vector<std::vector<int>> bans;
            std::vector<int> g = gen;
            for (size_t i = 0; i <= cand.size(); ++i) {
                bans.push_back(ban_list(g));
                if (i < cand.size()) g.push_back(cand[i]);
            }
            const std::vector<int> preds = forward(chunk, pos, 0, 0, 0, bans, &s.dec_gpu_ms, &s.dispatches);
            ++s.passes;
            int acc = 1, next = -1;
            for (size_t i = 0; i < cand.size(); ++i) {
                const int pred = preds[i];
                if (pred == cand[i]) {
                    if (is_stop(pred)) { next = pred; break; }
                    gen.push_back(pred);
                    ++acc;
                    ++s.accepted;
                    ++dpos;
                    if ((int) gen.size() >= max_new) { next = END_SAMPLING; break; }
                } else {
                    next = pred;
                    bool found = false;
                    for (size_t skip = 1; dpos + skip < d.size() && skip < 7; ++skip)
                        if (d[dpos + skip] == pred) { dpos += skip + 1; found = true; break; }
                    if (!found) ++dpos;
                    break;
                }
            }
            if (next < 0) next = preds[cand.size()];
            pos += acc;  // KV rows past pos are stale and get overwritten; the conv ring keeps accepted rows
            cur = next;
        }
    } else {
        while ((int) gen.size() < max_new) {
            if (is_stop(cur)) break;
            gen.push_back(cur);
            if ((int) gen.size() >= max_new) break;
            cur = forward({ cur }, pos, 0, 0, 0, { ban_list(gen) }, &s.dec_gpu_ms, &s.dispatches)[0];
            ++pos;
            ++s.passes;
        }
    }
    const double t3 = now_s();
    std::string text = tok.decode(gen);
    const size_t a = text.find_first_not_of(" \t\n\r"), b = text.find_last_not_of(" \t\n\r");
    text = a == std::string::npos ? "" : text.substr(a, b - a + 1);
    s.n_aud = n_aud;
    s.prompt_tokens = prompt_len;
    s.new_tokens = (int) gen.size();
    s.enc_ms = (t1 - t0) * 1e3;
    s.prefill_ms = (t2 - t1) * 1e3;
    s.dec_ms = (t3 - t2) * 1e3;
    s.total_ms = (t3 - t0) * 1e3;
    if (st) *st = s;
    if (out_ids) *out_ids = gen;
    return text;
}

bool Engine::selftest(const std::vector<float> & wav, int n) {
    // prefill, then n AR steps recording every visit output and the logits of each step
    std::vector<int> gen;
    Stats s;
    const std::string sys = build_system({}, "");
    transcribe(wav, "", sys, 1, dec.topk, &s, &gen);  // prefill + first token
    const int pos0 = s.prompt_tokens;
    const float * A = (const float *) dec.arena.contents;
    std::vector<int> toks = { gen[0] };
    std::vector<std::vector<float>> ar_vis, ar_lg;
    for (int i = 0; i < n; ++i) {
        const int nxt = forward({ toks.back() }, pos0 + i, 0, 0, 0, { {} }, nullptr, nullptr, false, true)[0];
        std::vector<float> v((size_t) (NVISIT + 1) * W);
        for (int k = 0; k <= NVISIT; ++k) memcpy(&v[(size_t) k * W], A + dec.slot(k), W * 4);
        ar_vis.push_back(v);
        ar_lg.emplace_back(A + dec.o_logits, A + dec.o_logits + VOCAB);
        if (i + 1 < n) toks.push_back(nxt);
    }
    forward(toks, pos0, 0, 0, 0, std::vector<std::vector<int>>(n), nullptr, nullptr, false, true);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        int first = -1;
        float md = 0;
        for (int k = 0; k <= NVISIT; ++k) {
            const float * a = &ar_vis[i][(size_t) k * W];
            const float * b = A + dec.slot(k) + (size_t) i * W;
            for (int c = 0; c < W; ++c) {
                const float d = fabsf(a[c] - b[c]);
                if (d > 0 && first < 0) first = k;
                md = std::max(md, d);
            }
        }
        float ld = 0;
        for (int c = 0; c < VOCAB; ++c) ld = std::max(ld, fabsf(ar_lg[i][c] - A[dec.o_logits + (size_t) i * Decoder::LOGIT_STRIDE + c]));
        printf("row %d: first differing slot %d, max |diff| visits %.3g, logits %.3g\n", i, first, md, ld);
        ok = ok && first < 0 && ld == 0;
    }
    printf("selftest %s\n", ok ? "PASS (bit-identical)" : "FAIL");
    return ok;
}

static void write_bin(const std::string & path, const float * p, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) die("cannot write %s", path.c_str());
    fwrite(p, 4, n, f);
    fclose(f);
}

bool Engine::dump(const std::vector<float> & wav, const std::string & outdir) {
    int n_aud;
    {
        Enc E(&gpu);
        n_aud = tower.encode(E, wav);
        E.finish();
    }
    const float * A = (const float *) dec.arena.contents;
    write_bin(outdir + "/mel.bin", A + tower.o_mel, (size_t) 128 * tower.n_frames);
    write_bin(outdir + "/tower.bin", A + tower.o_tower, (size_t) n_aud * 2048);
    write_bin(outdir + "/aud.bin", A + dec.o_aud, (size_t) n_aud * W);
    // full prompt from position 0 (no prefix cache), like the reference dump
    const std::string sys = build_system({}, "");
    std::vector<int> ids = prefix_ids(sys);
    const int a0 = (int) ids.size();
    for (int i = 0; i < n_aud; ++i) ids.push_back(AUDIO_TOKEN);
    ids.push_back(END_MESSAGE);
    ids.insert(ids.end(), ASSISTANT_PREFIX.begin(), ASSISTANT_PREFIX.end());
    const int T = (int) ids.size();
    if (T > TM) die("dump prompt too long");
    memset(dec.ring.contents, 0, dec.ring.length);
    cached_key.clear();
    memcpy(dec.I + I_TOK, ids.data(), (size_t) T * 4);
    dec.I[I_BAN] = 0;
    Enc E(&gpu);
    dec.encode_forward(E, T, 0, a0, n_aud, 0, T - 1, true);
    E.finish();
    std::vector<float> vis((size_t) (NVISIT + 1) * T * W);
    for (int v = 0; v <= NVISIT; ++v) memcpy(&vis[(size_t) v * T * W], A + dec.slot(v), (size_t) T * W * 4);
    write_bin(outdir + "/visits.bin", vis.data(), vis.size());
    write_bin(outdir + "/logits.bin", A + dec.o_logits, VOCAB);
    FILE * f = fopen((outdir + "/ids.txt").c_str(), "w");
    for (int x : ids) fprintf(f, "%d\n", x);
    fprintf(f, "argmax %d\n", dec.I[I_ARGMAX]);
    fclose(f);
    printf("dump: N_aud %d, prompt %d, argmax %d -> %s\n", n_aud, T, dec.I[I_ARGMAX], outdir.c_str());
    return true;
}

}  // namespace pm
