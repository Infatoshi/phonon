#include "engine.hpp"

#include <algorithm>
#include <cmath>

namespace pa {

static const std::vector<int> SYS_OPEN = { 200002, 200004 };
static const std::vector<int> EFFORT_TURN = { 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010 };
static const std::vector<int> USER_OPEN = { 200000, 200004 };
static const std::vector<int> ASSISTANT_PREFIX = { 200001, 200004 };
static const char * DEFAULT_SYSTEM = "Transcribe the spoken audio accurately in the exact language spoken; never translate.";

Mem read_mem() {
    Mem m;
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return m;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "VmRSS:", 6)) m.rss_kb = atol(line + 6);
        else if (!strncmp(line, "VmHWM:", 6)) m.hwm_kb = atol(line + 6);
    }
    fclose(f);
    return m;
}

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

void Engine::load(const std::string & model_dir, const std::string & spv_dir, int topk, size_t cache_bytes, int io_threads) {
    const double t0 = now_ms();
    dir = model_dir;
    gpu.init(spv_dir);
    if (!tok.load(dir + "/tokenizer.json")) die("tokenizer load failed");
    dec.load(&gpu, dir, topk, cache_bytes, io_threads);
    tower.init(dir);
    for (const char * k : { "lin_4_1", "lin_2_8", "lin_4_8", "lin_dq", "moe_1", "moe_4", "moe_18", "moe_dq", "attn_res", "rmsnorm",
                            "ctrl_down", "ctrl_out", "sconv", "qk_post", "attn", "argmax1", "argmax2", "copy", "gemm",
                            "layernorm", "tower_attn" })
        gpu.pipe(k);
    load_ms = now_ms() - t0;
}

std::vector<int> Engine::prompt_ids(int n_aud, int * a0) {
    std::vector<int> ids = SYS_OPEN;
    const std::vector<int> s = tok.encode(DEFAULT_SYSTEM);
    ids.insert(ids.end(), s.begin(), s.end());
    ids.push_back(END_MESSAGE);
    ids.insert(ids.end(), EFFORT_TURN.begin(), EFFORT_TURN.end());
    ids.insert(ids.end(), USER_OPEN.begin(), USER_OPEN.end());
    *a0 = (int) ids.size();
    for (int i = 0; i < n_aud; ++i) ids.push_back(AUDIO_TOKEN);
    ids.push_back(END_MESSAGE);
    ids.insert(ids.end(), ASSISTANT_PREFIX.begin(), ASSISTANT_PREFIX.end());
    return ids;
}

static std::string strip(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

std::string Engine::transcribe(const std::vector<float> & wav, const std::string & draft, int max_new, Stats * st,
                               std::vector<int> * out_ids) {
    Stats s;
    const double t0 = now_ms();
    s.audio_s = wav.size() / 16000.0;
    gpu.prof.phase = "enc  ";
    const int n_aud = tower.encode(gpu, dec, wav, &s.enc);
    s.mem_after_enc = read_mem();
    VLOG("encoded %d audio rows", n_aud);
    const double t1 = now_ms();
    gpu.prof.phase = "pre  ";
    int a0 = 0;
    const std::vector<int> ids = prompt_ids(n_aud, &a0);
    const int prompt_len = (int) ids.size();
    if (prompt_len + max_new + spec_k + 2 > CTX) max_new = std::max(0, CTX - prompt_len - spec_k - 2);
    dec.reset_ring();
    dec.ex.reset_stats();
    int cur = -1;
    for (int c0 = 0; c0 < prompt_len; c0 += TM) {
        const int c1 = std::min(prompt_len, c0 + TM);
        const std::vector<int> chunk(ids.begin() + c0, ids.begin() + c1);
        const int as = std::max(a0, c0), ae = std::min(a0 + n_aud, c1);
        const int na = std::max(0, ae - as);
        const bool last = c1 == prompt_len;
        const auto r = dec.forward(chunk, c0, as - c0, na, as - a0, last ? c1 - c0 - 1 : -1, { {} }, &s.pre);
        if (last) cur = r[0];
        VLOG("prefill rows %d..%d done", c0, c1);
    }
    s.pre_hits = dec.ex.hits; s.pre_miss = dec.ex.misses; s.pre_read_ms = dec.ex.read_ms; s.pre_bytes = dec.ex.bytes_read;
    dec.ex.reset_stats();
    const double t2 = now_ms();
    gpu.prof.phase = draft.empty() ? "ar   " : "spec ";
    std::vector<int> gen;
    int pos = prompt_len;
    if (!draft.empty()) {
        std::vector<int> d = tok.encode(strip(draft));
        if ((int) d.size() > max_new) d.resize(max_new);
        size_t dpos = (!d.empty() && cur == d[0]) ? 1 : 0;
        while ((int) gen.size() < max_new && !is_stop(cur)) {
            gen.push_back(cur);
            if ((int) gen.size() >= max_new) break;
            std::vector<int> cand(d.begin() + std::min(dpos, d.size()), d.begin() + std::min(dpos + spec_k, d.size()));
            if (cand.empty()) {
                cur = dec.forward({ cur }, pos, 0, 0, 0, 0, { ban_list(gen) }, &s.dec)[0];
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
            const std::vector<int> preds = dec.forward(chunk, pos, 0, 0, 0, 0, bans, &s.dec);
            VLOG("verify pass of %zu rows at %d", chunk.size(), pos);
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
            cur = dec.forward({ cur }, pos, 0, 0, 0, 0, { ban_list(gen) }, &s.dec)[0];
            VLOG("AR step at %d -> %d", pos, cur);
            ++pos;
            ++s.passes;
        }
    }
    const double t3 = now_ms();
    s.dec_hits = dec.ex.hits; s.dec_miss = dec.ex.misses; s.dec_read_ms = dec.ex.read_ms; s.dec_bytes = dec.ex.bytes_read;
    const std::string text = strip(tok.decode(gen));
    s.n_aud = n_aud;
    s.prompt_tokens = prompt_len;
    s.new_tokens = (int) gen.size();
    s.enc_ms = t1 - t0;
    s.prefill_ms = t2 - t1;
    s.dec_ms = t3 - t2;
    s.total_ms = t3 - t0;
    s.mem_end = read_mem();
    s.gpu_alloc_now = gpu.alloc_now;
    s.gpu_alloc_peak = gpu.alloc_peak;
    if (st) *st = s;
    if (out_ids) *out_ids = gen;
    return text;
}

// decode/verify bit-identity: n AR steps vs one verify pass over the same tokens (logits compared bitwise)
bool Engine::selftest(const std::vector<float> & wav, int n) {
    std::vector<int> gen;
    Stats s;
    transcribe(wav, "", 1, &s, &gen);  // prefill + first token
    const int pos0 = s.prompt_tokens;
    const float * A = (const float *) dec.arena.p;
    std::vector<int> toks = { gen[0] };
    std::vector<std::vector<float>> ar_lg;
    // snapshot the ring so the verify pass starts from the same conv history (positions pos0..)
    std::vector<uint8_t> ring0(dec.ring.p, dec.ring.p + dec.ring.size);
    for (int i = 0; i < n; ++i) {
        const int nxt = dec.forward({ toks.back() }, pos0 + i, 0, 0, 0, 0, { {} }, nullptr, true)[0];
        ar_lg.emplace_back(A + dec.o_logits, A + dec.o_logits + VOCAB);
        if (i + 1 < n) toks.push_back(nxt);
    }
    memcpy(dec.ring.p, ring0.data(), ring0.size());
    dec.forward(toks, pos0, 0, 0, 0, 0, std::vector<std::vector<int>>(n), nullptr, true);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        float ld = 0;
        int ndiff = 0;
        for (int c = 0; c < VOCAB; ++c) {
            const float d = fabsf(ar_lg[i][c] - A[dec.o_logits + (size_t) i * Decoder::LOGIT_STRIDE + c]);
            ld = std::max(ld, d);
            ndiff += d != 0;
        }
        printf("row %d: token %d, logits max |AR - verify| %.3g (%d differ)\n", i, toks[i], ld, ndiff);
        ok = ok && ld == 0;
    }
    printf("selftest %s\n", ok ? "PASS (verify pass bit-identical to AR decode)" : "FAIL");
    return ok;
}

static void write_bin(const std::string & path, const float * p, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) die("cannot write %s", path.c_str());
    fwrite(p, 4, n, f);
    fclose(f);
}

void Engine::dump(const std::vector<float> & wav, const std::string & outdir) {
    std::vector<float> mel;
    EncStats es;
    const int n_aud = tower.encode(gpu, dec, wav, &es, &mel);
    const float * A = (const float *) dec.arena.p;
    write_bin(outdir + "/mel.bin", mel.data(), mel.size());
    write_bin(outdir + "/aud.bin", A + dec.o_aud, (size_t) n_aud * W);
    int a0 = 0;
    const std::vector<int> ids = prompt_ids(n_aud, &a0);
    const int T = (int) ids.size();
    if (T > TM) die("dump prompt too long");
    dec.reset_ring();
    const auto r = dec.forward(ids, 0, a0, n_aud, 0, T - 1, { {} }, nullptr, true);
    std::vector<float> vis((size_t) (NVISIT + 1) * T * W);
    for (int v = 0; v <= NVISIT; ++v) memcpy(&vis[(size_t) v * T * W], A + dec.slot(v), (size_t) T * W * 4);
    write_bin(outdir + "/visits.bin", vis.data(), vis.size());
    write_bin(outdir + "/logits.bin", A + dec.o_logits, VOCAB);
    FILE * f = fopen((outdir + "/ids.txt").c_str(), "w");
    for (int x : ids) fprintf(f, "%d\n", x);
    fprintf(f, "argmax %d\n", r[0]);
    fclose(f);
    printf("dump: N_aud %d, prompt %d, argmax %d -> %s\n", n_aud, T, r[0], outdir.c_str());
}

}  // namespace pa
