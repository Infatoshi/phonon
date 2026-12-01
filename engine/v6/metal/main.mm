// phonon_metal: Phonon v6 (E=80 Q4_g64) speech-to-text on Apple Silicon in Objective-C++ and Metal.
//
//   phonon_metal [--model DIR] --wav WAV [--draft TEXT] [--topk 4] [--max-new 160] [--k 16]
//                [--vocab a,b] [--screen TEXT] [--bench [N]] [--both] [--json]
//   phonon_metal [--model DIR] --serve PORT          local HTTP server (/health, /v1/prewarm, /v1/dictate)
//   phonon_metal [--model DIR] --wav WAV --dump DIR  parity dumps (mel, tower, audio rows, visits, logits)
//
//   --draft TEXT   speculative draft (e.g. the Parakeet transcript); output is identical to AR decoding
//   --both         run AR and speculative decoding and compare (EXACT=True when identical)
//   --bench N      N timed runs after one warm-up run; prints medians
//   --shaders DIR  directory with shared.h / v6.metal / audio.metal (default: next to the binary)
#include "bench.hpp"
#include "server.hpp"

#include <algorithm>
#include <mach-o/dyld.h>

using namespace pm;

static std::string exe_dir() {
    char buf[4096];
    uint32_t n = sizeof buf;
    if (_NSGetExecutablePath(buf, &n) != 0) return ".";
    char real[PATH_MAX];
    if (!realpath(buf, real)) return ".";
    std::string s = real;
    return s.substr(0, s.rfind('/'));
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

struct Run {
    std::string text;
    std::vector<int> ids;
    std::vector<Stats> st;
    Stats med() const {
        Stats m = st.back();
        auto col = [&](double Stats::*f) { std::vector<double> v; for (auto & s : st) v.push_back(s.*f); return median(v); };
        m.enc_ms = col(&Stats::enc_ms); m.prefill_ms = col(&Stats::prefill_ms); m.dec_ms = col(&Stats::dec_ms);
        m.total_ms = col(&Stats::total_ms); m.enc_gpu_ms = col(&Stats::enc_gpu_ms);
        m.prefill_gpu_ms = col(&Stats::prefill_gpu_ms); m.dec_gpu_ms = col(&Stats::dec_gpu_ms);
        return m;
    }
};

static std::string json_str(const std::string & s) {
    NSData * d = [NSJSONSerialization dataWithJSONObject:@[ [NSString stringWithUTF8String:s.c_str()] ] options:0 error:nil];
    const std::string a((const char *) d.bytes, d.length);  // ["..."]
    return a.substr(1, a.size() - 2);
}

static void print_stats(const char * tag, const Stats & s, double peak_gb, bool json, const std::string & text) {
    if (json) {
        printf("{\"mode\":\"%s\",\"audio_s\":%.2f,\"audio_tokens\":%d,\"prompt_tokens\":%d,\"new_tokens\":%d,"
               "\"enc_ms\":%.2f,\"prefill_ms\":%.2f,\"dec_ms\":%.2f,\"step_ms\":%.2f,\"total_ms\":%.2f,\"passes\":%d,"
               "\"accepted\":%d,\"enc_gpu_ms\":%.2f,\"prefill_gpu_ms\":%.2f,\"dec_gpu_ms\":%.2f,\"dispatches\":%d,"
               "\"peak_gb\":%.2f,\"text\":%s}\n",
               tag, s.audio_s, s.n_aud, s.prompt_tokens, s.new_tokens, s.enc_ms, s.prefill_ms, s.dec_ms, s.step_ms(),
               s.total_ms, s.passes, s.accepted, s.enc_gpu_ms, s.prefill_gpu_ms, s.dec_gpu_ms, s.dispatches, peak_gb,
               json_str(text).c_str());
        return;
    }
    fprintf(stderr,
            "[%s] audio %.2fs (%d frames, prompt %d tok%s) | enc %.1f ms | prefill %.1f ms | decode %d tok in %.1f ms "
            "(%d passes, %.2f ms/pass%s) | total %.1f ms | gpu enc %.1f / prefill %.1f / dec %.1f ms | peak Metal %.2f GB\n",
            tag, s.audio_s, s.n_aud, s.prompt_tokens, s.prefix_hit ? ", prefix hit" : "", s.enc_ms, s.prefill_ms,
            s.new_tokens, s.dec_ms, s.passes, s.step_ms(),
            s.accepted ? (", " + std::to_string(s.accepted) + " accepted").c_str() : "", s.total_ms, s.enc_gpu_ms,
            s.prefill_gpu_ms, s.dec_gpu_ms, peak_gb);
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        std::string model = std::string(getenv("HOME") ? getenv("HOME") : "") +
                            "/Library/Application Support/Phonon/models/phonon_v6_e80_q4_g64";
        std::string wav_path, draft, dump_dir, vocab_s, screen, shaders = exe_dir();
        int topk = 4, max_new = 160, k = 16, bench = 0, port = 0, selftest = 0, kb = 0, pager = 0, eng_policy = 0;
        bool both = false, json = false, have_draft = false, prof = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) die("%s needs a value", a.c_str()); return argv[++i]; };
            if (a == "--model") model = next();
            else if (a == "--wav") wav_path = next();
            else if (a == "--draft") { draft = next(); have_draft = true; }
            else if (a == "--topk") topk = std::stoi(next());
            else if (a == "--max-new") max_new = std::stoi(next());
            else if (a == "--k") k = std::stoi(next());
            else if (a == "--vocab") vocab_s = next();
            else if (a == "--screen") screen = next();
            else if (a == "--shaders") shaders = next();
            else if (a == "--dump") dump_dir = next();
            else if (a == "--serve") port = std::stoi(next());
            else if (a == "--both") both = true;
            else if (a == "--selftest") selftest = std::stoi(next());
            else if (a == "--prof") prof = true;
            else if (a == "--kbench") kb = std::stoi(next());
            else if (a == "--json") json = true;
            else if (a == "--pager") pager = std::stoi(next());
            else if (a == "--pager-policy") eng_policy = next() == "lfu" ? 1 : 0;
            else if (a == "--bench") bench = (i + 1 < argc && isdigit(argv[i + 1][0])) ? std::stoi(argv[++i]) : 5;
            else if (a == "-h" || a == "--help") {
                fprintf(stderr, "usage: phonon_metal [--model DIR] (--wav WAV [--draft TEXT] [--topk 4] [--max-new 160] "
                                "[--k 16] [--vocab a,b] [--screen TEXT] [--bench [N]] [--both] [--json] [--dump DIR] | --serve PORT)\n");
                return 0;
            } else die("unknown argument %s (see --help)", a.c_str());
        }
        if (topk < 1 || topk > 6) die("--topk must be 1..6");
        if (k < 1 || k > SMALL_T - 1) die("--k must be 1..%d", SMALL_T - 1);
        Engine eng;
        eng.spec_k = k;
        eng.dec.pager_slots = pager;  // --pager N: model dir written by ios/pack_experts, N expert cache slots
        eng.dec.pager.policy = eng_policy;
        std::string err;
        if (!eng.load(model, shaders, topk, &err)) die("%s", err.c_str());
        fprintf(stderr, "phonon_metal: %s loaded in %.2f s (weights mmapped, %zu pipelines)\n",
                eng.gpu.dev.name.UTF8String, eng.load_s, eng.gpu.ps.size());
        if (port) return serve(eng, port, topk);
        if (kb) { kbench(eng, kb); return 0; }
        if (wav_path.empty()) die("need --wav or --serve (see --help)");
        std::vector<float> wav;
        if (!load_wav(wav_path, wav, &err)) die("%s", err.c_str());
        if (!dump_dir.empty()) return eng.dump(wav, dump_dir) ? 0 : 1;
        if (selftest) return eng.selftest(wav, std::min(selftest, SMALL_T)) ? 0 : 2;
        if (prof) {  // one warm run, then every dispatch timed on its own (adds per-dispatch overhead)
            const std::string sys0 = Engine::build_system({}, "");
            Stats s;
            eng.transcribe(wav, draft, sys0, max_new, topk, &s);
            g_prof.on = true;
            eng.transcribe(wav, draft, sys0, max_new, topk, &s);
            g_prof.on = false;
            std::vector<std::pair<double, std::string>> rows;
            double tot = 0;
            for (auto & kv : g_prof.ms) { rows.push_back({ kv.second.first, kv.first }); tot += kv.second.first; }
            std::sort(rows.rbegin(), rows.rend());
            printf("%-28s %10s %8s %10s\n", "phase kernel", "GPU ms", "calls", "us/call");
            for (auto & r : rows)
                printf("%-28s %10.2f %8d %10.1f\n", r.second.c_str(), r.first, g_prof.ms[r.second].second,
                       r.first * 1e3 / g_prof.ms[r.second].second);
            printf("total %.2f ms (passes %d, new tokens %d)\n", tot, s.passes, s.new_tokens);
            return 0;
        }
        std::vector<std::string> vocab;
        for (size_t p = 0; p < vocab_s.size();) {
            size_t e = vocab_s.find(',', p);
            if (e == std::string::npos) e = vocab_s.size();
            std::string t = vocab_s.substr(p, e - p);
            t.erase(0, t.find_first_not_of(' '));
            t.erase(t.find_last_not_of(' ') + 1);
            if (!t.empty()) vocab.push_back(t);
            p = e + 1;
        }
        const std::string sys = Engine::build_system(vocab, screen);
        auto run = [&](const std::string & d) {
            Run r;
            const int n = bench ? bench + 1 : 1;
            for (int i = 0; i < n; ++i) {
                Stats s;
                std::vector<int> ids;
                r.text = eng.transcribe(wav, d, sys, max_new, topk, &s, &ids);
                if (i > 0 && ids != r.ids) die("nondeterministic output across runs");
                r.ids = ids;
                if (!bench || i > 0) r.st.push_back(s);
            }
            return r;
        };
        const double peak = 0;
        if (both) {
            const Run ar = run(""), sp = run(draft);
            const double gb = eng.gpu.dev.currentAllocatedSize / 1e9;
            printf("AR:   %s\nSPEC: %s\nEXACT=%s\n", ar.text.c_str(), sp.text.c_str(), ar.ids == sp.ids ? "True" : "False");
            print_stats("ar", ar.med(), gb, json, ar.text);
            print_stats("spec", sp.med(), gb, json, sp.text);
            if (eng.dec.paged()) {
                const PagerStats & p = eng.dec.pager.st;
                fprintf(stderr, "[pager] %d slots | %ld lookups, hit %.1f%% | %ld misses, %.2f GB read in %.1f ms\n",
                        eng.dec.pager.nslots, p.lookups, p.hit_rate(), p.misses, p.bytes / 1e9, p.read_ms);
            }
            return ar.ids == sp.ids ? 0 : 2;
        }
        (void) peak;
        const Run r = run(have_draft ? draft : "");
        printf("%s\n", r.text.c_str());
        print_stats(have_draft ? "spec" : "ar", r.med(), eng.gpu.dev.currentAllocatedSize / 1e9, json, r.text);
        return 0;
    }
}
