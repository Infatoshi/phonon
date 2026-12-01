// phonon_android: Phonon v6 (E=80 Q4_g64) speech-to-text on Android in pure C++17 + Vulkan compute + NEON, with the
// MoE experts paged from UFS flash through an LRU cache (RSS stays far below the 9.6 GB model).
//
//   phonon_android [--model DIR] --wav WAV [--draft TEXT] [--mode ar|spec|both] [--k 16] [--max-new 160]
//                  [--topk 4] [--cache-mb 1024] [--io-threads 3] [--runs N] [--prof] [--json]
//   phonon_android [--model DIR] --kbench         kernel micro-benchmarks (read roofline, naive, production)
//   phonon_android [--model DIR] --wav WAV --selftest N   AR vs verify bit-identity over N tokens
//   phonon_android [--model DIR] --wav WAV --dump DIR     parity dumps (mel, audio rows, visits, logits)
#include <unistd.h>

#include <algorithm>
#include <cmath>

#include "engine.hpp"

namespace pa { int kbench(Engine & eng, int iters); int iobench(Engine & eng, int nblocks); }
using namespace pa;

static std::string exe_dir() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return ".";
    buf[n] = 0;
    std::string s = buf;
    return s.substr(0, s.rfind('/'));
}

static void print_stats(const char * tag, const Stats & s, const std::string & text, bool json) {
    const double tok_s = s.dec_ms > 0 ? s.new_tokens / (s.dec_ms / 1e3) : 0;
    auto pct = [](uint64_t h, uint64_t m) { return h + m ? 100.0 * h / (double) (h + m) : 0.0; };
    if (json) {
        printf("{\"mode\":\"%s\",\"audio_s\":%.2f,\"audio_tokens\":%d,\"prompt_tokens\":%d,\"new_tokens\":%d,"
               "\"enc_ms\":%.1f,\"prefill_ms\":%.1f,\"dec_ms\":%.1f,\"tok_s\":%.2f,\"passes\":%d,\"accepted\":%d,"
               "\"pre_hit\":%llu,\"pre_miss\":%llu,\"pre_read_ms\":%.1f,\"dec_hit\":%llu,\"dec_miss\":%llu,"
               "\"dec_read_ms\":%.1f,\"vmrss_mb\":%.1f,\"vmhwm_mb\":%.1f,\"gpu_alloc_mb\":%.1f,\"gpu_alloc_peak_mb\":%.1f,"
               "\"text\":\"%s\"}\n",
               tag, s.audio_s, s.n_aud, s.prompt_tokens, s.new_tokens, s.enc_ms, s.prefill_ms, s.dec_ms, tok_s, s.passes,
               s.accepted, (unsigned long long) s.pre_hits, (unsigned long long) s.pre_miss, s.pre_read_ms,
               (unsigned long long) s.dec_hits, (unsigned long long) s.dec_miss, s.dec_read_ms, s.mem_end.rss_kb / 1024.0,
               s.mem_end.hwm_kb / 1024.0, s.gpu_alloc_now / 1048576.0, s.gpu_alloc_peak / 1048576.0, text.c_str());
        return;
    }
    fprintf(stderr,
            "[%s] audio %.2fs (%d frames, prompt %d tok) | enc %.0f ms (mel %.1f, tower load %.0f, gpu %.0f) | "
            "prefill %.0f ms (gpu %.0f, route %.0f, page %.0f; experts hit %llu miss %llu = %.1f%% hit, %.0f MB in %.0f ms = %.2f GB/s) | "
            "decode %d tok in %.0f ms = %.2f tok/s (%d passes%s; gpu %.0f, submit wall %.0f, cpu other %.0f, page %.0f; experts hit %llu miss %llu = %.1f%% hit, "
            "%.0f MB in %.0f ms) | total %.0f ms | VmRSS %.0f MB VmHWM %.0f MB (after enc %.0f/%.0f) | GPU alloc %.0f MB (peak %.0f)\n",
            tag, s.audio_s, s.n_aud, s.prompt_tokens, s.enc_ms, s.enc.mel_ms, s.enc.load_ms, s.enc.gpu_ms, s.prefill_ms,
            s.pre.gpu_ms, s.pre.route_ms, s.pre.page_ms, (unsigned long long) s.pre_hits, (unsigned long long) s.pre_miss,
            pct(s.pre_hits, s.pre_miss), s.pre_bytes / 1e6, s.pre_read_ms,
            s.pre_read_ms > 0 ? s.pre_bytes / 1e6 / s.pre_read_ms : 0.0, s.new_tokens, s.dec_ms, tok_s, s.passes,
            s.accepted ? (", " + std::to_string(s.accepted) + " draft tokens accepted").c_str() : "", s.dec.gpu_ms,
            s.dec.submit_wall_ms, s.dec_ms - s.dec.submit_wall_ms - s.dec.page_ms, s.dec.page_ms, (unsigned long long) s.dec_hits, (unsigned long long) s.dec_miss, pct(s.dec_hits, s.dec_miss),
            s.dec_bytes / 1e6, s.dec_read_ms, s.total_ms, s.mem_end.rss_kb / 1024.0, s.mem_end.hwm_kb / 1024.0,
            s.mem_after_enc.rss_kb / 1024.0, s.mem_after_enc.hwm_kb / 1024.0, s.gpu_alloc_now / 1048576.0,
            s.gpu_alloc_peak / 1048576.0);
}

int main(int argc, char ** argv) {
    pin_to_cpu(7);
    std::string model = "/data/local/tmp/phonon_v6_q4", wav_path, draft, mode = "auto", dump_dir, shaders = exe_dir();
    int topk = 4, max_new = 160, k = 16, runs = 1, selftest = 0, io_threads = 3, kb = 0, iob = 0;
    size_t cache_mb = 1024;
    bool json = false, prof = false, prefill_gemm = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) die("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--wav") wav_path = next();
        else if (a == "--draft") draft = next();
        else if (a == "--mode") mode = next();
        else if (a == "--topk") topk = std::stoi(next());
        else if (a == "--max-new") max_new = std::stoi(next());
        else if (a == "--k") k = std::stoi(next());
        else if (a == "--runs") runs = std::stoi(next());
        else if (a == "--cache-mb") cache_mb = (size_t) std::stoul(next());
        else if (a == "--io-threads") io_threads = std::stoi(next());
        else if (a == "--shaders") shaders = next();
        else if (a == "--dump") dump_dir = next();
        else if (a == "--selftest") selftest = std::stoi(next());
        else if (a == "--kbench") kb = (i + 1 < argc && isdigit(argv[i + 1][0])) ? std::stoi(argv[++i]) : 20;
        else if (a == "--prof") prof = true;
        else if (a == "--iobench") iob = std::stoi(next());
        else if (a == "--json") json = true;
        else if (a == "--prefill-gemm") prefill_gemm = true;        else if (a == "--verbose") g_verbose = true;
        else if (a == "-h" || a == "--help") {
            fprintf(stderr, "see the header of src/main.cpp\n");
            return 0;
        } else die("unknown argument %s", a.c_str());
    }
    if (topk < 1 || topk > MAXK) die("--topk must be 1..%d", MAXK);
    if (k < 1 || k > SMALL_T - 1) die("--k must be 1..%d", SMALL_T - 1);
    Engine eng;
    eng.spec_k = k;
    eng.dec.prefill_gemm = prefill_gemm;    const Mem m0 = read_mem();
    eng.load(model, shaders, topk, cache_mb << 20, io_threads);
    const Mem m1 = read_mem();
    fprintf(stderr, "phonon_android: %s, loaded in %.0f ms: dense %.0f MB resident, expert LRU %d slots x %.2f MB = %.0f MB, "
                    "GPU alloc %.0f MB | expert reads O_DIRECT %s | VmRSS %.0f -> %.0f MB\n",
            eng.gpu.name.c_str(), eng.load_ms, eng.dec.dense.bytes / 1048576.0, eng.dec.ex.nslots,
            eng.dec.ex.stride / 1048576.0, eng.dec.ex.nslots * (double) eng.dec.ex.stride / 1048576.0,
            eng.gpu.alloc_now / 1048576.0, eng.dec.ex.direct_into_slot ? "into GPU slots (zero copy)" : "via bounce buffers",
            m0.rss_kb / 1024.0, m1.rss_kb / 1024.0);
    if (kb || iob) {
        const int rc = kb ? kbench(eng, kb) : iobench(eng, iob);
        fflush(stdout);
        eng.dec.ex.close(eng.gpu);
        return rc;
    }
    if (wav_path.empty()) die("need --wav (or --kbench)");
    std::vector<float> wav;
    std::string err;
    if (!load_wav(wav_path, wav, &err)) die("%s", err.c_str());
    if (!dump_dir.empty()) { eng.dump(wav, dump_dir); return 0; }
    if (selftest) return eng.selftest(wav, std::min(selftest, SMALL_T - 1)) ? 0 : 2;
    std::vector<std::string> modes;
    if (mode == "auto") modes = { draft.empty() ? "ar" : "spec" };
    else if (mode == "both") modes = { "ar", "spec" };
    else modes = { mode };
    std::vector<std::vector<int>> outs;
    for (const std::string & md : modes) {
        if (md == "spec" && draft.empty()) die("--mode spec needs --draft");
        for (int r = 0; r < runs; ++r) {
            Stats s;
            std::vector<int> ids;
            eng.gpu.prof.on = prof && r == runs - 1;
            eng.gpu.prof.ms.clear();
            const std::string text = eng.transcribe(wav, md == "spec" ? draft : "", max_new, &s, &ids);
            printf("%s\n", text.c_str());
            fflush(stdout);
            print_stats((md + " run " + std::to_string(r + 1)).c_str(), s, text, json);
            if (r == runs - 1) outs.push_back(ids);
            if (eng.gpu.prof.on) {
                std::vector<std::pair<double, std::string>> rows;
                double tot = 0;
                for (auto & kv : eng.gpu.prof.ms) { rows.push_back({ kv.second.first, kv.first }); tot += kv.second.first; }
                std::sort(rows.rbegin(), rows.rend());
                fprintf(stderr, "%-24s %10s %8s %10s\n", "phase kernel", "GPU ms", "calls", "us/call");
                for (auto & rr : rows)
                    fprintf(stderr, "%-24s %10.2f %8d %10.1f\n", rr.second.c_str(), rr.first,
                            eng.gpu.prof.ms[rr.second].second, rr.first * 1e3 / eng.gpu.prof.ms[rr.second].second);
                fprintf(stderr, "kernel total %.1f ms\n", tot);
                for (auto & kv : eng.gpu.prof.mhz)
                    fprintf(stderr, "GPU clock %s: %.0f MHz (GPU-time weighted)\n", kv.first.c_str(), kv.second.first / kv.second.second);
                eng.gpu.prof.mhz.clear();
                eng.gpu.prof.on = false;
            }
        }
    }
    if (outs.size() == 2) printf("EXACT=%s (AR and speculative token ids identical)\n", outs[0] == outs[1] ? "True" : "False");
    eng.dec.ex.close(eng.gpu);
    return 0;
}
