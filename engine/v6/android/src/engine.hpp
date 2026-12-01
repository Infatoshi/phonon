// phonon_android engine: prompt template, AR greedy decode and exact (lossless) speculative verification
// (mirrors ml/phonon_q4_mlx.py Phonon2.transcribe and engine/v6/metal/engine.mm).
#pragma once
#include "audio.hpp"
#include "tokenizer.hpp"

namespace pa {

constexpr int AUDIO_TOKEN = 200038, END_MESSAGE = 200010, END_SAMPLING = 200006;
inline bool is_stop(int t) { return t == 200006 || t == 200008 || t == 200010; }

struct Mem { long rss_kb = 0, hwm_kb = 0; };
Mem read_mem();

struct Stats {
    double audio_s = 0, enc_ms = 0, prefill_ms = 0, dec_ms = 0, total_ms = 0;
    EncStats enc;
    FwdStats pre, dec;
    int n_aud = 0, prompt_tokens = 0, new_tokens = 0, passes = 0, accepted = 0;
    uint64_t pre_hits = 0, pre_miss = 0, dec_hits = 0, dec_miss = 0;
    double pre_read_ms = 0, dec_read_ms = 0;
    uint64_t pre_bytes = 0, dec_bytes = 0;
    Mem mem_after_enc, mem_end;
    size_t gpu_alloc_peak = 0, gpu_alloc_now = 0;
};

struct Engine {
    Gpu gpu;
    Decoder dec;
    AudioTower tower;
    ph::Tokenizer tok;
    std::string dir;
    int spec_k = 16;
    double load_ms = 0;

    void load(const std::string & model_dir, const std::string & spv_dir, int topk, size_t cache_bytes, int io_threads);
    std::vector<int> prompt_ids(int n_aud, int * a0);
    std::string transcribe(const std::vector<float> & wav, const std::string & draft, int max_new, Stats * st,
                           std::vector<int> * out_ids = nullptr);
    bool selftest(const std::vector<float> & wav, int n);
    void dump(const std::vector<float> & wav, const std::string & outdir);
};

std::vector<int> ban_list(const std::vector<int> & gen);

}  // namespace pa
