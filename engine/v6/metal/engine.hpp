// phonon_metal engine: prompt template, prefix KV cache, greedy AR decode and exact speculative verification
// (mirrors ml/phonon_q4_mlx.py Phonon2.transcribe / prewarm_prefix / ban_repeats).
#pragma once
#include "audio.hpp"
#include "tokenizer.hpp"

namespace pm {

constexpr int AUDIO_TOKEN = 200038, END_MESSAGE = 200010, END_SAMPLING = 200006, CONTENT_THINKING = 200008;
inline bool is_stop(int t) { return t == 200006 || t == 200008 || t == 200010; }

struct Stats {
    double audio_s = 0, enc_ms = 0, prefill_ms = 0, dec_ms = 0, total_ms = 0;
    double enc_gpu_ms = 0, prefill_gpu_ms = 0, dec_gpu_ms = 0;
    int n_aud = 0, prompt_tokens = 0, new_tokens = 0, passes = 0, accepted = 0, dispatches = 0;
    bool prefix_hit = false;
    double step_ms() const { return passes ? dec_ms / passes : 0; }
};

struct Engine {
    Gpu gpu;
    Decoder dec;
    AudioTower tower;
    Tokenizer tok;
    std::string dir;
    double load_s = 0;
    int spec_k = 16;
    // prefix cache: the KV rows [0, p_len) and the conv ring snapshot of the last prewarmed system prompt
    std::string cached_key;
    int p_len = -1;

    bool load(const std::string & model_dir, const std::string & shader_dir, int topk, std::string * err);
    static std::string build_system(const std::vector<std::string> & vocab, const std::string & screen);
    // prefill the system prefix if not cached; returns true on a cache hit
    bool prewarm(const std::string & sys, int topk, double * ms = nullptr);
    std::string transcribe(const std::vector<float> & wav, const std::string & draft, const std::string & sys,
                           int max_new, int topk, Stats * st, std::vector<int> * out_ids = nullptr);

    // dumps for parity checks: mel, tower, audio rows, visit outputs, final logits of a full (uncached) prompt
    bool dump(const std::vector<float> & wav, const std::string & outdir);
    // decode/verify bit-identity check: n AR steps vs one verify pass over the same tokens, every visit compared
    bool selftest(const std::vector<float> & wav, int n);

  private:
    // one forward: ids at pos0; rows [0, n_aud) of the chunk embed audio rows starting at aud_row0; logits for rows
    // >= logit_row0 (-1 none) with per-row ban lists; returns argmax ids
    std::vector<int> forward(const std::vector<int> & ids, int pos0, int n_aud, int aud_row0, int logit_row0,
                             const std::vector<std::vector<int>> & bans, double * gpu_ms, int * ndisp,
                             bool restore_ring = false, bool write_capped = false);
    std::vector<int> prefix_ids(const std::string & sys);
};

std::vector<int> ban_list(const std::vector<int> & gen);  // ban_repeats: tokens completing an earlier 4-gram

}  // namespace pm
