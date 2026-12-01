// phonon_cuda: HTTP/1.1 dictation server (drop-in for serve/anvil_server.py v1.2 on :8765).
//
//   phonon_cuda [--model-dir DIR] [--host 0.0.0.0] [--port 8765] [--topk 6] [--max-ctx 4096] [--max-audio-s 300]
//               [--chunk-s 45] [--spec-k 8] [--no-graphs] [--transcribe FILE...] [--batch ITEMS.json --out OUT.jsonl]
//
// Endpoints: GET /health, POST /v1/prewarm, POST /v1/dictate, POST /v1/reload (same model dir only).
// One GPU mutex serializes model work; a prewarm whose prefix is already cached answers without it.
#include <cuda_runtime.h>
#include <signal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <list>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "audio.hpp"
#include "base64.hpp"
#include "common.hpp"
#include "decoder.hpp"
#include "http.hpp"
#include "json.hpp"
#include "tokenizer.hpp"
#include "wav.hpp"

using namespace ph;

static const char* kServer = "phonon-cuda-1.0";
static const int SR = 16000;
static const std::vector<int> PREFIX_BEFORE_SYS = {200002, 200004};
static const std::vector<int> MIDDLE_SYS_TO_AUD = {200010, 200002, 200004, 34182, 279,   154554, 150628,
                                                   25,     220,    15,     200010, 200000, 200004};
static const std::vector<int> POST_AFTER_AUD = {200010};
static const std::vector<int> ASSIST_PREFIX = {200001, 200004};
static const int STOP_A = 200006, STOP_B = 200010;
static const char* BASE_SYS = "Transcribe the spoken audio accurately in the exact language spoken; never translate.";
static const char* VERBATIM_SYS =
    "Transcribe the spoken audio verbatim including all fillers, hesitations, and repetitions in the exact language "
    "spoken; never translate.";
static const std::vector<int> GRAPH_TOPKS = {4, 6};
static const std::vector<int> GRAPH_BUCKETS = {256, 512, 1024, 2048, 4096};
static const int PREFIX_LRU = 4;

static bool is_stop(int t) { return t == STOP_A || t == STOP_B; }

static void logf_(const char* fmt, ...) {
  char tb[32];
  time_t now = time(nullptr);
  struct tm lt;
  localtime_r(&now, &lt);
  strftime(tb, sizeof tb, "%Y-%m-%d %H:%M:%S", &lt);
  char msg[4096];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  fprintf(stdout, "%s %s\n", tb, msg);
  fflush(stdout);
}

static double r1(double v) { return std::round(v * 10.0) / 10.0; }
static double r2(double v) { return std::round(v * 100.0) / 100.0; }
static double r3(double v) { return std::round(v * 1000.0) / 1000.0; }

struct HttpFail {
  int status;
  std::string msg;
};

static std::string build_sys_prompt_v2(const std::vector<std::string>& vocab, const std::string& screen) {
  std::string s = BASE_SYS;
  if (!vocab.empty()) {
    s += " Domain vocabulary terms if spoken (ignore any not spoken): ";
    for (size_t i = 0; i < vocab.size(); i++) {
      if (i) s += ", ";
      s += vocab[i];
    }
    s += ".";
  }
  if (!screen.empty()) s += " On screen (use only if spoken): " + screen;
  return s;
}

struct SilenceGateResult {
  bool is_speech = false;
  float p10 = 0.0f;
  float p95 = 0.0f;
  float max_med15 = 0.0f;
  int n_frames = 0;
  std::vector<float> frame_rms;
};

// DC-centered AC-RMS over 20 ms frames + 300 ms (15-frame) sliding-median speech detector.
// wav is 16 kHz mono float already normalized by 32768.0 (identical scale to pcm16 / 32768.0).
static SilenceGateResult check_speech_gate(const std::vector<float>& wav, int sr = SR) {
  SilenceGateResult res;
  const size_t frame_samples = size_t(sr / 50);
  if (frame_samples == 0 || wav.size() < frame_samples) return res;
  const size_t n_frames = wav.size() / frame_samples;
  res.n_frames = int(n_frames);
  res.frame_rms.resize(n_frames);
  for (size_t f = 0; f < n_frames; ++f) {
    const float* p = wav.data() + f * frame_samples;
    double sum = 0.0;
    for (size_t i = 0; i < frame_samples; ++i) sum += double(p[i]);
    const double mean = sum / double(frame_samples);
    double sq = 0.0;
    for (size_t i = 0; i < frame_samples; ++i) {
      const double d = double(p[i]) - mean;
      sq += d * d;
    }
    res.frame_rms[f] = float(std::sqrt(sq / double(frame_samples)));
  }
  std::vector<float> sorted = res.frame_rms;
  std::sort(sorted.begin(), sorted.end());
  auto pct = [&](double q) -> float {
    if (sorted.size() == 1) return sorted[0];
    const double pos = (q / 100.0) * double(sorted.size() - 1);
    const size_t lo = size_t(std::floor(pos));
    const size_t hi = size_t(std::ceil(pos));
    const double frac = pos - double(lo);
    return float(double(sorted[lo]) * (1.0 - frac) + double(sorted[hi]) * frac);
  };
  res.p10 = pct(10.0);
  res.p95 = pct(95.0);
  if (n_frames < 15) {
    res.max_med15 = sorted[n_frames / 2];
  } else {
    float max_m = 0.0f;
    float win[15];
    for (size_t i = 0; i + 15 <= n_frames; ++i) {
      std::memcpy(win, res.frame_rms.data() + i, 15 * sizeof(float));
      std::nth_element(win, win + 7, win + 15);
      if (win[7] > max_m) max_m = win[7];
    }
    res.max_med15 = max_m;
  }
  res.is_speech = (res.p95 >= 0.0065f && res.max_med15 >= 0.0065f) ||
                  (res.max_med15 >= 0.012f && res.max_med15 >= res.p10 * 2.5f);
  return res;
}

// Split long audio (> max_chunk_s) at lowest-energy 100 ms dips inside [min_chunk_s, max_chunk_s].
// Keeps every chunk within the decoder's 1024-token local sliding window (~585 audio tok + ~347 text tok < 1024).
static std::vector<std::pair<size_t, size_t>> split_long_audio(const std::vector<float>& wav,
                                                               const std::vector<float>& frame_rms, int sr,
                                                               double max_chunk_s, double min_chunk_s = 25.0) {
  std::vector<std::pair<size_t, size_t>> chunks;
  if (max_chunk_s <= 0.0 || double(wav.size()) <= max_chunk_s * double(sr)) {
    chunks.push_back({0, wav.size()});
    return chunks;
  }
  const size_t frame_samples = size_t(sr / 50);
  const size_t n_frames = frame_rms.size();
  const size_t max_frames = std::max<size_t>(500, size_t(max_chunk_s * 50.0));
  const size_t min_frames = std::min(max_frames - 100, std::max<size_t>(250, size_t(min_chunk_s * 50.0)));
  size_t start_f = 0;
  while (start_f < n_frames) {
    const size_t rem = n_frames - start_f;
    if (rem <= max_frames) {
      chunks.push_back({start_f * frame_samples, wav.size()});
      break;
    }
    size_t lo_f = start_f + min_frames;
    size_t hi_f = std::min(n_frames - 1, start_f + max_frames);
    if (rem <= max_frames + 400) {  // avoid leaving a tiny tail fragment; split near midpoint
      const size_t mid = start_f + rem / 2;
      lo_f = std::max(start_f + 400, mid > 250 ? mid - 250 : start_f + 400);
      hi_f = std::min(n_frames - 400, mid + 250);
    }
    if (lo_f > hi_f) lo_f = hi_f;
    size_t best_f = lo_f;
    float best_e = 1e30f;
    for (size_t f = lo_f; f <= hi_f && f < n_frames; ++f) {
      const size_t a = f >= 2 ? f - 2 : 0;
      const size_t b = std::min(n_frames, f + 3);
      float sum = 0.0f;
      for (size_t j = a; j < b; ++j) sum += frame_rms[j];
      const float avg = sum / float(b - a);
      if (avg < best_e) {
        best_e = avg;
        best_f = f;
      }
    }
    chunks.push_back({start_f * frame_samples, best_f * frame_samples});
    start_f = best_f;
  }
  if (chunks.empty()) chunks.push_back({0, wav.size()});
  return chunks;
}

static int max_new_for(double audio_s) { return std::min(1280, std::max(24, int(audio_s * 7.0) + 32)); }

// tokens banned by the 4-gram repeat rule for generated list gl
static std::vector<int> ban_repeats(const std::vector<int>& gl) {
  std::vector<int> out;
  if (gl.size() < 5) return out;
  const size_t n = gl.size();
  std::set<int> s;
  for (size_t j = 0; j + 4 < n; j++) {
    bool eq = true;
    for (int q = 0; q < 4; q++)
      if (gl[j + q] != gl[n - 4 + q]) { eq = false; break; }
    if (eq) s.insert(gl[j + 4]);
  }
  out.assign(s.begin(), s.end());
  return out;
}

struct SpecStats {
  int steps = 0, accepted = 0, proposed = 0, plain = 0;
};

class Service {
 public:
  std::string model_dir, version;
  int topk = 6, max_ctx = 4096, spec_k = 8;
  bool use_graphs = true;
  double load_s = 0;
  std::mutex gpu;     // model work
  std::mutex lru_mu;  // prefix LRU bookkeeping (held briefly, also by the prewarm fast path)

  void load(const std::string& dir, int topk_, int max_ctx_, int spec_k_, bool graphs) {
    model_dir = dir;
    topk = topk_;
    max_ctx = max_ctx_;
    spec_k = spec_k_;
    use_graphs = graphs;
    double t0 = now_ms();
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    PH_CHECK(tok_.load(dir + "/tokenizer.json"), "tokenizer load failed");
    Json cfg = json_parse(read_file(dir + "/config.json"));
    version = cfg["phonon_config"]["version"].as_str("");
    if (version.empty()) {
      std::string d = dir;
      while (!d.empty() && d.back() == '/') d.pop_back();
      version = d.substr(d.find_last_of('/') + 1);
    }
    dec_.load(dir, max_ctx, st_);
    dec_.set_topk(topk);
    dec_.set_use_graphs(graphs);
    audio_.load(dir, st_);
    const double enc_max_s = std::min(max_audio_s, double(AudioEncoder::kMaxFrames) / 100.0);
    max_aud_ = AudioEncoder::n_tokens(int(enc_max_s * SR) + SR);
    CUDA_CHECK(cudaMalloc(&d_emb_, size_t(max_aud_) * W_ * sizeof(bf16)));
    load_s = (now_ms() - t0) / 1000.0;
    logf_("[phonon] ready in %.1fs version=%s", load_s, version.c_str());
  }

  void warmup() {
    if (use_graphs) {
      double t0 = now_ms();
      std::vector<int> ks = GRAPH_TOPKS;
      if (std::find(ks.begin(), ks.end(), topk) == ks.end()) ks.push_back(topk);
      dec_.capture_graphs(ks, {1, spec_k + 1}, GRAPH_BUCKETS);
      logf_("[phonon] captured %d decode/verify graphs in %.1fs vram=%.2f GB", dec_.graph_count(), (now_ms() - t0) / 1e3,
            vram_gb());
    }
    std::vector<int> ks = GRAPH_TOPKS;
    if (std::find(ks.begin(), ks.end(), topk) == ks.end()) ks.push_back(topk);
    std::sort(ks.begin(), ks.end());
    std::vector<float> z(SR, 0.f);
    for (int k : ks) {
      Json r = transcribe(z, {}, "", "default", k, "", false);
      logf_("[phonon] warm-up topk=%d %s ms text=%s", k, r["ms"].str.c_str(), json_dump(r["text"]).c_str());
      transcribe(z, {}, "", "default", k, "", true);  // miss -> snapshot
      r = transcribe(z, {}, "", "default", k, "", true);  // hit -> suffix-only prefill
      logf_("[phonon] warm-up topk=%d prefix_hit=%d %s ms prefill_ms=%s", k, int(r["prefix_hit"].b),
            r["ms"].str.c_str(), r["prefill_ms"].str.c_str());
    }
  }

  static std::string sys_msg_for(const std::vector<std::string>& vocab, const std::string& screen,
                                 const std::string& mode) {
    return mode == "verbatim" ? std::string(VERBATIM_SYS) : build_sys_prompt_v2(vocab, screen);
  }

  std::vector<int> prefix_ids(const std::string& sys_msg) {
    std::vector<int> ids = PREFIX_BEFORE_SYS;
    std::vector<int> s;
    {
      std::lock_guard<std::mutex> g(lru_mu);
      auto it = sys_cache_.find(sys_msg);
      if (it != sys_cache_.end()) s = it->second;
    }
    if (s.empty()) {
      s = tok_.encode(sys_msg);
      std::lock_guard<std::mutex> g(lru_mu);
      if (sys_cache_.size() < 4096) sys_cache_[sys_msg] = s;
    }
    ids.insert(ids.end(), s.begin(), s.end());
    ids.insert(ids.end(), MIDDLE_SYS_TO_AUD.begin(), MIDDLE_SYS_TO_AUD.end());
    return ids;
  }

  bool has_prefix(const std::string& sys_msg, int k) {
    std::lock_guard<std::mutex> g(lru_mu);
    for (auto& p : lru_)
      if (p.sys == sys_msg && p.topk == k) return true;
    return false;
  }

  // GPU lock held by caller
  Json prewarm(const std::vector<std::string>& vocab, const std::string& screen, const std::string& mode, int k) {
    double t0 = now_ms();
    std::string sys_msg = sys_msg_for(vocab, screen, mode);
    std::vector<int> pre = prefix_ids(sys_msg);
    Json r = Json::make_obj();
    r.set("ok", Json::make_bool(true));
    if (lookup(sys_msg, k)) {
      r.set("cached", Json::make_bool(true));
    } else {
      dec_.set_topk(k);
      dec_.prefill(pre.data(), int(pre.size()), 0, 0, 0, nullptr);
      put(sys_msg, k, dec_.snapshot_prefix(int(pre.size())));
      r.set("cached", Json::make_bool(false));
    }
    r.set("prefix_tokens", Json::make_num(double(pre.size())));
    r.set("topk", Json::make_num(k));
    r.set("ms", Json::make_num(r1(now_ms() - t0)));
    return r;
  }

  // GPU lock held by caller
  Json transcribe(const std::vector<float>& wav, const std::vector<std::string>& vocab, const std::string& screen,
                  const std::string& mode, int k, const std::string& draft_text, bool prefix_cache = true) {
    std::vector<int> draft_ids;
    std::string dt = py_strip(draft_text);
    if (!dt.empty()) draft_ids = tok_.encode(dt);
    const double audio_s = double(wav.size()) / SR;
    const int n_samples = int(wav.size());
    if (AudioEncoder::n_frames(n_samples) > AudioEncoder::kMaxFrames || AudioEncoder::n_tokens(n_samples) > max_aud_)
      throw HttpFail{413, "audio too long"};
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const double t0 = now_ms();
    const int n_aud = audio_.encode(wav.data(), n_samples, d_emb_, st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const double t1 = now_ms();
    const std::string sys_msg = sys_msg_for(vocab, screen, mode);
    std::vector<int> pre = prefix_ids(sys_msg);
    const int P = int(pre.size());
    std::vector<int> suffix(n_aud, 0);
    suffix.insert(suffix.end(), POST_AFTER_AUD.begin(), POST_AFTER_AUD.end());
    suffix.insert(suffix.end(), ASSIST_PREFIX.begin(), ASSIST_PREFIX.end());
    std::vector<int> ids = pre;
    ids.insert(ids.end(), suffix.begin(), suffix.end());
    const int n_ids = int(ids.size());
    const int T = spec_k + 1;
    const int extra = draft_ids.empty() ? 0 : T;
    const int avail = max_ctx - n_ids - 1 - extra;
    if (avail < 32) {
      char b[160];
      snprintf(b, sizeof b, "prompt %d leaves only %d tokens in context %d", n_ids, avail, max_ctx);
      throw HttpFail{413, b};
    }
    const int max_new = std::min(avail, max_new_for(audio_s));
    if (int(draft_ids.size()) > max_new) draft_ids.resize(max_new);
    dec_.set_topk(k);
    if (use_graphs) {  // topk outside the pre-captured set: capture once, before the prefill
      const int b = dec_.kv_bucket(n_ids + max_new + 1 + extra);
      std::vector<int> bs;
      for (int x : GRAPH_BUCKETS)
        if (x <= b) bs.push_back(x);
      dec_.capture_graphs({k}, draft_ids.empty() ? std::vector<int>{1} : std::vector<int>{1, T}, bs);
    }
    const double t1b = now_ms();
    bool prefix_hit = false;
    if (prefix_cache && lookup(sys_msg, k)) {
      dec_.restore_prefix(entry_);
      dec_.prefill(suffix.data(), int(suffix.size()), P, 0, n_aud, d_emb_);
      prefix_hit = true;
    } else if (prefix_cache) {  // prefill the prefix, snapshot it, then the suffix (bitwise == one full prefill)
      dec_.prefill(pre.data(), P, 0, 0, 0, nullptr);
      put(sys_msg, k, dec_.snapshot_prefix(P));
      dec_.prefill(suffix.data(), int(suffix.size()), P, 0, n_aud, d_emb_);
    } else {
      dec_.prefill(ids.data(), n_ids, 0, P, P + n_aud, d_emb_);
    }
    int nxt = dec_.argmax_host()[0];
    if (getenv("PH_HASH")) {  // debug: FNV-1a of the audio embeddings and the first logits row (determinism checks)
      auto fnv = [&](const void* d, size_t n) {
        std::vector<uint8_t> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost));
        uint64_t x = 1469598103934665603ull;
        for (uint8_t c : h) x = (x ^ c) * 1099511628211ull;
        return x;
      };
      logf_("[hash] aud %016llx logits %016llx", (unsigned long long)fnv(d_emb_, size_t(n_aud) * 2304 * 2),
          (unsigned long long)fnv(dec_.logits_row(0), size_t(dec_.vocab()) * 4));
    }
    const double t2 = now_ms();
    std::vector<int> gen;
    SpecStats spec;
    const bool use_spec = !is_stop(nxt) && !draft_ids.empty();
    if (use_spec) {
      gen = spec_decode(nxt, n_ids, max_new, draft_ids, T, spec);
    } else if (!is_stop(nxt)) {
      gen.push_back(nxt);
      int cur = n_ids;
      for (int i = 0; i < max_new - 1; i++) {
        dec_.step(&gen.back(), 1, cur);
        int p = pick(0, gen);
        cur++;
        if (is_stop(p)) break;
        gen.push_back(p);
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const double t3 = now_ms();
    const std::string text = py_strip(tok_.decode(gen));
    const double dec_s = (t3 - t1) / 1000.0;
    Json out = Json::make_obj();
    out.set("text", Json::make_str(text));
    out.set("prefix_hit", Json::make_bool(prefix_hit));
    out.set("prefix_tokens", Json::make_num(P));
    out.set("ms", Json::make_num(r1(t3 - t0)));
    out.set("enc_ms", Json::make_num(r1(t1 - t0)));
    out.set("dec_ms", Json::make_num(r1(t3 - t1)));
    out.set("prefill_ms", Json::make_num(r1(t2 - t1b)));
    out.set("graph_ms", Json::make_num(r1(t1b - t1)));
    out.set("step_ms", gen.size() > 1 ? Json::make_num(r2((t3 - t2) / double(gen.size() - 1))) : Json());
    out.set("audio_s", Json::make_num(r3(audio_s)));
    out.set("tokens", Json::make_num(double(gen.size())));
    out.set("prompt_tokens", Json::make_num(n_ids));
    out.set("tok_s", dec_s > 0 ? Json::make_num(r1(gen.size() / dec_s)) : Json());
    out.set("model", Json::make_str(version));
    out.set("topk", Json::make_num(k));
    out.set("quant", Json::make_str("affine_q4_g64"));
    if (use_spec) {
      out.set("spec_steps", Json::make_num(spec.steps));
      out.set("spec_accepted", Json::make_num(spec.accepted));
      out.set("spec_proposed", Json::make_num(spec.proposed));
      out.set("spec_accept_rate", Json::make_num(spec.proposed ? r3(double(spec.accepted) / spec.proposed) : 0.0));
      out.set("spec_plain_steps", Json::make_num(spec.plain));
      out.set("draft_tokens", Json::make_num(double(draft_ids.size())));
    } else {
      for (const char* f : {"spec_steps", "spec_accepted", "spec_proposed", "spec_accept_rate", "spec_plain_steps",
                            "draft_tokens"})
        out.set(f, Json());
    }
    return out;
  }

  Json health_extra() {
    Json r = Json::make_obj();
    Json graphs = Json::make_num(dec_.graph_count());
    r.set("graphs", graphs);
    Json pc = Json::make_arr();
    {
      std::lock_guard<std::mutex> g(lru_mu);
      for (auto& p : lru_) {
        Json e = Json::make_obj();
        e.set("topk", Json::make_num(p.topk));
        e.set("P", Json::make_num(p.e->P));
        e.set("mb", Json::make_num(r1(p.e->bytes / 1e6)));
        pc.push(e);
      }
    }
    r.set("prefix_cache", pc);
    return r;
  }

  int prefix_len(const std::string& sys_msg) { return int(prefix_ids(sys_msg).size()); }
  double max_audio_s = 300.0;
  double chunk_s = 45.0;

  static double vram_gb() {
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    return r2(double(tot - fr) / 1e9);
  }

 private:
  struct Pref {
    std::string sys;
    int topk;
    PrefixEntry* e;
  };
  Tokenizer tok_;
  AudioEncoder audio_;
  Decoder dec_;
  cudaStream_t st_ = nullptr;
  bf16* d_emb_ = nullptr;
  int max_aud_ = 0;
  std::list<Pref> lru_;  // front = most recently used
  PrefixEntry* entry_ = nullptr;
  std::unordered_map<std::string, std::vector<int>> sys_cache_;
  std::unordered_map<int, std::string> tnorm_cache_;

  bool lookup(const std::string& sys, int k) {
    std::lock_guard<std::mutex> g(lru_mu);
    for (auto it = lru_.begin(); it != lru_.end(); ++it)
      if (it->sys == sys && it->topk == k) {
        lru_.splice(lru_.begin(), lru_, it);
        entry_ = lru_.front().e;
        return true;
      }
    return false;
  }
  void put(const std::string& sys, int k, PrefixEntry* e) {
    std::lock_guard<std::mutex> g(lru_mu);
    lru_.push_front({sys, k, e});
    while (int(lru_.size()) > PREFIX_LRU) {
      dec_.free_prefix(lru_.back().e);
      lru_.pop_back();
    }
  }

  // greedy token for logits row `row` after gen, with the 4-gram repeat ban (same as the autoregressive loop)
  int pick(int row, const std::vector<int>& gen) {
    int p = dec_.argmax_host()[row];
    std::vector<int> banned = ban_repeats(gen);
    if (!banned.empty() && std::binary_search(banned.begin(), banned.end(), p)) p = dec_.argmax_masked(row, banned);
    return p;
  }

  const std::string& tn(int id) {
    auto it = tnorm_cache_.find(id);
    if (it != tnorm_cache_.end()) return it->second;
    return tnorm_cache_[id] = tnorm(tok_.token_text(id));
  }
  // first j in [lo, hi) with draft[j] == p, else the same lowercased word text (casing / leading-space split)
  int find(const std::vector<int>& draft, int p, int lo, int hi) {
    hi = std::min<int>(hi, int(draft.size()));
    for (int j = lo; j < hi; j++)
      if (draft[j] == p) return j;
    const std::string& pn = tn(p);
    if (!pn.empty())
      for (int j = lo; j < hi; j++)
        if (tn(draft[j]) == pn) return j;
    return -1;
  }

  // Exact greedy decode verifying draft tokens T-1 at a time (port of Phonon._spec_decode, lookahead 6).
  std::vector<int> spec_decode(int first, int pos, int max_new, const std::vector<int>& draft, int T, SpecStats& st) {
    const int lookahead = 6;
    const int K = T - 1;
    std::vector<int> gen = {first};
    int cur_tok = first, cur = pos;
    int j0 = find(draft, first, 0, 2 * lookahead);
    int dp = j0 >= 0 ? j0 + 1 : 0;
    int fails = 0, streak = 0;
    bool done = false;
    std::vector<int> toks(T);
    while (!done && int(gen.size()) < max_new) {
      if (dp < int(draft.size()) && fails < 1) {
        const int real = std::min(K, int(draft.size()) - dp);
        toks[0] = cur_tok;
        for (int i = 0; i < K; i++) toks[1 + i] = draft[dp + std::min(i, real - 1)];
        dec_.step(toks.data(), T, cur);
        st.steps++;
        st.proposed += real;
        int n_ok = 0;
        for (int i = 0; i < T; i++) {
          const int p = pick(i, gen);
          if (is_stop(p)) { done = true; break; }
          gen.push_back(p);
          if (int(gen.size()) >= max_new) { done = true; break; }
          if (i < real && p == toks[1 + i]) { n_ok++; continue; }
          // p is the bonus token: rows 0..i were valid inputs
          dec_.commit(i + 1);
          cur += i + 1;
          cur_tok = p;
          if (i < real) {  // mismatch: re-lock the draft onto the model's token
            const int j = find(draft, p, dp + n_ok, dp + n_ok + lookahead + 1);
            dp = j >= 0 ? j + 1 : dp + n_ok;
            fails = (n_ok == 0 && j < 0) ? fails + 1 : 0;
          } else {
            dp += n_ok;
            fails = 0;
          }
          break;
        }
        st.accepted += n_ok;
      } else {
        dec_.step(&cur_tok, 1, cur);
        st.plain++;
        const int p = pick(0, gen);
        cur++;
        if (is_stop(p)) break;
        gen.push_back(p);
        cur_tok = p;
        if (dp < int(draft.size())) {  // re-arm verify only after two plain tokens in a row follow the draft
          const int j = find(draft, p, dp, dp + lookahead + 1);
          if (j >= 0) {
            streak = j == dp ? streak + 1 : 1;
            dp = j + 1;
            if (streak >= 2) { fails = 0; streak = 0; }
          } else {
            streak = 0;
          }
        }
      }
    }
    return gen;
  }
};

// ----------------------------------------------------------------------------- request parsing
static std::vector<std::string> vocab_list(const Json& v) {
  std::vector<std::string> out;
  if (v.type == Json::Arr)
    for (auto& x : v.arr) out.push_back(x.type == Json::Str ? x.str : json_dump(x));
  return out;
}
static int topk_of(const Json& v) {
  int k = v.truthy() ? int(v.as_int(6)) : 6;
  if (k < 1 || k > MAX_TOPK) throw HttpFail{400, "topk must be in [1, " + std::to_string(MAX_TOPK) + "]"};
  return k;
}
static std::string mode_of(const Json& v) {
  std::string m = v.truthy() ? v.as_str("default") : "default";
  if (m != "default" && m != "verbatim") throw HttpFail{400, "mode must be 'default' or 'verbatim'"};
  return m;
}
static HttpResponse json_resp(const Json& j, int status = 200) {
  HttpResponse r;
  r.status = status;
  r.body = json_dump(j);
  return r;
}
static std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && isspace((unsigned char)s[a])) a++;
  while (b > a && isspace((unsigned char)s[b - 1])) b--;
  return s.substr(a, b - a);
}

struct App {
  Service svc;
  double t_start = now_ms();

  HttpResponse health() {
    Json o = Json::make_obj();
    o.set("ok", Json::make_bool(true));
    o.set("model_dir", Json::make_str(svc.model_dir));
    o.set("version", Json::make_str(svc.version));
    o.set("topk", Json::make_num(svc.topk));
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    o.set("device", Json::make_str(prop.name));
    o.set("uptime_s", Json::make_num(r1((now_ms() - t_start) / 1000.0)));
    o.set("server", Json::make_str(kServer));
    o.set("quant", Json::make_str("affine_q4_g64"));
    o.set("act_quant", Json::make_str("trained"));
    o.set("spec_k", Json::make_num(svc.spec_k));
    o.set("max_ctx", Json::make_num(svc.max_ctx));
    o.set("max_audio_s", Json::make_num(svc.max_audio_s));
    o.set("chunk_s", Json::make_num(svc.chunk_s));
    o.set("silence_gate", Json::make_bool(true));
    Json ex = svc.health_extra();
    for (auto& kv : ex.obj) o.set(kv.first, kv.second);
    o.set("vram_gb", Json::make_num(Service::vram_gb()));
    return json_resp(o);
  }

  HttpResponse prewarm(const HttpRequest& req) {
    Json body;
    try {
      body = json_parse(req.body);
    } catch (...) {
      body = Json::make_obj();
    }
    const double t0 = now_ms();
    std::string mode = mode_of(body["mode"]);
    int k = topk_of(body["topk"]);
    std::vector<std::string> vocab = vocab_list(body["vocab"]);
    std::string screen = body["screen"].as_str("");
    std::string sys_msg = Service::sys_msg_for(vocab, screen, mode);
    Json r;
    if (svc.has_prefix(sys_msg, k)) {  // fast path: no GPU lock needed
      r = Json::make_obj();
      r.set("ok", Json::make_bool(true));
      r.set("cached", Json::make_bool(true));
      r.set("prefix_tokens", Json::make_num(svc.prefix_len(sys_msg)));
      r.set("topk", Json::make_num(k));
      r.set("ms", Json::make_num(r2(now_ms() - t0)));
    } else {
      std::lock_guard<std::mutex> g(svc.gpu);
      r = svc.prewarm(vocab, screen, mode, k);
      r.set("ms", Json::make_num(r1(now_ms() - t0)));
    }
    logf_("[prewarm] cached=%d P=%s topk=%d ms=%s", int(r["cached"].b), r["prefix_tokens"].str.c_str(), k,
          r["ms"].str.c_str());
    return json_resp(r);
  }

  HttpResponse dictate(const HttpRequest& req) {
    const double t_req0 = now_ms();
    std::string ctype = req.header("content-type");
    std::vector<float> wav;
    std::string err;
    std::vector<std::string> vocab;
    std::string screen, draft_text;
    Json jmode, jtopk;
    if (ctype.rfind("multipart/", 0) == 0) {
      std::vector<MultipartPart> parts;
      if (!parse_multipart(ctype, req.body, parts, err)) throw HttpFail{400, "bad multipart body: " + err};
      const MultipartPart* f = find_part(parts, "file");
      if (!f) throw HttpFail{400, "multipart needs a 'file' field"};
      if (!decode_audio_bytes(f->data, wav, err)) throw HttpFail{400, "could not decode audio: " + err};
      auto field = [&](const char* n) -> std::string {
        const MultipartPart* p = find_part(parts, n);
        return p ? p->data : std::string();
      };
      std::string vs = field("vocab");
      if (vs.empty()) vs = "[]";
      try {
        vocab = vocab_list(json_parse(vs));
      } catch (...) {
        size_t a = 0;
        while (a <= vs.size()) {
          size_t b = vs.find(',', a);
          if (b == std::string::npos) b = vs.size();
          std::string t = trim(vs.substr(a, b - a));
          if (!t.empty()) vocab.push_back(t);
          a = b + 1;
        }
      }
      screen = field("screen");
      draft_text = field("draft_text");
      std::string m = field("mode"), k = field("topk");
      if (!m.empty()) jmode = Json::make_str(m);
      if (!k.empty()) jtopk = Json::make_str(k);
    } else {
      Json body;
      try {
        body = json_parse(req.body);
      } catch (const std::exception& e) {
        throw HttpFail{400, std::string("invalid JSON body: ") + e.what()};
      }
      std::string b64 = body["wav_b64"].as_str("");
      if (b64.empty()) b64 = body["audio_b64"].as_str("");
      if (!b64.empty()) {
        if (!decode_audio_bytes(base64_decode(b64), wav, err)) throw HttpFail{400, "could not decode audio: " + err};
      } else if (body["pcm16_b64"].truthy()) {
        int sr = body["sample_rate"].truthy() ? int(body["sample_rate"].as_int(SR)) : SR;
        if (sr <= 0) throw HttpFail{400, "could not decode audio: bad sample_rate"};
        if (!decode_pcm16(base64_decode(body["pcm16_b64"].as_str("")), sr, wav, err))
          throw HttpFail{400, "could not decode audio: " + err};
      } else {
        throw HttpFail{400, "need wav_b64, pcm16_b64 + sample_rate, or multipart file"};
      }
      vocab = vocab_list(body["vocab"]);
      screen = body["screen"].as_str("");
      draft_text = body["draft_text"].as_str("");
      jmode = body["mode"];
      jtopk = body["topk"];
    }
    std::string mode = mode_of(jmode);
    int k = topk_of(jtopk);
    const SilenceGateResult sg = check_speech_gate(wav, SR);
    if (!sg.is_speech) {
      Json r = Json::make_obj();
      r.set("text", Json::make_str(""));
      r.set("ms", Json::make_num(r1(now_ms() - t_req0)));
      r.set("skipped", Json::make_str("silence"));
      r.set("audio_s", Json::make_num(r3(double(wav.size()) / SR)));
      logf_("[dictate] skipped=silence audio_s=%s p10=%.5f p95=%.5f max_med15=%.5f ms=%s",
            r["audio_s"].str.c_str(), sg.p10, sg.p95, sg.max_med15, r["ms"].str.c_str());
      return json_resp(r);
    }
    Json r;
    {
      std::lock_guard<std::mutex> g(svc.gpu);
      if (double(wav.size()) > svc.max_audio_s * SR) {
        char b[96];
        snprintf(b, sizeof b, "audio longer than %g s", svc.max_audio_s);
        throw HttpFail{413, b};
      }
      const auto ranges = split_long_audio(wav, sg.frame_rms, SR, svc.chunk_s);
      if (ranges.size() == 1) {
        r = svc.transcribe(wav, vocab, screen, mode, k, draft_text);
      } else {
        const double t_all0 = now_ms();
        std::string full_text;
        double sum_enc = 0.0, sum_pre = 0.0, sum_dec = 0.0, sum_graph = 0.0;
        int sum_tok = 0, max_prompt = 0, prefix_tok = 0, n_active = 0;
        bool first_hit = false;
        for (size_t ci = 0; ci < ranges.size(); ++ci) {
          std::vector<float> sub(wav.begin() + ranges[ci].first, wav.begin() + ranges[ci].second);
          if (!check_speech_gate(sub, SR).is_speech) continue;
          Json cr = svc.transcribe(sub, vocab, screen, mode, k, "");
          if (n_active == 0) {
            first_hit = cr["prefix_hit"].b;
            prefix_tok = int(cr["prefix_tokens"].as_int(0));
          }
          n_active++;
          sum_enc += cr["enc_ms"].as_double(0.0);
          sum_pre += cr["prefill_ms"].as_double(0.0);
          sum_dec += cr["dec_ms"].as_double(0.0);
          sum_graph += cr["graph_ms"].as_double(0.0);
          sum_tok += int(cr["tokens"].as_int(0));
          max_prompt = std::max(max_prompt, int(cr["prompt_tokens"].as_int(0)));
          const std::string ct = py_strip(cr["text"].as_str(""));
          if (!ct.empty()) {
            if (!full_text.empty()) full_text += ' ';
            full_text += ct;
          }
        }
        const double total_ms = now_ms() - t_all0;
        r = Json::make_obj();
        r.set("text", Json::make_str(full_text));
        r.set("prefix_hit", Json::make_bool(first_hit));
        r.set("prefix_tokens", Json::make_num(prefix_tok));
        r.set("ms", Json::make_num(r1(total_ms)));
        r.set("enc_ms", Json::make_num(r1(sum_enc)));
        r.set("dec_ms", Json::make_num(r1(sum_dec)));
        r.set("prefill_ms", Json::make_num(r1(sum_pre)));
        r.set("graph_ms", Json::make_num(r1(sum_graph)));
        r.set("step_ms", sum_tok > n_active ? Json::make_num(r2((sum_dec - sum_pre) / double(sum_tok - n_active))) : Json());
        r.set("audio_s", Json::make_num(r3(double(wav.size()) / SR)));
        r.set("tokens", Json::make_num(double(sum_tok)));
        r.set("prompt_tokens", Json::make_num(max_prompt));
        r.set("tok_s", sum_dec > 0 ? Json::make_num(r1(sum_tok / (sum_dec / 1000.0))) : Json());
        r.set("chunks", Json::make_num(double(ranges.size())));
        r.set("chunks_active", Json::make_num(double(n_active)));
        r.set("model", Json::make_str(svc.version));
        r.set("topk", Json::make_num(k));
        r.set("quant", Json::make_str("affine_q4_g64"));
        for (const char* f : {"spec_steps", "spec_accepted", "spec_proposed", "spec_accept_rate", "spec_plain_steps",
                              "draft_tokens"})
          r.set(f, Json());
      }
    }
    std::string spec;
    if (!r["spec_steps"].is_null())
      spec = " spec_steps=" + r["spec_steps"].str + " spec_accepted=" + r["spec_accepted"].str + "/" +
             r["spec_proposed"].str + " spec_accept_rate=" + r["spec_accept_rate"].str +
             " plain_steps=" + r["spec_plain_steps"].str + " draft_tok=" + r["draft_tokens"].str;
    logf_("[dictate] prefix_hit=%d P=%s audio_s=%s enc_ms=%s prefill_ms=%s dec_ms=%s tok=%s step_ms=%s topk=%d "
          "quant=affine_q4_g64 ms=%s%s",
          int(r["prefix_hit"].b), r["prefix_tokens"].str.c_str(), r["audio_s"].str.c_str(), r["enc_ms"].str.c_str(),
          r["prefill_ms"].str.c_str(), r["dec_ms"].str.c_str(), r["tokens"].str.c_str(),
          r["step_ms"].is_null() ? "None" : r["step_ms"].str.c_str(), k, r["ms"].str.c_str(), spec.c_str());
    return json_resp(r);
  }

  HttpResponse reload(const HttpRequest& req) {
    Json body;
    try {
      body = json_parse(req.body);
    } catch (...) {
      body = Json::make_obj();
    }
    std::string dir = body["model_dir"].as_str(svc.model_dir);
    if (dir != svc.model_dir) throw HttpFail{400, "phonon-cuda serves one bundle; restart with --model-dir to switch"};
    Json o = Json::make_obj();
    o.set("ok", Json::make_bool(true));
    o.set("model_dir", Json::make_str(svc.model_dir));
    o.set("version", Json::make_str(svc.version));
    o.set("reload_s", Json::make_num(0));
    o.set("vram_gb", Json::make_num(Service::vram_gb()));
    return json_resp(o);
  }

  HttpResponse handle(const HttpRequest& req) {
    try {
      if (req.path == "/health" && (req.method == "GET" || req.method == "HEAD")) return health();
      if (req.path == "/v1/prewarm" && req.method == "POST") return prewarm(req);
      if (req.path == "/v1/dictate" && req.method == "POST") return dictate(req);
      if (req.path == "/v1/reload" && req.method == "POST") return reload(req);
      if (req.path == "/health" || req.path == "/v1/prewarm" || req.path == "/v1/dictate" || req.path == "/v1/reload")
        return http_error(405, "Method Not Allowed");
      return http_error(404, "Not Found");
    } catch (const HttpFail& f) {
      return http_error(f.status, f.msg);
    } catch (const std::exception& e) {
      logf_("[error] %s %s: %s", req.method.c_str(), req.path.c_str(), e.what());
      return http_error(500, e.what());
    }
  }
};

static HttpServer* g_server = nullptr;
static void on_signal(int) {
  if (g_server) g_server->stop();
}

static bool read_audio_file(const std::string& path, std::vector<float>& wav) {
  std::string err;
  if (!decode_audio_bytes(read_file(path), wav, err)) {
    fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str());
    return false;
  }
  return true;
}

// Offline list mode for evals: items [{"id", "path", "topk"?, "draft_text"?, "vocab"?, "mode"?}] -> one JSON line each.
static int run_batch(App& app, const std::string& items_path, const std::string& out_path) {
  Json items = json_parse(read_file(items_path));
  FILE* out = out_path.empty() ? stdout : fopen(out_path.c_str(), "w");
  PH_CHECK(out, "open %s", out_path.c_str());
  int n = 0;
  for (auto& it : items.arr) {
    std::vector<float> wav;
    if (!read_audio_file(it["path"].as_str(), wav)) continue;
    int k = it["topk"].truthy() ? int(it["topk"].as_int()) : app.svc.topk;
    std::string mode = it["mode"].as_str("default");
    std::vector<std::string> vocab = vocab_list(it["vocab"]);
    std::string screen = it["screen"].as_str("");
    std::lock_guard<std::mutex> g(app.svc.gpu);
    if (it["prewarm"].truthy()) app.svc.prewarm(vocab, screen, mode, k);
    Json r = app.svc.transcribe(wav, vocab, screen, mode, k, it["draft_text"].as_str(""),
                                !it.has("prefix_cache") || it["prefix_cache"].truthy());
    Json line = Json::make_obj();
    line.set("id", it["id"]);
    for (auto& kv : r.obj) line.set(kv.first, kv.second);
    fprintf(out, "%s\n", json_dump(line).c_str());
    fflush(out);
    n++;
  }
  if (out != stdout) fclose(out);
  logf_("[batch] %d items -> %s", n, out_path.empty() ? "stdout" : out_path.c_str());
  return 0;
}

int main(int argc, char** argv) {
  std::string model_dir = "/data/phonon/models/phonon_frontier_v6_e80_q4_g64", host = "0.0.0.0";
  int port = 8765, topk = 6, max_ctx = 4096, spec_k = 8;
  double max_audio_s = 300.0, chunk_s = 45.0;
  bool graphs = true, transcribe_mode = false;
  std::vector<std::string> files;
  std::string batch, out;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      PH_CHECK(i + 1 < argc, "missing value for %s", a.c_str());
      return argv[++i];
    };
    if (a == "--model-dir") model_dir = next();
    else if (a == "--host") host = next();
    else if (a == "--port") port = std::stoi(next());
    else if (a == "--topk") topk = std::stoi(next());
    else if (a == "--max-ctx") max_ctx = std::stoi(next());
    else if (a == "--max-audio-s") max_audio_s = std::stod(next());
    else if (a == "--chunk-s") chunk_s = std::stod(next());
    else if (a == "--spec-k") spec_k = std::stoi(next());
    else if (a == "--no-graphs") graphs = false;
    else if (a == "--batch") batch = next();
    else if (a == "--out") out = next();
    else if (a == "--transcribe") transcribe_mode = true;
    else if (transcribe_mode && a.rfind("--", 0) != 0) files.push_back(a);
    else {
      fprintf(stderr,
              "usage: phonon_cuda [--model-dir D] [--host H] [--port P] [--topk K] [--max-ctx N] [--max-audio-s S] "
              "[--spec-k K] [--no-graphs] [--transcribe FILE...] [--batch ITEMS.json --out OUT.jsonl]\n");
      return 2;
    }
  }
  PH_CHECK(topk >= 1 && topk <= MAX_TOPK, "--topk in [1, %d]", MAX_TOPK);
  PH_CHECK(spec_k >= 1 && spec_k + 1 <= MAX_STEP_ROWS, "--spec-k in [1, %d]", MAX_STEP_ROWS - 1);
  setvbuf(stdout, nullptr, _IOLBF, 0);
  App app;
  app.svc.max_audio_s = max_audio_s;
  app.svc.chunk_s = chunk_s;
  app.svc.load(model_dir, topk, max_ctx, spec_k, graphs);
  app.svc.warmup();
  logf_("[phonon] vram=%.2f GB", Service::vram_gb());
  if (transcribe_mode) {
    for (auto& f : files) {
      std::vector<float> wav;
      if (!read_audio_file(f, wav)) continue;
      std::lock_guard<std::mutex> g(app.svc.gpu);
      Json r = app.svc.transcribe(wav, {}, "", "default", topk, "");
      Json line = Json::make_obj();
      line.set("file", Json::make_str(f));
      for (auto& kv : r.obj) line.set(kv.first, kv.second);
      printf("%s\n", json_dump(line).c_str());
    }
    return 0;
  }
  if (!batch.empty()) return run_batch(app, batch, out);
  HttpServer server(host, port, [&](const HttpRequest& r) { return app.handle(r); });
  g_server = &server;
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  signal(SIGPIPE, SIG_IGN);
  logf_("[phonon] %s listening on %s:%d", kServer, host.c_str(), port);
  if (!server.run()) {
    logf_("[phonon] failed to bind %s:%d", host.c_str(), port);
    return 1;
  }
  logf_("[phonon] stopped");
  return 0;
}
