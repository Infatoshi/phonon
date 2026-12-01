// Stage-1 decoder parity: compare against ref/decoder_ref.py dumps (visit partials, logits, greedy tokens).
// Usage: test_decoder MODEL_DIR REF_CLIP_DIR [--graphs] [--steps N]
#include <algorithm>
#include <cmath>
#include <set>

#include "decoder.hpp"
#include "json.hpp"

using namespace ph;

static std::vector<float> read_f32(const std::string& p, size_t n) {
  std::vector<float> v(n);
  FILE* f = fopen(p.c_str(), "rb");
  PH_CHECK(f, "open %s", p.c_str());
  PH_CHECK(fread(v.data(), 4, n, f) == n, "short %s", p.c_str());
  fclose(f);
  return v;
}

struct Cmp {
  double max_abs = 0, max_ref = 0, dot = 0, na = 0, nb = 0;
  size_t n = 0;
};
static Cmp compare(const std::vector<float>& a, const std::vector<float>& b) {
  Cmp c;
  size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) continue;
    c.max_abs = std::max(c.max_abs, std::fabs(double(a[i]) - b[i]));
    c.max_ref = std::max(c.max_ref, std::fabs(double(b[i])));
    c.dot += double(a[i]) * b[i];
    c.na += double(a[i]) * a[i];
    c.nb += double(b[i]) * b[i];
    c.n++;
  }
  return c;
}

static std::vector<int> topk_idx(const std::vector<float>& v, int k) {
  std::vector<int> idx(v.size());
  for (size_t i = 0; i < v.size(); i++) idx[i] = int(i);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
    float x = std::isfinite(v[a]) ? v[a] : -1e30f, y = std::isfinite(v[b]) ? v[b] : -1e30f;
    return x > y || (x == y && a < b);
  });
  idx.resize(k);
  return idx;
}

static std::set<int> ban_repeats(const std::vector<int>& gl) {
  std::set<int> out;
  if (gl.size() < 5) return out;
  size_t n = gl.size();
  for (size_t j = 0; j + 4 < n; j++) {
    bool eq = true;
    for (int q = 0; q < 4; q++)
      if (gl[j + q] != gl[n - 4 + q]) { eq = false; break; }
    if (eq) out.insert(gl[j + 4]);
  }
  return out;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  PH_CHECK(argc >= 3, "usage: test_decoder MODEL_DIR REF_DIR [--graphs]");
  std::string model = argv[1], ref = argv[2];
  bool graphs = false;
  for (int i = 3; i < argc; i++)
    if (std::string(argv[i]) == "--graphs") graphs = true;
  Json meta = json_parse(read_file(ref + "/index.json"));
  std::vector<int> ids;
  for (auto& v : meta["prompt_ids"].arr) ids.push_back(int(v.as_int()));
  int P = int(meta["P"].as_int()), n_aud = int(meta["n_aud"].as_int());
  int n = int(ids.size());
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  Decoder dec;
  dec.load(model, 2048, st);
  dec.set_topk(4);
  // audio embeddings
  auto& ti = meta["tensors"]["prefill/emb"];
  std::vector<float> emb = read_f32(ref + "/" + ti["file"].str, size_t(n_aud) * W_);
  std::vector<uint16_t> embh(emb.size());
  for (size_t i = 0; i < emb.size(); i++) embh[i] = f32_to_bf16_host(emb[i]);
  bf16* d_emb;
  CUDA_CHECK(cudaMalloc(&d_emb, embh.size() * 2));
  CUDA_CHECK(cudaMemcpy(d_emb, embh.data(), embh.size() * 2, cudaMemcpyHostToDevice));

  auto report = [&](const std::string& tag, const std::string& refname, const std::vector<float>& mine) {
    if (!meta["tensors"].has(refname)) return;
    auto& t = meta["tensors"][refname];
    size_t cnt = 1;
    for (auto& s : t["shape"].arr) cnt *= size_t(s.as_int());
    std::vector<float> r = read_f32(ref + "/" + t["file"].str, cnt);
    Cmp c = compare(mine, r);
    double cos = c.dot / std::sqrt(c.na * c.nb + 1e-30);
    printf("  %-28s n=%-8zu max_abs=%-10.4g max_ref=%-9.4g cos=%.6f%s\n", tag.c_str(), c.n, c.max_abs, c.max_ref, cos,
           mine.size() != cnt ? " SIZE-MISMATCH" : "");
  };

  // ---- 1) full prefill with taps
  dec.tap_enabled = true;
  double t0 = now_ms();
  dec.prefill(ids.data(), n, 0, P, P + n_aud, d_emb);
  double t1 = now_ms();
  printf("prefill n=%d %.1f ms (with taps)\n", n, t1 - t0);
  std::vector<std::string> names;
  for (auto& kv : dec.taps) names.push_back(kv.first);
  if (const char* dd = getenv("PH_DUMP")) {
    for (auto& kv : dec.taps) {
      std::string p = std::string(dd) + "/" + kv.first + ".f32";
      FILE* f = fopen(p.c_str(), "wb");
      fwrite(kv.second.data(), 4, kv.second.size(), f);
      fclose(f);
    }
  }
  for (auto& nm : names) report("prefill/" + nm, "prefill/" + nm, dec.taps[nm]);
  std::vector<float> lg(VOCAB_PAD);
  CUDA_CHECK(cudaMemcpy(lg.data(), dec.logits_row(0), VOCAB_PAD * 4, cudaMemcpyDeviceToHost));
  report("prefill/logits", "prefill/logits", lg);
  auto t5 = topk_idx(lg, 5);
  printf("  top5 mine:");
  for (int x : t5) printf(" %d(%.3f)", x, lg[x]);
  printf("\n  top5 ref: ");
  for (size_t i = 0; i < meta["top5"].size(); i++)
    printf(" %lld(%.3f)", (long long)meta["top5"][i].as_int(), meta["top5_vals"][i].as_double());
  printf("\n");
  // ---- 2) two eager decode steps
  std::vector<int> ft;
  for (auto& v : meta["first_tokens"].arr) ft.push_back(int(v.as_int()));
  int tok = dec.argmax_host()[0];
  printf("first token mine=%d ref=%d\n", tok, ft[0]);
  for (int s = 0; s < 2; s++) {
    dec.taps.clear();
    int tk = ft[s];
    dec.step(&tk, 1, n + s);
    for (auto& kv : dec.taps) report("step" + std::to_string(s) + "/" + kv.first, "step" + std::to_string(s) + "/" + kv.first, kv.second);
    CUDA_CHECK(cudaMemcpy(lg.data(), dec.logits_row(0), VOCAB_PAD * 4, cudaMemcpyDeviceToHost));
    report("step" + std::to_string(s) + "/logits", "step" + std::to_string(s) + "/logits", lg);
    printf("  step%d argmax mine=%d ref=%d\n", s, dec.argmax_host()[0], ft[s + 1]);
  }
  dec.tap_enabled = false;
  dec.taps.clear();
  // ---- 3) prefix flow + greedy decode
  if (graphs) {
    double g0 = now_ms();
    dec.capture_graphs({4}, {1}, {256, 512});
    printf("captured graphs in %.0f ms\n", now_ms() - g0);
  }
  std::vector<int> gen_ref;
  for (auto& v : meta["gen_ids"].arr) gen_ref.push_back(int(v.as_int()));
  dec.prefill(ids.data(), P, 0, 0, 0, nullptr);
  PrefixEntry* pe = dec.snapshot_prefix(P);
  for (int rep = 0; rep < 2; rep++) {
    dec.restore_prefix(pe);
    double a = now_ms();
    dec.prefill(ids.data() + P, n - P, P, 0, n_aud, d_emb);
    double b = now_ms();
    std::vector<int> gen;
    int nx = dec.argmax_host()[0];
    int cur = n;
    int max_new = std::min(240, std::max(24, int(meta["n_samples"].as_int() / 16000.0 * 7.0) + 16));
    if (nx != 200006 && nx != 200010) {
      gen.push_back(nx);
      for (int i = 0; i < max_new - 1; i++) {
        dec.step(&gen.back(), 1, cur);
        int p = dec.argmax_host()[0];
        auto banned = ban_repeats(gen);
        if (!banned.empty() && banned.count(p)) p = dec.argmax_masked(0, std::vector<int>(banned.begin(), banned.end()));
        cur++;
        if (p == 200006 || p == 200010) break;
        gen.push_back(p);
      }
    }
    double c = now_ms();
    bool same = gen == gen_ref;
    printf("rep%d prefix-suffix prefill %.1f ms, decode %zu tok %.1f ms (%.2f ms/step) match_ref=%s\n", rep, b - a,
           gen.size(), c - b, (c - b) / std::max<size_t>(1, gen.size() - 1), same ? "YES" : "NO");
    if (!same) {
      printf("  mine:");
      for (int x : gen) printf(" %d", x);
      printf("\n  ref: ");
      for (int x : gen_ref) printf(" %d", x);
      printf("\n");
    }
  }
  dec.free_prefix(pe);
  return 0;
}
