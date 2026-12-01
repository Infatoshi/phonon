// test_audio: compare the CUDA audio front-end against ref/out/audio (dumped by ref/audio_ref.py).
// Usage: test_audio [model_dir] [ref_dir]
// Per clip: chained stage errors (logmel, conv, layer0, layer23, lnpost, mm, final) and teacher-forced
// stage errors (layer0 from ref conv, layer23 from ref layer22, head from ref layer23). Then warm timing.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "audio.hpp"
#include "json.hpp"

using namespace ph;

static std::vector<float> read_f32(const std::string& path, size_t expect) {
  std::string s = read_file(path);
  PH_CHECK(s.size() == expect * 4, "%s: %zu bytes, expected %zu floats", path.c_str(), s.size(), expect);
  std::vector<float> v(expect);
  memcpy(v.data(), s.data(), s.size());
  return v;
}

static std::vector<float> d2h_bf16(const bf16* d, size_t n) {
  std::vector<uint16_t> b(n);
  CUDA_CHECK(cudaMemcpy(b.data(), d, n * 2, cudaMemcpyDeviceToHost));
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = bf16_to_f32_host(b[i]);
  return f;
}

static bf16* h2d_bf16(const std::vector<float>& f) {
  std::vector<uint16_t> b(f.size());
  for (size_t i = 0; i < f.size(); ++i) b[i] = f32_to_bf16_host(f[i]);
  bf16* d;
  CUDA_CHECK(cudaMalloc(&d, b.size() * 2));
  CUDA_CHECK(cudaMemcpy(d, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
  return d;
}

struct Err {
  double maxabs = 0, meanabs = 0, exact = 0, refmax = 0;
};
static Err compare(const std::vector<float>& a, const std::vector<float>& r) {
  Err e;
  size_t eq = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = std::fabs(double(a[i]) - double(r[i]));
    e.maxabs = std::max(e.maxabs, d);
    e.meanabs += d;
    e.refmax = std::max(e.refmax, std::fabs(double(r[i])));
    eq += (a[i] == r[i]);
  }
  e.meanabs /= double(a.size());
  e.exact = double(eq) / double(a.size());
  return e;
}
// relative L2 error and the minimum per-row cosine similarity (rows of width D)
static void rel_cos(const std::vector<float>& a, const std::vector<float>& r, int D, double& rel, double& mincos) {
  double num = 0, den = 0;
  mincos = 1;
  for (size_t row = 0; row < a.size() / D; ++row) {
    double ab = 0, aa = 0, bb = 0;
    for (int j = 0; j < D; ++j) {
      double x = a[row * D + j], y = r[row * D + j];
      ab += x * y; aa += x * x; bb += y * y;
      num += (x - y) * (x - y);
    }
    den += bb;
    mincos = std::min(mincos, ab / std::sqrt(aa * bb + 1e-30));
  }
  rel = std::sqrt(num / (den + 1e-30));
}

static void print_err(const char* clip, const char* stage, const Err& e) {
  printf("  %-6s %-14s max_abs %.3e  mean_abs %.3e  bf16_exact %6.2f%%  (|ref|max %.2f)\n", clip, stage, e.maxabs,
         e.meanabs, 100.0 * e.exact, e.refmax);
}

int main(int argc, char** argv) {
  std::string model = argc > 1 ? argv[1] : "/data/phonon/models/phonon_frontier_v6_e80_q4_g64";
  std::string ref = argc > 2 ? argv[2] : "ref/out/audio";
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  size_t free0, total;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  AudioEncoder enc;
  double t0 = now_ms();
  if (argc > 4 && std::string(argv[4]) == "noat") enc.set_autotune(false);
  enc.load(model, s);
  size_t free1;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  printf("load %.0f ms, encoder vram_bytes %.1f MiB (cudaMemGetInfo delta %.1f MiB incl. context/cuBLAS)\n",
         now_ms() - t0, enc.vram_bytes() / 1048576.0, (free0 - free1) / 1048576.0);

  bool ok = true, strict = true;
  {  // tables
    Json tj = json_parse(read_file(ref + "/tables.json"));
    std::vector<float> mt = read_f32(ref + "/mel_T.bin", 201 * 128), mine = AudioEncoder::mel_filters();
    Err e = compare(mine, mt);
    printf("tables: mel_T max_abs %.3e exact %.2f%%;", e.maxabs, 100 * e.exact);
    std::vector<float> pe = read_f32(ref + "/posemb.bin", 13 * 1024), pm = AudioEncoder::pos_table();
    Err e2 = compare(pm, pe);
    size_t bfeq = 0;
    for (size_t i = 0; i < pe.size(); ++i) bfeq += f32_to_bf16_host(pe[i]) == f32_to_bf16_host(pm[i]);
    printf(" posemb fp32 max_abs %.3e, bf16 exact %.2f%%\n", e2.maxabs, 100.0 * bfeq / pe.size());
    (void)tj;
  }

  const char* clips[] = {"c1p7", "c7p9", "c8p1", "c15p1", "c0p3", "zeros1s", "cat30", "c90"};
  const int maxN = 1170;
  bf16 *t_logmel, *t_conv, *t_l0, *t_l23, *t_lnp, *t_mm, *out, *scratch;
  CUDA_CHECK(cudaMalloc(&t_logmel, (size_t)128 * 9000 * 2));
  CUDA_CHECK(cudaMalloc(&t_conv, (size_t)maxN * 2048));
  CUDA_CHECK(cudaMalloc(&t_l0, (size_t)maxN * 2048));
  CUDA_CHECK(cudaMalloc(&t_l23, (size_t)maxN * 2048));
  CUDA_CHECK(cudaMalloc(&t_lnp, (size_t)maxN * 2048));
  CUDA_CHECK(cudaMalloc(&t_mm, (size_t)maxN * 4096));
  CUDA_CHECK(cudaMalloc(&out, (size_t)maxN * 2304 * 2));
  CUDA_CHECK(cudaMalloc(&scratch, (size_t)maxN * 2304 * 2));
  bf16 *t_c1, *t_c3;
  CUDA_CHECK(cudaMalloc(&t_c1, (size_t)AudioEncoder::kConvGroup * 3200 * 480 * 2));
  CUDA_CHECK(cudaMalloc(&t_c3, (size_t)AudioEncoder::kConvGroup * 208 * 480 * 2));
  std::vector<std::vector<float>> wavs;
  printf("\n%-8s %6s %5s  %-12s %-12s\n", "clip", "sec", "N", "final max", "final mean");
  std::vector<std::string> summary;
  const bool bench_only = argc > 3 && std::string(argv[3]) == "bench";
  if (bench_only) {
    std::string d = ref + "/c7p9";
    Json meta = json_parse(read_file(d + "/meta.json"));
    wavs.push_back(read_f32(d + "/wav.bin", meta["n_samples"].as_int()));
  }
  for (const char* clip : clips) {
    if (bench_only) break;
    std::string d = ref + "/" + clip;
    Json meta = json_parse(read_file(d + "/meta.json"));
    int ns = int(meta["n_samples"].as_int());
    std::vector<float> wav = read_f32(d + "/wav.bin", ns);
    int N = AudioEncoder::n_tokens(ns), L = AudioEncoder::n_frames(ns);
    PH_CHECK(meta["final"][0].as_int() == N, "%s: n_tokens %d vs ref %lld", clip, N, (long long)meta["final"][0].as_int());
    PH_CHECK(meta["logmel"][1].as_int() == L, "%s: frames", clip);
    AudioTaps taps;
    taps.logmel = t_logmel; taps.conv = t_conv; taps.layer0 = t_l0; taps.layer23 = t_l23;
    taps.lnpost = t_lnp; taps.mm = t_mm; taps.conv1 = t_c1; taps.conv3 = t_c3;
    int n = enc.encode(wav.data(), ns, out, s, &taps);
    PH_CHECK(n == N, "encode returned %d", n);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaGetLastError());
    printf("[%s] samples %d frames %d tokens %d\n", clip, ns, L, N);
    auto R = [&](const char* name, size_t cnt) { return read_f32(d + "/" + name + ".bin", cnt); };
    std::vector<float> r_logmel = R("logmel", (size_t)128 * L), r_conv = R("conv", (size_t)N * 1024),
                       r_l0 = R("layer0", (size_t)N * 1024), r_l22 = R("layer22", (size_t)N * 1024),
                       r_l23 = R("layer23", (size_t)N * 1024), r_lnp = R("lnpost", (size_t)N * 1024),
                       r_mm = R("mm", (size_t)N * 2048), r_fin = R("final", (size_t)N * 2304);
    print_err(clip, "logmel", compare(d2h_bf16(t_logmel, (size_t)128 * L), r_logmel));
    if ((L + 99) / 100 <= AudioEncoder::kConvGroup) {
      const int nch = (L + 99) / 100;
      std::vector<float> m1 = d2h_bf16(t_c1, (size_t)nch * 3200 * 480), r1 = R("conv1", (size_t)nch * 3200 * 480);
      std::vector<float> p1(m1.size());
      for (int c = 0; c < nch; ++c)
        for (int o = 0; o < 480; ++o)
          for (int p = 0; p < 3200; ++p) p1[((size_t)c * 480 + o) * 3200 + p] = m1[((size_t)c * 3200 + p) * 480 + o];
      print_err(clip, "conv1", compare(p1, r1));
      std::vector<float> m3 = d2h_bf16(t_c3, (size_t)nch * 208 * 480), r3 = R("conv3", (size_t)nch * 208 * 480);
      std::vector<float> p3(m3.size());
      for (int c = 0; c < nch; ++c)
        for (int o = 0; o < 480; ++o)
          for (int f = 0; f < 16; ++f)
            for (int t = 0; t < 13; ++t)
              p3[(((size_t)c * 480 + o) * 16 + f) * 13 + t] = m3[(((size_t)c * 13 + t) * 16 + f) * 480 + o];
      print_err(clip, "conv3", compare(p3, r3));
    }
    print_err(clip, "conv+pos",compare(d2h_bf16(t_conv, (size_t)N * 1024), r_conv));
    print_err(clip, "layer0", compare(d2h_bf16(t_l0, (size_t)N * 1024), r_l0));
    print_err(clip, "layer23", compare(d2h_bf16(t_l23, (size_t)N * 1024), r_l23));
    print_err(clip, "ln_post", compare(d2h_bf16(t_lnp, (size_t)N * 1024), r_lnp));
    print_err(clip, "mm_proj", compare(d2h_bf16(t_mm, (size_t)N * 2048), r_mm));
    std::vector<float> mine = d2h_bf16(out, (size_t)N * 2304);
    Err ef = compare(mine, r_fin);
    print_err(clip, "FINAL", ef);
    // noise envelope: fp32 oracle and torch-with-other-kernels
    std::vector<float> r32 = R("final_fp32", (size_t)N * 2304), ralt = R("final_alt", (size_t)N * 2304);
    Err eo = compare(mine, r32), et = compare(r_fin, r32), ea = compare(ralt, r_fin);
    print_err(clip, "ours-vs-fp32", eo);
    print_err(clip, "torch-vs-fp32", et);
    print_err(clip, "torchalt-vs-t", ea);
    double rel_o, cos_o, rel_a, cos_a, rel_t, cos_t;
    rel_cos(mine, r_fin, 2304, rel_o, cos_o);
    rel_cos(ralt, r_fin, 2304, rel_a, cos_a);
    rel_cos(r_fin, r32, 2304, rel_t, cos_t);
    double rel_of, cos_of;
    rel_cos(mine, r32, 2304, rel_of, cos_of);
    printf("  %-6s rel_L2 / min_row_cos: ours-vs-torch %.2e / %.6f  torchalt-vs-torch %.2e / %.6f  "
           "ours-vs-fp32 %.2e / %.6f  torch-vs-fp32 %.2e / %.6f\n",
           clip, rel_o, cos_o, rel_a, cos_a, rel_of, cos_of, rel_t, cos_t);
    // teacher forced
    {
      bf16* h = h2d_bf16(r_conv);
      enc.run_layers(h, N, 0, 1, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      print_err(clip, "tf:layer0", compare(d2h_bf16(h, (size_t)N * 1024), r_l0));
      CUDA_CHECK(cudaFree(h));
      h = h2d_bf16(r_l22);
      enc.run_layers(h, N, 23, 24, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      print_err(clip, "tf:layer23", compare(d2h_bf16(h, (size_t)N * 1024), r_l23));
      CUDA_CHECK(cudaFree(h));
      h = h2d_bf16(r_l23);
      enc.run_head(h, N, scratch, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      print_err(clip, "tf:head", compare(d2h_bf16(scratch, (size_t)N * 2304), r_fin));
      CUDA_CHECK(cudaFree(h));
    }
    float enc_ms;
    {  // warm per-clip encode time (CUDA events, median of 11)
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0));
      CUDA_CHECK(cudaEventCreate(&e1));
      std::vector<float> tt;
      for (int i = 0; i < 14; ++i) {
        CUDA_CHECK(cudaEventRecord(e0, s));
        enc.encode(wav.data(), ns, out, s);
        CUDA_CHECK(cudaEventRecord(e1, s));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 3) tt.push_back(ms);
      }
      std::sort(tt.begin(), tt.end());
      enc_ms = tt[5];
      CUDA_CHECK(cudaEventDestroy(e0));
      CUDA_CHECK(cudaEventDestroy(e1));
    }
    char buf[200];
    snprintf(buf, sizeof buf, "%-8s %6.2f %5d %6.2f  %.3e %.3e | %.3e %.3e | %.3e %.3e | %.3e %.3e", clip,
             ns / 16000.0, N, enc_ms, ef.maxabs, ef.meanabs, ea.maxabs, ea.meanabs, eo.maxabs, eo.meanabs,
             et.maxabs, et.meanabs);
    summary.push_back(buf);
    if (ef.maxabs > 1e-2) strict = false;
    // pass criterion: at the bf16 noise floor, i.e. no further from the fp32 oracle than torch-bf16 itself
    // (relative L2 within 1.5x, worst-row cosine to the oracle within 0.01 of torch's worst row)
    if (!(rel_of <= 1.5 * rel_t + 1e-3) || cos_of < cos_t - 0.01) {
      ok = false;
      printf("  %s: NOISE-FLOOR CHECK FAILED\n", clip);
    }
    if (std::string(clip) == "c7p9") wavs.push_back(wav);
  }
  printf("\nclip sec N encode_ms, then final embeddings (max_abs mean_abs): ours-vs-torch | torchalt-vs-torch | "
         "ours-vs-fp32 | torch-vs-fp32\n");
  for (auto& l : summary) printf("%s\n", l.c_str());

  // ---- timing: warm encode of the 7.9 s clip
  {
    const std::vector<float>& w = wavs[0];
    for (int i = 0; i < 10; ++i) enc.encode(w.data(), int(w.size()), out, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<float> ts;
    std::vector<double> walls;
    for (int i = 0; i < 50; ++i) {
      double w0 = now_ms();
      CUDA_CHECK(cudaEventRecord(e0, s));
      enc.encode(w.data(), int(w.size()), out, s);
      CUDA_CHECK(cudaEventRecord(e1, s));
      CUDA_CHECK(cudaEventSynchronize(e1));
      walls.push_back(now_ms() - w0);
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    std::sort(walls.begin(), walls.end());
    printf("\nwarm encode 7.9 s (N=%d): cuda-event median %.3f ms (min %.3f, p90 %.3f), wall median %.3f ms\n",
           AudioEncoder::n_tokens(int(w.size())), ts[25], ts[0], ts[45], walls[25]);
    enc.set_profile(true);
    std::vector<std::vector<float>> acc(4);
    for (int i = 0; i < 20; ++i) {
      enc.encode(w.data(), int(w.size()), out, s);
      auto p = enc.last_profile();
      for (int j = 0; j < 4; ++j) acc[j].push_back(p[j].second);
    }
    auto p = enc.last_profile();
    printf("stage breakdown (median of 20):\n");
    for (int j = 0; j < 4; ++j) {
      std::sort(acc[j].begin(), acc[j].end());
      printf("  %-22s %.3f ms\n", p[j].first.c_str(), acc[j][10]);
    }
    enc.set_profile(false);
  }
  printf("\nstrict final max_abs <= 1e-2: %s (unreachable: torch with other cuDNN/SDPA kernels differs from itself "
         "by the same amount, see torchalt column)\n", strict ? "yes" : "no");
  printf("%s (ours vs fp32 oracle: rel_L2 within 1.5x and worst-row cosine within 0.01 of torch-bf16 vs oracle)\n",
         ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
