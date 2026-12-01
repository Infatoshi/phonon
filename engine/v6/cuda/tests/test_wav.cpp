// test_wav: compares ph::decode_audio_bytes / decode_pcm16 against ref/wav_ref.py outputs (bitwise).
// usage: test_wav MANIFEST_JSON
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "json.hpp"
#include "wav.hpp"

using namespace ph;

static bool slurp(const std::string& path, std::string& s) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  s.resize(size_t(ftell(f)));
  fseek(f, 0, SEEK_SET);
  bool ok = s.empty() || fread(&s[0], 1, s.size(), f) == s.size();
  fclose(f);
  return ok;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s manifest.json\n", argv[0]); return 2; }
  std::string mj;
  if (!slurp(argv[1], mj)) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
  Json man = json_parse(mj);
  int n_ok = 0, n_fail = 0, n_err_ok = 0;
  double worst = 0;
  size_t total_samples = 0, total_bit_mismatch = 0;
  double decode_ms = 0;
  double max_ms = 0;
  std::string max_name;
  for (size_t i = 0; i < man.size(); i++) {
    const Json& m = man[i];
    std::string name = m["name"].str, raw;
    if (!slurp(m["path"].str, raw)) { printf("FAIL %s: cannot read input\n", name.c_str()); n_fail++; continue; }
    std::vector<float> got;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = m["kind"].str == "wav" ? decode_audio_bytes(raw, got, err) : decode_pcm16(raw, int(m["sr"].as_int()), got, err);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    decode_ms += ms;
    if (ms > max_ms) { max_ms = ms; max_name = name; }
    if (m.has("error")) {
      if (!ok) { n_err_ok++; printf("ok   %-40s expected error: py=[%s] cpp=[%s]\n", name.c_str(), m["error"].str.c_str(), err.c_str()); }
      else { n_fail++; printf("FAIL %s: python raised [%s] but C++ decoded %zu samples\n", name.c_str(), m["error"].str.c_str(), got.size()); }
      continue;
    }
    if (!ok) { n_fail++; printf("FAIL %s: C++ error %s\n", name.c_str(), err.c_str()); continue; }
    std::string ref;
    slurp(m["out"].str, ref);
    size_t n = ref.size() / 4;
    if (got.size() != n) { n_fail++; printf("FAIL %s: length %zu vs ref %zu\n", name.c_str(), got.size(), n); continue; }
    const float* rf = (const float*)ref.data();
    size_t mism = 0;
    double md = 0;
    for (size_t k = 0; k < n; k++) {
      uint32_t a, b;
      memcpy(&a, &got[k], 4);
      memcpy(&b, &rf[k], 4);
      if (a != b) {
        mism++;
        if (!(std::isnan(got[k]) && std::isnan(rf[k]))) {
          double d = std::fabs(double(got[k]) - double(rf[k]));
          if (std::isnan(d)) d = INFINITY;
          if (d > md) md = d;
        }
      }
    }
    total_samples += n;
    total_bit_mismatch += mism;
    if (md > worst) worst = md;
    if (mism == 0) n_ok++;
    else n_fail++;
    if (mism || name.rfind("synth", 0) == 0 || name.rfind("pcm16", 0) == 0 || name.rfind("elliot", 0) == 0)
      printf("%s %-40s n=%-8zu bit_mismatch=%zu max_abs_diff=%.3g\n", mism ? "FAIL" : "ok  ", name.c_str(), n, mism, md);
  }
  printf("cases=%zu bitwise_exact=%d expected_errors_matched=%d failures=%d\n", man.size(), n_ok, n_err_ok, n_fail);
  printf("samples compared=%zu bit_mismatches=%zu max_abs_diff=%.3g\n", total_samples, total_bit_mismatch, worst);
  printf("decode time total %.1f ms, slowest %s %.2f ms\n", decode_ms, max_name.c_str(), max_ms);
  printf("%s\n", n_fail ? "FAILED" : "ALL PASS");
  return n_fail ? 1 : 0;
}
