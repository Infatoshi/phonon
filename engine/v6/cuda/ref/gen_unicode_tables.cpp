// Generates src/unicode_tables.inc from the Unicode Character Database.
//
// Two Unicode versions are involved on purpose:
//   * the HF `tokenizers` wheel (0.23.x) uses oniguruma 6.9.10 -> Unicode 16.0 for \p{..} and \s
//     (probed: U+1C8A Ll is a letter, U+323B0 (17.0) is not);
//   * Python 3.12 `str.lower()` / `re` \w use Unicode 15.0 (unicodedata.unidata_version).
//
// usage: gen_unicode_tables UCD16_DIR UCD15_DIR > src/unicode_tables.inc
//   UCD16_DIR: UnicodeData.txt, PropList.txt         (https://www.unicode.org/Public/16.0.0/ucd/)
//   UCD15_DIR: UnicodeData.txt, DerivedCoreProperties.txt (https://www.unicode.org/Public/15.0.0/ucd/)
//
// Flag bits (uint16 per code point, two-stage table with 128-entry blocks):
//   0 TL   tokenizer \p{L}           1 TU  [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
//   2 TLW  [\p{Ll}\p{Lm}\p{Lo}\p{M}] 3 TN  \p{N}
//   4 TWS  \s (White_Space)          5 PW  Python re \w (L* | numeric | '_')
//   6 PCASED Python Cased            7 PCI Python Case_Ignorable
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static const int N = 0x110000;

static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == d) { out.push_back(cur); cur.clear(); } else cur += c;
  }
  out.push_back(cur);
  return out;
}

static std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

struct Ucd {
  std::vector<std::string> gc = std::vector<std::string>(N, "Cn");
  std::vector<bool> numeric = std::vector<bool>(N, false);
  std::vector<int> lower = std::vector<int>(N, -1);
};

static void load_unicode_data(const std::string& path, Ucd& u) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  std::string line;
  int range_start = -1;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    auto fl = split(line, ';');
    int cp = (int)strtol(fl[0].c_str(), nullptr, 16);
    const std::string& name = fl[1];
    if (name.find(", First>") != std::string::npos) { range_start = cp; continue; }
    int lo = cp, hi = cp;
    if (name.find(", Last>") != std::string::npos) lo = range_start;
    for (int c = lo; c <= hi; c++) {
      u.gc[c] = fl[2];
      u.numeric[c] = !fl[8].empty();
      if (!fl[13].empty()) u.lower[c] = (int)strtol(fl[13].c_str(), nullptr, 16);
    }
  }
}

static void load_prop(const std::string& path, const std::string& prop, std::vector<bool>& out) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  std::string line;
  while (std::getline(f, line)) {
    auto h = line.find('#');
    if (h != std::string::npos) line = line.substr(0, h);
    if (trim(line).empty()) continue;
    auto fl = split(line, ';');
    if (fl.size() < 2 || trim(fl[1]) != prop) continue;
    std::string r = trim(fl[0]);
    int lo, hi;
    auto dd = r.find("..");
    if (dd != std::string::npos) {
      lo = (int)strtol(r.substr(0, dd).c_str(), nullptr, 16);
      hi = (int)strtol(r.substr(dd + 2).c_str(), nullptr, 16);
    } else {
      lo = hi = (int)strtol(r.c_str(), nullptr, 16);
    }
    for (int c = lo; c <= hi; c++) out[c] = true;
  }
}

int main(int argc, char** argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s UCD16_DIR UCD15_DIR\n", argv[0]); return 1; }
  std::string d16 = argv[1], d15 = argv[2];
  Ucd u16, u15;
  load_unicode_data(d16 + "/UnicodeData.txt", u16);
  load_unicode_data(d15 + "/UnicodeData.txt", u15);
  std::vector<bool> ws(N, false), cased(N, false), ci(N, false);
  load_prop(d16 + "/PropList.txt", "White_Space", ws);
  load_prop(d15 + "/DerivedCoreProperties.txt", "Cased", cased);
  load_prop(d15 + "/DerivedCoreProperties.txt", "Case_Ignorable", ci);

  std::vector<uint16_t> fl(N, 0);
  for (int c = 0; c < N; c++) {
    const std::string& g = u16.gc[c];
    bool L = g[0] == 'L', M = g[0] == 'M', Nn = g[0] == 'N';
    uint16_t f = 0;
    if (L) f |= 1;
    if (g == "Lu" || g == "Lt" || g == "Lm" || g == "Lo" || M) f |= 2;
    if (g == "Ll" || g == "Lm" || g == "Lo" || M) f |= 4;
    if (Nn) f |= 8;
    if (ws[c]) f |= 16;
    const std::string& g15 = u15.gc[c];
    if (g15[0] == 'L' || u15.numeric[c] || c == '_') f |= 32;
    if (cased[c]) f |= 64;
    if (ci[c]) f |= 128;
    fl[c] = f;
  }

  // two-stage table
  const int B = 128;
  std::map<std::vector<uint16_t>, int> blocks;
  std::vector<std::vector<uint16_t>> blist;
  std::vector<int> stage1;
  for (int b = 0; b < N / B; b++) {
    std::vector<uint16_t> blk(fl.begin() + b * B, fl.begin() + (b + 1) * B);
    auto it = blocks.find(blk);
    int idx;
    if (it == blocks.end()) {
      idx = (int)blist.size();
      blocks[blk] = idx;
      blist.push_back(blk);
    } else {
      idx = it->second;
    }
    stage1.push_back(idx);
  }

  printf("// GENERATED by ref/gen_unicode_tables.cpp from UCD 16.0.0 (tokenizer classes, White_Space)\n");
  printf("// and UCD 15.0.0 (Python 3.12 \\w, lower(), Cased, Case_Ignorable). Do not edit.\n");
  printf("#pragma once\n#include <cstdint>\nnamespace ph { namespace uni {\n");
  printf("enum : uint16_t { TL = 1, TU = 2, TLW = 4, TN = 8, TWS = 16, PW = 32, PCASED = 64, PCI = 128 };\n");
  printf("static const int kBlockShift = 7;\n");
  printf("static const uint16_t kStage1[%d] = {", (int)stage1.size());
  for (size_t i = 0; i < stage1.size(); i++) printf("%s%s%d", i ? "," : "", i % 32 ? "" : "\n", stage1[i]);
  printf("};\n");
  printf("static const uint16_t kStage2[%d][%d] = {\n", (int)blist.size(), B);
  for (auto& blk : blist) {
    printf("{");
    for (int i = 0; i < B; i++) printf("%s%d", i ? "," : "", blk[i]);
    printf("},\n");
  }
  printf("};\n");
  // Python 3.12 (UCD 15.0) simple lowercase mapping, sorted by code point
  std::vector<std::pair<int, int>> lm;
  for (int c = 0; c < N; c++)
    if (u15.lower[c] >= 0 && u15.lower[c] != c) lm.push_back({c, u15.lower[c]});
  printf("static const uint32_t kLower[%d][2] = {", (int)lm.size());
  for (size_t i = 0; i < lm.size(); i++) printf("%s%s{%d,%d}", i ? "," : "", i % 8 ? "" : "\n", lm[i].first, lm[i].second);
  printf("};\n");
  printf("static const int kLowerN = %d;\n", (int)lm.size());
  printf("}}  // namespace ph::uni\n");
  fprintf(stderr, "blocks=%zu lower=%zu\n", blist.size(), lm.size());
  return 0;
}
