// test_tokenizer: compares ph::Tokenizer against HF outputs dumped by ref/tok_ref.py.
// usage: test_tokenizer TOKENIZER_JSON REF_JSON
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "json.hpp"
#include "tokenizer.hpp"

using namespace ph;

static std::string slurp(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
  std::string s;
  fseek(f, 0, SEEK_END);
  s.resize(size_t(ftell(f)));
  fseek(f, 0, SEEK_SET);
  if (!s.empty() && fread(&s[0], 1, s.size(), f) != s.size()) exit(2);
  fclose(f);
  return s;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static std::string show(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c < 0x20 || c == 0x7f) { char b[8]; snprintf(b, sizeof b, "\\x%02x", c); o += b; }
    else o += char(c);
  }
  return o.size() > 160 ? o.substr(0, 160) + "..." : o;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s tokenizer.json tok_ref.json\n", argv[0]); return 2; }
  Tokenizer tok;
  auto t0 = std::chrono::steady_clock::now();
  if (!tok.load(argv[1])) { fprintf(stderr, "load failed\n"); return 1; }
  double load_ms = ms_since(t0);
  printf("load: %.1f ms (internal %.1f ms), vocab_size=%d\n", load_ms, tok.load_ms(), tok.vocab_size());
  // repeat load to show steady-state (page cache warm)
  {
    Tokenizer t2;
    auto t1 = std::chrono::steady_clock::now();
    t2.load(argv[1]);
    printf("load (2nd): %.1f ms\n", ms_since(t1));
  }

  Json ref = json_parse(slurp(argv[2]));
  int fails = 0, shown = 0;
  auto fail = [&](const char* what, const std::string& text, const std::string& detail) {
    fails++;
    if (shown++ < 25) printf("FAIL %s: text=[%s] %s\n", what, show(text).c_str(), detail.c_str());
  };
  auto ids_str = [](const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < 40; i++) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
  };

  // ---- encode / decode / strip on text cases
  const Json& cases = ref["cases"];
  int enc_ok = 0, dec_ok = 0, strip_ok = 0;
  std::map<std::string, std::pair<int, int>> by_tag;
  for (size_t i = 0; i < cases.size(); i++) {
    const Json& c = cases[i];
    const std::string& text = c["text"].str;
    std::vector<int> want;
    for (auto& x : c["ids"].arr) want.push_back(int(x.as_int()));
    std::vector<int> got = tok.encode(text);
    auto& bt = by_tag[c["tag"].str];
    bt.second++;
    if (got == want) { enc_ok++; bt.first++; }
    else fail("encode", text, "want=" + ids_str(want) + " got=" + ids_str(got));
    std::string d = tok.decode(want);
    if (d == c["dec"].str) dec_ok++;
    else fail("decode", text, "want=[" + show(c["dec"].str) + "] got=[" + show(d) + "]");
    if (py_strip(d) == c["dec_strip"].str) strip_ok++;
    else fail("strip", text, "got=[" + show(py_strip(d)) + "]");
  }
  printf("encode: %d/%zu exact\n", enc_ok, cases.size());
  for (auto& kv : by_tag) printf("  %-16s %d/%d\n", kv.first.c_str(), kv.second.first, kv.second.second);
  printf("decode(encode ids): %d/%zu exact\n", dec_ok, cases.size());
  printf("py_strip(decode): %d/%zu exact\n", strip_ok, cases.size());

  // ---- random id-list decodes (partial UTF-8 -> U+FFFD)
  const Json& dc = ref["decode_cases"];
  int dd_ok = 0;
  for (size_t i = 0; i < dc.size(); i++) {
    std::vector<int> ids;
    for (auto& x : dc[i]["ids"].arr) ids.push_back(int(x.as_int()));
    std::string d = tok.decode(ids);
    if (d == dc[i]["dec"].str) dd_ok++;
    else fail("decode_list", ids_str(ids), "want=[" + show(dc[i]["dec"].str) + "] got=[" + show(d) + "]");
  }
  printf("decode(random id lists): %d/%zu exact\n", dd_ok, dc.size());

  // ---- every token: token_text, strip, tnorm
  const Json& toks = ref["tokens"];
  int tt_ok = 0, ts_ok = 0, tn_ok = 0;
  for (size_t i = 0; i < toks.size(); i++) {
    const Json& t = toks[i];
    int id = int(t[0].as_int());
    std::string s = tok.token_text(id);
    if (s == t[1].str) tt_ok++;
    else fail("token_text", std::to_string(id), "want=[" + show(t[1].str) + "] got=[" + show(s) + "]");
    if (py_strip(t[1].str) == t[2].str) ts_ok++;
    else fail("token_strip", t[1].str, "got=[" + show(py_strip(t[1].str)) + "]");
    if (tnorm(t[1].str) == t[3].str) tn_ok++;
    else fail("token_tnorm", t[1].str, "want=[" + show(t[3].str) + "] got=[" + show(tnorm(t[1].str)) + "]");
  }
  printf("token_text: %d/%zu, strip: %d/%zu, tnorm: %d/%zu exact\n", tt_ok, toks.size(), ts_ok, toks.size(), tn_ok,
         toks.size());

  // ---- python helpers on arbitrary text
  const Json& py = ref["py"];
  int ps_ok = 0, pl_ok = 0, pt_ok = 0;
  for (size_t i = 0; i < py.size(); i++) {
    const std::string& t = py[i][0].str;
    if (py_strip(t) == py[i][1].str) ps_ok++; else fail("py_strip", t, "");
    if (py_lower(t) == py[i][2].str) pl_ok++; else fail("py_lower", t, "want=[" + show(py[i][2].str) + "] got=[" + show(py_lower(t)) + "]");
    if (tnorm(t) == py[i][3].str) pt_ok++; else fail("tnorm", t, "want=[" + show(py[i][3].str) + "] got=[" + show(tnorm(t)) + "]");
  }
  printf("python helpers on %zu texts: strip %d, lower %d, tnorm %d exact\n", py.size(), ps_ok, pl_ok, pt_ok);

  // ---- timing
  {
    std::string s300;
    for (size_t i = 0; i < cases.size() && s300.size() < 300; i++)
      if (cases[i]["tag"].str == "item.gold") s300 += cases[i]["text"].str + " ";
    s300.resize(300);
    while (!s300.empty() && (s300.back() & 0xC0) == 0x80) s300.pop_back();
    if (!s300.empty() && (unsigned char)s300.back() >= 0xC0) s300.pop_back();
    const int R = 2000;
    size_t ntok = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < R; r++) ntok += tok.encode(s300).size();
    double us = ms_since(t1) * 1000.0 / R;
    printf("encode %zu-char string: %.1f us/call (%zu tokens)\n", s300.size(), us, ntok / R);
    std::string sys;
    for (size_t i = 0; i < cases.size(); i++)
      if (cases[i]["tag"].str == "sys.default" && cases[i]["text"].str.size() > sys.size()) sys = cases[i]["text"].str;
    t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < R; r++) ntok += tok.encode(sys).size();
    printf("encode longest sys prompt (%zu bytes): %.1f us/call\n", sys.size(), ms_since(t1) * 1000.0 / R);
    std::vector<int> all;
    for (size_t i = 0; i < cases.size(); i++) for (auto& x : cases[i]["ids"].arr) all.push_back(int(x.as_int()));
    t1 = std::chrono::steady_clock::now();
    size_t nb = tok.decode(all).size();
    printf("decode %zu ids -> %zu bytes: %.2f ms\n", all.size(), nb, ms_since(t1));
  }

  printf("%s (%d failures)\n", fails ? "FAILED" : "ALL PASS", fails);
  return fails ? 1 : 0;
}
