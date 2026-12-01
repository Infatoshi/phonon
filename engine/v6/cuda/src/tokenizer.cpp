// phonon_cuda: HF fast-tokenizer reimplementation (see tokenizer.hpp). No regex/ICU libraries: the
// pre-tokenizer regex is hand-compiled below and Unicode classes come from src/unicode_tables.inc.
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <queue>
#include <stdexcept>

#include "json.hpp"
#include "unicode_tables.inc"

namespace ph {

namespace {

// The exact Split pattern this file implements (onig, Unicode 16.0). load() refuses anything else.
const char* kPattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

inline uint16_t uflags(uint32_t c) {
  if (c >= 0x110000) return 0;
  return uni::kStage2[uni::kStage1[c >> uni::kBlockShift]][c & 127];
}

void put_utf8(std::string& o, uint32_t c) {
  if (c < 0x80) o += char(c);
  else if (c < 0x800) { o += char(0xC0 | (c >> 6)); o += char(0x80 | (c & 63)); }
  else if (c < 0x10000) { o += char(0xE0 | (c >> 12)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
  else { o += char(0xF0 | (c >> 18)); o += char(0x80 | ((c >> 12) & 63)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
}

// Validates one UTF-8 sequence at s[i]; returns its length (1..4) and the code point, or 0 with
// `bad` = number of bytes forming the maximal invalid subpart (Rust/Python "replace" semantics).
inline int utf8_next(const unsigned char* s, size_t n, size_t i, uint32_t& cp, int& bad) {
  unsigned char b = s[i];
  if (b < 0x80) { cp = b; return 1; }
  int w;
  unsigned char lo = 0x80, hi = 0xBF;
  if (b >= 0xC2 && b <= 0xDF) w = 2;
  else if (b >= 0xE0 && b <= 0xEF) { w = 3; if (b == 0xE0) lo = 0xA0; if (b == 0xED) hi = 0x9F; }
  else if (b >= 0xF0 && b <= 0xF4) { w = 4; if (b == 0xF0) lo = 0x90; if (b == 0xF4) hi = 0x8F; }
  else { bad = 1; return 0; }
  if (i + 1 >= n || s[i + 1] < lo || s[i + 1] > hi) { bad = 1; return 0; }
  if (w == 2) { cp = ((b & 0x1F) << 6) | (s[i + 1] & 0x3F); return 2; }
  if (i + 2 >= n || (s[i + 2] & 0xC0) != 0x80) { bad = 2; return 0; }
  if (w == 3) { cp = ((b & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); return 3; }
  if (i + 3 >= n || (s[i + 3] & 0xC0) != 0x80) { bad = 3; return 0; }
  cp = ((b & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
  return 4;
}

bool utf8_valid(const std::string& s) {
  const unsigned char* p = (const unsigned char*)s.data();
  size_t n = s.size(), i = 0;
  while (i < n) {
    if (p[i] < 0x80) { i++; continue; }
    uint32_t cp; int bad;
    int k = utf8_next(p, n, i, cp, bad);
    if (!k) return false;
    i += k;
  }
  return true;
}

// decode valid UTF-8 into code points + byte offsets (offs has n+1 entries)
void to_cps(const std::string& s, std::vector<uint32_t>& cps, std::vector<uint32_t>& offs) {
  const unsigned char* p = (const unsigned char*)s.data();
  size_t n = s.size(), i = 0;
  cps.clear(); offs.clear();
  while (i < n) {
    uint32_t cp; int bad;
    int k = utf8_next(p, n, i, cp, bad);
    if (!k) { cp = 0xFFFD; k = bad; }
    cps.push_back(cp);
    offs.push_back(uint32_t(i));
    i += k;
  }
  offs.push_back(uint32_t(n));
}

// GPT-2 bytes_to_unicode
struct ByteMap {
  uint32_t b2u[256];
  int16_t u2b[512];
  ByteMap() {
    for (int i = 0; i < 512; i++) u2b[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
      bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
      b2u[b] = keep ? uint32_t(b) : uint32_t(256 + n++);
    }
    for (int b = 0; b < 256; b++) u2b[b2u[b]] = int16_t(b);
  }
};
const ByteMap& bytemap() { static ByteMap m; return m; }

// byte-level string -> raw bytes; false if some char is outside the byte alphabet
bool bytelevel_decode(const std::string& s, std::string& out) {
  const ByteMap& bm = bytemap();
  out.clear();
  const unsigned char* p = (const unsigned char*)s.data();
  size_t n = s.size(), i = 0;
  while (i < n) {
    uint32_t cp; int bad;
    int k = utf8_next(p, n, i, cp, bad);
    if (!k || cp >= 512 || bm.u2b[cp] < 0) return false;
    out += char(bm.u2b[cp]);
    i += k;
  }
  return true;
}

inline uint64_t hash_bytes(const char* p, size_t n) {
  uint64_t h = 1469598103934665603ull ^ (n * 0x9E3779B97F4A7C15ull);
  for (size_t i = 0; i < n; i++) { h ^= (unsigned char)p[i]; h *= 1099511628211ull; }
  return h ^ (h >> 29);
}
inline uint64_t hash_key(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
  return k;
}

// ---- fast JSON string reader (for the 1M vocab/merge strings) ----
[[noreturn]] void jfail(const char* m) { throw std::runtime_error(std::string("tokenizer.json: ") + m); }
inline void jws(const char*& p, const char* e) {
  while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
}
inline void jexpect(const char*& p, const char* e, char c) {
  jws(p, e);
  if (p >= e || *p != c) jfail("unexpected character");
  p++;
}
uint32_t jhex4(const char*& p, const char* e) {
  if (e - p < 4) jfail("short \\u");
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    char c = *p++;
    v <<= 4;
    if (c >= '0' && c <= '9') v |= c - '0';
    else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
    else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
    else jfail("bad hex");
  }
  return v;
}
void jstr(const char*& p, const char* e, std::string& o) {
  jws(p, e);
  if (p >= e || *p != '"') jfail("expected string");
  p++;
  o.clear();
  for (;;) {
    const char* q = p;
    while (q < e && *q != '"' && *q != '\\') q++;
    o.append(p, q);
    p = q;
    if (p >= e) jfail("unterminated string");
    if (*p == '"') { p++; return; }
    p++;  // backslash
    if (p >= e) jfail("bad escape");
    char x = *p++;
    switch (x) {
      case '"': o += '"'; break;
      case '\\': o += '\\'; break;
      case '/': o += '/'; break;
      case 'b': o += '\b'; break;
      case 'f': o += '\f'; break;
      case 'n': o += '\n'; break;
      case 'r': o += '\r'; break;
      case 't': o += '\t'; break;
      case 'u': {
        uint32_t c = jhex4(p, e);
        if (c >= 0xD800 && c < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
          const char* save = p;
          p += 2;
          uint32_t c2 = jhex4(p, e);
          if (c2 >= 0xDC00 && c2 < 0xE000) c = 0x10000 + ((c - 0xD800) << 10) + (c2 - 0xDC00);
          else { p = save; c = 0xFFFD; }
        } else if (c >= 0xD800 && c < 0xE000) {
          c = 0xFFFD;
        }
        put_utf8(o, c);
        break;
      }
      default: jfail("bad escape char");
    }
  }
}
long jint(const char*& p, const char* e) {
  jws(p, e);
  char* end = nullptr;
  long v = strtol(p, &end, 10);
  if (end == p) jfail("expected integer");
  p = end;
  return v;
}
// after a value inside a container: returns true if another element follows
inline bool jnext(const char*& p, const char* e, char close) {
  jws(p, e);
  if (p < e && *p == ',') { p++; return true; }
  if (p < e && *p == close) { p++; return false; }
  jfail("expected , or close");
}

// ---------------------------------------------------------------- pre-tokenizer regex
// Hand-compiled backtracking semantics of kPattern (oniguruma leftmost-first alternation, greedy
// quantifiers). F[i] = Unicode flags of cps[i]; returns match end or 0 if no alternative matches.
struct Matcher {
  const uint32_t* c;
  const uint16_t* F;
  size_t n;

  bool isP(size_t i) const {  // [^\r\n\p{L}\p{N}]
    return i < n && !(F[i] & (uni::TL | uni::TN)) && c[i] != '\r' && c[i] != '\n';
  }
  size_t run(size_t i, uint16_t mask) const {
    size_t j = i;
    while (j < n && (F[j] & mask)) j++;
    return j - i;
  }
  static bool ci(uint32_t x, char lower) {  // onig case-insensitive single char (s also folds U+017F)
    if (x == uint32_t(lower) || x == uint32_t(lower - 32)) return true;
    return lower == 's' && x == 0x17F;
  }
  size_t contraction(size_t i) const {  // (?i:'s|'t|'re|'ve|'m|'ll|'d)? at i; returns length
    if (i >= n || c[i] != '\'' || i + 1 >= n) return 0;
    uint32_t a = c[i + 1];
    if (ci(a, 's') || ci(a, 't') || ci(a, 'm') || ci(a, 'd')) return 2;
    if (i + 2 < n) {
      uint32_t b = c[i + 2];
      if (ci(a, 'r') && ci(b, 'e')) return 3;
      if (ci(a, 'v') && ci(b, 'e')) return 3;
      if (ci(a, 'l') && ci(b, 'l')) return 3;
    }
    return 0;
  }
  size_t alt1(size_t s) const {
    for (int p = 1; p >= 0; p--) {
      if (p && !isP(s)) continue;
      size_t t = s + p;
      size_t k = run(t, uni::TU);
      for (size_t kk = k + 1; kk-- > 0;) {
        size_t q = t + kk;
        if (q < n && (F[q] & uni::TLW)) {
          size_t e = q + run(q, uni::TLW);
          return e + contraction(e);
        }
      }
    }
    return 0;
  }
  size_t alt2(size_t s) const {
    for (int p = 1; p >= 0; p--) {
      if (p && !isP(s)) continue;
      size_t t = s + p;
      size_t k = run(t, uni::TU);
      if (k == 0) continue;
      size_t e = t + k;
      e += run(e, uni::TLW);
      return e + contraction(e);
    }
    return 0;
  }
  size_t alt3(size_t s) const {
    size_t k = 0;
    while (k < 3 && s + k < n && (F[s + k] & uni::TN)) k++;
    return k ? s + k : 0;
  }
  bool isQ(size_t i) const { return i < n && !(F[i] & (uni::TWS | uni::TL | uni::TN)); }
  size_t alt4(size_t s) const {
    for (int p = 1; p >= 0; p--) {
      if (p && !(s < n && c[s] == ' ')) continue;
      size_t t = s + p;
      size_t k = 0;
      while (isQ(t + k)) k++;
      if (!k) continue;
      size_t e = t + k;
      while (e < n && (c[e] == '\r' || c[e] == '\n' || c[e] == '/')) e++;
      return e;
    }
    return 0;
  }
  size_t match(size_t s) const {
    size_t e;
    if ((e = alt1(s))) return e;
    if ((e = alt2(s))) return e;
    if ((e = alt3(s))) return e;
    if ((e = alt4(s))) return e;
    size_t w = run(s, uni::TWS);
    if (!w) return 0;
    // \s*[\r\n]+ : last CR/LF inside the whitespace run
    for (size_t j = s + w; j-- > s;)
      if (c[j] == '\r' || c[j] == '\n') return j + 1;
    // \s+(?!\S)
    if (s + w == n) return s + w;
    if (w >= 2) return s + w - 1;
    // \s+
    return s + w;
  }
};

}  // namespace

std::string utf8_lossy(const std::string& bytes) {
  const unsigned char* p = (const unsigned char*)bytes.data();
  size_t n = bytes.size(), i = 0;
  std::string o;
  o.reserve(n + 8);
  while (i < n) {
    size_t j = i;
    while (j < n && p[j] < 0x80) j++;
    o.append(bytes, i, j - i);
    i = j;
    if (i >= n) break;
    uint32_t cp; int bad;
    int k = utf8_next(p, n, i, cp, bad);
    if (k) { o.append(bytes, i, k); i += k; }
    else { o += "\xEF\xBF\xBD"; i += bad; }
  }
  return o;
}

// ---------------------------------------------------------------- hashing
int Tokenizer::vocab_find(const char* p, size_t n) const {
  uint64_t h = hash_bytes(p, n) & vmask_;
  for (;;) {
    int32_t id = vtab_[h];
    if (id < 0) return -1;
    if (len_[id] == n && memcmp(arena_.data() + off_[id], p, n) == 0) return id;
    h = (h + 1) & vmask_;
  }
}
void Tokenizer::vocab_insert(int id) {
  const char* p = arena_.data() + off_[id];
  size_t n = len_[id];
  uint64_t h = hash_bytes(p, n) & vmask_;
  for (;;) {
    int32_t cur = vtab_[h];
    if (cur < 0) { vtab_[h] = id; return; }
    if (len_[cur] == n && memcmp(arena_.data() + off_[cur], p, n) == 0) { vtab_[h] = id; return; }
    h = (h + 1) & vmask_;
  }
}
const Tokenizer::MergeSlot* Tokenizer::merge_find(int a, int b) const {
  uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
  uint64_t h = hash_key(key) & mmask_;
  for (;;) {
    const MergeSlot& s = mtab_[h];
    if (s.rank < 0) return nullptr;
    if (s.key == key) return &s;
    h = (h + 1) & mmask_;
  }
}
void Tokenizer::merge_insert(int a, int b, int rank, int id) {
  uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
  uint64_t h = hash_key(key) & mmask_;
  for (;;) {
    MergeSlot& s = mtab_[h];
    if (s.rank < 0 || s.key == key) { s.key = key; s.rank = rank; s.id = id; return; }  // later wins (HashMap)
    h = (h + 1) & mmask_;
  }
}

int Tokenizer::token_id(const std::string& s) const {
  for (auto& sp : specials_)
    if (sp.text == s) return sp.id;
  return vocab_find(s.data(), s.size());
}

// ---------------------------------------------------------------- load
bool Tokenizer::load(const std::string& path) {
  auto t0 = std::chrono::steady_clock::now();
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "[tokenizer] cannot open %s\n", path.c_str()); return false; }
  std::string data;
  fseek(f, 0, SEEK_END);
  long fsz = ftell(f);
  fseek(f, 0, SEEK_SET);
  data.resize(size_t(fsz));
  size_t got = fsz > 0 ? fread(&data[0], 1, size_t(fsz), f) : 0;
  fclose(f);
  if (got != size_t(fsz)) { fprintf(stderr, "[tokenizer] short read %s\n", path.c_str()); return false; }

  std::vector<std::pair<std::string, long>> vocab;  // raw bytes, id
  std::vector<std::pair<std::string, std::string>> merges;  // raw bytes
  Json added, pretok, normalizer, decoder;
  std::vector<std::pair<std::string, Json>> model_misc;
  size_t n_unmappable = 0;
  try {
    const char* p = data.data();
    const char* e = p + data.size();
    jexpect(p, e, '{');
    std::string key, a, b, raw;
    jws(p, e);
    if (p < e && *p == '}') jfail("empty document");
    do {
      jstr(p, e, key);
      jexpect(p, e, ':');
      if (key == "model") {
        jexpect(p, e, '{');
        do {
          std::string mk;
          jstr(p, e, mk);
          jexpect(p, e, ':');
          if (mk == "vocab") {
            jexpect(p, e, '{');
            jws(p, e);
            if (*p == '}') { p++; }
            else {
              vocab.reserve(200000);
              do {
                jstr(p, e, a);
                jexpect(p, e, ':');
                long id = jint(p, e);
                if (!bytelevel_decode(a, raw)) { n_unmappable++; raw = a; id = -1 - id; }
                vocab.emplace_back(raw, id);
              } while (jnext(p, e, '}'));
            }
          } else if (mk == "merges") {
            jexpect(p, e, '[');
            jws(p, e);
            if (*p == ']') { p++; }
            else {
              merges.reserve(430000);
              std::string ra, rb;
              do {
                jws(p, e);
                if (*p == '[') {
                  p++;
                  jstr(p, e, a);
                  jexpect(p, e, ',');
                  jstr(p, e, b);
                  jexpect(p, e, ']');
                } else {
                  jstr(p, e, a);  // legacy "a b"
                  size_t sp = a.find(' ', 1);
                  if (sp == std::string::npos) jfail("bad merge");
                  b = a.substr(sp + 1);
                  a.resize(sp);
                }
                if (!bytelevel_decode(a, ra) || !bytelevel_decode(b, rb)) jfail("merge with non byte-level token");
                merges.emplace_back(ra, rb);
              } while (jnext(p, e, ']'));
            }
          } else {
            json_detail::Parser ps{p, e};
            model_misc.emplace_back(mk, ps.value());
            p = ps.p;
          }
        } while (jnext(p, e, '}'));
      } else {
        json_detail::Parser ps{p, e};
        Json v = ps.value();
        p = ps.p;
        if (key == "added_tokens") added = std::move(v);
        else if (key == "pre_tokenizer") pretok = std::move(v);
        else if (key == "normalizer") normalizer = std::move(v);
        else if (key == "decoder") decoder = std::move(v);
      }
    } while (jnext(p, e, '}'));
  } catch (const std::exception& ex) {
    fprintf(stderr, "[tokenizer] parse error: %s\n", ex.what());
    return false;
  }

  // ---- validate the pipeline is the one implemented here
  auto bad = [&](const char* why) { fprintf(stderr, "[tokenizer] unsupported tokenizer.json: %s\n", why); return false; };
  auto mget = [&](const char* k) -> const Json& {
    static Json null_json;
    for (auto& kv : model_misc) if (kv.first == k) return kv.second;
    return null_json;
  };
  if (mget("type").as_str() != "BPE") return bad("model.type != BPE");
  if (!mget("ignore_merges").truthy()) return bad("ignore_merges must be true");
  if (mget("byte_fallback").truthy()) return bad("byte_fallback");
  if (!mget("dropout").is_null()) return bad("dropout");
  if (!mget("continuing_subword_prefix").is_null() || !mget("end_of_word_suffix").is_null()) return bad("subword affixes");
  if (!normalizer.is_null()) return bad("normalizer must be null");
  if (decoder["type"].as_str() != "ByteLevel") return bad("decoder != ByteLevel");
  {
    const Json& seq = pretok["pretokenizers"];
    if (pretok["type"].as_str() != "Sequence" || seq.size() != 2) return bad("pre_tokenizer layout");
    const Json& sp = seq[0];
    const Json& bl = seq[1];
    if (sp["type"].as_str() != "Split" || sp["pattern"]["Regex"].as_str() != kPattern ||
        sp["behavior"].as_str() != "Isolated" || sp["invert"].truthy())
      return bad("Split pattern differs from the hand-compiled one");
    if (bl["type"].as_str() != "ByteLevel" || bl["use_regex"].truthy() || bl["add_prefix_space"].truthy())
      return bad("ByteLevel pre-tokenizer options");
  }

  // ---- vocab
  n_base_ = 0;
  for (auto& v : vocab) n_base_ = std::max<int>(n_base_, int(v.second >= 0 ? v.second : -1 - v.second) + 1);
  int max_id = n_base_ - 1;
  for (size_t i = 0; i < added.size(); i++) max_id = std::max<int>(max_id, int(added[i]["id"].as_int()));
  tok_bytes_.assign(size_t(max_id + 1), std::string());
  std::vector<char> is_base(size_t(n_base_), 0);
  size_t total = 0;
  for (auto& v : vocab) total += v.first.size();
  arena_.clear();
  arena_.reserve(total);
  off_.assign(size_t(n_base_), 0);
  len_.assign(size_t(n_base_), 0);
  for (auto& v : vocab) {
    bool mappable = v.second >= 0;
    int id = int(mappable ? v.second : -1 - v.second);
    is_base[size_t(id)] = 1;
    tok_bytes_[size_t(id)] = v.first;
    if (mappable) {
      off_[size_t(id)] = uint32_t(arena_.size());
      len_[size_t(id)] = uint32_t(v.first.size());
      arena_ += v.first;
    }
  }
  size_t cap = 1;
  while (cap < vocab.size() * 2) cap <<= 1;
  vtab_.assign(cap, -1);
  vmask_ = cap - 1;
  for (auto& v : vocab)
    if (v.second >= 0) vocab_insert(int(v.second));
  for (int bt = 0; bt < 256; bt++) {
    char ch = char(bt);
    byte_id_[bt] = vocab_find(&ch, 1);
    if (byte_id_[bt] < 0) return bad("byte token missing from vocab");
  }

  // ---- merges
  cap = 1;
  while (cap < merges.size() * 2) cap <<= 1;
  mtab_.assign(cap, MergeSlot{0, -1, -1});
  mmask_ = cap - 1;
  std::string cat;
  for (size_t r = 0; r < merges.size(); r++) {
    auto& m = merges[r];
    int ia = vocab_find(m.first.data(), m.first.size());
    int ib = vocab_find(m.second.data(), m.second.size());
    cat = m.first;
    cat += m.second;
    int ic = vocab_find(cat.data(), cat.size());
    if (ia < 0 || ib < 0 || ic < 0) return bad("merge token out of vocabulary");
    merge_insert(ia, ib, int(r), ic);
  }

  // ---- added tokens (decode: ByteLevel decoder maps chars if all are in the byte alphabet)
  specials_.clear();
  for (size_t i = 0; i < added.size(); i++) {
    const Json& t = added[i];
    int id = int(t["id"].as_int());
    std::string content = t["content"].as_str();
    if (t["normalized"].truthy() || t["lstrip"].truthy() || t["rstrip"].truthy() || t["single_word"].truthy())
      return bad("added token options (normalized/lstrip/rstrip/single_word) not implemented");
    std::string rawb;
    tok_bytes_[size_t(id)] = bytelevel_decode(content, rawb) ? rawb : content;
    specials_.push_back({content, id});
  }
  std::stable_sort(specials_.begin(), specials_.end(),
                   [](const Special& x, const Special& y) { return x.text.size() > y.text.size(); });
  for (auto& sp : specials_)
    if (sp.text.size() < 2 || sp.text[0] != '<' || sp.text[1] != '|') return bad("added token not of the form <|...");

  load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (n_unmappable) fprintf(stderr, "[tokenizer] note: %zu vocab tokens outside the byte alphabet\n", n_unmappable);
  return true;
}

// ---------------------------------------------------------------- encode
void Tokenizer::bpe(const char* p, size_t n, std::vector<int>& out) const {
  struct Sym { int c, prev, next, len; };
  struct Mg { int pos, rank, id; };
  auto cmp = [](const Mg& x, const Mg& y) {  // max-heap top = lowest rank, then lowest pos
    if (x.rank != y.rank) return x.rank > y.rank;
    return x.pos > y.pos;
  };
  std::vector<Sym> sy(n);
  for (size_t i = 0; i < n; i++)
    sy[i] = Sym{byte_id_[(unsigned char)p[i]], int(i) - 1, i + 1 < n ? int(i) + 1 : -1, 1};
  std::priority_queue<Mg, std::vector<Mg>, decltype(cmp)> q(cmp);
  for (size_t i = 0; i + 1 < n; i++)
    if (const MergeSlot* m = merge_find(sy[i].c, sy[i + 1].c)) q.push(Mg{int(i), m->rank, m->id});
  while (!q.empty()) {
    Mg top = q.top();
    q.pop();
    Sym& cur = sy[size_t(top.pos)];
    if (cur.len == 0 || cur.next < 0) continue;
    int nx = cur.next;
    Sym right = sy[size_t(nx)];
    const MergeSlot* chk = merge_find(cur.c, right.c);
    if (!chk || chk->id != top.id) continue;
    cur.c = top.id;
    cur.len += right.len;
    cur.next = right.next;
    sy[size_t(nx)].len = 0;
    if (right.next >= 0) sy[size_t(right.next)].prev = top.pos;
    if (cur.prev >= 0)
      if (const MergeSlot* m = merge_find(sy[size_t(cur.prev)].c, cur.c)) q.push(Mg{cur.prev, m->rank, m->id});
    if (cur.next >= 0)
      if (const MergeSlot* m = merge_find(cur.c, sy[size_t(cur.next)].c)) q.push(Mg{top.pos, m->rank, m->id});
  }
  for (size_t i = 0; i < n; i++)
    if (sy[i].len) out.push_back(sy[i].c);
}

void Tokenizer::encode_segment(const std::string& s, std::vector<int>& out) const {
  if (s.empty()) return;
  std::vector<uint32_t> cps, offs;
  to_cps(s, cps, offs);
  std::vector<uint16_t> F(cps.size());
  for (size_t i = 0; i < cps.size(); i++) F[i] = uflags(cps[i]);
  Matcher m{cps.data(), F.data(), cps.size()};
  size_t n = cps.size(), i = 0, gap = 0;
  auto emit = [&](size_t a, size_t b) {
    const char* p = s.data() + offs[a];
    size_t len = offs[b] - offs[a];
    int id = vocab_find(p, len);
    if (id >= 0) out.push_back(id);
    else bpe(p, len, out);
  };
  while (i < n) {
    size_t e = m.match(i);
    if (e > i) {
      if (gap < i) emit(gap, i);
      emit(i, e);
      i = e;
      gap = e;
    } else {
      i++;
    }
  }
  if (gap < n) emit(gap, n);
}

std::vector<int> Tokenizer::encode(const std::string& in) const {
  std::vector<int> out;
  const std::string* sp = &in;
  std::string fixed;
  if (!utf8_valid(in)) { fixed = utf8_lossy(in); sp = &fixed; }
  const std::string& s = *sp;
  size_t start = 0, pos = 0;
  while ((pos = s.find("<|", pos)) != std::string::npos) {
    const Special* hit = nullptr;
    for (auto& t : specials_)
      if (s.compare(pos, t.text.size(), t.text) == 0) { hit = &t; break; }
    if (!hit) { pos++; continue; }
    encode_segment(s.substr(start, pos - start), out);
    out.push_back(hit->id);
    pos += hit->text.size();
    start = pos;
  }
  encode_segment(s.substr(start), out);
  return out;
}

// ---------------------------------------------------------------- decode
std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string b;
  for (int id : ids)
    if (id >= 0 && size_t(id) < tok_bytes_.size()) b += tok_bytes_[size_t(id)];
  return utf8_lossy(b);
}

std::string Tokenizer::token_text(int id) const { return decode(std::vector<int>{id}); }

// ---------------------------------------------------------------- Python string helpers
static bool py_space(uint32_t c) {
  if (c < 0x80) return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20);
  return c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 ||
         c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

std::string py_strip(const std::string& in) {
  std::vector<uint32_t> cps, offs;
  to_cps(in, cps, offs);
  size_t a = 0, b = cps.size();
  while (a < b && py_space(cps[a])) a++;
  while (b > a && py_space(cps[b - 1])) b--;
  return in.substr(offs[a], offs[b] - offs[a]);
}

static uint32_t simple_lower(uint32_t c) {
  if (c < 0x80) return (c >= 'A' && c <= 'Z') ? c + 32 : c;
  int lo = 0, hi = uni::kLowerN - 1;
  while (lo <= hi) {
    int mid = (lo + hi) / 2;
    if (uni::kLower[mid][0] == c) return uni::kLower[mid][1];
    if (uni::kLower[mid][0] < c) lo = mid + 1; else hi = mid - 1;
  }
  return c;
}

std::string py_lower(const std::string& in) {
  std::vector<uint32_t> cps, offs;
  to_cps(in, cps, offs);
  std::string o;
  o.reserve(in.size());
  size_t n = cps.size();
  for (size_t i = 0; i < n; i++) {
    uint32_t c = cps[i];
    if (c == 0x130) { o += 'i'; put_utf8(o, 0x307); continue; }
    if (c == 0x3A3) {  // Final_Sigma (CPython handle_capital_sigma)
      long j = long(i) - 1;
      uint32_t x = 0;
      for (; j >= 0; j--) { x = cps[size_t(j)]; if (!(uflags(x) & uni::PCI)) break; }
      bool fs = j >= 0 && (uflags(x) & uni::PCASED);
      if (fs && i + 1 < n) {
        size_t k = i + 1;
        for (; k < n; k++) { x = cps[k]; if (!(uflags(x) & uni::PCI)) break; }
        fs = k == n || !(uflags(x) & uni::PCASED);
      }
      put_utf8(o, fs ? 0x3C2 : 0x3C3);
      continue;
    }
    put_utf8(o, simple_lower(c));
  }
  return o;
}

std::string tnorm(const std::string& s) {
  std::string l = py_lower(s);
  std::vector<uint32_t> cps, offs;
  to_cps(l, cps, offs);
  std::string o;
  for (uint32_t c : cps)
    if (c == '\'' || (uflags(c) & uni::PW)) put_utf8(o, c);
  return o;
}

}  // namespace ph
