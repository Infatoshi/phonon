// Pure Objective-C++17 byte-level BPE tokenizer. See tokenizer.hpp.
//
// Pipeline (mirrors HF tokenizers 0.23):
//   1. AddedVocabulary: split input on added-token contents (leftmost-longest), emit their ids.
//   2. Split pre-tokenizer (Isolated) with the o200k-style regex, hand-written matcher below.
//   3. ByteLevel (no prefix space, no regex): bytes -> byte-level chars; we work on raw bytes.
//   4. BPE with ignore_merges=true: whole-word vocab hit first, else rank-ordered merge loop.
// Decode: id -> token bytes (byte-level decoded), specials skipped, UTF-8 lossy (Rust rules).

#import <Foundation/Foundation.h>

#include "tokenizer.hpp"

#include <dlfcn.h>

#include <cstring>
#include <mutex>
#include <algorithm>
#include <queue>

namespace pm {

// ---------------------------------------------------------------------------------------------
// Unicode character classes
// ---------------------------------------------------------------------------------------------
namespace {

constexpr uint8_t kOnigUnicodeMajor = 16;

bool is_white_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}

// Per-code-point class bits, built once (~10 ms) from ICU general categories via libicucore, which
// Foundation already loads. NSCharacterSet is not usable here: its letter sets miss whole scripts
// (e.g. Tangut). Empty if ICU symbols cannot be resolved (load() then fails).
const std::vector<uint8_t>& flag_table() {
  static std::vector<uint8_t> table;
  static std::once_flag once;
  std::call_once(once, [] {
    using CharTypeFn = int8_t (*)(int32_t);
    using CharAgeFn = void (*)(int32_t, uint8_t*);
    @autoreleasepool {
      (void)[NSCharacterSet whitespaceCharacterSet];  // ensure Foundation (and libicucore) are loaded
    }
    CharTypeFn char_type = reinterpret_cast<CharTypeFn>(dlsym(RTLD_DEFAULT, "u_charType"));
    CharAgeFn char_age = reinterpret_cast<CharAgeFn>(dlsym(RTLD_DEFAULT, "u_charAge"));
    if (!char_type || !char_age) return;
    table.assign(0x110000, 0);
    for (uint32_t c = 0; c < 0x110000; ++c) {
      // UCharCategory: 0 Cn, 1 Lu, 2 Ll, 3 Lt, 4 Lm, 5 Lo, 6 Mn, 7 Me, 8 Mc, 9 Nd, 10 Nl, 11 No, 17 Co.
      int t = char_type(int32_t(c));
      if (t != 0 && c >= 0x80) {
        // HF tokenizers' Oniguruma uses Unicode 16.0 tables (checked against tokenizers 0.23.3: Unicode 16
        // letters split as letters, Unicode 17 additions do not); system ICU may be newer (17.0 on macOS 27).
        uint8_t age[4] = {0, 0, 0, 0};
        char_age(int32_t(c), age);
        if (age[0] > kOnigUnicodeMajor) t = 0;
      }
      // Apple's ICU gives some Private Use code points (U+F870..U+F8FF) letter/mark/digit categories;
      // standard Unicode (and Oniguruma) has every PUA code point as Co.
      if ((c >= 0xE000 && c <= 0xF8FF) || c >= 0xF0000) t = 17;
      uint8_t f = 0;
      if (t >= 1 && t <= 5) f |= detail::kCpL;
      if (t >= 9 && t <= 11) f |= detail::kCpN;
      if (t == 1 || t == 3 || t == 4 || t == 5 || (t >= 6 && t <= 8)) f |= detail::kCpA;
      if (t == 2 || t == 4 || t == 5 || (t >= 6 && t <= 8)) f |= detail::kCpB;
      if (is_white_space(c)) f |= detail::kCpWS;
      if (c == '\r' || c == '\n') f |= detail::kCpCRLF;
      table[c] = f;
    }
  });
  return table;
}

}  // namespace

uint8_t detail::cp_flags(uint32_t cp) {
  const std::vector<uint8_t>& t = flag_table();
  return cp < t.size() ? t[cp] : 0;
}

// ---------------------------------------------------------------------------------------------
// Byte-level alphabet (GPT-2 bytes_to_unicode)
// ---------------------------------------------------------------------------------------------
namespace {

struct ByteLevelMap {
  uint16_t byte_to_cp[256];
  int16_t cp_to_byte[324];
  ByteLevelMap() {
    for (int i = 0; i < 324; ++i) cp_to_byte[i] = -1;
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      uint16_t cp = direct[b] ? uint16_t(b) : uint16_t(256 + n++);
      byte_to_cp[b] = cp;
      cp_to_byte[cp] = int16_t(b);
    }
  }
};
const ByteLevelMap kBL;

// Decode one UTF-8 code point; returns length consumed (>=1). Invalid -> cp=0xFFFFFFFF, len 1.
inline int utf8_next(const uint8_t* s, size_t n, uint32_t* cp) {
  uint8_t c = s[0];
  if (c < 0x80) { *cp = c; return 1; }
  int len; uint32_t v; uint8_t lo = 0x80, hi = 0xBF;
  if (c >= 0xC2 && c <= 0xDF) { len = 2; v = c & 0x1F; }
  else if (c >= 0xE0 && c <= 0xEF) { len = 3; v = c & 0x0F; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
  else if (c >= 0xF0 && c <= 0xF4) { len = 4; v = c & 0x07; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
  else { *cp = 0xFFFFFFFFu; return 1; }
  for (int i = 1; i < len; ++i) {
    if (size_t(i) >= n) { *cp = 0xFFFFFFFFu; return i; }
    uint8_t d = s[i];
    if (d < lo || d > hi) { *cp = 0xFFFFFFFFu; return i; }
    lo = 0x80; hi = 0xBF;
    v = (v << 6) | (d & 0x3F);
  }
  *cp = v;
  return len;
}

// Byte-level string (UTF-8 of mapped chars) -> raw bytes. False if a char is outside the alphabet.
bool bytelevel_to_raw(const char* s, size_t n, std::string& out) {
  out.clear();
  const uint8_t* p = reinterpret_cast<const uint8_t*>(s);
  size_t i = 0;
  while (i < n) {
    uint32_t cp;
    int l = utf8_next(p + i, n - i, &cp);
    if (cp >= 324 || kBL.cp_to_byte[cp] < 0) return false;
    out.push_back(char(kBL.cp_to_byte[cp]));
    i += size_t(l);
  }
  return true;
}

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) out.push_back(char(cp));
  else if (cp < 0x800) { out.push_back(char(0xC0 | (cp >> 6))); out.push_back(char(0x80 | (cp & 0x3F))); }
  else if (cp < 0x10000) {
    out.push_back(char(0xE0 | (cp >> 12))); out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(char(0xF0 | (cp >> 18))); out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(char(0x80 | ((cp >> 6) & 0x3F))); out.push_back(char(0x80 | (cp & 0x3F)));
  }
}

inline uint64_t hash_bytes(const char* s, size_t n) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; ++i) { h ^= uint8_t(s[i]); h *= 0x100000001b3ull; }
  return h ^ (h >> 29);
}

inline uint64_t hash_u64(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
  return k;
}

// ---------------------------------------------------------------------------------------------
// Minimal JSON reader (enough for tokenizer.json)
// ---------------------------------------------------------------------------------------------
struct Json {
  const char* p;
  const char* e;
  std::string err;
  std::string scratch;

  bool fail(const std::string& m) {
    if (err.empty()) err = m + " at byte offset " + std::to_string(size_t(e - p)) + " from end";
    p = e;
    return false;
  }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
  bool peek(char c) { ws(); return p < e && *p == c; }
  bool eat(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
  bool expect(char c) { return eat(c) || fail(std::string("expected '") + c + "'"); }

  static int hexv(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }
  bool hex4(uint32_t* v) {
    if (e - p < 4) return false;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) { int h = hexv(p[i]); if (h < 0) return false; r = (r << 4) | uint32_t(h); }
    p += 4; *v = r;
    return true;
  }
  bool str(std::string& out) {
    out.clear();
    if (!expect('"')) return false;
    for (;;) {
      const char* s = p;
      while (p < e && *p != '"' && *p != '\\') ++p;
      out.append(s, size_t(p - s));
      if (p >= e) return fail("unterminated string");
      if (*p == '"') { ++p; return true; }
      ++p;  // backslash
      if (p >= e) return fail("bad escape");
      char c = *p++;
      switch (c) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t v;
          if (!hex4(&v)) return fail("bad \\u escape");
          if (v >= 0xD800 && v <= 0xDBFF && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
            const char* save = p;
            p += 2;
            uint32_t lo;
            if (hex4(&lo) && lo >= 0xDC00 && lo <= 0xDFFF) v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
            else p = save;
          }
          if (v >= 0xD800 && v <= 0xDFFF) v = 0xFFFD;
          append_utf8(out, v);
          break;
        }
        default: return fail("bad escape");
      }
    }
  }
  bool skip_string() {
    if (!expect('"')) return false;
    while (p < e) {
      if (*p == '\\') { p += 2; continue; }
      if (*p == '"') { ++p; return true; }
      ++p;
    }
    return fail("unterminated string");
  }
  bool integer(long long* v) {
    ws();
    bool neg = false;
    if (p < e && *p == '-') { neg = true; ++p; }
    if (p >= e || *p < '0' || *p > '9') return fail("expected integer");
    long long r = 0;
    while (p < e && *p >= '0' && *p <= '9') r = r * 10 + (*p++ - '0');
    if (p < e && (*p == '.' || *p == 'e' || *p == 'E')) return fail("expected integer, got float");
    *v = neg ? -r : r;
    return true;
  }
  bool literal(const char* lit) {
    size_t n = std::strlen(lit);
    if (size_t(e - p) < n || std::memcmp(p, lit, n) != 0) return fail(std::string("expected ") + lit);
    p += n;
    return true;
  }
  bool boolean(bool* b) {
    ws();
    if (p < e && *p == 't') { *b = true; return literal("true"); }
    if (p < e && *p == 'f') { *b = false; return literal("false"); }
    return fail("expected bool");
  }
  bool skip() {
    ws();
    if (p >= e) return fail("unexpected end");
    char c = *p;
    if (c == '"') return skip_string();
    if (c == '{') {
      ++p;
      if (eat('}')) return true;
      do {
        if (!skip_string() || !expect(':') || !skip()) return false;
      } while (eat(','));
      return expect('}');
    }
    if (c == '[') {
      ++p;
      if (eat(']')) return true;
      do { if (!skip()) return false; } while (eat(','));
      return expect(']');
    }
    if (c == 't') return literal("true");
    if (c == 'f') return literal("false");
    if (c == 'n') return literal("null");
    if (c == '-' || (c >= '0' && c <= '9')) {
      while (p < e && std::strchr("+-0123456789.eE", *p)) ++p;
      return true;
    }
    return fail("unexpected character");
  }
  // Iterate object members: f(key) must consume the value.
  template <class F>
  bool object(F&& f) {
    if (!expect('{')) return false;
    if (eat('}')) return true;
    std::string key;
    do {
      if (!str(key) || !expect(':')) return false;
      if (!f(key)) return false;
    } while (eat(','));
    return expect('}');
  }
  template <class F>
  bool array(F&& f) {
    if (!expect('[')) return false;
    if (eat(']')) return true;
    do { if (!f()) return false; } while (eat(','));
    return expect(']');
  }
};

constexpr const char* kExpectedSplitRegex =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

}  // namespace

// ---------------------------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------------------------
struct AddedToken {
  int id;
  bool special;
  std::string content;  // raw UTF-8 as matched in input text
};

struct TokenizerImpl {
  // Token bytes (raw, byte-level decoded) for every id in [0, n_ids).
  std::string arena;
  std::vector<uint32_t> tok_off, tok_len;
  std::vector<uint8_t> skip_on_decode;  // special added tokens (and vocab tokens equal to them)
  std::vector<uint8_t> has_tok;
  int model_vocab = 0;
  int total_vocab = 0;

  // Raw-bytes -> model id (open addressing).
  std::vector<int32_t> vslots;
  uint64_t vmask = 0;

  // (left id, right id) -> (rank, new id).
  struct MergeSlot { uint64_t key; uint32_t rank; int32_t id; };
  std::vector<MergeSlot> mslots;
  uint64_t mmask = 0;

  int byte_id[256];

  // Added tokens bucketed by first byte, longest first.
  std::vector<AddedToken> added;
  std::vector<int> added_by_byte[256];

  int vocab_find(const char* s, size_t n) const {
    uint64_t h = hash_bytes(s, n) & vmask;
    for (;;) {
      int32_t id = vslots[h];
      if (id < 0) return -1;
      if (tok_len[size_t(id)] == n && std::memcmp(arena.data() + tok_off[size_t(id)], s, n) == 0) return id;
      h = (h + 1) & vmask;
    }
  }
  void vocab_insert(int id) {
    uint64_t h = hash_bytes(arena.data() + tok_off[size_t(id)], tok_len[size_t(id)]) & vmask;
    while (vslots[h] >= 0) h = (h + 1) & vmask;
    vslots[h] = id;
  }
  const MergeSlot* merge_find(int a, int b) const {
    uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
    uint64_t h = hash_u64(key) & mmask;
    for (;;) {
      const MergeSlot& s = mslots[h];
      if (s.key == ~0ull) return nullptr;
      if (s.key == key) return &s;
      h = (h + 1) & mmask;
    }
  }
  void merge_insert(int a, int b, uint32_t rank, int id) {
    uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
    uint64_t h = hash_u64(key) & mmask;
    while (mslots[h].key != ~0ull && mslots[h].key != key) h = (h + 1) & mmask;
    mslots[h] = MergeSlot{key, rank, id};  // later duplicates overwrite (HF HashMap collect)
  }

  void bpe(const char* s, size_t n, std::vector<int>& out) const;
  void encode_segment(const char* s, size_t n, std::vector<int>& out) const;
};

// BPE on one pre-token (raw bytes). Mirrors tokenizers::models::bpe::Word::merge_all.
void TokenizerImpl::bpe(const char* s, size_t n, std::vector<int>& out) const {
  int whole = vocab_find(s, n);  // ignore_merges
  if (whole >= 0) { out.push_back(whole); return; }

  struct Sym { int id; int prev; int next; bool alive; };
  struct Item { uint32_t rank; int pos; int new_id; };
  struct Cmp {
    bool operator()(const Item& a, const Item& b) const {
      return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos;  // min-heap on (rank, pos)
    }
  };
  std::vector<Sym> sym;
  sym.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    int id = byte_id[uint8_t(s[i])];
    if (id < 0) continue;  // unreachable for this vocab (all 256 bytes present)
    int idx = int(sym.size());
    sym.push_back(Sym{id, idx - 1, -1, true});
    if (idx > 0) sym[size_t(idx - 1)].next = idx;
  }
  std::vector<Item> heap_storage;
  heap_storage.reserve(sym.size());
  std::priority_queue<Item, std::vector<Item>, Cmp> q(Cmp(), std::move(heap_storage));
  for (size_t i = 0; i + 1 < sym.size(); ++i) {
    if (const MergeSlot* m = merge_find(sym[i].id, sym[i + 1].id)) q.push(Item{m->rank, int(i), m->id});
  }
  while (!q.empty()) {
    Item top = q.top();
    q.pop();
    Sym& cur = sym[size_t(top.pos)];
    if (!cur.alive || cur.next < 0) continue;
    int nx = cur.next;
    const MergeSlot* m = merge_find(cur.id, sym[size_t(nx)].id);
    if (!m || m->id != top.new_id) continue;
    cur.id = top.new_id;
    sym[size_t(nx)].alive = false;
    cur.next = sym[size_t(nx)].next;
    if (cur.next >= 0) sym[size_t(cur.next)].prev = top.pos;
    if (cur.prev >= 0) {
      if (const MergeSlot* pm = merge_find(sym[size_t(cur.prev)].id, cur.id)) q.push(Item{pm->rank, cur.prev, pm->id});
    }
    if (cur.next >= 0) {
      if (const MergeSlot* nm = merge_find(cur.id, sym[size_t(cur.next)].id)) q.push(Item{nm->rank, top.pos, nm->id});
    }
  }
  for (int i = sym.empty() ? -1 : 0; i >= 0; i = sym[size_t(i)].next) out.push_back(sym[size_t(i)].id);
}

// Split one segment (no added tokens inside) with the o200k regex, Isolated behavior.
// emit(byte_offset, byte_len) is called for each piece in order.
template <class Emit>
static void split_pretokens(const char* s, size_t n, Emit&& emit) {
  if (n == 0) return;
  const std::vector<uint8_t>& ft = flag_table();
  // Decode to code points with byte offsets. Invalid UTF-8 bytes become single "other" chars.
  std::vector<uint32_t> cps;
  std::vector<uint8_t> fl;
  std::vector<uint32_t> off;
  cps.reserve(n); fl.reserve(n); off.reserve(n + 1);
  const uint8_t* p = reinterpret_cast<const uint8_t*>(s);
  for (size_t i = 0; i < n;) {
    uint32_t cp;
    int l = utf8_next(p + i, n - i, &cp);
    if (cp == 0xFFFFFFFFu) { cps.push_back(0xFFFD); fl.push_back(0); }
    else { cps.push_back(cp); fl.push_back(cp < ft.size() ? ft[cp] : 0); }
    off.push_back(uint32_t(i));
    i += size_t(l);
  }
  off.push_back(uint32_t(n));
  const size_t N = cps.size();
  using namespace detail;
  auto has = [&](size_t i, uint8_t m) { return i < N && (fl[i] & m); };
  auto isX = [&](size_t i) { return i < N && !(fl[i] & (kCpL | kCpN | kCpCRLF)); };   // [^\r\n\p{L}\p{N}]
  auto isY = [&](size_t i) { return i < N && !(fl[i] & (kCpWS | kCpL | kCpN)); };     // [^\s\p{L}\p{N}]
  auto run = [&](size_t i, uint8_t m) { size_t j = i; while (has(j, m)) ++j; return j - i; };
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)?
  auto suffix = [&](size_t e) -> size_t {
    if (e >= N || cps[e] != '\'' || e + 1 >= N) return e;
    auto fold = [](uint32_t c) -> uint32_t {
      if (c >= 'A' && c <= 'Z') return c + 32;
      if (c == 0x017F) return 's';  // LATIN SMALL LETTER LONG S case-folds to 's'
      return c;
    };
    uint32_t c1 = fold(cps[e + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return e + 2;
    if (e + 2 < N) {
      uint32_t c2 = fold(cps[e + 2]);
      if ((c1 == 'r' || c1 == 'v') && c2 == 'e') return e + 3;
      if (c1 == 'l' && c2 == 'l') return e + 3;
    }
    return e;
  };
  auto match = [&](size_t i) -> size_t {
    // Alt 1: X? A* B+ suffix?
    for (int take = isX(i) ? 1 : 0; take >= 0; --take) {
      size_t st = i + size_t(take);
      size_t a = run(st, kCpA);
      for (size_t k = a + 1; k-- > 0;) {
        if (has(st + k, kCpB)) {
          size_t e = st + k + run(st + k, kCpB);
          return suffix(e);
        }
      }
    }
    // Alt 2: X? A+ B* suffix?
    for (int take = isX(i) ? 1 : 0; take >= 0; --take) {
      size_t st = i + size_t(take);
      size_t a = run(st, kCpA);
      if (a > 0) {
        size_t e = st + a;
        e += run(e, kCpB);
        return suffix(e);
      }
    }
    // Alt 3: \p{N}{1,3}
    if (has(i, kCpN)) {
      size_t e = i + 1;
      while (e < i + 3 && has(e, kCpN)) ++e;
      return e;
    }
    // Alt 4: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
    {
      size_t st = (cps[i] == ' ') ? i + 1 : i;
      size_t e = st;
      while (isY(e)) ++e;
      if (e > st) {
        while (e < N && (cps[e] == '\r' || cps[e] == '\n' || cps[e] == '/')) ++e;
        return e;
      }
    }
    size_t w = run(i, kCpWS);
    if (w > 0) {
      // Alt 5: \s* [\r\n]+  -> ends right after the last \r/\n inside the whitespace run.
      for (size_t k = w; k-- > 0;) {
        if (fl[i + k] & kCpCRLF) return i + k + 1;
      }
      // Alt 6: \s+ (?!\S)
      if (i + w == N) return i + w;
      if (w >= 2) return i + w - 1;
      // Alt 7: \s+
      return i + w;
    }
    return i;  // no match
  };

  size_t i = 0, gap = 0;
  while (i < N) {
    size_t e = match(i);
    if (e == i) { ++i; continue; }  // unmatched char stays in a gap piece (unreachable for this regex)
    if (gap < i) emit(off[gap], off[i] - off[gap]);
    emit(off[i], off[e] - off[i]);
    i = gap = e;
  }
  if (gap < N) emit(off[gap], off[N] - off[gap]);
}

void TokenizerImpl::encode_segment(const char* s, size_t n, std::vector<int>& out) const {
  split_pretokens(s, n, [&](size_t o, size_t l) { bpe(s + o, l, out); });
}

std::vector<std::string> detail::pretokenize(const std::string& segment) {
  std::vector<std::string> pieces;
  split_pretokens(segment.data(), segment.size(),
                  [&](size_t o, size_t l) { pieces.emplace_back(segment, o, l); });
  return pieces;
}

// ---------------------------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------------------------
bool Tokenizer::load(const std::string& path, std::string* err) {
  auto set_err = [&](const std::string& m) { if (err) *err = m; return false; };
  NSData* data = nil;
  @autoreleasepool {
    NSError* nserr = nil;
    data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]
                                  options:NSDataReadingMappedIfSafe
                                    error:&nserr];
    if (!data) return set_err("cannot read " + path);
  }
  if (flag_table().empty()) return set_err("ICU u_charType/u_charAge unavailable (libicucore)");

  auto impl = std::make_shared<TokenizerImpl>();
  TokenizerImpl& T = *impl;
  Json J{static_cast<const char*>(data.bytes), static_cast<const char*>(data.bytes) + data.length, {}, {}};

  struct VocabEntry { uint32_t off, len; int id; };
  std::vector<VocabEntry> vocab;
  std::string model_type, regex, split_behavior;
  bool ignore_merges = false, regex_found = false, saw_merges = false, saw_vocab = false;
  bool normalizer_null = true, has_bytelevel_pre = false, decoder_bytelevel = false;
  std::string tmp, a_raw, b_raw, ab;
  // Merges reference vocab, so they are buffered as (a, b) raw-byte offsets if they come first.
  std::string merge_buf;
  std::vector<uint32_t> merge_off;  // triples: a_off, a_len, b_len (b follows a)
  std::string bad_merge;

  auto parse_merge = [&]() -> bool {
    std::string ua, ub;
    J.ws();
    if (J.peek('[')) {
      int k = 0;
      bool ok = J.array([&]() {
        std::string& dst = (k == 0) ? ua : ub;
        ++k;
        if (k > 2) return J.fail("merge with more than 2 parts");
        return J.str(dst);
      });
      if (!ok) return false;
      if (k != 2) return J.fail("merge must have 2 parts");
    } else {
      if (!J.str(tmp)) return false;
      size_t sp = tmp.find(' ');
      if (sp == std::string::npos || tmp.find(' ', sp + 1) != std::string::npos) return J.fail("bad merge string");
      ua = tmp.substr(0, sp);
      ub = tmp.substr(sp + 1);
    }
    if (!bytelevel_to_raw(ua.data(), ua.size(), a_raw) || !bytelevel_to_raw(ub.data(), ub.size(), b_raw)) {
      if (bad_merge.empty()) bad_merge = ua + " " + ub;
      a_raw.clear(); b_raw.clear();
      merge_off.push_back(0xFFFFFFFFu); merge_off.push_back(0); merge_off.push_back(0);
      return true;
    }
    merge_off.push_back(uint32_t(merge_buf.size()));
    merge_off.push_back(uint32_t(a_raw.size()));
    merge_off.push_back(uint32_t(b_raw.size()));
    merge_buf += a_raw;
    merge_buf += b_raw;
    return true;
  };

  auto find_regex = [&](auto&& self, int depth) -> bool {
    // Walk a pre_tokenizer value, collecting the Split regex/behavior and ByteLevel presence.
    J.ws();
    if (depth > 16) return J.fail("pre_tokenizer too deep");
    if (J.peek('{')) {
      return J.object([&](const std::string& k) {
        if (k == "Regex") { regex_found = true; return J.str(regex); }
        if (k == "behavior") { J.ws(); if (J.peek('"')) return J.str(split_behavior); return J.skip(); }
        if (k == "type") {
          J.ws();
          if (J.peek('"')) { if (!J.str(tmp)) return false; if (tmp == "ByteLevel") has_bytelevel_pre = true; return true; }
          return J.skip();
        }
        return self(self, depth + 1);
      });
    }
    if (J.peek('[')) return J.array([&]() { return self(self, depth + 1); });
    return J.skip();
  };

  bool ok = J.object([&](const std::string& key) {
    if (key == "added_tokens") {
      return J.array([&]() {
        AddedToken t{-1, false, {}};
        bool ok2 = J.object([&](const std::string& k) {
          if (k == "id") { long long v; if (!J.integer(&v)) return false; t.id = int(v); return true; }
          if (k == "content") return J.str(t.content);
          if (k == "special") return J.boolean(&t.special);
          return J.skip();
        });
        if (ok2) T.added.push_back(std::move(t));
        return ok2;
      });
    }
    if (key == "normalizer") { J.ws(); if (!J.peek('n')) normalizer_null = false; return J.skip(); }
    if (key == "pre_tokenizer") return find_regex(find_regex, 0);
    if (key == "decoder") {
      J.ws();
      if (!J.peek('{')) return J.skip();
      return J.object([&](const std::string& k) {
        if (k == "type") { if (!J.str(tmp)) return false; decoder_bytelevel = (tmp == "ByteLevel"); return true; }
        return J.skip();
      });
    }
    if (key == "model") {
      return J.object([&](const std::string& k) {
        if (k == "type") return J.str(model_type);
        if (k == "ignore_merges") return J.boolean(&ignore_merges);
        if (k == "vocab") {
          saw_vocab = true;
          vocab.reserve(1 << 18);
          T.arena.reserve(2u << 20);
          return J.object([&](const std::string& tok) {
            long long v;
            if (!J.integer(&v)) return false;
            if (!bytelevel_to_raw(tok.data(), tok.size(), a_raw)) {
              // Not representable in the byte-level alphabet: decoder falls back to the raw UTF-8.
              a_raw = tok;
              vocab.push_back(VocabEntry{uint32_t(T.arena.size()), uint32_t(a_raw.size()), -int(v) - 2});
            } else {
              vocab.push_back(VocabEntry{uint32_t(T.arena.size()), uint32_t(a_raw.size()), int(v)});
            }
            T.arena += a_raw;
            return true;
          });
        }
        if (k == "merges") {
          saw_merges = true;
          merge_off.reserve(3u * 450000u);
          merge_buf.reserve(8u << 20);
          return J.array(parse_merge);
        }
        if (k == "dropout" || k == "unk_token" || k == "continuing_subword_prefix" || k == "end_of_word_suffix") {
          J.ws();
          if (!J.peek('n')) return J.fail("unsupported BPE option: " + k);
          return J.skip();
        }
        if (k == "byte_fallback") { bool b; if (!J.boolean(&b)) return false; if (b) return J.fail("byte_fallback unsupported"); return true; }
        return J.skip();
      });
    }
    return J.skip();
  });
  if (!ok) return set_err("tokenizer.json parse error: " + J.err);
  if (model_type != "BPE" || !saw_vocab || !saw_merges) return set_err("model is not a BPE with vocab+merges");
  if (!ignore_merges) return set_err("expected model.ignore_merges=true");
  if (!normalizer_null) return set_err("normalizer must be null");
  if (!regex_found || regex != kExpectedSplitRegex || split_behavior != "Isolated" || !has_bytelevel_pre)
    return set_err("unsupported pre_tokenizer (expected o200k Split(Isolated) + ByteLevel)");
  if (!decoder_bytelevel) return set_err("decoder must be ByteLevel");
  if (!bad_merge.empty()) return set_err("merge token outside byte-level alphabet: " + bad_merge);

  // Ids.
  int max_id = -1;
  for (const VocabEntry& v : vocab) max_id = std::max(max_id, v.id >= 0 ? v.id : -v.id - 2);
  T.model_vocab = int(vocab.size());
  int n_ids = max_id + 1;
  for (const AddedToken& t : T.added) n_ids = std::max(n_ids, t.id + 1);
  T.tok_off.assign(size_t(n_ids), 0);
  T.tok_len.assign(size_t(n_ids), 0);
  T.has_tok.assign(size_t(n_ids), 0);
  T.skip_on_decode.assign(size_t(n_ids), 0);
  size_t vcap = 1;
  while (vcap < vocab.size() * 2 + 2) vcap <<= 1;
  T.vslots.assign(vcap, -1);
  T.vmask = vcap - 1;
  for (const VocabEntry& v : vocab) {
    int id = v.id >= 0 ? v.id : -v.id - 2;
    if (T.has_tok[size_t(id)]) return set_err("duplicate vocab id " + std::to_string(id));
    T.tok_off[size_t(id)] = v.off;
    T.tok_len[size_t(id)] = v.len;
    T.has_tok[size_t(id)] = 1;
    if (v.id >= 0) T.vocab_insert(id);
  }
  for (int b = 0; b < 256; ++b) {
    char c = char(b);
    T.byte_id[b] = T.vocab_find(&c, 1);
  }

  // Merges.
  size_t n_merges = merge_off.size() / 3;
  size_t mcap = 1;
  while (mcap < n_merges * 2 + 2) mcap <<= 1;
  T.mslots.assign(mcap, TokenizerImpl::MergeSlot{~0ull, 0, 0});
  T.mmask = mcap - 1;
  for (size_t r = 0; r < n_merges; ++r) {
    uint32_t o = merge_off[3 * r], la = merge_off[3 * r + 1], lb = merge_off[3 * r + 2];
    const char* pa = merge_buf.data() + o;
    int ia = T.vocab_find(pa, la);
    int ib = T.vocab_find(pa + la, lb);
    int in = T.vocab_find(pa, size_t(la) + lb);
    if (ia < 0 || ib < 0 || in < 0) return set_err("merge #" + std::to_string(r) + " references token outside vocab");
    T.merge_insert(ia, ib, uint32_t(r), in);
  }

  // Added tokens: decode bytes + matcher buckets.
  int extra = 0;
  for (size_t k = 0; k < T.added.size(); ++k) {
    const AddedToken& t = T.added[k];
    if (t.id < 0 || t.content.empty()) return set_err("bad added token");
    std::string raw;
    if (!bytelevel_to_raw(t.content.data(), t.content.size(), raw)) raw = t.content;
    if (!T.has_tok[size_t(t.id)]) {
      ++extra;
      T.tok_off[size_t(t.id)] = uint32_t(T.arena.size());
      T.tok_len[size_t(t.id)] = uint32_t(raw.size());
      T.arena += raw;
      T.has_tok[size_t(t.id)] = 1;
    }
    if (t.special) {
      T.skip_on_decode[size_t(t.id)] = 1;
      // HF checks specialness by token string: a vocab token whose string equals the content is skipped too.
      int same = T.vocab_find(raw.data(), raw.size());
      if (same >= 0) T.skip_on_decode[size_t(same)] = 1;
    }
    T.added_by_byte[uint8_t(t.content[0])].push_back(int(k));
  }
  for (auto& bucket : T.added_by_byte) {
    std::stable_sort(bucket.begin(), bucket.end(), [&](int x, int y) {
      return T.added[size_t(x)].content.size() > T.added[size_t(y)].content.size();
    });
  }
  T.total_vocab = T.model_vocab + extra;
  impl_ = std::move(impl);
  if (err) err->clear();
  return true;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
  std::vector<int> out;
  if (!impl_) return out;
  const TokenizerImpl& T = *impl_;
  out.reserve(text.size() / 3 + 4);
  const char* s = text.data();
  size_t n = text.size(), seg = 0, i = 0;
  while (i < n) {
    const std::vector<int>& bucket = T.added_by_byte[uint8_t(s[i])];
    int hit = -1;
    for (int k : bucket) {
      const std::string& c = T.added[size_t(k)].content;
      if (c.size() <= n - i && std::memcmp(s + i, c.data(), c.size()) == 0) { hit = k; break; }  // longest first
    }
    if (hit < 0) { ++i; continue; }
    T.encode_segment(s + seg, i - seg, out);
    out.push_back(T.added[size_t(hit)].id);
    i += T.added[size_t(hit)].content.size();
    seg = i;
  }
  T.encode_segment(s + seg, n - seg, out);
  return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string bytes;
  if (!impl_) return bytes;
  const TokenizerImpl& T = *impl_;
  for (int id : ids) {
    if (id < 0 || size_t(id) >= T.has_tok.size() || !T.has_tok[size_t(id)] || T.skip_on_decode[size_t(id)]) continue;
    bytes.append(T.arena.data() + T.tok_off[size_t(id)], T.tok_len[size_t(id)]);
  }
  // String::from_utf8_lossy: each maximal invalid subpart -> U+FFFD.
  std::string out;
  out.reserve(bytes.size());
  const uint8_t* p = reinterpret_cast<const uint8_t*>(bytes.data());
  size_t n = bytes.size();
  for (size_t i = 0; i < n;) {
    uint32_t cp;
    int l = utf8_next(p + i, n - i, &cp);
    if (cp == 0xFFFFFFFFu) out += "\xEF\xBF\xBD";
    else out.append(bytes, i, size_t(l));
    i += size_t(l);
  }
  return out;
}

int Tokenizer::vocab_size() const { return impl_ ? impl_->total_vocab : 0; }

}  // namespace pm
