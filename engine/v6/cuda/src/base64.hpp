// phonon_cuda: base64 (RFC 4648 standard alphabet; decode also accepts the URL-safe '-' '_').
// decode ignores whitespace and any non-alphabet byte (like Python b64decode(validate=False)), stops at '=',
// and accepts missing padding. A dangling single sextet at the end is dropped.
#pragma once
#include <cstdint>
#include <string>

namespace ph {

inline std::string base64_encode(const std::string& in) {
  static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string o;
  o.resize((in.size() + 2) / 3 * 4);
  const unsigned char* p = (const unsigned char*)in.data();
  size_t n = in.size(), i = 0, j = 0;
  for (; i + 3 <= n; i += 3) {
    uint32_t v = (uint32_t(p[i]) << 16) | (uint32_t(p[i + 1]) << 8) | p[i + 2];
    o[j++] = A[v >> 18];
    o[j++] = A[(v >> 12) & 63];
    o[j++] = A[(v >> 6) & 63];
    o[j++] = A[v & 63];
  }
  if (n - i == 1) {
    uint32_t v = uint32_t(p[i]) << 16;
    o[j++] = A[v >> 18];
    o[j++] = A[(v >> 12) & 63];
    o[j++] = '=';
    o[j++] = '=';
  } else if (n - i == 2) {
    uint32_t v = (uint32_t(p[i]) << 16) | (uint32_t(p[i + 1]) << 8);
    o[j++] = A[v >> 18];
    o[j++] = A[(v >> 12) & 63];
    o[j++] = A[(v >> 6) & 63];
    o[j++] = '=';
  }
  return o;
}

namespace b64_detail {
struct Table {
  int8_t t[256];
  Table() {
    for (int i = 0; i < 256; i++) t[i] = -1;
    const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; i++) t[(unsigned char)A[i]] = int8_t(i);
    t[(unsigned char)'-'] = 62;
    t[(unsigned char)'_'] = 63;
    t[(unsigned char)'='] = -2;
  }
};
inline const Table& table() { static Table tb; return tb; }
}  // namespace b64_detail

inline std::string base64_decode(const char* s, size_t n) {
  const int8_t* T = b64_detail::table().t;
  std::string o;
  o.resize(n / 4 * 3 + 3);
  unsigned char* out = (unsigned char*)&o[0];
  size_t j = 0, i = 0;
  // fast path: 4 clean symbols at a time
  while (i + 4 <= n) {
    int a = T[(unsigned char)s[i]], b = T[(unsigned char)s[i + 1]], c = T[(unsigned char)s[i + 2]],
        d = T[(unsigned char)s[i + 3]];
    if ((a | b | c | d) < 0) break;
    uint32_t v = (uint32_t(a) << 18) | (uint32_t(b) << 12) | (uint32_t(c) << 6) | uint32_t(d);
    out[j++] = uint8_t(v >> 16);
    out[j++] = uint8_t(v >> 8);
    out[j++] = uint8_t(v);
    i += 4;
  }
  // slow path: skip junk, stop at padding
  uint32_t acc = 0;
  int k = 0;
  for (; i < n; i++) {
    int v = T[(unsigned char)s[i]];
    if (v == -2) break;
    if (v < 0) continue;
    acc = (acc << 6) | uint32_t(v);
    if (++k == 4) {
      out[j++] = uint8_t(acc >> 16);
      out[j++] = uint8_t(acc >> 8);
      out[j++] = uint8_t(acc);
      acc = 0;
      k = 0;
    }
  }
  if (k == 2) out[j++] = uint8_t(acc >> 4);
  else if (k == 3) { out[j++] = uint8_t(acc >> 10); out[j++] = uint8_t(acc >> 2); }
  o.resize(j);
  return o;
}
inline std::string base64_decode(const std::string& s) { return base64_decode(s.data(), s.size()); }

}  // namespace ph
