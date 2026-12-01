// phonon_cuda: minimal JSON value + parser + serializer (UTF-8, no exceptions on well-formed input).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ph {

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  double num = 0;
  std::string str;  // Str value, or the raw number text for Num
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;  // insertion order kept

  bool is_null() const { return type == Null; }
  bool has(const std::string& k) const {
    if (type != Obj) return false;
    for (auto& kv : obj)
      if (kv.first == k) return true;
    return false;
  }
  const Json& operator[](const std::string& k) const {
    static const Json null_json;
    if (type != Obj) return null_json;
    for (auto& kv : obj)
      if (kv.first == k) return kv.second;
    return null_json;
  }
  const Json& operator[](size_t i) const { return arr.at(i); }
  size_t size() const { return type == Arr ? arr.size() : type == Obj ? obj.size() : 0; }
  int64_t as_int(int64_t def = 0) const {
    if (type == Num) return int64_t(num);
    if (type == Bool) return b ? 1 : 0;
    if (type == Str) {
      try { return std::stoll(str); } catch (...) { return def; }
    }
    return def;
  }
  double as_double(double def = 0) const {
    if (type == Num) return num;
    if (type == Str) {
      try { return std::stod(str); } catch (...) { return def; }
    }
    return def;
  }
  bool truthy() const {
    switch (type) {
      case Null: return false;
      case Bool: return b;
      case Num: return num != 0;
      case Str: return !str.empty();
      case Arr: return !arr.empty();
      case Obj: return !obj.empty();
    }
    return false;
  }
  std::string as_str(const std::string& def = "") const {
    if (type == Str) return str;
    if (type == Num) return str;
    return def;
  }

  // builders
  static Json make_str(const std::string& s) { Json j; j.type = Str; j.str = s; return j; }
  static Json make_num(double v) {
    Json j; j.type = Num; j.num = v;
    char buf[64];
    if (v == double(int64_t(v)) && v > -9e15 && v < 9e15) snprintf(buf, sizeof buf, "%lld", (long long)v);
    else {
      // shortest text that round-trips (Python repr style: 318.6, not 318.60000000000002)
      for (int p = 1; p <= 17; p++) {
        snprintf(buf, sizeof buf, "%.*g", p, v);
        if (strtod(buf, nullptr) == v) break;
      }
    }
    j.str = buf;
    return j;
  }
  static Json make_bool(bool v) { Json j; j.type = Bool; j.b = v; return j; }
  static Json make_arr() { Json j; j.type = Arr; return j; }
  static Json make_obj() { Json j; j.type = Obj; return j; }
  Json& set(const std::string& k, Json v) {
    type = Obj;
    for (auto& kv : obj)
      if (kv.first == k) { kv.second = std::move(v); return *this; }
    obj.emplace_back(k, std::move(v));
    return *this;
  }
  Json& push(Json v) { type = Arr; arr.push_back(std::move(v)); return *this; }
};

namespace json_detail {

struct Parser {
  const char* p;
  const char* e;
  [[noreturn]] void fail(const char* msg) { throw std::runtime_error(std::string("json: ") + msg); }
  void ws() {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
  }
  static void put_utf8(std::string& o, uint32_t c) {
    if (c < 0x80) o += char(c);
    else if (c < 0x800) { o += char(0xC0 | (c >> 6)); o += char(0x80 | (c & 63)); }
    else if (c < 0x10000) { o += char(0xE0 | (c >> 12)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
    else { o += char(0xF0 | (c >> 18)); o += char(0x80 | ((c >> 12) & 63)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
  }
  uint32_t hex4() {
    if (e - p < 4) fail("short \\u");
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
      char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad hex");
    }
    return v;
  }
  std::string string() {
    if (p >= e || *p != '"') fail("expected string");
    p++;
    std::string o;
    while (p < e && *p != '"') {
      char c = *p++;
      if (c != '\\') { o += c; continue; }
      if (p >= e) fail("bad escape");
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
          uint32_t c1 = hex4();
          if (c1 >= 0xD800 && c1 < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
            const char* save = p;
            p += 2;
            uint32_t c2 = hex4();
            if (c2 >= 0xDC00 && c2 < 0xE000) c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
            else { p = save; c1 = 0xFFFD; }
          } else if (c1 >= 0xD800 && c1 < 0xE000) {
            c1 = 0xFFFD;
          }
          put_utf8(o, c1);
          break;
        }
        default: fail("bad escape char");
      }
    }
    if (p >= e) fail("unterminated string");
    p++;
    return o;
  }
  Json value(int depth = 0) {
    if (depth > 256) fail("too deep");
    ws();
    if (p >= e) fail("unexpected end");
    Json j;
    char c = *p;
    if (c == '{') {
      p++;
      j.type = Json::Obj;
      ws();
      if (p < e && *p == '}') { p++; return j; }
      for (;;) {
        ws();
        std::string k = string();
        ws();
        if (p >= e || *p != ':') fail("expected :");
        p++;
        j.obj.emplace_back(std::move(k), value(depth + 1));
        ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == '}') { p++; break; }
        fail("expected , or }");
      }
    } else if (c == '[') {
      p++;
      j.type = Json::Arr;
      ws();
      if (p < e && *p == ']') { p++; return j; }
      for (;;) {
        j.arr.push_back(value(depth + 1));
        ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == ']') { p++; break; }
        fail("expected , or ]");
      }
    } else if (c == '"') {
      j.type = Json::Str;
      j.str = string();
    } else if (c == 't' && e - p >= 4 && !strncmp(p, "true", 4)) {
      p += 4; j.type = Json::Bool; j.b = true;
    } else if (c == 'f' && e - p >= 5 && !strncmp(p, "false", 5)) {
      p += 5; j.type = Json::Bool; j.b = false;
    } else if (c == 'n' && e - p >= 4 && !strncmp(p, "null", 4)) {
      p += 4;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      const char* s = p;
      p++;
      while (p < e && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) p++;
      j.type = Json::Num;
      j.str.assign(s, p);
      j.num = strtod(j.str.c_str(), nullptr);
    } else {
      fail("unexpected char");
    }
    return j;
  }
};

inline void dump_str(std::string& o, const std::string& s) {
  o += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          snprintf(buf, sizeof buf, "\\u%04x", c);
          o += buf;
        } else {
          o += char(c);  // UTF-8 passes through (ensure_ascii=False)
        }
    }
  }
  o += '"';
}

inline void dump(std::string& o, const Json& j) {
  switch (j.type) {
    case Json::Null: o += "null"; break;
    case Json::Bool: o += j.b ? "true" : "false"; break;
    case Json::Num: o += j.str.empty() ? "0" : j.str; break;
    case Json::Str: dump_str(o, j.str); break;
    case Json::Arr:
      o += '[';
      for (size_t i = 0; i < j.arr.size(); i++) {
        if (i) o += ',';
        dump(o, j.arr[i]);
      }
      o += ']';
      break;
    case Json::Obj:
      o += '{';
      for (size_t i = 0; i < j.obj.size(); i++) {
        if (i) o += ',';
        dump_str(o, j.obj[i].first);
        o += ':';
        dump(o, j.obj[i].second);
      }
      o += '}';
      break;
  }
}

}  // namespace json_detail

inline Json json_parse(const char* data, size_t n) {
  json_detail::Parser ps{data, data + n};
  Json j = ps.value();
  return j;
}
inline Json json_parse(const std::string& s) { return json_parse(s.data(), s.size()); }
inline std::string json_dump(const Json& j) {
  std::string o;
  json_detail::dump(o, j);
  return o;
}

}  // namespace ph
