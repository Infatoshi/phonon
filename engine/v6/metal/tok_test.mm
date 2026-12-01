// Standalone parity test for pm::Tokenizer.
// Usage: tok_test [tokenizer.json] [cases.json ...]
// Each case file is a JSON list of {"s"?: str, "ids": [int], "dec"?: str} or {"s": str, "lens": [int]}.
//   lens present -> pre-tokenizer pieces of s must have these code-point lengths (HF pre_tokenize_str).
//   s present  -> encode(s) must equal ids; if no "dec", decode(ids) must round-trip to s
//                 (only when s contains no special-token text).
//   dec present -> decode(ids) must equal dec.
#import <Foundation/Foundation.h>

#include "tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

static std::string to_std(NSString* s) {
  NSData* d = [s dataUsingEncoding:NSUTF8StringEncoding];
  return std::string(static_cast<const char*>(d.bytes), d.length);
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string show(const std::vector<int>& v, size_t lim = 24) {
  std::string r = "[";
  for (size_t i = 0; i < v.size() && i < lim; ++i) r += (i ? "," : "") + std::to_string(v[i]);
  if (v.size() > lim) r += ",...(" + std::to_string(v.size()) + ")";
  return r + "]";
}

static std::string clip(const std::string& s, size_t lim = 80) {
  return s.size() > lim ? s.substr(0, lim) + "..." : s;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string path = argc > 1 ? argv[1]
                                : std::string(getenv("HOME") ? getenv("HOME") : "") +
                                      "/Library/Application Support/Phonon/models/phonon_v6_e80_q4_g64/tokenizer.json";
    std::vector<std::string> files;
    for (int i = 2; i < argc; ++i) files.push_back(argv[i]);
    if (files.empty()) files = {"/tmp/pm_ref/tok.json", "/tmp/pm_tok/cases.json", "/tmp/pm_tok/decode.json",
                                "/tmp/pm_tok/unicode.json", "/tmp/pm_tok/pretok.json"};

    pm::Tokenizer tok;
    std::string err;
    double t0 = now_ms();
    if (!tok.load(path, &err)) { std::printf("load failed: %s\n", err.c_str()); return 2; }
    double t1 = now_ms();
    std::printf("load (cold, incl. Unicode tables): %.1f ms, vocab_size=%d\n", t1 - t0, tok.vocab_size());
    for (int r = 0; r < 3; ++r) {
      pm::Tokenizer t2;
      double a = now_ms();
      t2.load(path, &err);
      std::printf("load (warm run %d): %.1f ms\n", r + 1, now_ms() - a);
    }


    static const char* kSpecialMarkers[] = {"<|"};
    long pass = 0, fail = 0, pre_checks = 0, enc_checks = 0, dec_checks = 0, rt_checks = 0;
    for (const std::string& f : files) {
      NSData* d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:f.c_str()]];
      if (!d) { std::printf("missing %s (skipped)\n", f.c_str()); continue; }
      NSArray* arr = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
      long fpass = 0, ffail = 0;
      for (NSDictionary* c in arr) {
        if (NSArray* lens = c[@"lens"]) {
          // Pre-tokenizer parity: piece lengths in code points.
          ++pre_checks;
          std::string ss = to_std(c[@"s"]);
          std::vector<std::string> pieces = pm::detail::pretokenize(ss);
          std::vector<long> got;
          for (const std::string& p : pieces) {
            long n = 0;
            for (unsigned char ch : p) n += (ch & 0xC0) != 0x80;
            got.push_back(n);
          }
          size_t k = 0, pos = 0;
          while (k < got.size() && k < lens.count && got[k] == [lens[k] longValue]) pos += size_t(got[k++]);
          bool same = k == got.size() && k == lens.count;
          if (!same) {
            if (fail + ffail < 15) {
              NSString* s = c[@"s"];
              NSUInteger cpi = 0, u16 = 0;
              while (cpi < pos && u16 < s.length) { u16 += CFStringIsSurrogateHighCharacter([s characterAtIndex:u16]) ? 2 : 1; ++cpi; }
              NSUInteger len = MIN((NSUInteger)6, s.length - u16);
              std::string near;
              NSString* sub = [s substringWithRange:NSMakeRange(u16, len)];
              for (NSUInteger q = 0; q < sub.length;) {
                UTF32Char cp = [sub characterAtIndex:q];
                if (CFStringIsSurrogateHighCharacter(unichar(cp)) && q + 1 < sub.length) {
                  cp = CFStringGetLongCharacterForSurrogatePair(unichar(cp), [sub characterAtIndex:q + 1]);
                  q += 2;
                } else {
                  ++q;
                }
                char buf[16];
                std::snprintf(buf, sizeof buf, " U+%04X", unsigned(cp));
                near += buf;
              }
              std::printf("PRETOK FAIL %s: at piece %zu (cp %zu) want len %ld got %ld near%s\n", f.c_str(), k, pos,
                          k < lens.count ? [lens[k] longValue] : -1L, k < got.size() ? got[k] : -1L, near.c_str());
            }
            ++ffail;
          } else {
            ++fpass;
          }
          continue;
        }
        std::vector<int> ids;
        for (NSNumber* n in c[@"ids"]) ids.push_back(n.intValue);
        bool ok = true;
        NSString* s = c[@"s"];
        NSString* dec = c[@"dec"];
        std::string ss = s ? to_std(s) : std::string();
        if (s) {
          ++enc_checks;
          std::vector<int> got = tok.encode(ss);
          if (got != ids) {
            ok = false;
            if (fail + ffail < 15)
              std::printf("ENC FAIL %s: s=\"%s\"\n  want %s\n  got  %s\n", f.c_str(), clip(ss).c_str(),
                          show(ids).c_str(), show(got).c_str());
          }
        }
        if (dec) {
          ++dec_checks;
          std::string want = to_std(dec), got = tok.decode(ids);
          if (got != want) {
            ok = false;
            if (fail + ffail < 15)
              std::printf("DEC FAIL %s: ids=%s\n  want \"%s\"\n  got  \"%s\"\n", f.c_str(), show(ids).c_str(),
                          clip(want).c_str(), clip(got).c_str());
          }
        } else if (s && ss.find(kSpecialMarkers[0]) == std::string::npos) {
          ++rt_checks;
          std::string got = tok.decode(ids);
          if (got != ss) {
            ok = false;
            if (fail + ffail < 15) std::printf("ROUNDTRIP FAIL %s: \"%s\"\n", f.c_str(), clip(ss).c_str());
          }
        }
        ok ? ++fpass : ++ffail;
      }
      std::printf("%-28s %6ld cases: %ld pass, %ld fail\n", f.c_str(), fpass + ffail, fpass, ffail);
      pass += fpass;
      fail += ffail;
    }

    // Encode speed on a ~200-char sentence.
    std::string s200 =
        "Right, but why is it taking so long to transcribe? Didn't we optimize it for performance or did we not "
        "do that yet? Let's check the Metal kernels, the KV cache, and the 4-bit weights (group size 64).";
    std::vector<int> ids;
    const int iters = 20000;
    double a = now_ms();
    for (int i = 0; i < iters; ++i) ids = tok.encode(s200);
    double enc_us = (now_ms() - a) * 1000.0 / iters;
    a = now_ms();
    std::string back;
    for (int i = 0; i < iters; ++i) back = tok.decode(ids);
    double dec_us = (now_ms() - a) * 1000.0 / iters;
    std::printf("encode %zu chars -> %zu ids: %.2f us/call; decode: %.2f us/call\n", s200.size(), ids.size(), enc_us,
                dec_us);

    std::printf("checks: %ld pretokenize, %ld encode, %ld decode, %ld round-trip\n", pre_checks, enc_checks,
                dec_checks, rt_checks);
    std::printf("TOTAL %ld cases: %ld pass, %ld fail\n", pass + fail, pass, fail);
    return fail ? 1 : 0;
  }
}
