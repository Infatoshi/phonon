// phonon_cuda: shared helpers (error checks, bf16/fp16 host conversions, timing).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define CUDA_CHECK(x)                                                                       \
  do {                                                                                      \
    cudaError_t err__ = (x);                                                                \
    if (err__ != cudaSuccess) {                                                             \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err__), __FILE__,   \
              __LINE__, cudaGetErrorString(err__));                                         \
      std::abort();                                                                         \
    }                                                                                       \
  } while (0)

#define PH_CHECK(cond, ...)                                                                 \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      fprintf(stderr, "check failed %s at %s:%d: ", #cond, __FILE__, __LINE__);            \
      fprintf(stderr, __VA_ARGS__);                                                         \
      fprintf(stderr, "\n");                                                                \
      std::abort();                                                                         \
    }                                                                                       \
  } while (0)

namespace ph {

using bf16 = __nv_bfloat16;

inline float bf16_to_f32_host(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// round-to-nearest-even fp32 -> bf16 bits (NaN kept quiet)
inline uint16_t f32_to_bf16_host(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return uint16_t(u >> 16);
}

inline float f16_to_f32_host(uint16_t h) {
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  uint32_t u;
  if (e == 0) {
    if (m == 0) {
      u = s << 31;
    } else {
      e = 127 - 15 + 1;
      while (!(m & 1024)) { m <<= 1; e--; }
      m &= 1023;
      u = (s << 31) | (e << 23) | (m << 13);
    }
  } else if (e == 31) {
    u = (s << 31) | 0x7f800000u | (m << 13);
  } else {
    u = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
  }
  float f;
  memcpy(&f, &u, 4);
  return f;
}

inline double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// read a whole file into a string (throws nothing; aborts on failure)
inline std::string read_file(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  PH_CHECK(f, "cannot open %s", path.c_str());
  std::string s;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  s.resize(size_t(n));
  if (n > 0) PH_CHECK(fread(&s[0], 1, size_t(n), f) == size_t(n), "short read %s", path.c_str());
  fclose(f);
  return s;
}

}  // namespace ph
