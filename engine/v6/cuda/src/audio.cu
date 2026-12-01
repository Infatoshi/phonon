// phonon_cuda audio front-end. See audio.hpp. Rounding points mirror the torch reference
// (anvil_server.AudioEncoder.encode, torch 2.15, SDPA flash backend, autocast projector):
//   stft/mel fp32 -> log10 -> normalize fp32 -> bf16
//   conv: bf16(conv) then bf16(+bias) then bf16(gelu)          (cuDNN conv + separate bias add_)
//   linear: bf16(x.W^T + b) single rounding                     (cuBLASLt bias epilogue)
//   gelu(erf) on a bf16 tensor: fp32 x*0.5*(1+erff(x*M_SQRT1_2)) -> bf16
//   residual adds rounded to bf16; LayerNorm fp32 internal, bf16 out
//   attention: flash-2 style, S fp32, P rounded to bf16 for PV, row sums from fp32 P, O/l -> bf16
//   projector (autocast): RMSNorm in fp32 (eps = fp32 eps, fp32 weight) -> bf16 cast for fc1,
//     fc weights/biases cast fp32->bf16, fc out bf16, final RMSNorm fp32 -> bf16
#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <cfloat>

#include "safetensors.hpp"

namespace ph {

namespace {

#define LT_CHECK(x)                                                                    \
  do {                                                                                 \
    cublasStatus_t st__ = (x);                                                         \
    PH_CHECK(st__ == CUBLAS_STATUS_SUCCESS, "cublasLt status %d", int(st__));          \
  } while (0)

__device__ __forceinline__ float gelu_erf(float x) {
  return x * 0.5f * (1.0f + erff(x * 0.70710678118654752440f));
}
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// order-preserving float <-> uint for atomicMax (0 is below every encoded float)
__device__ __forceinline__ unsigned f2ord(float f) {
  unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float ord2f(unsigned u) {
  return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}

// ---------------------------------------------------------------- STFT power + mel + log10
// wav: padded samples (n >= 8000). Frame t covers reflect-padded indices [160t, 160t+400) with center pad 200.
// kFPB frames per block share every twiddle read. Mel dot products skip the exact-zero filter taps
// (krange[m] = first/last nonzero bin), which leaves the fp32 sum unchanged.
constexpr int kFPB = 8;
__global__ void __launch_bounds__(256) stft_mel_kernel(const float* __restrict__ wav, int n, int L,
                                                       const float* __restrict__ hann, const float* __restrict__ twid,
                                                       const float* __restrict__ melT, const int* __restrict__ krange,
                                                       float* __restrict__ logmel, unsigned* __restrict__ gmax) {
  __shared__ float xw[kFPB][400];
  __shared__ float cs[400], sn[400];
  __shared__ float pw[kFPB][202];
  __shared__ float red[8];
  const int t0 = blockIdx.x * kFPB, tid = threadIdx.x;
  for (int i = tid; i < kFPB * 400; i += blockDim.x) {
    int f = i / 400, j = i % 400;
    int idx = (t0 + f) * 160 + j - 200;
    if (idx < 0) idx = -idx;
    if (idx >= n) idx = 2 * (n - 1) - idx;
    idx = min(max(idx, 0), n - 1);  // frames past L (tail block) read valid memory, results unused
    xw[f][j] = wav[idx] * hann[j];
  }
  for (int j = tid; j < 400; j += blockDim.x) {
    cs[j] = twid[j];
    sn[j] = twid[400 + j];
  }
  __syncthreads();
  if (tid < 201) {
    const int k = tid;
    float re[kFPB], im[kFPB];
#pragma unroll
    for (int f = 0; f < kFPB; ++f) re[f] = im[f] = 0.f;
    int ph = 0;
    for (int j = 0; j < 400; ++j) {
      float c = cs[ph], sv = sn[ph];
#pragma unroll
      for (int f = 0; f < kFPB; ++f) {
        re[f] = fmaf(xw[f][j], c, re[f]);
        im[f] = fmaf(xw[f][j], sv, im[f]);
      }
      ph += k;
      if (ph >= 400) ph -= 400;
    }
#pragma unroll
    for (int f = 0; f < kFPB; ++f) {
      float a = hypotf(re[f], im[f]);  // torch: stft(...).abs().pow(2)
      pw[f][k] = a * a;
    }
  }
  __syncthreads();
  float lmax = -FLT_MAX;
  for (int i = tid; i < kFPB * 128; i += blockDim.x) {
    int f = i >> 7, m = i & 127;
    int t = t0 + f;
    if (t >= L) continue;
    float acc = 0.f;
    for (int k = krange[2 * m]; k <= krange[2 * m + 1]; ++k) acc = fmaf(pw[f][k], melT[k * 128 + m], acc);
    float lg = log10f(fmaxf(acc, 1e-10f));
    logmel[(size_t)t * 128 + m] = lg;
    lmax = fmaxf(lmax, lg);
  }
  for (int o = 16; o; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
  if ((tid & 31) == 0) red[tid >> 5] = lmax;
  __syncthreads();
  if (tid == 0) {
    float m = red[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
    atomicMax(gmax, f2ord(m));
  }
}

__device__ __forceinline__ float norm_mel(float lg, float floorv) {
  return bfr((fmaxf(lg, floorv) + 4.0f) / 4.0f);
}

// tap: normalized log-mel (128, L) bf16
__global__ void logmel_tap_kernel(const float* __restrict__ logmel, const unsigned* __restrict__ gmax, int L,
                                  bf16* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= L * 128) return;
  int m = i / L, t = i % L;
  float floorv = ord2f(*gmax) - 8.0f;
  out[i] = __float2bfloat16_rn(norm_mel(logmel[(size_t)t * 128 + m], floorv));
}

// ---------------------------------------------------------------- conv2d1 (Cin=1), fused mel normalization
// out a1: [chunk][f 64][t 50][c 480] bf16 (post bias + gelu). One block per (chunk, f); 8 channels per thread.
__global__ void __launch_bounds__(256) conv1_kernel(const float* __restrict__ logmel, const unsigned* __restrict__ gmax,
                                                    int L, int chunk0, const bf16* __restrict__ w,
                                                    const bf16* __restrict__ b, bf16* __restrict__ out) {
  __shared__ float xin[3][102];  // mel rows 2f-1..2f+1, chunk time -1..100
  __shared__ __align__(16) float ws[9][480];
  __shared__ __align__(16) float bs[480];
  const int cl = blockIdx.x / 64, f = blockIdx.x % 64, tid = threadIdx.x;
  const int ch = chunk0 + cl;
  const float floorv = ord2f(*gmax) - 8.0f;
  for (int i = tid; i < 3 * 102; i += blockDim.x) {
    int r = i / 102, tt = i % 102 - 1;
    int mel = 2 * f - 1 + r;
    float v = 0.f;
    if (mel >= 0 && mel < 128 && tt >= 0 && tt < 100) {
      int g = ch * 100 + tt;
      if (g < L) v = norm_mel(logmel[(size_t)g * 128 + mel], floorv);
    }
    xin[r][tt + 1] = v;
  }
  for (int i = tid; i < 480 * 9; i += blockDim.x) ws[i % 9][i / 9] = __bfloat162float(w[i]);
  for (int i = tid; i < 480; i += blockDim.x) bs[i] = __bfloat162float(b[i]);
  __syncthreads();
  bf16* o = out + ((size_t)cl * 64 + f) * 50 * 480;
  for (int i = tid; i < 50 * 60; i += blockDim.x) {
    int t = i / 60, c0 = (i % 60) * 8;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh)
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        float x = xin[kh][2 * t + kw];
        float4 w0 = *(const float4*)&ws[kh * 3 + kw][c0], w1 = *(const float4*)&ws[kh * 3 + kw][c0 + 4];
        acc[0] = fmaf(w0.x, x, acc[0]); acc[1] = fmaf(w0.y, x, acc[1]);
        acc[2] = fmaf(w0.z, x, acc[2]); acc[3] = fmaf(w0.w, x, acc[3]);
        acc[4] = fmaf(w1.x, x, acc[4]); acc[5] = fmaf(w1.y, x, acc[5]);
        acc[6] = fmaf(w1.z, x, acc[6]); acc[7] = fmaf(w1.w, x, acc[7]);
      }
    uint4 ov;
    bf16* oe = (bf16*)&ov;
#pragma unroll
    for (int j = 0; j < 8; ++j) oe[j] = __float2bfloat16_rn(gelu_erf(bfr(bfr(acc[j]) + bs[c0 + j])));
    *(uint4*)(o + t * 480 + c0) = ov;
  }
}

// ---------------------------------------------------------------- im2col (channel-last, 3x3 stride 2 pad 1)
// in: [chunk][Fi][Ti][480]; col: rows ordered (chunk, fo, to) or (chunk, to, fo) when tmajor; k = (kh*3+kw)*480+c.
// If bias != null the input is a raw conv output: apply bf16(+bias) then bf16(gelu) on the fly.
__global__ void im2col_kernel(const bf16* __restrict__ in, int nch, int Fi, int Ti, int Fo, int To, int tmajor,
                              const bf16* __restrict__ bias, bf16* __restrict__ col) {
  const size_t total = (size_t)nch * Fo * To * 9 * 60;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  int v = int(i % 60);
  size_t r = i / 60;
  int kk = int(r % 9);
  size_t p = r / 9;
  int a = int(p % (tmajor ? Fo : To));
  size_t q = p / (tmajor ? Fo : To);
  int bb = int(q % (tmajor ? To : Fo));
  int cl = int(q / (tmajor ? To : Fo));
  int fo = tmajor ? a : bb, to = tmajor ? bb : a;
  int kh = kk / 3, kw = kk % 3;
  int fi = 2 * fo - 1 + kh, ti = 2 * to - 1 + kw;
  uint4 val = make_uint4(0, 0, 0, 0);
  if (fi >= 0 && fi < Fi && ti >= 0 && ti < Ti) {
    val = *(const uint4*)(in + (((size_t)cl * Fi + fi) * Ti + ti) * 480 + v * 8);
    if (bias) {
      uint4 bv = *(const uint4*)(bias + v * 8);
      bf16* e = (bf16*)&val;
      const bf16* be = (const bf16*)&bv;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        e[j] = __float2bfloat16_rn(gelu_erf(bfr(__bfloat162float(e[j]) + __bfloat162float(be[j]))));
    }
  }
  *(uint4*)(col + p * 4320 + kk * 480 + v * 8) = val;
}

// in place: x[r][c] = bf16(gelu(bf16(x + bias[c]))), C channels (multiple of 8)
__global__ void bias_gelu_kernel(bf16* __restrict__ x, const bf16* __restrict__ bias, size_t rows, int C,
                                 int double_round) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t nv = rows * C / 8;
  if (i >= nv) return;
  int c0 = int((i * 8) % C);
  uint4 val = *(uint4*)(x + i * 8);
  bf16* e = (bf16*)&val;
  if (bias) {
    uint4 bv = *(const uint4*)(bias + c0);
    const bf16* be = (const bf16*)&bv;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float s = __bfloat162float(e[j]) + __bfloat162float(be[j]);
      e[j] = __float2bfloat16_rn(gelu_erf(double_round ? bfr(s) : s));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) e[j] = __float2bfloat16_rn(gelu_erf(__bfloat162float(e[j])));
  }
  *(uint4*)(x + i * 8) = val;
}

// h[ch*13+t] = bf16(co[...] + bf16(pe[t])) for kept rows of chunks [chunk0, chunk0+nch)
__global__ void posemb_kernel(const bf16* __restrict__ co, const bf16* __restrict__ pe, int chunk0, int nch,
                              int ntok, bf16* __restrict__ h) {
  int r = blockIdx.x;  // local row in group: cl*13+t
  int grow = chunk0 * 13 + r;
  if (grow >= ntok) return;
  int t = r % 13;
  for (int c = threadIdx.x; c < 1024; c += blockDim.x)
    h[(size_t)grow * 1024 + c] =
        __float2bfloat16_rn(__bfloat162float(co[(size_t)r * 1024 + c]) + __bfloat162float(pe[t * 1024 + c]));
}

// ---------------------------------------------------------------- residual add + LayerNorm (1024 wide)
// if tmp: h = bf16(h + tmp) (written back). y = LN(h) bf16. One block (128 threads) per row, 8 elems/thread.
__global__ void add_ln_kernel(bf16* __restrict__ h, const bf16* __restrict__ tmp, const bf16* __restrict__ w,
                              const bf16* __restrict__ b, bf16* __restrict__ y) {
  const int row = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[4];
  bf16* hr = h + (size_t)row * 1024 + tid * 8;
  uint4 hv = *(uint4*)hr;
  bf16* he = (bf16*)&hv;
  float x[8];
  if (tmp) {
    uint4 tv = *(const uint4*)(tmp + (size_t)row * 1024 + tid * 8);
    const bf16* te = (const bf16*)&tv;
#pragma unroll
    for (int j = 0; j < 8; ++j) he[j] = __float2bfloat16_rn(__bfloat162float(he[j]) + __bfloat162float(te[j]));
    *(uint4*)hr = hv;
  }
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = __bfloat162float(he[j]);
    s += x[j];
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((tid & 31) == 0) red[tid >> 5] = s;
  __syncthreads();
  float mean = (red[0] + red[1] + red[2] + red[3]) * (1.0f / 1024.0f);
  __syncthreads();
  float v = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float d = x[j] - mean;
    v = fmaf(d, d, v);
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((tid & 31) == 0) red[tid >> 5] = v;
  __syncthreads();
  float var = (red[0] + red[1] + red[2] + red[3]) * (1.0f / 1024.0f);
  float rstd = rsqrtf(var + 1e-5f);
  uint4 wv = *(const uint4*)(w + tid * 8), bv = *(const uint4*)(b + tid * 8);
  const bf16 *we = (const bf16*)&wv, *be = (const bf16*)&bv;
  uint4 ov;
  bf16* oe = (bf16*)&ov;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    oe[j] = __float2bfloat16_rn((x[j] - mean) * rstd * __bfloat162float(we[j]) + __bfloat162float(be[j]));
  *(uint4*)(y + (size_t)row * 1024 + tid * 8) = ov;
}

// h = bf16(h + tmp)
__global__ void add_kernel(bf16* __restrict__ h, const bf16* __restrict__ tmp, size_t n8) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  uint4 hv = *(uint4*)(h + i * 8), tv = *(const uint4*)(tmp + i * 8);
  bf16* he = (bf16*)&hv;
  const bf16* te = (const bf16*)&tv;
#pragma unroll
  for (int j = 0; j < 8; ++j) he[j] = __float2bfloat16_rn(__bfloat162float(he[j]) + __bfloat162float(te[j]));
  *(uint4*)(h + i * 8) = hv;
}

// RMSNorm in fp32 (autocast): y = bf16(x * rsqrt(mean(x^2) + eps) * w). One block (256 thr) per row, D % 8 == 0.
__global__ void rmsnorm_kernel(const bf16* __restrict__ x, const float* __restrict__ w, int D, bf16* __restrict__ y) {
  const int row = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xr = x + (size_t)row * D;
  float s = 0.f;
  for (int i = tid; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    s = fmaf(v, v, s);
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((tid & 31) == 0) red[tid >> 5] = s;
  __syncthreads();
  float tot = 0.f;
  for (int i = 0; i < (int)(blockDim.x >> 5); ++i) tot += red[i];
  float r = rsqrtf(tot / float(D) + 1.1920928955078125e-07f);
  for (int i = tid; i < D; i += blockDim.x)
    y[(size_t)row * D + i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * r * w[i]);
}

// ---------------------------------------------------------------- attention (flash-2 style, head_dim 64)
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&v;
}

// qkv: (N, 3072) rows [q | k | v], head h at cols h*64. out: (N, 1024).
// W warps per block, 16 query rows per warp: grid (ceil(N/(16W)), 16), 32W threads. Keys in tiles of 64.
template <int W>
__global__ void __launch_bounds__(32 * W) attn_kernel(const bf16* __restrict__ qkv, bf16* __restrict__ out, int N) {
  constexpr int LD = 72;
  __shared__ __align__(16) bf16 sQ[16 * W * LD];
  __shared__ __align__(16) bf16 sK[64 * LD];
  __shared__ __align__(16) bf16 sV[64 * LD];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.y, q0 = blockIdx.x * 16 * W;
  const int g = lane >> 2, c4 = lane & 3;
  const float sl2 = 0.125f * 1.4426950408889634f;  // softmax_scale * log2(e)

  for (int i = tid; i < 128 * W; i += 32 * W) {
    int r = i >> 3, cv = i & 7;
    int row = q0 + r;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (row < N) v = *(const uint4*)(qkv + (size_t)row * 3072 + h * 64 + cv * 8);
    *(uint4*)(sQ + r * LD + cv * 8) = v;
  }
  __syncthreads();
  uint32_t qf[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
    ldsm_x4(qf[kk], sQ + (warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)) * LD + 16 * kk + 8 * (lane >> 4));

  float o[8][4];
#pragma unroll
  for (int d = 0; d < 8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  for (int k0 = 0; k0 < N; k0 += 64) {
    __syncthreads();
    for (int i = tid; i < 512; i += 32 * W) {
      int r = i >> 3, cv = i & 7;
      int row = k0 + r;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (row < N) {
        kv = *(const uint4*)(qkv + (size_t)row * 3072 + 1024 + h * 64 + cv * 8);
        vv = *(const uint4*)(qkv + (size_t)row * 3072 + 2048 + h * 64 + cv * 8);
      }
      *(uint4*)(sK + r * LD + cv * 8) = kv;
      *(uint4*)(sV + r * LD + cv * 8) = vv;
    }
    __syncthreads();
    float s[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t bk[4];
        ldsm_x4(bk, sK + (8 * j + (lane & 7)) * LD + 32 * kp + 8 * (lane >> 3));
        mma16816(s[j], qf[2 * kp], bk[0], bk[1]);
        mma16816(s[j], qf[2 * kp + 1], bk[2], bk[3]);
      }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = k0 + 8 * j + 2 * c4;
      if (col >= N) { s[j][0] = -INFINITY; s[j][2] = -INFINITY; }
      if (col + 1 >= N) { s[j][1] = -INFINITY; s[j][3] = -INFINITY; }
      mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
      mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    float a0 = exp2f((m0 - mn0) * sl2), a1 = exp2f((m1 - mn1) * sl2);
    m0 = mn0;
    m1 = mn1;
    float ms0 = mn0 * sl2, ms1 = mn1 * sl2;
    float rs0 = 0.f, rs1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[j][0] = exp2f(fmaf(s[j][0], sl2, -ms0));
      s[j][1] = exp2f(fmaf(s[j][1], sl2, -ms0));
      s[j][2] = exp2f(fmaf(s[j][2], sl2, -ms1));
      s[j][3] = exp2f(fmaf(s[j][3], sl2, -ms1));
      rs0 += s[j][0] + s[j][1];
      rs1 += s[j][2] + s[j][3];
    }
    l0 = l0 * a0 + rs0;
    l1 = l1 * a1 + rs1;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      o[d][0] *= a0; o[d][1] *= a0;
      o[d][2] *= a1; o[d][3] *= a1;
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t pa[4];
      pa[0] = pack_bf16(s[2 * kk][0], s[2 * kk][1]);
      pa[1] = pack_bf16(s[2 * kk][2], s[2 * kk][3]);
      pa[2] = pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[3] = pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t bv[4];
        ldsm_x4_t(bv, sV + (16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1)) * LD + 16 * dp + 8 * (lane >> 4));
        mma16816(o[2 * dp], pa, bv[0], bv[1]);
        mma16816(o[2 * dp + 1], pa, bv[2], bv[3]);
      }
    }
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  float i0 = 1.f / l0, i1 = 1.f / l1;
  int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    int col = h * 64 + 8 * d + 2 * c4;
    if (r0 < N) *(__nv_bfloat162*)(out + (size_t)r0 * 1024 + col) = __floats2bfloat162_rn(o[d][0] * i0, o[d][1] * i0);
    if (r1 < N) *(__nv_bfloat162*)(out + (size_t)r1 * 1024 + col) = __floats2bfloat162_rn(o[d][2] * i1, o[d][3] * i1);
  }
}

inline unsigned cdiv(size_t a, size_t b) { return unsigned((a + b - 1) / b); }

// ---------------------------------------------------------------- host tables
}  // namespace

// transformers.audio_utils.mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney", mel_scale="slaney"), float64
std::vector<float> AudioEncoder::mel_filters() {
  const int nf = 201, nm = 128;
  auto hz2mel = [](double f) {
    const double min_log_hz = 1000.0, min_log_mel = 15.0, logstep = 27.0 / std::log(6.4);
    double m = 3.0 * f / 200.0;
    if (f >= min_log_hz) m = min_log_mel + std::log(f / min_log_hz) * logstep;
    return m;
  };
  auto mel2hz = [](double m) {
    const double min_log_hz = 1000.0, min_log_mel = 15.0, logstep = std::log(6.4) / 27.0;
    double f = 200.0 * m / 3.0;
    if (m >= min_log_mel) f = min_log_hz * std::exp(logstep * (m - min_log_mel));
    return f;
  };
  auto linspace = [](double a, double b, int n) {
    std::vector<double> y(n);
    double step = (b - a) / double(n - 1);
    for (int i = 0; i < n; ++i) y[i] = double(i) * step + a;
    y[n - 1] = b;
    return y;
  };
  std::vector<double> melf = linspace(hz2mel(0.0), hz2mel(8000.0), nm + 2);
  std::vector<double> ff(nm + 2);
  for (int i = 0; i < nm + 2; ++i) ff[i] = mel2hz(melf[i]);
  std::vector<double> fft = linspace(0.0, 8000.0, nf);
  std::vector<float> out((size_t)nf * nm);
  for (int k = 0; k < nf; ++k)
    for (int m = 0; m < nm; ++m) {
      double down = -(ff[m] - fft[k]) / (ff[m + 1] - ff[m]);
      double up = (ff[m + 2] - fft[k]) / (ff[m + 2] - ff[m + 1]);
      double v = std::max(0.0, std::min(down, up));
      v *= 2.0 / (ff[m + 2] - ff[m]);
      out[(size_t)k * nm + m] = float(v);
    }
  return out;
}

// SinusoidsPositionEmbedding(13, 1024).compute_default_singular_positional_embedding(), fp32
std::vector<float> AudioEncoder::pos_table() {
  const double inc = std::log(10000.0) / double(512 - 1);
  std::vector<float> pe((size_t)13 * 1024);
  for (int i = 0; i < 512; ++i) {
    float inv = std::exp(float(-inc) * float(i));
    for (int t = 0; t < 13; ++t) {
      float st = float(t) * inv;
      pe[(size_t)t * 1024 + i] = std::sin(st);
      pe[(size_t)t * 1024 + 512 + i] = std::cos(st);
    }
  }
  return pe;
}

// ---------------------------------------------------------------- AudioEncoder
AudioEncoder::~AudioEncoder() {
  for (auto& kv : plans_) {
    cublasLtMatmulDescDestroy(kv.second.desc);
    cublasLtMatrixLayoutDestroy(kv.second.a);
    cublasLtMatrixLayoutDestroy(kv.second.b);
    cublasLtMatrixLayoutDestroy(kv.second.c);
  }
  for (void* p : allocs_) cudaFree(p);
  if (h_wav_pinned_) cudaFreeHost(h_wav_pinned_);
  if (h2d_done_) cudaEventDestroy(h2d_done_);
  for (auto& e : ev_)
    if (e) cudaEventDestroy(e);
  if (lt_) cublasLtDestroy(lt_);
}

int AudioEncoder::n_tokens(int n_samples) {
  int L = n_frames(n_samples);
  auto post = [](int v) {
    for (int i = 0; i < 3; ++i) v = v > 0 ? (v - 1) / 2 + 1 : 0;
    return v;
  };
  return (L / kChunk) * kTokPerChunk + post(L % kChunk);
}

void* AudioEncoder::dalloc(size_t bytes) {
  void* p = nullptr;
  bytes = (bytes + 255) & ~size_t(255);
  CUDA_CHECK(cudaMalloc(&p, bytes));
  allocs_.push_back(p);
  vram_bytes_ += bytes;
  return p;
}

void* AudioEncoder::upload(const void* host, size_t bytes) {
  void* d = dalloc(bytes);
  CUDA_CHECK(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice));
  return d;
}

void AudioEncoder::load(const std::string& model_dir, cudaStream_t stream) {
  SafeTensors at, pj;
  at.open(model_dir + "/audio_tower.safetensors");
  pj.open(model_dir + "/projector.safetensors");
  at.prefetch();
  auto bf = [&](const std::string& n, std::vector<int64_t> shape) -> const TensorInfo& {
    const TensorInfo& t = at.get(n);
    PH_CHECK(t.dtype == "BF16", "%s dtype %s", n.c_str(), t.dtype.c_str());
    PH_CHECK(t.shape == shape, "%s shape mismatch", n.c_str());
    return t;
  };
  auto up = [&](const std::string& n, std::vector<int64_t> shape) {
    const TensorInfo& t = bf(n, shape);
    return (bf16*)upload(t.data, t.nbytes);
  };
  const std::string T = "model.audio_tower.";
  // conv weights: torch [o][c][kh][kw] -> channel-last [o][kh][kw][c]
  c1_w_ = up(T + "conv2d1.weight", {480, 1, 3, 3});
  c1_b_ = up(T + "conv2d1.bias", {480});
  auto conv_perm = [&](const std::string& n) {
    const TensorInfo& t = bf(n, {480, 480, 3, 3});
    const uint16_t* s = (const uint16_t*)t.data;
    std::vector<uint16_t> d((size_t)480 * 4320);
    for (int o = 0; o < 480; ++o)
      for (int c = 0; c < 480; ++c)
        for (int k = 0; k < 9; ++k) d[(size_t)o * 4320 + k * 480 + c] = s[((size_t)o * 480 + c) * 9 + k];
    return (bf16*)upload(d.data(), d.size() * 2);
  };
  c2_w_ = conv_perm(T + "conv2d2.weight");
  c2_b_ = up(T + "conv2d2.bias", {480});
  c3_w_ = conv_perm(T + "conv2d3.weight");
  c3_b_ = up(T + "conv2d3.bias", {480});
  {  // conv_out [o][c*16+f] -> [o][f*480+c]
    const TensorInfo& t = bf(T + "conv_out.weight", {1024, 7680});
    const uint16_t* s = (const uint16_t*)t.data;
    std::vector<uint16_t> d((size_t)1024 * 7680);
    for (int o = 0; o < 1024; ++o)
      for (int c = 0; c < 480; ++c)
        for (int f = 0; f < 16; ++f) d[(size_t)o * 7680 + f * 480 + c] = s[(size_t)o * 7680 + c * 16 + f];
    cout_w_ = (bf16*)upload(d.data(), d.size() * 2);
  }
  layers_.resize(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    std::string p = T + "layers." + std::to_string(l) + ".";
    Layer& L = layers_[l];
    L.ln1_w = up(p + "self_attn_layer_norm.weight", {1024});
    L.ln1_b = up(p + "self_attn_layer_norm.bias", {1024});
    L.ln2_w = up(p + "final_layer_norm.weight", {1024});
    L.ln2_b = up(p + "final_layer_norm.bias", {1024});
    {
      std::vector<uint8_t> w((size_t)3072 * 1024 * 2), b(3072 * 2);
      const char* nm[3] = {"q_proj", "k_proj", "v_proj"};
      for (int i = 0; i < 3; ++i) {
        const TensorInfo& tw = bf(p + "self_attn." + nm[i] + ".weight", {1024, 1024});
        const TensorInfo& tb = bf(p + "self_attn." + nm[i] + ".bias", {1024});
        memcpy(w.data() + (size_t)i * tw.nbytes, tw.data, tw.nbytes);
        memcpy(b.data() + (size_t)i * tb.nbytes, tb.data, tb.nbytes);
      }
      L.qkv_w = (bf16*)upload(w.data(), w.size());
      L.qkv_b = (bf16*)upload(b.data(), b.size());
    }
    L.o_w = up(p + "self_attn.out_proj.weight", {1024, 1024});
    L.o_b = up(p + "self_attn.out_proj.bias", {1024});
    L.fc1_w = up(p + "fc1.weight", {4096, 1024});
    L.fc1_b = up(p + "fc1.bias", {4096});
    L.fc2_w = up(p + "fc2.weight", {1024, 4096});
    L.fc2_b = up(p + "fc2.bias", {1024});
  }
  lnp_w_ = up(T + "ln_post.weight", {1024});
  lnp_b_ = up(T + "ln_post.bias", {1024});
  const std::string M = "model.multi_modal_projector.";
  mm1_w_ = up(M + "linear_1.weight", {1024, 1024});
  mm1_b_ = up(M + "linear_1.bias", {1024});
  mm2_w_ = up(M + "linear_2.weight", {2048, 1024});
  mm2_b_ = up(M + "linear_2.bias", {2048});
  // projector: fp32 weights; autocast casts Linear weight/bias to bf16 (RNE); RMSNorm stays fp32
  auto f32 = [&](const std::string& n, std::vector<int64_t> shape) -> const float* {
    const TensorInfo& t = pj.get(n);
    PH_CHECK(t.dtype == "F32" && t.shape == shape, "projector %s", n.c_str());
    return (const float*)t.data;
  };
  auto up_cast = [&](const std::string& n, std::vector<int64_t> shape) {
    const TensorInfo& t = pj.get(n);
    const float* s = f32(n, shape);
    std::vector<uint16_t> d((size_t)t.numel());
    for (size_t i = 0; i < d.size(); ++i) d[i] = f32_to_bf16_host(s[i]);
    return (bf16*)upload(d.data(), d.size() * 2);
  };
  pin_w_ = (float*)upload(f32("in_norm.weight", {2048}), 2048 * 4);
  pout_w_ = (float*)upload(f32("out_norm.weight", {2304}), 2304 * 4);
  pfc1_w_ = up_cast("fc1.weight", {2304, 2048});
  pfc1_b_ = up_cast("fc1.bias", {2304});
  pfc2_w_ = up_cast("fc2.weight", {2304, 2304});
  pfc2_b_ = up_cast("fc2.bias", {2304});

  // tables: mel filterbank (float64 -> fp32), DFT twiddles (float64 -> fp32), periodic Hann, positional embedding
  {
    std::vector<float> mt = mel_filters();
    melT_ = (float*)upload(mt.data(), mt.size() * 4);
    std::vector<int> kr(256);
    for (int m = 0; m < 128; ++m) {
      int lo = 201, hi = -1;
      for (int k = 0; k < 201; ++k)
        if (mt[(size_t)k * 128 + m] != 0.f) { lo = std::min(lo, k); hi = std::max(hi, k); }
      kr[2 * m] = lo; kr[2 * m + 1] = hi;
    }
    krange_ = (int*)upload(kr.data(), kr.size() * 4);
    std::vector<float> tw(800), hw(400);
    for (int j = 0; j < 400; ++j) {
      double a = 2.0 * M_PI * double(j) / 400.0;
      tw[j] = float(std::cos(a));
      tw[400 + j] = float(-std::sin(a));
      // torch.hann_window(400, periodic=True) in fp32: 0.5 - 0.5*cos(2*pi*n/400)
      float t = float(j) * float(2.0 * M_PI / 400.0);
      hw[j] = std::cos(t) * -0.5f + 0.5f;
    }
    twid_ = (float*)upload(tw.data(), tw.size() * 4);
    hann_ = (float*)upload(hw.data(), hw.size() * 4);
    std::vector<float> pf = pos_table();  // cast to bf16 like .to(c.dtype)
    std::vector<uint16_t> pe(pf.size());
    for (size_t i = 0; i < pf.size(); ++i) pe[i] = f32_to_bf16_host(pf[i]);
    posemb_ = (bf16*)upload(pe.data(), pe.size() * 2);
  }

  // workspaces (sized for kMaxFrames)
  const int maxS = kMaxFrames * kHop + kHop;
  const int maxCh = (kMaxFrames + kChunk - 1) / kChunk;
  const int maxN = maxCh * kTokPerChunk;
  const int G = kConvGroup;
  CUDA_CHECK(cudaMallocHost(&h_wav_pinned_, (size_t)maxS * 4));
  CUDA_CHECK(cudaEventCreateWithFlags(&h2d_done_, cudaEventDisableTiming));
  for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
  d_wav_ = (float*)dalloc((size_t)maxS * 4);
  logmel_ = (float*)dalloc((size_t)kMaxFrames * 128 * 4);
  gmax_ = (unsigned*)dalloc(256);
  a1_ = (bf16*)dalloc((size_t)G * 64 * 50 * 480 * 2);
  col_ = (bf16*)dalloc((size_t)G * 800 * 4320 * 2);
  y2_ = (bf16*)dalloc((size_t)G * 800 * 480 * 2);
  y3_ = (bf16*)dalloc((size_t)G * 208 * 480 * 2);
  co_ = (bf16*)dalloc((size_t)G * 13 * 1024 * 2);
  h_ = (bf16*)dalloc((size_t)maxN * 1024 * 2);
  x_ = (bf16*)dalloc((size_t)maxN * 1024 * 2);
  qkv_ = (bf16*)dalloc((size_t)maxN * 3072 * 2);
  ao_ = (bf16*)dalloc((size_t)maxN * 1024 * 2);
  tmp_ = (bf16*)dalloc((size_t)maxN * 1024 * 2);
  ff_ = (bf16*)dalloc((size_t)maxN * 4096 * 2);
  mmo_ = (bf16*)dalloc((size_t)maxN * 2048 * 2);
  pa_ = (bf16*)dalloc((size_t)maxN * 2304 * 2);
  pb_ = (bf16*)dalloc((size_t)maxN * 2304 * 2);

  LT_CHECK(cublasLtCreate(&lt_));
  lt_ws_ = dalloc(lt_ws_bytes_);
  CUDA_CHECK(cudaDeviceSynchronize());
  prepare_gemms(stream);
}

// M bucket for GEMM plans: algorithms are chosen per bucket at load (tuned at the largest reachable M of the
// bucket) and reused for every M inside it, so the hot path never queries heuristics or synchronizes.
int AudioEncoder::gemm_bucket(int M) {
  if (M <= 64) return (M + 15) / 16 * 16;
  if (M <= 256) return (M + 31) / 32 * 32;
  if (M <= 1024) return (M + 127) / 128 * 128;
  int b = 2048;
  while (b < M) b *= 2;
  return b;
}

AudioEncoder::GemmPlan& AudioEncoder::make_plan(int M, int N, int K, const bf16* bias, const bf16* W, const bf16* X,
                                                bf16* Y, cudaStream_t s) {
  auto key = std::make_tuple(gemm_bucket(M), N, K, bias != nullptr);
  auto it = plans_.find(key);
  if (it != plans_.end()) return it->second;
  GemmPlan p;
  p.has_bias = bias != nullptr;
  LT_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (p.has_bias) {
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
    cudaDataType_t bt = CUDA_R_16BF;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N));
  cublasLtMatmulPreference_t pref;
  LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes_,
                                                sizeof(lt_ws_bytes_)));
  cublasLtMatmulHeuristicResult_t res[16];
  int nres = 0;
  LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_, p.desc, p.a, p.b, p.c, p.c, pref, autotune_ ? 16 : 1, res, &nres));
  PH_CHECK(nres > 0, "no cublasLt algo for M=%d N=%d K=%d", M, N, K);
  p.algo = res[0].algo;
  cublasLtMatmulPreferenceDestroy(pref);
  if (autotune_ && nres > 1) {
    const float alpha = 1.f, beta = 0.f;
    float best = 1e30f;
    for (int i = 0; i < nres; ++i) {
      if (cublasLtMatmul(lt_, p.desc, &alpha, W, p.a, X, p.b, &beta, Y, p.c, Y, p.c, &res[i].algo, lt_ws_,
                         lt_ws_bytes_, s) != CUBLAS_STATUS_SUCCESS)
        continue;
      CUDA_CHECK(cudaEventRecord(ev_[5], s));
      for (int r = 0; r < 3; ++r)
        LT_CHECK(cublasLtMatmul(lt_, p.desc, &alpha, W, p.a, X, p.b, &beta, Y, p.c, Y, p.c, &res[i].algo, lt_ws_,
                                lt_ws_bytes_, s));
      CUDA_CHECK(cudaEventRecord(ev_[4], s));
      CUDA_CHECK(cudaEventSynchronize(ev_[4]));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[5], ev_[4]));
      if (ms < best) {
        best = ms;
        p.algo = res[i].algo;
      }
    }
  }
  return plans_.emplace(key, p).first->second;
}

// Build (and autotune) every GEMM plan reachable for 1..kMaxFrames frames.
void AudioEncoder::prepare_gemms(cudaStream_t s) {
  struct Shape {
    const bf16 *W, *bias;
    int N, K;
    std::vector<int> Ms;
  };
  const int maxN = n_tokens(kMaxFrames * kHop);
  std::vector<int> toks, c2, c3, co;
  for (int n = 1; n <= maxN; ++n) toks.push_back(n);
  for (int g = 1; g <= kConvGroup; ++g) {
    c2.push_back(g * 800);
    c2.push_back(g * 208);
    co.push_back(g * 13);
  }
  const Layer& L = layers_[0];
  std::vector<Shape> shapes = {
      {L.qkv_w, L.qkv_b, 3072, 1024, toks}, {L.o_w, L.o_b, 1024, 1024, toks},
      {L.fc1_w, L.fc1_b, 4096, 1024, toks}, {L.fc2_w, L.fc2_b, 1024, 4096, toks},
      {mm2_w_, mm2_b_, 2048, 1024, toks},   {pfc1_w_, pfc1_b_, 2304, 2048, toks},
      {pfc2_w_, pfc2_b_, 2304, 2304, toks}, {c2_w_, nullptr, 480, 4320, c2},
      {cout_w_, nullptr, 1024, 7680, co},
  };
  // scratch operands large enough for every tuned shape (contents irrelevant for timing)
  CUDA_CHECK(cudaMemsetAsync(col_, 0, (size_t)kConvGroup * 800 * 4320 * 2, s));
  for (auto& sh : shapes) {
    std::map<int, int> maxm;  // bucket -> largest reachable M
    for (int m : sh.Ms) maxm[gemm_bucket(m)] = std::max(maxm[gemm_bucket(m)], m);
    for (auto& kv : maxm) make_plan(kv.second, sh.N, sh.K, sh.bias, sh.W, col_, a1_, s);
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
}

void AudioEncoder::gemm(bf16* Y, const bf16* X, const bf16* W, const bf16* bias, int M, int N, int K,
                        cudaStream_t s) {
  auto it = plans_.find(std::make_tuple(gemm_bucket(M), N, K, bias != nullptr));
  PH_CHECK(it != plans_.end(), "no GEMM plan for M=%d N=%d K=%d (prepare_gemms not run?)", M, N, K);
  GemmPlan& p = it->second;
  if (p.has_bias)
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  uint64_t cols = uint64_t(M);
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols)));
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols)));
  const float alpha = 1.f, beta = 0.f;
  LT_CHECK(cublasLtMatmul(lt_, p.desc, &alpha, W, p.a, X, p.b, &beta, Y, p.c, Y, p.c, &p.algo, lt_ws_, lt_ws_bytes_, s));
}

void AudioEncoder::run_layers(bf16* h, int N, int l0, int l1, cudaStream_t s) {
  for (int l = l0; l < l1; ++l) {
    const Layer& L = layers_[l];
    add_ln_kernel<<<N, 128, 0, s>>>(h, l == l0 ? nullptr : tmp_, L.ln1_w, L.ln1_b, x_);
    layer_tail(h, N, L, s);
  }
  add_kernel<<<cdiv((size_t)N * 128, 256), 256, 0, s>>>(h, tmp_, (size_t)N * 128);
}

void AudioEncoder::layer_tail(bf16* h, int N, const Layer& L, cudaStream_t s) {
  gemm(qkv_, x_, L.qkv_w, L.qkv_b, N, 3072, 1024, s);
  if (N <= 640)
    attn_kernel<2><<<dim3(cdiv(N, 32), 16), 64, 0, s>>>(qkv_, ao_, N);
  else
    attn_kernel<4><<<dim3(cdiv(N, 64), 16), 128, 0, s>>>(qkv_, ao_, N);
  gemm(tmp_, ao_, L.o_w, L.o_b, N, 1024, 1024, s);
  add_ln_kernel<<<N, 128, 0, s>>>(h, tmp_, L.ln2_w, L.ln2_b, x_);
  gemm(ff_, x_, L.fc1_w, L.fc1_b, N, 4096, 1024, s);
  bias_gelu_kernel<<<cdiv((size_t)N * 4096 / 8, 256), 256, 0, s>>>(ff_, nullptr, N, 4096, 0);
  gemm(tmp_, ff_, L.fc2_w, L.fc2_b, N, 1024, 4096, s);
}

void AudioEncoder::run_head(const bf16* h, int N, bf16* out, cudaStream_t s, const AudioTaps* taps) {
  // ln_post (no residual): x_ = LN(h)
  add_ln_kernel<<<N, 128, 0, s>>>(const_cast<bf16*>(h), nullptr, lnp_w_, lnp_b_, x_);
  if (taps && taps->lnpost) CUDA_CHECK(cudaMemcpyAsync(taps->lnpost, x_, (size_t)N * 2048, cudaMemcpyDeviceToDevice, s));
  gemm(ao_, x_, mm1_w_, mm1_b_, N, 1024, 1024, s);
  bias_gelu_kernel<<<cdiv((size_t)N * 1024 / 8, 256), 256, 0, s>>>(ao_, nullptr, N, 1024, 0);
  gemm(mmo_, ao_, mm2_w_, mm2_b_, N, 2048, 1024, s);
  if (taps && taps->mm) CUDA_CHECK(cudaMemcpyAsync(taps->mm, mmo_, (size_t)N * 4096, cudaMemcpyDeviceToDevice, s));
  rmsnorm_kernel<<<N, 256, 0, s>>>(mmo_, pin_w_, 2048, pa_);
  gemm(pb_, pa_, pfc1_w_, pfc1_b_, N, 2304, 2048, s);
  bias_gelu_kernel<<<cdiv((size_t)N * 2304 / 8, 256), 256, 0, s>>>(pb_, nullptr, N, 2304, 0);
  gemm(pa_, pb_, pfc2_w_, pfc2_b_, N, 2304, 2304, s);
  rmsnorm_kernel<<<N, 256, 0, s>>>(pa_, pout_w_, 2304, out);
}

int AudioEncoder::encode(const float* wav16k, int n_samples, __nv_bfloat16* out, cudaStream_t s,
                         const AudioTaps* taps) {
  const int npad = n_samples < kMinLen ? kMinLen : n_samples;
  const int L = npad / kHop;
  PH_CHECK(L <= kMaxFrames, "audio too long: %d frames > %d", L, kMaxFrames);
  PH_CHECK(npad <= kMaxFrames * kHop + kHop, "audio too long");
  const int N = n_tokens(n_samples);
  const int nch = (L + kChunk - 1) / kChunk;

  // one H2D copy through pinned staging (waits only for the previous call's copy to finish)
  CUDA_CHECK(cudaEventSynchronize(h2d_done_));
  memcpy(h_wav_pinned_, wav16k, (size_t)n_samples * 4);
  if (npad > n_samples) memset(h_wav_pinned_ + n_samples, 0, (size_t)(npad - n_samples) * 4);
  if (profile_) CUDA_CHECK(cudaEventRecord(ev_[0], s));
  CUDA_CHECK(cudaMemcpyAsync(d_wav_, h_wav_pinned_, (size_t)npad * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaEventRecord(h2d_done_, s));

  CUDA_CHECK(cudaMemsetAsync(gmax_, 0, 4, s));
  stft_mel_kernel<<<cdiv(L, kFPB), 256, 0, s>>>(d_wav_, npad, L, hann_, twid_, melT_, krange_, logmel_, gmax_);
  if (taps && taps->logmel) logmel_tap_kernel<<<cdiv((size_t)L * 128, 256), 256, 0, s>>>(logmel_, gmax_, L, taps->logmel);
  if (profile_) CUDA_CHECK(cudaEventRecord(ev_[1], s));

  for (int c0 = 0; c0 < nch; c0 += kConvGroup) {
    const int gc = std::min(kConvGroup, nch - c0);
    conv1_kernel<<<gc * 64, 256, 0, s>>>(logmel_, gmax_, L, c0, c1_w_, c1_b_, a1_);
    size_t n2 = (size_t)gc * 800 * 9 * 60;
    im2col_kernel<<<cdiv(n2, 256), 256, 0, s>>>(a1_, gc, 64, 50, 32, 25, 0, nullptr, col_);
    gemm(y2_, col_, c2_w_, nullptr, gc * 800, 480, 4320, s);
    size_t n3 = (size_t)gc * 208 * 9 * 60;
    im2col_kernel<<<cdiv(n3, 256), 256, 0, s>>>(y2_, gc, 32, 25, 16, 13, 1, c2_b_, col_);
    gemm(y3_, col_, c3_w_, nullptr, gc * 208, 480, 4320, s);
    bias_gelu_kernel<<<cdiv((size_t)gc * 208 * 480 / 8, 256), 256, 0, s>>>(y3_, c3_b_, (size_t)gc * 208, 480, 1);
    if (taps && c0 == 0) {
      if (taps->conv1)
        CUDA_CHECK(cudaMemcpyAsync(taps->conv1, a1_, (size_t)gc * 3200 * 480 * 2, cudaMemcpyDeviceToDevice, s));
      if (taps->conv3)
        CUDA_CHECK(cudaMemcpyAsync(taps->conv3, y3_, (size_t)gc * 208 * 480 * 2, cudaMemcpyDeviceToDevice, s));
    }
    gemm(co_, y3_, cout_w_, nullptr, gc * 13, 1024, 7680, s);
    posemb_kernel<<<gc * 13, 256, 0, s>>>(co_, posemb_, c0, gc, N, h_);
  }
  if (taps && taps->conv) CUDA_CHECK(cudaMemcpyAsync(taps->conv, h_, (size_t)N * 2048, cudaMemcpyDeviceToDevice, s));
  if (profile_) CUDA_CHECK(cudaEventRecord(ev_[2], s));

  if (taps && taps->layer0) {
    run_layers(h_, N, 0, 1, s);
    CUDA_CHECK(cudaMemcpyAsync(taps->layer0, h_, (size_t)N * 2048, cudaMemcpyDeviceToDevice, s));
    run_layers(h_, N, 1, kLayers, s);
  } else {
    run_layers(h_, N, 0, kLayers, s);
  }
  if (taps && taps->layer23) CUDA_CHECK(cudaMemcpyAsync(taps->layer23, h_, (size_t)N * 2048, cudaMemcpyDeviceToDevice, s));
  if (profile_) CUDA_CHECK(cudaEventRecord(ev_[3], s));
  run_head(h_, N, out, s, taps);
  if (profile_) CUDA_CHECK(cudaEventRecord(ev_[4], s));
  CUDA_CHECK(cudaGetLastError());
  return N;
}

std::vector<std::pair<std::string, float>> AudioEncoder::last_profile() const {
  std::vector<std::pair<std::string, float>> r;
  if (!profile_) return r;
  const char* names[4] = {"h2d+stft/mel", "conv stack", "24 layers", "ln_post+mm+projector"};
  CUDA_CHECK(cudaEventSynchronize(ev_[4]));
  for (int i = 0; i < 4; ++i) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[i], ev_[i + 1]));
    r.push_back({names[i], ms});
  }
  return r;
}

}  // namespace ph
