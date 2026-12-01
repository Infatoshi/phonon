// phonon_cuda: Q4_g64 / bf16 linear kernels.
//  * step GEMV (M <= 16): 4 or 32 lanes per weight row, uint4 (32 nibbles) loads, fp32 FMA; every output row runs
//    the identical instruction sequence whatever M is (bitwise row-invariant: decode == speculative verify).
//  * prefill GEMM (M > 16): mma.sync m16n8k16 bf16 tensor cores; Q4 nibbles are exact in bf16, so per group
//    acc += scale * (x . q) + bias * sum(x) like the reference tile kernel.
#include "dec_common.cuh"
#include "dec_kernels.hpp"

namespace ph {


// ============================================================================ step GEMV
// LPR lanes share one weight row (LPR 128: the whole block); each lane walks items it = c, c + LPR, ... in order and
// the lanes are combined by a fixed xor tree. A thread owns RR consecutive rows so one x load feeds RR rows (RR
// depends on M; LPR does not, so every row's arithmetic is the same for decode and speculative verify).
template <int LPR, int RR, int MAXM, bool Q4, bool EXPERT>
__device__ __forceinline__ void gemv_tile(const GemvSeg& sg, int tile, int M, const int* rows, int x_div,
                                          float softcap, int vocab) {
  constexpr int RPW = LPR >= 32 ? 1 : 32 / LPR;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = LPR == 128 ? int(threadIdx.x) : lane % LPR, rsub = LPR >= 32 ? 0 : lane / LPR;
  const int n0 = (LPR == 128 ? tile : tile * (4 * RPW) + warp * RPW + rsub) * RR;
  const int K = sg.K;
  int nn[RR];
#pragma unroll
  for (int r = 0; r < RR; r++) nn[r] = min(n0 + r, sg.N - 1);
  float acc[MAXM][RR];
#pragma unroll
  for (int m = 0; m < MAXM; m++)
#pragma unroll
    for (int r = 0; r < RR; r++) acc[m][r] = 0.f;
  const bf16* xrow[MAXM];
#pragma unroll
  for (int m = 0; m < MAXM; m++) {
    int rr = 0;
    if (m < M) rr = EXPERT ? rows[m] / x_div : m;
    xrow[m] = sg.x + size_t(rr) * sg.x_stride;
  }
  if (Q4) {
    const int items = K >> 5;
    const uint4* wr[RR];
    const __half *sr[RR], *br[RR];
#pragma unroll
    for (int r = 0; r < RR; r++) {
      wr[r] = reinterpret_cast<const uint4*>(static_cast<const uint32_t*>(sg.w) + size_t(nn[r]) * (K >> 3));
      sr[r] = sg.s + size_t(nn[r]) * (K >> 6);
      br[r] = sg.b + size_t(nn[r]) * (K >> 6);
    }
    // batches of NB items per lane: every weight load of a batch is issued before any math (rows of K <= 3072 are
    // one batch at 32 lanes); items are still consumed in order, so the per-row arithmetic does not change.
    constexpr int NB = 3;
#pragma unroll 1
    for (int it0 = c; it0 < items; it0 += LPR * NB) {
      uint4 qb[NB][RR];
      __half sb[NB][RR], bb[NB][RR];
#pragma unroll
      for (int j = 0; j < NB; j++) {
        const int itj = it0 + j * LPR;
        const bool ok = itj < items;
#pragma unroll
        for (int r = 0; r < RR; r++) {
          qb[j][r] = ok ? __ldg(wr[r] + itj) : make_uint4(0, 0, 0, 0);
          sb[j][r] = ok ? __ldg(sr[r] + (itj >> 1)) : __half();
          bb[j][r] = ok ? __ldg(br[r] + (itj >> 1)) : __half();
        }
      }
#pragma unroll
    for (int j = 0; j < NB; j++) {
      const int it = it0 + j * LPR;
      if (it >= items) break;
      uint4 qv[RR];
      float sv[RR], bv[RR];
#pragma unroll
      for (int r = 0; r < RR; r++) {
        qv[r] = qb[j][r];
        sv[r] = __half2float(sb[j][r]);
        bv[r] = __half2float(bb[j][r]);
      }
#pragma unroll
      for (int m = 0; m < MAXM; m++) {
        if (m < M) {
          const uint4* xp = reinterpret_cast<const uint4*>(xrow[m] + it * 32);
          uint4 xv[4];
#pragma unroll
          for (int u = 0; u < 4; u++) xv[u] = __ldg(xp + u);
          float xs = 0.f;
#pragma unroll
          for (int u = 0; u < 4; u++) {
            const uint32_t* xw = &xv[u].x;
#pragma unroll
            for (int e = 0; e < 4; e++) {
              xs = __fadd_rn(xs, bfbits_lo(xw[e]));
              xs = __fadd_rn(xs, bfbits_hi(xw[e]));
            }
          }
#pragma unroll
          for (int r = 0; r < RR; r++) {
            const uint32_t* qw = &qv[r].x;
            float dot = 0.f;
#pragma unroll
            for (int u = 0; u < 4; u++) {
              const uint32_t* xw = &xv[u].x;
#pragma unroll
              for (int e = 0; e < 4; e++) {
                const uint32_t q = qw[u];
                float q0 = __uint_as_float(((q >> (8 * e)) & 0xFu) | 0x4B000000u) - 8388608.f;
                float q1 = __uint_as_float(((q >> (8 * e + 4)) & 0xFu) | 0x4B000000u) - 8388608.f;
                dot = __fmaf_rn(q0, bfbits_lo(xw[e]), dot);
                dot = __fmaf_rn(q1, bfbits_hi(xw[e]), dot);
              }
            }
            acc[m][r] = __fmaf_rn(sv[r], dot, acc[m][r]);
            acc[m][r] = __fmaf_rn(bv[r], xs, acc[m][r]);
          }
        }
      }
    }
    }
  } else {
    const int items = K >> 3;
    const uint4* wr[RR];
#pragma unroll
    for (int r = 0; r < RR; r++) wr[r] = reinterpret_cast<const uint4*>(static_cast<const bf16*>(sg.w) + size_t(nn[r]) * K);
#pragma unroll 1
    for (int it = c; it < items; it += LPR) {
      uint4 wv[RR];
#pragma unroll
      for (int r = 0; r < RR; r++) wv[r] = __ldg(wr[r] + it);
#pragma unroll
      for (int m = 0; m < MAXM; m++) {
        if (m < M) {
          uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow[m] + it * 8));
          const uint32_t* xw = &xv.x;
#pragma unroll
          for (int r = 0; r < RR; r++) {
            const uint32_t* ww = &wv[r].x;
            float a = acc[m][r];
#pragma unroll
            for (int e = 0; e < 4; e++) {
              a = __fmaf_rn(bfbits_lo(ww[e]), bfbits_lo(xw[e]), a);
              a = __fmaf_rn(bfbits_hi(ww[e]), bfbits_hi(xw[e]), a);
            }
            acc[m][r] = a;
          }
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MAXM; m++)
#pragma unroll
    for (int r = 0; r < RR; r++)
#pragma unroll
      for (int o = (LPR < 32 ? LPR : 32) / 2; o > 0; o >>= 1)
        acc[m][r] = __fadd_rn(acc[m][r], __shfl_xor_sync(0xffffffffu, acc[m][r], o));
  if (LPR == 128) {
    __shared__ float red[4][MAXM * RR];
    if (lane == 0)
#pragma unroll
      for (int m = 0; m < MAXM; m++)
#pragma unroll
        for (int r = 0; r < RR; r++) red[warp][m * RR + r] = acc[m][r];
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MAXM; m++)
#pragma unroll
      for (int r = 0; r < RR; r++)
        acc[m][r] = ((red[0][m * RR + r] + red[1][m * RR + r]) + red[2][m * RR + r]) + red[3][m * RR + r];
  }
  if (c == 0) {
#pragma unroll
    for (int r = 0; r < RR; r++) {
      const int n = n0 + r;
      if (n >= sg.N) break;
#pragma unroll
      for (int m = 0; m < MAXM; m++) {
        if (m < M) {
          int orow = EXPERT ? rows[m] : m;
          float v = acc[m][r];
          if (sg.softcap) {
            v = softcap * tanhf(v / softcap);
            if (n >= vocab) v = -INFINITY;
          }
          if (sg.out_f32)
            static_cast<float*>(sg.out)[size_t(orow) * sg.out_stride + n] = v;
          else
            static_cast<bf16*>(sg.out)[size_t(orow) * sg.out_stride + n] = f2bf(v);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------- Q4 step GEMV on tensor cores
// Block = 16 weight rows x all of K; its 4 warps take the 64-groups j = warp, warp + 4, ... and are summed in a fixed
// order at the end. Per group a thread (g = lane / 4, t = lane % 4) holds words 2t, 2t+1 of rows g and g + 8
// (k = 64j + 16t + 0..15). A word's nibbles (i, i + 4) become one exact bf16x2 pair, so mma step s (0..3) uses
// slots {2t, 2t+1, 2t+8, 2t+9} <-> k = 64j + 16t + {s, s+4, 8+s, 12+s}; B (x rows as columns) is gathered the same
// way. A second mma against all-ones A gives each column's group sum (the bias term). mma columns are independent,
// so a row's result does not depend on how many x rows (M) ride along: decode == speculative verify bitwise.
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t nib_pair_bf16(uint32_t w, int s) {
  // nibbles s and s + 4 of w -> bf16x2 (q_s, q_{s+4}) exactly: (0x4300 | q) is 128 + q in bf16
  uint32_t u = ((w >> (4 * s)) & 0x000F000Fu) | 0x43004300u;
  __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&u);
  v = __hsub2(v, __floats2bfloat162_rn(128.f, 128.f));
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int NT, bool EXPERT>
__device__ __forceinline__ void gemv_mma_tile(const GemvSeg& sg, int tile, int M, const int* rows, int x_div,
                                              float softcap, int vocab) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int K = sg.K, G = K >> 6, N = sg.N;
  const int r0 = tile * 16 + g, r1 = r0 + 8;
  const int q0 = min(r0, N - 1), q1 = min(r1, N - 1);
  const uint2* w0 = reinterpret_cast<const uint2*>(static_cast<const uint32_t*>(sg.w) + size_t(q0) * (K >> 3)) + t;
  const uint2* w1 = reinterpret_cast<const uint2*>(static_cast<const uint32_t*>(sg.w) + size_t(q1) * (K >> 3)) + t;
  const __half *s0 = sg.s + size_t(q0) * G, *s1 = sg.s + size_t(q1) * G;
  const __half *b0 = sg.b + size_t(q0) * G, *b1 = sg.b + size_t(q1) * G;
  const bf16* xr[NT];
  bool xok[NT];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int m = g + 8 * nt;
    xok[nt] = m < M;
    const int xrow = xok[nt] ? (EXPERT ? rows[m] / x_div : m) : 0;
    xr[nt] = sg.x + size_t(xrow) * sg.x_stride + 16 * t;
  }
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[nt][i] = 0.f;
  constexpr uint32_t ONES = 0x3F803F80u;
#ifndef PH_MMA_NBG
#define PH_MMA_NBG 4
#endif
  constexpr int NBG = PH_MMA_NBG;  // groups per warp whose weights are all in flight before any math
#pragma unroll 1
  for (int j0 = warp; j0 < G; j0 += 4 * NBG) {
    uint2 pwa[NBG], pwb[NBG];
    __half psa[NBG], psb[NBG], pba[NBG], pbb[NBG];
#pragma unroll
    for (int u = 0; u < NBG; u++) {
      const int j = j0 + 4 * u;
      const bool ok = j < G;
      pwa[u] = ok ? __ldg(w0 + 4 * j) : make_uint2(0, 0);
      pwb[u] = ok ? __ldg(w1 + 4 * j) : make_uint2(0, 0);
      psa[u] = ok ? __ldg(s0 + j) : __half();
      psb[u] = ok ? __ldg(s1 + j) : __half();
      pba[u] = ok ? __ldg(b0 + j) : __half();
      pbb[u] = ok ? __ldg(b1 + j) : __half();
    }
#pragma unroll
  for (int u = 0; u < NBG; u++) {
    const int j = j0 + 4 * u;
    if (j >= G) break;
    const uint2 wa = pwa[u], wb = pwb[u];
    const float sa = __half2float(psa[u]), sb = __half2float(psb[u]);
    const float ba = __half2float(pba[u]), bb = __half2float(pbb[u]);
    uint32_t bx[NT][8];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      if (xok[nt]) {
        const uint4 X0 = __ldg(reinterpret_cast<const uint4*>(xr[nt] + 64 * j));
        const uint4 X1 = __ldg(reinterpret_cast<const uint4*>(xr[nt] + 64 * j + 8));
        // X0 = x[k0 + 0..7], X1 = x[k0 + 8..15]; b0(s) = (x[s], x[s+4]), b1(s) = (x[8+s], x[12+s])
        const uint32_t xa[4] = {X0.x, X0.y, X0.z, X0.w}, xb[4] = {X1.x, X1.y, X1.z, X1.w};
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const uint32_t lo0 = xa[s >> 1], hi0 = xa[2 + (s >> 1)];
          const uint32_t lo1 = xb[s >> 1], hi1 = xb[2 + (s >> 1)];
          const uint32_t sel = (s & 1) ? 0x7632u : 0x5410u;  // pick the low or high bf16 of each word
          bx[nt][2 * s] = __byte_perm(lo0, hi0, sel);
          bx[nt][2 * s + 1] = __byte_perm(lo1, hi1, sel);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) bx[nt][i] = 0u;
      }
    }
    float d[NT][4], e[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int i = 0; i < 4; i++) d[nt][i] = e[nt][i] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint32_t a0 = nib_pair_bf16(wa.x, s), a1 = nib_pair_bf16(wb.x, s);
      const uint32_t a2 = nib_pair_bf16(wa.y, s), a3 = nib_pair_bf16(wb.y, s);
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        mma16816(d[nt], a0, a1, a2, a3, bx[nt][2 * s], bx[nt][2 * s + 1]);
        mma16816(e[nt], ONES, ONES, ONES, ONES, bx[nt][2 * s], bx[nt][2 * s + 1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      acc[nt][0] = __fmaf_rn(ba, e[nt][0], __fmaf_rn(sa, d[nt][0], acc[nt][0]));
      acc[nt][1] = __fmaf_rn(ba, e[nt][1], __fmaf_rn(sa, d[nt][1], acc[nt][1]));
      acc[nt][2] = __fmaf_rn(bb, e[nt][2], __fmaf_rn(sb, d[nt][2], acc[nt][2]));
      acc[nt][3] = __fmaf_rn(bb, e[nt][3], __fmaf_rn(sb, d[nt][3], acc[nt][3]));
    }
  }
  }
  __shared__ float red[4][32][NT * 4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][nt * 4 + i] = acc[nt][i];
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float v0 = ((red[0][lane][nt * 4 + i] + red[1][lane][nt * 4 + i]) + red[2][lane][nt * 4 + i]) +
                       red[3][lane][nt * 4 + i];
      const int n = (i < 2) ? r0 : r1;      // weight row
      const int m = 8 * nt + 2 * t + (i & 1);  // x row (mma column)
      if (n >= N || m >= M) continue;
      const int orow = EXPERT ? rows[m] : m;
      float v = v0;
      if (sg.softcap) {
        v = softcap * tanhf(v / softcap);
        if (n >= vocab) v = -INFINITY;
      }
      if (sg.out_f32)
        static_cast<float*>(sg.out)[size_t(orow) * sg.out_stride + n] = v;
      else
        static_cast<bf16*>(sg.out)[size_t(orow) * sg.out_stride + n] = f2bf(v);
    }
  }
}

// bf16-weight version of the tensor-core GEMV (controllers, router, sink, dynamic-conv taps): same tile shape, k
// permutation and fixed cross-warp reduction; weights feed A directly and accumulate straight into the mma C.
__device__ __forceinline__ void frag16(const uint4& X0, const uint4& X1, uint32_t* f) {
  // 16 consecutive bf16 (X0 = 0..7, X1 = 8..15) -> f[2s] = (v[s], v[s+4]), f[2s+1] = (v[8+s], v[12+s])
  const uint32_t xa[4] = {X0.x, X0.y, X0.z, X0.w}, xb[4] = {X1.x, X1.y, X1.z, X1.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t sel = (s & 1) ? 0x7632u : 0x5410u;
    f[2 * s] = __byte_perm(xa[s >> 1], xa[2 + (s >> 1)], sel);
    f[2 * s + 1] = __byte_perm(xb[s >> 1], xb[2 + (s >> 1)], sel);
  }
}

template <int NT>
__device__ __forceinline__ void gemv_mma_bf16_tile(const GemvSeg& sg, int tile, int M) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int K = sg.K, G = K >> 6, N = sg.N;
  const int r0 = tile * 16 + g, r1 = r0 + 8;
  const bf16* wa = static_cast<const bf16*>(sg.w) + size_t(min(r0, N - 1)) * K + 16 * t;
  const bf16* wb = static_cast<const bf16*>(sg.w) + size_t(min(r1, N - 1)) * K + 16 * t;
  const bf16* xr[NT];
  bool xok[NT];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int m = g + 8 * nt;
    xok[nt] = m < M;
    xr[nt] = sg.x + size_t(xok[nt] ? m : 0) * sg.x_stride + 16 * t;
  }
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[nt][i] = 0.f;
#pragma unroll 2
  for (int j = warp; j < G; j += 4) {
    uint32_t fa[8], fb[8];
    frag16(__ldg(reinterpret_cast<const uint4*>(wa + 64 * j)), __ldg(reinterpret_cast<const uint4*>(wa + 64 * j + 8)), fa);
    frag16(__ldg(reinterpret_cast<const uint4*>(wb + 64 * j)), __ldg(reinterpret_cast<const uint4*>(wb + 64 * j + 8)), fb);
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      uint32_t bx[8];
      if (xok[nt]) {
        frag16(__ldg(reinterpret_cast<const uint4*>(xr[nt] + 64 * j)),
               __ldg(reinterpret_cast<const uint4*>(xr[nt] + 64 * j + 8)), bx);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) bx[i] = 0u;
      }
#pragma unroll
      for (int s = 0; s < 4; s++) mma16816(acc[nt], fa[2 * s], fb[2 * s], fa[2 * s + 1], fb[2 * s + 1], bx[2 * s], bx[2 * s + 1]);
    }
  }
  __shared__ float red[4][32][NT * 4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][nt * 4 + i] = acc[nt][i];
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float v = ((red[0][lane][nt * 4 + i] + red[1][lane][nt * 4 + i]) + red[2][lane][nt * 4 + i]) +
                      red[3][lane][nt * 4 + i];
      const int n = (i < 2) ? r0 : r1;
      const int m = 8 * nt + 2 * t + (i & 1);
      if (n >= N || m >= M) continue;
      if (sg.out_f32)
        static_cast<float*>(sg.out)[size_t(m) * sg.out_stride + n] = v;
      else
        static_cast<bf16*>(sg.out)[size_t(m) * sg.out_stride + n] = f2bf(v);
    }
  }
}

template <int RR, int MAXM, bool Q4>
__device__ __forceinline__ void gemv_dispatch(const GemvSeg& sg, int tile, int M, float softcap, int vocab) {
  switch (sg.lpr) {
    case 4: gemv_tile<4, RR, MAXM, Q4, false>(sg, tile, M, nullptr, 1, softcap, vocab); break;
    case 8: gemv_tile<8, RR, MAXM, Q4, false>(sg, tile, M, nullptr, 1, softcap, vocab); break;
    case 16: gemv_tile<16, RR, MAXM, Q4, false>(sg, tile, M, nullptr, 1, softcap, vocab); break;
    case 32: gemv_tile<32, RR, MAXM, Q4, false>(sg, tile, M, nullptr, 1, softcap, vocab); break;
    default: gemv_tile<128, 1, MAXM, Q4, false>(sg, tile, M, nullptr, 1, softcap, vocab); break;  // one row per block
  }
}

// blockIdx.y = chunk of MAXM x rows (prefill-sized bf16 projections run as row-chunked GEMVs)
template <int RR, int MAXM>
__global__ void __launch_bounds__(128) gemv_dense_kernel(GemvBatch b, int M, float softcap, int vocab, int bf16_mma) {
  int tile = blockIdx.x;
  int si = 0;
#pragma unroll 1
  for (int i = 1; i < b.nseg; i++)
    if (tile >= b.seg[i].tile0) si = i;
  GemvSeg sg = b.seg[si];
  tile -= sg.tile0;
  const int r0 = blockIdx.y * MAXM;
  const int Mloc = min(MAXM, M - r0);
  sg.x += size_t(r0) * sg.x_stride;
  sg.out = sg.out_f32 ? static_cast<void*>(static_cast<float*>(sg.out) + size_t(r0) * sg.out_stride)
                      : static_cast<void*>(static_cast<bf16*>(sg.out) + size_t(r0) * sg.out_stride);
  if (sg.q4) gemv_mma_tile<(MAXM > 8 ? 2 : 1), false>(sg, tile, Mloc, nullptr, 1, softcap, vocab);
  else if (bf16_mma) gemv_mma_bf16_tile<(MAXM > 8 ? 2 : 1)>(sg, tile, Mloc);
  else gemv_dispatch<RR, MAXM, false>(sg, tile, Mloc, softcap, vocab);
}

// Rows per thread: decode (M = 1) wants many independent weight loads per x load; verify (M <= 16) is register-bound.
#ifndef PH_RR_STEP
#define PH_RR_STEP 1
#endif
constexpr int RR_STEP = PH_RR_STEP, RR_VERIFY = 2;

// Lanes per row from the weight shape only (never from M, so decode and verify stay bitwise identical): a warp reads
// 512 contiguous bytes of one row per load (DRAM-friendly); a whole block per row when every thread gets >= 2 items;
// never more lanes than the row has 16-byte items.
static int lpr_target(int) { return 128; }
static int lpr_cap(int lpr, int items) {
  if (lpr == 128 && items < 256) lpr = 32;
  while (lpr > 4 && lpr > items) lpr >>= 1;
  return lpr;
}
static int rows_per_tile(int lpr, int rr) { return lpr == 128 ? 1 : 4 * (32 / lpr) * rr; }
static int plan_batch(GemvBatch& b, int rr, bool bf16_mma) {
  int totalN = 0;
  for (int i = 0; i < b.nseg; i++) totalN += b.seg[i].N;
  const int tgt = lpr_target(totalN);
  b.ntiles = 0;
  for (int i = 0; i < b.nseg; i++) {
    GemvSeg& s = b.seg[i];
    s.lpr = lpr_cap(tgt, s.q4 ? s.K / 32 : s.K / 8);
    s.tile0 = b.ntiles;
    const int rpt = (s.q4 || bf16_mma) ? 16 : rows_per_tile(s.lpr, rr);  // tensor-core tiles of 16 rows
    b.ntiles += (s.N + rpt - 1) / rpt;
  }
  return b.ntiles;
}

void gemv_add(GemvBatch& b, const Q4Mat& w, const bf16* x, int x_stride, void* out, int out_stride, int out_f32) {
  PH_CHECK(b.nseg < MAX_SEGS, "too many gemv segments");
  PH_CHECK(w.K % 64 == 0, "Q4 K %d", w.K);
  GemvSeg& s = b.seg[b.nseg++];
  s = GemvSeg();
  s.w = w.w; s.s = w.s; s.b = w.b; s.N = w.N; s.K = w.K; s.q4 = 1;
  s.x = x; s.x_stride = x_stride; s.out = out; s.out_stride = out_stride; s.out_f32 = out_f32;
}

void gemv_add_bf16(GemvBatch& b, const bf16* w, int N, int K, const bf16* x, int x_stride, void* out, int out_stride,
                   int out_f32) {
  PH_CHECK(b.nseg < MAX_SEGS, "too many gemv segments");
  PH_CHECK(K % 8 == 0, "bf16 K %d", K);
  GemvSeg& s = b.seg[b.nseg++];
  s = GemvSeg();
  s.w = w; s.N = N; s.K = K; s.q4 = 0;
  s.x = x; s.x_stride = x_stride; s.out = out; s.out_stride = out_stride; s.out_f32 = out_f32;
}

void gemv_launch(const GemvBatch& b0, int M, float softcap, int vocab, cudaStream_t st) {
  PH_CHECK(M >= 1, "gemv M=%d", M);
  if (b0.nseg == 0) return;
  GemvBatch b = b0;
  // bf16 weights: FMA lanes for decode / verify (many small blocks, latency-bound); tensor-core tiles for prefill
  // row chunks. Both decode (M = 1) and verify (M <= 16) take the same path, so they stay bitwise identical.
  int bf16_mma = 1;
  for (int i = 0; i < b.nseg; i++)
    if (!b.seg[i].q4 && b.seg[i].K % 64) bf16_mma = 0;
  if (M <= 16) bf16_mma = 0;
  if (M == 1) {
    int nt = plan_batch(b, RR_STEP, false);
    gemv_dense_kernel<RR_STEP, 1><<<nt, 128, 0, st>>>(b, M, softcap, vocab, 0);
  } else {
    int nt = plan_batch(b, RR_VERIFY, bf16_mma);
    gemv_dense_kernel<RR_VERIFY, 16><<<dim3(nt, (M + 15) / 16), 128, 0, st>>>(b, M, softcap, vocab, bf16_mma);
  }
  CUDA_CHECK(cudaGetLastError());
}

constexpr int EXPERT_LPR = 32;
template <int RR, int MAXM>
__global__ void __launch_bounds__(128) gemv_expert_kernel(GemvSeg sg, Q4Mat w, int x_div, const int* plan) {
  const int u = blockIdx.y;
  const int n_active = plan[0];
  if (u >= n_active) return;
  const int e = plan[1 + u];
  const int cnt = plan[1 + PLAN_SLOTS + u];
  const int* rows = plan + 1 + 2 * PLAN_SLOTS + u * PLAN_ROWS;
  GemvSeg s2 = sg;
  s2.w = w.w + size_t(e) * w.w_estride;
  s2.s = w.s + size_t(e) * w.s_estride;
  s2.b = w.b + size_t(e) * w.s_estride;
  gemv_mma_tile<(MAXM > 8 ? 2 : 1), true>(s2, blockIdx.x, cnt, rows, x_div, 0.f, 0);
}

void expert_gemv(const Q4Mat& w, const bf16* x, int x_stride, int x_div, const int* plan, int max_slots, int maxm,
                 bf16* out, int out_stride, cudaStream_t st) {
  GemvSeg s;
  s.N = w.N; s.K = w.K; s.q4 = 1; s.x = x; s.x_stride = x_stride; s.out = out; s.out_stride = out_stride;
  s.lpr = EXPERT_LPR;
  PH_CHECK(w.K / 32 >= EXPERT_LPR, "expert K %d", w.K);
  dim3 grid((w.N + 15) / 16, max_slots);
  if (maxm == 1)
    gemv_expert_kernel<RR_STEP, 1><<<grid, 128, 0, st>>>(s, w, x_div, plan);
  else
    gemv_expert_kernel<RR_VERIFY, 16><<<grid, 128, 0, st>>>(s, w, x_div, plan);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ prefill GEMM (tensor cores)
constexpr int GBM = 64, GBN = 64, GBK = 64;

__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* p) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// swizzled 64x64 bf16 tile: row r, 16B chunk ch -> element offset
__device__ __forceinline__ int swz(int r, int ch) { return r * 64 + ((ch ^ (r & 7)) << 3); }

__device__ __forceinline__ uint32_t byte_to_bf16x2(uint32_t byte) {
  uint32_t v = (byte & 0xFu) | ((byte & 0xF0u) << 12) | 0x43004300u;
  __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&v);
  h = __hsub2(h, __floats2bfloat162_rn(128.f, 128.f));
  return *reinterpret_cast<uint32_t*>(&h);
}

struct GemmSmemQ4 {
  bf16 x[2][GBM * GBK];
  uint32_t wq[2][GBN * 8];
  float sc[2][GBN];
  float bi[2][GBN];
  float xs[GBM];
};
struct GemmSmemBF {
  bf16 x[2][GBM * GBK];
  bf16 w[2][GBN * GBK];
};

// rows: x row index per tile row (gather), orow: output row; cnt rows valid.
template <bool Q4>
__device__ __forceinline__ void gemm_tile(const void* wbase, const __half* sbase, const __half* bbase, int N, int K,
                                          const bf16* x, int x_stride, const int* xrows, const int* orows, int cnt,
                                          int n0, void* out, int out_stride, int out_f32, char* smem_raw) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;  // warp tile: rows wm*32.., cols wn*32..
  const int G = K / GBK;
  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;

  auto load_stage = [&](int stage, int g) {
    if (Q4) {
      GemmSmemQ4* sm = reinterpret_cast<GemmSmemQ4*>(smem_raw);
      // x: 64 rows x 8 chunks
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 128;
        int r = idx >> 3, ch = idx & 7;
        bool ok = r < cnt;
        const bf16* src = x + size_t(ok ? xrows[r] : 0) * x_stride + g * GBK + ch * 8;
        cp_async16(&sm->x[stage][swz(r, ch)], src, ok);
      }
      // weights: 64 rows x 32 bytes = 2 chunks/row
      {
        int r = tid >> 1, h = tid & 1;
        int n = n0 + r;
        bool ok = n < N;
        const uint32_t* src = static_cast<const uint32_t*>(wbase) + size_t(ok ? n : 0) * (K >> 3) + g * 8 + h * 4;
        cp_async16(&sm->wq[stage][r * 8 + h * 4], src, ok);
      }
    } else {
      GemmSmemBF* sm = reinterpret_cast<GemmSmemBF*>(smem_raw);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 128;
        int r = idx >> 3, ch = idx & 7;
        bool ok = r < cnt;
        const bf16* src = x + size_t(ok ? xrows[r] : 0) * x_stride + g * GBK + ch * 8;
        cp_async16(&sm->x[stage][swz(r, ch)], src, ok);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 128;
        int r = idx >> 3, ch = idx & 7;
        int n = n0 + r;
        bool ok = n < N;
        const bf16* src = static_cast<const bf16*>(wbase) + size_t(ok ? n : 0) * K + g * GBK + ch * 8;
        cp_async16(&sm->w[stage][swz(r, ch)], src, ok);
      }
    }
    cp_async_commit();
  };
  auto load_scales = [&](int stage, int g) {
    if (Q4) {
      GemmSmemQ4* sm = reinterpret_cast<GemmSmemQ4*>(smem_raw);
      if (tid < 64) {
        int n = n0 + tid;
        sm->sc[stage][tid] = n < N ? __half2float(sbase[size_t(n) * (K >> 6) + g]) : 0.f;
      } else {
        int r = tid - 64, n = n0 + r;
        sm->bi[stage][r] = n < N ? __half2float(bbase[size_t(n) * (K >> 6) + g]) : 0.f;
      }
    }
  };

  load_stage(0, 0);
  load_scales(0, 0);
  for (int g = 0; g < G; g++) {
    int st = g & 1;
    if (g + 1 < G) {
      load_stage(st ^ 1, g + 1);
      load_scales(st ^ 1, g + 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    if (Q4) {
      GemmSmemQ4* sm = reinterpret_cast<GemmSmemQ4*>(smem_raw);
      // per-row sum of the x group
      {
        int r = tid >> 1, h = tid & 1;
        float s = 0.f;
#pragma unroll
        for (int ch = 0; ch < 4; ch++) {
          const uint4 v = *reinterpret_cast<const uint4*>(&sm->x[st][swz(r, h * 4 + ch)]);
          const uint32_t* vw = &v.x;
#pragma unroll
          for (int e = 0; e < 4; e++) s += bfbits_lo(vw[e]) + bfbits_hi(vw[e]);
        }
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (h == 0) sm->xs[r] = s;
      }
      __syncthreads();
      float d[2][4][4];
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int q = 0; q < 4; q++) d[i][j][q] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        uint32_t a[2][4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
          int r = wm * 32 + i * 16 + (lane & 15);
          int ch = kk * 2 + (lane >> 4);
          ldmatrix_x4(a[i], &sm->x[st][swz(r, ch)]);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
          int nr = wn * 32 + j * 8 + (lane >> 2);
          int c = lane & 3;
          uint32_t w0 = sm->wq[st][nr * 8 + 2 * kk], w1 = sm->wq[st][nr * 8 + 2 * kk + 1];
          uint32_t bfr[2] = {byte_to_bf16x2((w0 >> (8 * c)) & 0xFF), byte_to_bf16x2((w1 >> (8 * c)) & 0xFF)};
#pragma unroll
          for (int i = 0; i < 2; i++) mma_bf16(d[i][j], a[i], bfr);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          int col = wn * 32 + j * 8 + (lane & 3) * 2;
          int row = wm * 32 + i * 16 + (lane >> 2);
          float s0 = sm->sc[st][col], s1 = sm->sc[st][col + 1];
          float b0 = sm->bi[st][col], b1 = sm->bi[st][col + 1];
          float x0 = sm->xs[row], x1 = sm->xs[row + 8];
          acc[i][j][0] += d[i][j][0] * s0 + x0 * b0;
          acc[i][j][1] += d[i][j][1] * s1 + x0 * b1;
          acc[i][j][2] += d[i][j][2] * s0 + x1 * b0;
          acc[i][j][3] += d[i][j][3] * s1 + x1 * b1;
        }
    } else {
      GemmSmemBF* sm = reinterpret_cast<GemmSmemBF*>(smem_raw);
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        uint32_t a[2][4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
          int r = wm * 32 + i * 16 + (lane & 15);
          int ch = kk * 2 + (lane >> 4);
          ldmatrix_x4(a[i], &sm->x[st][swz(r, ch)]);
        }
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          uint32_t bq[4];
          int r = wn * 32 + jj * 16 + (lane & 7) + ((lane >> 4) << 3);
          int ch = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bq, &sm->w[st][swz(r, ch)]);
#pragma unroll
          for (int i = 0; i < 2; i++) {
            mma_bf16(acc[i][jj * 2], a[i], bq);
            mma_bf16(acc[i][jj * 2 + 1], a[i], bq + 2);
          }
        }
      }
    }
    __syncthreads();
  }
  // epilogue
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int col = n0 + wn * 32 + j * 8 + (lane & 3) * 2;
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        int r = wm * 32 + i * 16 + (lane >> 2) + hh * 8;
        if (r >= cnt) continue;
        size_t base = size_t(orows[r]) * out_stride;
#pragma unroll
        for (int q = 0; q < 2; q++) {
          int n = col + q;
          if (n >= N) continue;
          float v = acc[i][j][hh * 2 + q];
          if (out_f32) static_cast<float*>(out)[base + n] = v;
          else static_cast<bf16*>(out)[base + n] = f2bf(v);
        }
      }
    }
}

template <bool Q4>
__global__ void __launch_bounds__(128) gemm_dense_kernel(const void* w, const __half* s, const __half* b, int N, int K,
                                                         const bf16* x, int x_stride, int M, void* out,
                                                         int out_stride, int out_f32) {
  extern __shared__ __align__(16) char smem[];
  __shared__ int rows[GBM];
  int m0 = blockIdx.y * GBM;
  if (threadIdx.x < GBM) rows[threadIdx.x] = m0 + threadIdx.x;
  __syncthreads();
  int cnt = min(GBM, M - m0);
  gemm_tile<Q4>(w, s, b, N, K, x, x_stride, rows, rows, cnt, blockIdx.x * GBN, out, out_stride, out_f32, smem);
}

void gemm_q4(const Q4Mat& w, const bf16* x, int x_stride, int M, void* out, int out_stride, int out_f32,
             cudaStream_t st) {
  dim3 grid((w.N + GBN - 1) / GBN, (M + GBM - 1) / GBM);
  size_t sm = sizeof(GemmSmemQ4);
  gemm_dense_kernel<true><<<grid, 128, sm, st>>>(w.w, w.s, w.b, w.N, w.K, x, x_stride, M, out, out_stride, out_f32);
  CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16(const bf16* w, int N, int K, const bf16* x, int x_stride, int M, void* out, int out_stride,
               int out_f32, cudaStream_t st) {
  PH_CHECK(K % 64 == 0, "gemm_bf16 K=%d", K);
  dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM);
  size_t sm = sizeof(GemmSmemBF);
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(gemm_dense_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm)));
    attr = true;
  }
  gemm_dense_kernel<false><<<grid, 128, sm, st>>>(w, nullptr, nullptr, N, K, x, x_stride, M, out, out_stride, out_f32);
  CUDA_CHECK(cudaGetLastError());
}

// prefill plan layout: [0] n_tiles, tile_e[max_tiles], tile_start[max_tiles], tile_cnt[max_tiles], srows[A]
__global__ void __launch_bounds__(128) gemm_expert_kernel(Q4Mat w, const bf16* x, int x_stride, int x_div,
                                                          const int* plan, int max_tiles, bf16* out, int out_stride) {
  extern __shared__ __align__(16) char smem[];
  __shared__ int xr[GBM], orw[GBM];
  int t = blockIdx.y;
  if (t >= plan[0]) return;
  int e = plan[1 + t], start = plan[1 + max_tiles + t], cnt = plan[1 + 2 * max_tiles + t];
  const int* srows = plan + 1 + 3 * max_tiles;
  if (threadIdx.x < GBM) {
    int a = threadIdx.x < cnt ? srows[start + threadIdx.x] : 0;
    xr[threadIdx.x] = a / x_div;
    orw[threadIdx.x] = a;
  }
  __syncthreads();
  gemm_tile<true>(w.w + size_t(e) * w.w_estride, w.s + size_t(e) * w.s_estride, w.b + size_t(e) * w.s_estride, w.N,
                  w.K, x, x_stride, xr, orw, cnt, blockIdx.x * GBN, out, out_stride, 0, smem);
}

void expert_gemm(const Q4Mat& w, const bf16* x, int x_stride, int x_div, const int* plan, int max_tiles, bf16* out,
                 int out_stride, cudaStream_t st) {
  dim3 grid((w.N + GBN - 1) / GBN, max_tiles);
  gemm_expert_kernel<<<grid, 128, sizeof(GemmSmemQ4), st>>>(w, x, x_stride, x_div, plan, max_tiles, out, out_stride);
  CUDA_CHECK(cudaGetLastError());
}

int plan_prefill_max_tiles(int A) { return (A + GBM - 1) / GBM + NE; }

// ---------------------------------------------------------------------------- batched prefill GEMM (Q4 segments)
__global__ void __launch_bounds__(128) gemm_batch_kernel(GemvBatch b, int M) {
  extern __shared__ __align__(16) char smem[];
  __shared__ int rows[GBM];
  int tile = blockIdx.x;
  int si = 0;
#pragma unroll 1
  for (int i = 1; i < b.nseg; i++)
    if (tile >= b.seg[i].tile0) si = i;
  const GemvSeg& sg = b.seg[si];
  tile -= sg.tile0;
  const int m0 = blockIdx.y * GBM;
  if (threadIdx.x < GBM) rows[threadIdx.x] = m0 + threadIdx.x;
  __syncthreads();
  const int cnt = min(GBM, M - m0);
  gemm_tile<true>(sg.w, sg.s, sg.b, sg.N, sg.K, sg.x, sg.x_stride, rows, rows, cnt, tile * GBN, sg.out, sg.out_stride,
                  sg.out_f32, smem);
}

// One launcher for every projection: <= 16 rows -> step GEMVs (row-invariant); more rows -> all Q4 segments in one
// tensor-core GEMM launch, bf16 segments (small controller / router / sink matrices) as row-chunked GEMVs.
void linear_launch(const GemvBatch& b0, int M, cudaStream_t st) {
  if (M <= 16) {
    gemv_launch(b0, M, 0.f, 0, st);
    return;
  }
  GemvBatch q, f;
  for (int i = 0; i < b0.nseg; i++) {
    const GemvSeg& s = b0.seg[i];
    PH_CHECK(!s.softcap, "softcap seg in prefill linear");
    if (s.q4) {
      GemvSeg& d = q.seg[q.nseg++];
      d = s;
      d.tile0 = q.ntiles;
      q.ntiles += (s.N + GBN - 1) / GBN;
    } else {
      f.seg[f.nseg++] = s;
    }
  }
  if (q.nseg) {
    gemm_batch_kernel<<<dim3(q.ntiles, (M + GBM - 1) / GBM), 128, sizeof(GemmSmemQ4), st>>>(q, M);
    CUDA_CHECK(cudaGetLastError());
  }
  if (f.nseg) gemv_launch(f, M, 0.f, 0, st);
}


}  // namespace ph
