// phonon_cuda: decoder row kernels (attention residual, controllers, q/k/v prep, attention, routing, MoE glue).
#include <cstdlib>

#include "dec_common.cuh"
#include "dec_kernels.hpp"

namespace ph {

constexpr int OFF_R = 3072, OFF_K = 6528, OFF_V = 7552;  // qkv row: q | r | gate | k | v
constexpr int RT = 768;           // threads for W-wide row kernels (24 warps: latency-bound single-row blocks)
constexpr int EPT = W_ / RT;      // 3 elements per thread (strided)
constexpr int PT = 256;           // threads for prep_kernel

// Deterministic block reduction of NV values at once (all threads receive results).
template <int NV>
__device__ __forceinline__ void block_sum_vec(float* v, float* sbuf /* NV * 8 */) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  constexpr int NW = RT / 32;
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] = warp_sum(v[i]);
  __syncthreads();
  if (lane == 0)
#pragma unroll
    for (int i = 0; i < NV; i++) sbuf[i * NW + w] = v[i];
  __syncthreads();
  // thread i sums value i over the warps in a fixed order, then everyone reads the NV totals
  float* tot = sbuf + NV * NW;
  if (threadIdx.x < NV) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < NW; j++) s += sbuf[threadIdx.x * NW + j];
    tot[threadIdx.x] = s;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] = tot[i];
  __syncthreads();
}

// Per-element activation fake-quant (same math as nvfp4_quantize_mantissa / mxfp8_quantize_dequant). Must be called
// by full warps: an NVFP4 16-block is a half warp, an MXFP8 32-group a warp (xor-shuffle sums = the pairwise tree).
__device__ __forceinline__ float nvfp4_elem(float x, float encoder, float decoder, float outer) {
  float bm = fabsf(x);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
  float best = 0.f, best_err = 0.f;
#pragma unroll
  for (int c = 0; c < 2; c++) {
    float inv_max = c == 0 ? (1.0f / 6.0f) : 0.25f;
    float sc = e4m3_round(fminf(bm * (encoder * inv_max), 448.f));
    float inverse = fminf(1.0f / (sc * decoder), FLT_MAX);
    float v = x * inverse;
    float mag = fabsf(v);
    // boundaries {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5}, grid {0, .5, 1, 1.5, 2, 3, 4, 6} (selects, no local arrays)
    int code = (0.25f < mag) + (0.75f < mag) + (1.25f < mag) + (1.75f < mag) + (2.5f < mag) + (3.5f < mag) + (5.0f < mag);
    int cc = code < 6 ? code : 6;
    float bc = cc <= 3 ? 0.25f + 0.5f * float(cc) : (cc == 4 ? 2.5f : (cc == 5 ? 3.5f : 5.0f));
    if (mag == bc && (code & 1)) code += 1;
    float r = code <= 4 ? 0.5f * float(code) : (code == 5 ? 3.f : (code == 6 ? 4.f : 6.f));
    if (signbit(v)) r = -r;
    float m = r * sc;
    float e = fabsf(m * outer - x);
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) e = e + __shfl_xor_sync(0xffffffffu, e, o);
    if (c == 0 || e < best_err) { best = m; best_err = e; }
  }
  return best;
}
__device__ __forceinline__ float mxfp8_elem(float x) {
  const float min_scale = 5.877471754111438e-39f;
  float amax = warp_max(fabsf(x));
  float raw = amax * (1.0f / 448.0f);
  int bits = __float_as_int(raw);
  int ex = ((bits + 0x007FFFFF) & 0x7F800000) >> 23;
  if (raw <= min_scale) ex = 0;
  ex = ex > 254 ? 254 : ex;
  float scale = fmaxf(__int_as_float(ex << 23), min_scale);
  float inverse = ex == 0 ? 1.7014118346046923e38f : 1.0f / scale;
  float v = fminf(fmaxf(x * inverse, -448.f), 448.f);
  return e4m3_round(v) * scale;
}

// Quantize one row held in smem (fp32) into xq (bf16) / xo. act: 0 nvfp4, 1 mxfp8, 2 none.
// One element per thread per round (n and blockDim multiples of 32).
__device__ void quant_row_smem(const float* row, int n, int act, bf16* xq, float* xo, float* sbuf) {
  if (act == 0) {
    float am = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) am = fmaxf(am, fabsf(row[i]));
    am = block_max(am, sbuf);
    const float encoder = fminf(1536.0f / am, FLT_MAX);
    const float decoder = 1.0f / encoder;
    const float outer = am * (1.0f / 1536.0f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xq[i] = f2bf(nvfp4_elem(row[i], encoder, decoder, outer));
    if (threadIdx.x == 0 && xo) *xo = outer;
  } else if (act == 1) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) xq[i] = f2bf(mxfp8_elem(row[i]));
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) xq[i] = f2bf(row[i]);
  }
}

// ---------------------------------------------------------------------------- split rows (decode / verify)
// For <= 16 rows a row is spread over SPLIT blocks of 256 threads (one element each); row-wide sums go through a
// global partial buffer and a per-row arrival counter. Totals are summed in block order, so every block (and every
// row count) sees the same bits. Only one stream ever runs these kernels, so the counters are not shared.
constexpr int SPLIT = W_ / 256;  // 9
constexpr int SPLIT_ROWS = 16;   // arn / ctrl rows (x up to 3 controllers)
constexpr int SPLIT_CROWS = 64;  // counter / partial slots
constexpr int SPLIT_NV = 40;
enum { CTR_ARN = 0, CTR_CTRL = 1, CTR_MID = 2, CTR_KINDS = 3 };
__device__ float g_split_part[CTR_KINDS][SPLIT_CROWS][3][SPLIT][SPLIT_NV];
__device__ unsigned g_split_ctr[CTR_KINDS][SPLIT_CROWS][32];  // one 128-byte line per counter

__device__ __forceinline__ void split_barrier(unsigned* ctr, int nblk) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned old = atomicAdd(ctr, 1u);
    const unsigned target = (old / nblk + 1) * nblk;
    while (int(*reinterpret_cast<volatile unsigned*>(ctr) - target) < 0) {
    }
    __threadfence();
  }
  __syncthreads();
}

// Row-wide sum (or max) of NV values per thread across the blockDim threads of each of nblk blocks.
template <int NV, bool MAX>
__device__ __forceinline__ void split_reduce(float* v, float* sbuf /* >= NV * nwarps + NV */, float* gp /* [nblk][SPLIT_NV] */,
                                             unsigned* ctr, int nblk) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] = MAX ? warp_max(v[i]) : warp_sum(v[i]);
  if (lane == 0)
#pragma unroll
    for (int i = 0; i < NV; i++) sbuf[i * nw + w] = v[i];
  __syncthreads();
  if (threadIdx.x < NV) {
    float s = MAX ? -INFINITY : 0.f;
    for (int j = 0; j < nw; j++) s = MAX ? fmaxf(s, sbuf[threadIdx.x * nw + j]) : s + sbuf[threadIdx.x * nw + j];
    gp[blockIdx.x * SPLIT_NV + threadIdx.x] = s;
  }
  split_barrier(ctr, nblk);
  float* tot = sbuf + NV * nw;
  if (threadIdx.x < NV) {
    float s = MAX ? -INFINITY : 0.f;
    for (int b = 0; b < nblk; b++) {
      const float pv = __ldcg(gp + b * SPLIT_NV + threadIdx.x);
      s = MAX ? fmaxf(s, pv) : s + pv;
    }
    tot[threadIdx.x] = s;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] = tot[i];
  __syncthreads();
}

// ============================================================================ attention residual (+ conv, norm, quant)
__global__ void __launch_bounds__(RT) arn_kernel(ArnArgs a) {
  const int t = blockIdx.x;
  __shared__ float sbuf[36 * (RT / 32) + 40];
  __shared__ float qrow[W_];
  float x[7][EPT];
  int ns = a.nsrc;
#pragma unroll
  for (int s = 0; s < 6; s++)
    if (s < ns)
#pragma unroll
      for (int i = 0; i < EPT; i++) x[s][i] = bf2f(a.src[s][size_t(t) * W_ + threadIdx.x + i * RT]);
  if (a.conv_mode) {
    // attn_c = bf16(((sum_tap win[t - (3 - tap)] * w4[tap]) + raw[t]) * 5^-0.5)
    float cv[EPT];
#pragma unroll
    for (int i = 0; i < EPT; i++) {
      int c = threadIdx.x + i * RT;
      float acc = 0.f;
      float cur = 0.f;
#pragma unroll
      for (int tap = 0; tap < 4; tap++) {
        int r = t - (3 - tap);
        float xv = r >= 0 ? bf2f(a.conv_raw[size_t(r) * W_ + c]) : bf2f(a.conv_tail[(3 + r) * W_ + c]);
        float term = xv * a.conv_w4[c * 4 + tap];
        acc = tap == 0 ? term : acc + term;
        if (tap == 3) cur = xv;
      }
      float y = round_bf((acc + cur) * 0.44721359549995793f);
      cv[i] = y;
      a.conv_out[size_t(t) * W_ + c] = f2bf(y);
      if (a.conv_win) {
        a.conv_win[size_t(3 + t) * W_ + c] = f2bf(cur);
        if (t == 0)
          for (int r = 0; r < 3; r++) a.conv_win[size_t(r) * W_ + c] = a.conv_tail[r * W_ + c];
      }
    }
    if (a.conv_mode == 1) {
#pragma unroll
      for (int i = 0; i < EPT; i++) x[ns - 1][i] = x[ns - 1][i] + cv[i];
    } else {
#pragma unroll
      for (int i = 0; i < EPT; i++) x[ns][i] = cv[i];
      ns += 1;
    }
  }
  float outv[4][EPT];
  if (a.plain) {
#pragma unroll
    for (int i = 0; i < EPT; i++) outv[0][i] = x[0][i];
  } else {
    // per-source sum of squares and per-(query, source) dots
    float red[7 + 4 * 7];
#pragma unroll
    for (int j = 0; j < 35; j++) red[j] = 0.f;
#pragma unroll
    for (int s = 0; s < 7; s++)
      if (s < ns)
#pragma unroll
        for (int i = 0; i < EPT; i++) red[s] += x[s][i] * x[s][i];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      if (q >= a.nq) break;
      for (int i = threadIdx.x; i < W_; i += RT) qrow[i] = a.q[size_t(q) * W_ + i];
      __syncthreads();
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns)
#pragma unroll
          for (int i = 0; i < EPT; i++) red[7 + q * 7 + s] += x[s][i] * qrow[threadIdx.x + i * RT];
      __syncthreads();
    }
    block_sum_vec<35>(red, sbuf);
    float rstd[7];
#pragma unroll
    for (int s = 0; s < 7; s++) rstd[s] = s < ns ? rsqrtf(red[s] / float(W_) + a.eps) : 0.f;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      if (q >= a.nq) break;
      float lg[7], mx = -INFINITY;
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns) {
          lg[s] = red[7 + q * 7 + s] * rstd[s];
          mx = fmaxf(mx, lg[s]);
        }
      float den = 0.f;
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns) {
          lg[s] = expf(lg[s] - mx);
          den += lg[s];
        }
      float p[7];
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns) p[s] = lg[s] / den * rstd[s];
#pragma unroll
      for (int i = 0; i < EPT; i++) {
        float o = 0.f;
#pragma unroll
        for (int s = 0; s < 7; s++)
          if (s < ns) o += p[s] * x[s][i];
        outv[q][i] = o;
      }
    }
  }
  const int nout = a.plain ? 1 : a.nq;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    if (q >= nout) break;
    const bf16* nw = a.norm[q];
    float y[EPT];
    if (nw) {
      float ss[1] = {0.f};
#pragma unroll
      for (int i = 0; i < EPT; i++) ss[0] += outv[q][i] * outv[q][i];
      block_sum_vec<1>(ss, sbuf);
      float r = rsqrtf(ss[0] / float(W_) + a.eps);
#pragma unroll
      for (int i = 0; i < EPT; i++) y[i] = round_bf(outv[q][i] * r * bf2f(nw[threadIdx.x + i * RT]));
    } else {
#pragma unroll
      for (int i = 0; i < EPT; i++) y[i] = round_bf(outv[q][i]);
    }
#pragma unroll
    for (int i = 0; i < EPT; i++) a.out[q][size_t(t) * W_ + threadIdx.x + i * RT] = f2bf(y[i]);
    if (q == 0 && a.quant >= 0) {
#pragma unroll
      for (int i = 0; i < EPT; i++) qrow[threadIdx.x + i * RT] = y[i];
      __syncthreads();
      quant_row_smem(qrow, W_, a.quant, a.xq + size_t(t) * W_, a.xo ? a.xo + t : nullptr, sbuf);
      __syncthreads();
    }
  }
}

// Same math as arn_kernel, one element per thread, row spread over SPLIT blocks (grid = (SPLIT, rows)).
__global__ void __launch_bounds__(256) arn_split_kernel(ArnArgs a) {
  const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  __shared__ float sbuf[36 * 8 + 40];
  unsigned* ctr = g_split_ctr[CTR_ARN][t];
  float x[7];
  int ns = a.nsrc;
#pragma unroll
  for (int s = 0; s < 6; s++)
    if (s < ns) x[s] = bf2f(a.src[s][size_t(t) * W_ + c]);
  if (a.conv_mode) {
    float acc = 0.f, cur = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; tap++) {
      int r = t - (3 - tap);
      float xv = r >= 0 ? bf2f(a.conv_raw[size_t(r) * W_ + c]) : bf2f(a.conv_tail[(3 + r) * W_ + c]);
      float term = xv * a.conv_w4[c * 4 + tap];
      acc = tap == 0 ? term : acc + term;
      if (tap == 3) cur = xv;
    }
    float y = round_bf((acc + cur) * 0.44721359549995793f);
    a.conv_out[size_t(t) * W_ + c] = f2bf(y);
    if (a.conv_win) {
      a.conv_win[size_t(3 + t) * W_ + c] = f2bf(cur);
      if (t == 0)
        for (int r = 0; r < 3; r++) a.conv_win[size_t(r) * W_ + c] = a.conv_tail[r * W_ + c];
    }
    if (a.conv_mode == 1) {
#pragma unroll
      for (int s = 0; s < 6; s++)
        if (s == ns - 1) x[s] = x[s] + y;
    } else {
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s == ns) x[s] = y;
      ns += 1;
    }
  }
  float outv[4] = {0.f, 0.f, 0.f, 0.f};
  if (a.plain) {
    outv[0] = x[0];
  } else {
    float red[35];
#pragma unroll
    for (int j = 0; j < 35; j++) red[j] = 0.f;
#pragma unroll
    for (int s = 0; s < 7; s++)
      if (s < ns) red[s] = x[s] * x[s];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      if (q >= a.nq) break;
      const float qv = a.q[size_t(q) * W_ + c];
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns) red[7 + q * 7 + s] = x[s] * qv;
    }
    split_reduce<35, false>(red, sbuf, &g_split_part[CTR_ARN][t][0][0][0], ctr, SPLIT);
    float rstd[7];
#pragma unroll
    for (int s = 0; s < 7; s++) rstd[s] = s < ns ? rsqrtf(red[s] / float(W_) + a.eps) : 0.f;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      if (q >= a.nq) break;
      float lg[7], mx = -INFINITY;
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns) {
          lg[s] = red[7 + q * 7 + s] * rstd[s];
          mx = fmaxf(mx, lg[s]);
        }
      float den = 0.f;
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns) {
          lg[s] = expf(lg[s] - mx);
          den += lg[s];
        }
      float o = 0.f;
#pragma unroll
      for (int s = 0; s < 7; s++)
        if (s < ns) o += (lg[s] / den * rstd[s]) * x[s];
      outv[q] = o;
    }
  }
  const int nout = a.plain ? 1 : a.nq;
  // all output norms share one row-wide reduction
  bool anynorm = false;
  float ss[4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const bool has = q < nout && a.norm[q] != nullptr;
    anynorm |= has;
    ss[q] = has ? outv[q] * outv[q] : 0.f;
  }
  if (anynorm) split_reduce<4, false>(ss, sbuf, &g_split_part[CTR_ARN][t][1][0][0], ctr, SPLIT);
  float y0 = 0.f;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    if (q >= nout) break;
    float y;
    if (a.norm[q]) y = round_bf(outv[q] * rsqrtf(ss[q] / float(W_) + a.eps) * bf2f(a.norm[q][c]));
    else y = round_bf(outv[q]);
    a.out[q][size_t(t) * W_ + c] = f2bf(y);
    if (q == 0) y0 = y;
  }
  if (a.quant == 0) {
    float am[1] = {fabsf(y0)};
    split_reduce<1, true>(am, sbuf, &g_split_part[CTR_ARN][t][2][0][0], ctr, SPLIT);
    const float encoder = fminf(1536.0f / am[0], FLT_MAX);
    const float decoder = 1.0f / encoder;
    const float outer = am[0] * (1.0f / 1536.0f);
    a.xq[size_t(t) * W_ + c] = f2bf(nvfp4_elem(y0, encoder, decoder, outer));
    if (c == 0 && a.xo) a.xo[t] = outer;
  } else if (a.quant == 1) {
    a.xq[size_t(t) * W_ + c] = f2bf(mxfp8_elem(y0));
  } else if (a.quant == 2) {
    a.xq[size_t(t) * W_ + c] = f2bf(y0);
  }
}

void arn_launch(const ArnArgs& a, int rows, cudaStream_t st) {
  PH_CHECK(a.nsrc + (a.conv_mode == 2) <= 7 && a.nq <= 4, "arn sizes");
  static const bool no_split = getenv("PH_NO_SPLIT") != nullptr;  // debug: force the single-block kernel
  if (rows <= SPLIT_ROWS && !no_split)
    arn_split_kernel<<<dim3(SPLIT, rows), 256, 0, st>>>(a);
  else
    arn_kernel<<<rows, RT, 0, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ loop controllers
__global__ void __launch_bounds__(RT) ctrl_pre_kernel(CtrlArgs a) {
  const int t = blockIdx.x, j = blockIdx.y;
  __shared__ float sbuf[16 * 8];
  float d[EPT], m[EPT], ss[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < EPT; i++) {
    int c = threadIdx.x + i * RT;
    d[i] = bf2f(a.dest[j][size_t(t) * W_ + c]);
    m[i] = bf2f(a.msg[j][size_t(t) * W_ + c]);
    ss[0] += d[i] * d[i];
    ss[1] += m[i] * m[i];
  }
  block_sum_vec<2>(ss, sbuf);
  float r0 = rsqrtf(ss[0] / float(W_) + 1e-6f), r1 = rsqrtf(ss[1] / float(W_) + 1e-6f);
  bf16* o = a.normed[j] + size_t(t) * 2 * W_;
#pragma unroll
  for (int i = 0; i < EPT; i++) {
    int c = threadIdx.x + i * RT;
    o[c] = f2bf(d[i] * r0);
    o[W_ + c] = f2bf(m[i] * r1);
  }
}

__global__ void __launch_bounds__(RT) ctrl_post_kernel(CtrlArgs a) {
  const int t = blockIdx.x, j = blockIdx.y;
  __shared__ float sbuf[16 * 8];
  __shared__ float qrow[W_];
  float mx[EPT], ss[1] = {0.f};
  const bf16* g = a.g[j] + size_t(t) * 2 * W_;
#pragma unroll
  for (int i = 0; i < EPT; i++) {
    int c = threadIdx.x + i * RT;
    float gain = bf2f(g[c]), forget = bf2f(g[W_ + c]);
    float d = bf2f(a.dest[j][size_t(t) * W_ + c]), m = bf2f(a.msg[j][size_t(t) * W_ + c]);
    mx[i] = (1.0f - tanhf(forget)) * d + tanhf(gain) * m;
    ss[0] += mx[i] * mx[i];
  }
  block_sum_vec<1>(ss, sbuf);
  float r = rsqrtf(ss[0] / float(W_) + 1e-6f);
  float y[EPT];
#pragma unroll
  for (int i = 0; i < EPT; i++) {
    int c = threadIdx.x + i * RT;
    y[i] = round_bf(mx[i] * r * bf2f(a.nw[j][c]));
    a.out[j][size_t(t) * W_ + c] = f2bf(y[i]);
  }
  if (a.quant >= 0) {
#pragma unroll
    for (int i = 0; i < EPT; i++) qrow[threadIdx.x + i * RT] = y[i];
    __syncthreads();
    quant_row_smem(qrow, W_, a.quant, a.xq + size_t(t) * W_, a.xo ? a.xo + t : nullptr, sbuf);
  }
}

// ctrl_post with the row spread over SPLIT blocks: grid (SPLIT, rows * n)
__global__ void __launch_bounds__(256) ctrl_post_split_kernel(CtrlArgs a) {
  const int t = blockIdx.y / a.n, j = blockIdx.y % a.n, c = blockIdx.x * 256 + threadIdx.x;
  __shared__ float sbuf[16 * 8];
  const int slot = blockIdx.y;
  unsigned* ctr = g_split_ctr[CTR_CTRL][slot];
  const bf16* g = a.g[j] + size_t(t) * 2 * W_;
  const float gain = bf2f(g[c]), forget = bf2f(g[W_ + c]);
  const float d = bf2f(a.dest[j][size_t(t) * W_ + c]), m = bf2f(a.msg[j][size_t(t) * W_ + c]);
  const float mx = (1.0f - tanhf(forget)) * d + tanhf(gain) * m;
  float ss[1] = {mx * mx};
  split_reduce<1, false>(ss, sbuf, &g_split_part[CTR_CTRL][slot][0][0][0], ctr, SPLIT);
  const float y = round_bf(mx * rsqrtf(ss[0] / float(W_) + 1e-6f) * bf2f(a.nw[j][c]));
  a.out[j][size_t(t) * W_ + c] = f2bf(y);
  if (a.quant == 0) {
    float am[1] = {fabsf(y)};
    split_reduce<1, true>(am, sbuf, &g_split_part[CTR_CTRL][slot][1][0][0], ctr, SPLIT);
    const float encoder = fminf(1536.0f / am[0], FLT_MAX);
    const float decoder = 1.0f / encoder;
    const float outer = am[0] * (1.0f / 1536.0f);
    a.xq[size_t(t) * W_ + c] = f2bf(nvfp4_elem(y, encoder, decoder, outer));
    if (c == 0 && a.xo) a.xo[t] = outer;
  } else if (a.quant == 1) {
    a.xq[size_t(t) * W_ + c] = f2bf(mxfp8_elem(y));
  } else if (a.quant == 2) {
    a.xq[size_t(t) * W_ + c] = f2bf(y);
  }
}

void ctrl_pre_launch(const CtrlArgs& a, int rows, cudaStream_t st) {
  ctrl_pre_kernel<<<dim3(rows, a.n), RT, 0, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}
void ctrl_post_launch(const CtrlArgs& a, int rows, cudaStream_t st) {
  if (rows * a.n <= SPLIT_CROWS && rows <= SPLIT_ROWS)
    ctrl_post_split_kernel<<<dim3(SPLIT, rows * a.n), 256, 0, st>>>(a);
  else
    ctrl_post_kernel<<<dim3(rows, a.n), RT, 0, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ q/k/v prep: conv, l2 clip, norms, cache write, rel
__global__ void __launch_bounds__(PT) prep_kernel(PrepArgs a) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float rsh[NH * DREL];
  const int pos = a.d_pos[0] + t;
  const float tau = 1.0f + a.alpha * logf(fmaxf(float(pos + 1) / a.n_floor, 1.0f));
  const bf16* row = a.qkv + size_t(t) * a.qkv_stride;
  const int part = blockIdx.y;  // 0: k/v, 1: q, 2..5: rel bias quarter
  // ---- k and v: conv over the window (tail rows for t - lag < 0), then clip / norm; 4 channels per thread
#pragma unroll
  for (int kv = 0; kv < 2; kv++) {
    if (part != 0) break;
    const int off = kv == 0 ? OFF_K : OFF_V;
    const bf16* tail = kv == 0 ? a.k_tail : a.v_tail;
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int c = tid * 4 + i;
      float xw[4];  // xw[lag]
#pragma unroll
      for (int lag = 0; lag < 4; lag++) {
        int r = t - lag;
        xw[lag] = r >= 0 ? bf2f(a.qkv[size_t(r) * a.qkv_stride + off + c]) : bf2f(tail[(3 + r) * 1024 + c]);
      }
      float acc = 0.f;
      if (a.local) {
        const float* w4 = kv == 0 ? a.k_w4 : a.v_w4;
#pragma unroll
        for (int tap = 0; tap < 4; tap++) {
          float term = xw[3 - tap] * w4[c * 4 + tap];
          acc = tap == 0 ? term : acc + term;
        }
        y[i] = round_bf((acc + xw[0]) * 0.44721359549995793f);
      } else {
        const bf16* sw = kv == 0 ? a.k_static : a.v_static;
        const bf16* dy = a.dyn + size_t(t) * 64 + kv * 32 + (c >> 7) * 4;
#pragma unroll
        for (int lag = 0; lag < 4; lag++) {
          float wgt = bf2f(sw[lag * 1024 + c]) + bf2f(dy[lag]);
          float term = xw[lag] * wgt;
          acc = lag == 0 ? term : acc + term;
        }
        y[i] = round_bf((acc + xw[0]) * 0.3333333333333333f);
      }
      bf16* win = kv == 0 ? a.k_win : a.v_win;
      if (win) {
        win[size_t(3 + t) * 1024 + c] = row[off + c];
        if (t == 0)
          for (int r = 0; r < 3; r++) win[r * 1024 + c] = tail[r * 1024 + c];
      }
    }
    // head = 128 channels = one warp (4 per lane)
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) ss += y[i] * y[i];
    ss = warp_sum(ss);
    bf16* cache = (kv == 0 ? a.kc : a.vc) + size_t(pos) * 1024;
    if (kv == 0) {
      float nrm = sqrtf(ss);
      float f = fminf(a.qk_thr / (nrm + 1e-6f), 1.0f);
#pragma unroll
      for (int i = 0; i < 4; i++) cache[tid * 4 + i] = f2bf(y[i] * f);
    } else {
      float r = rsqrtf(ss / 128.f + 1e-6f);
#pragma unroll
      for (int i = 0; i < 4; i++) cache[tid * 4 + i] = f2bf(y[i] * r);
    }
  }
  if (part == 0) return;
  // ---- q: 24 heads x 128, warp per head (3 rounds of 8 heads)
  for (int h = warp; h < NH && part == 1; h += 8) {
    float v[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int d = lane * 4 + i;
      v[i] = bf2f(row[h * HD + d]) * bf2f(a.q_scale[h * HD + d]);
      ss += v[i] * v[i];
    }
    ss = warp_sum(ss);
    float f = fminf(a.qk_thr / (sqrtf(ss) + 1e-6f), 1.0f);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float y = round_bf(v[i] * f) * tau;
      a.qp[size_t(t) * 3072 + h * HD + lane * 4 + i] = f2bf(y);
    }
  }
  if (part == 1) return;
  // ---- r: 24 heads x 16, 16 threads per head (half warp); every rel block recomputes it
  for (int idx = tid; idx < NH * DREL; idx += PT) {
    int h = idx >> 4, j = idx & 15;
    float v = bf2f(row[OFF_R + idx]) * bf2f(a.rel_scale[idx]);
    float ss = v * v;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float f = fminf(a.rel_thr / (sqrtf(ss) + 1e-6f), 1.0f);
    rsh[h * DREL + j] = round_bf(round_bf(v * f) * tau);
  }
  __syncthreads();
  // ---- rel bias: rel[h][dist] = bf16(sum_j r[h][j] * rel_proj[j][dist]); this block's quarter of the distances
  {
    const int dist = (part - 2) * PT + tid;
    float pj[DREL];
#pragma unroll
    for (int j = 0; j < DREL; j++) pj[j] = bf2f(a.rel_proj[j * EXT + dist]);
    bf16* o = a.relb + size_t(t) * NH * EXT + dist;
#pragma unroll 4
    for (int h = 0; h < NH; h++) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < DREL; j++) acc = __fmaf_rn(rsh[h * DREL + j], pj[j], acc);
      o[h * EXT] = f2bf(acc);
    }
  }
}

void prep_launch(const PrepArgs& a, int rows, cudaStream_t st) {
  prep_kernel<<<dim3(rows, 6), PT, 0, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ attention (step): split-K partials + combine
constexpr int ACH = 64;  // keys per chunk (fixed absolute boundaries -> row-invariant)

// block = (chunk of 64 keys, kv head, row); 192 threads: score phase thread = (head g, key j), PV phase thread =
// (head g, dim pair). Everything reduces in a fixed order, independent of how many rows the pass has.
__global__ void __launch_bounds__(192) attn_step_kernel(AttnArgs a, int nchunks) {
  const int c = blockIdx.x, n = blockIdx.y, t = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int pos = a.d_pos[0] + t;
  const int lo = a.local ? max(pos - a.window, 0) : 0;
  const int k0 = c * ACH;
  if (k0 > pos || k0 + ACH <= lo) return;  // never read by the combine
  __shared__ float qs[3][HD];
  __shared__ float ps[3][ACH];
  __shared__ float red[6];
  for (int i = tid; i < 3 * HD; i += 192) qs[i / HD][i % HD] = bf2f(a.qp[size_t(t) * 3072 + n * 3 * HD + i]);
  __syncthreads();
  const int g = tid >> 6, j = tid & 63;
  const int h = n * 3 + g;
  const int key = k0 + j;
  float sc = -INFINITY;
  if (key >= lo && key <= pos) {
    const uint4* kp = reinterpret_cast<const uint4*>(a.kc + (size_t(key) * NKV + n) * HD);
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int u = 0; u < 16; u++) {
      uint4 kv = __ldg(kp + u);
      const uint32_t* kw = &kv.x;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        d0 = __fmaf_rn(qs[g][u * 8 + 2 * e], bfbits_lo(kw[e]), d0);
        d1 = __fmaf_rn(qs[g][u * 8 + 2 * e + 1], bfbits_hi(kw[e]), d1);
      }
    }
    float v = (d0 + d1) * 0.08838834764831845f;  // 128^-0.5
    int dist = pos - key;
    if (dist < EXT) v += bf2f(a.relb[(size_t(t) * NH + h) * EXT + dist]);
    sc = v;
  }
  float m = warp_max(sc);
  if (lane == 0) red[warp] = m;
  __syncthreads();
  m = fmaxf(red[2 * g], red[2 * g + 1]);
  float p = sc == -INFINITY ? 0.f : expf(sc - m);
  ps[g][j] = p;
  float l = warp_sum(p);
  __syncthreads();
  if (lane == 0) red[warp] = l;
  __syncthreads();
  l = red[2 * g] + red[2 * g + 1];
  const int dp = tid & 63;
  float a0 = 0.f, a1 = 0.f;
  const int jmax = min(ACH, pos - k0 + 1);
  for (int jj = 0; jj < jmax; jj++) {
    float pj = ps[g][jj];
    uint32_t vv = *reinterpret_cast<const uint32_t*>(a.vc + (size_t(k0 + jj) * NKV + n) * HD + 2 * dp);
    a0 = __fmaf_rn(pj, bfbits_lo(vv), a0);
    a1 = __fmaf_rn(pj, bfbits_hi(vv), a1);
  }
  float* part = a.part + ((size_t(t) * NH + h) * nchunks + c) * (HD + 4);
  *reinterpret_cast<float2*>(part + 4 + 2 * dp) = make_float2(a0, a1);
  if (dp == 0) {
    part[0] = m;
    part[1] = l;
  }
}

__global__ void __launch_bounds__(128) attn_combine_kernel(AttnArgs a, int nchunks) {
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const int pos = a.d_pos[0] + t;
  const int lo = a.local ? max(pos - a.window, 0) : 0;
  const int c0 = lo / ACH, c1 = pos / ACH;
  const float* base = a.part + (size_t(t) * NH + h) * nchunks * (HD + 4);
  float m = -INFINITY;
  for (int c = c0; c <= c1; c++) m = fmaxf(m, base[c * (HD + 4)]);
  float l = 0.f, acc = 0.f;
  for (int c = c0; c <= c1; c++) {
    const float* p = base + c * (HD + 4);
    float f = expf(p[0] - m);
    l += p[1] * f;
    acc += p[4 + d] * f;
  }
  float lse = m + logf(l);
  float sk = bf2f(a.sink[size_t(t) * NH + h]);
  float fct = 1.0f / (1.0f + expf(sk - lse));
  float o = (acc / l) * fct;
  float g = bf2f(a.gate[size_t(t) * a.gate_stride + h * HD + d]);
  a.out[size_t(t) * 3072 + h * HD + d] = f2bf(o * sigmoidf_(g));
}

void attn_step_launch(const AttnArgs& a, int T, int nchunks, cudaStream_t st) {
  attn_step_kernel<<<dim3(nchunks, NKV, T), 192, 0, st>>>(a, nchunks);
  attn_combine_kernel<<<dim3(NH, T), 128, 0, st>>>(a, nchunks);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ attention (prefill): fp32 SIMT flash
constexpr int PQ = 16;   // query rows per block
constexpr int PK = 64;   // keys per tile
struct PrefSmem {
  float q[3 * PQ][HD];        // 24 KB
  bf16 kt[HD][PK];            // 16 KB (transposed)
  bf16 v[PK][HD];             // 16 KB
  float s[3 * PQ][PK];        // 12 KB
  float m[3 * PQ], l[3 * PQ], alpha[3 * PQ];
};
__global__ void __launch_bounds__(256) attn_prefill_kernel(AttnArgs a, int rows, int q_off) {
  extern __shared__ __align__(16) char smraw[];
  PrefSmem& sm = *reinterpret_cast<PrefSmem*>(smraw);
  const int tile = blockIdx.x, n = blockIdx.y, tid = threadIdx.x;
  const int t0 = tile * PQ;
  const int nrow = min(PQ, rows - t0);
  for (int i = tid; i < 3 * PQ * HD; i += 256) {
    int p = i / HD, d = i % HD;
    int g = p / PQ, r = p % PQ;
    float v = 0.f;
    if (r < nrow) v = bf2f(a.qp[size_t(t0 + r) * 3072 + (n * 3 + g) * HD + d]);
    sm.q[p][d] = v;
  }
  if (tid < 3 * PQ) {
    sm.m[tid] = -INFINITY;
    sm.l[tid] = 0.f;
  }
  const int qa0 = q_off + t0, qa1 = q_off + t0 + nrow - 1;
  const int klo = a.local ? max(qa0 - a.window, 0) : 0;
  const int kstart = (klo / PK) * PK;
  // PV accumulators: thread d = tid % 128 over pairs (tid/128)*24 .. +23
  const int dd = tid & 127, pg = tid >> 7;
  float acc[24];
#pragma unroll
  for (int i = 0; i < 24; i++) acc[i] = 0.f;
  const float sm_scale = 0.08838834764831845f;
  __syncthreads();
  for (int kb = kstart; kb <= qa1; kb += PK) {
    // load K (transposed) and V tiles
    for (int i = tid; i < PK * (HD / 8); i += 256) {
      int j = i / (HD / 8), ch = i % (HD / 8);
      int key = kb + j;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (key <= qa1) {
        kv = *reinterpret_cast<const uint4*>(a.kc + (size_t(key) * NKV + n) * HD + ch * 8);
        vv = *reinterpret_cast<const uint4*>(a.vc + (size_t(key) * NKV + n) * HD + ch * 8);
      }
      const bf16* kp = reinterpret_cast<const bf16*>(&kv);
#pragma unroll
      for (int e = 0; e < 8; e++) sm.kt[ch * 8 + e][j] = kp[e];
      *reinterpret_cast<uint4*>(&sm.v[j][ch * 8]) = vv;
    }
    __syncthreads();
    // scores: thread -> key j = tid % 64, pairs (tid / 64) * 12 .. +11
    {
      const int j = tid & 63, pbase = (tid >> 6) * 12;
      float sc[12];
#pragma unroll
      for (int i = 0; i < 12; i++) sc[i] = 0.f;
      for (int d = 0; d < HD; d++) {
        float kv = bf2f(sm.kt[d][j]);
#pragma unroll
        for (int i = 0; i < 12; i++) sc[i] = __fmaf_rn(sm.q[pbase + i][d], kv, sc[i]);
      }
      const int key = kb + j;
#pragma unroll
      for (int i = 0; i < 12; i++) {
        int p = pbase + i, g = p / PQ, r = p % PQ;
        int qa = q_off + t0 + r;
        int dist = qa - key;
        bool ok = r < nrow && dist >= 0 && (!a.local || dist <= a.window);
        float v = sc[i] * sm_scale;
        if (ok && dist < EXT) v += bf2f(a.relb[(size_t(t0 + r) * NH + n * 3 + g) * EXT + dist]);
        sm.s[p][j] = ok ? v : -INFINITY;
      }
    }
    __syncthreads();
    // online softmax per pair: warp w handles pairs w*6 .. w*6+5
    {
      const int w = tid >> 5, lane = tid & 31;
      for (int pp = 0; pp < 6; pp++) {
        int p = w * 6 + pp;
        float s0 = sm.s[p][lane], s1 = sm.s[p][lane + 32];
        float mx = warp_max(fmaxf(s0, s1));
        float mold = sm.m[p];
        float mnew = fmaxf(mold, mx);
        float e0 = 0.f, e1 = 0.f, al = 1.f;
        if (mnew != -INFINITY) {
          e0 = expf(s0 - mnew);
          e1 = expf(s1 - mnew);
          al = expf(mold - mnew);
        }
        float ls = warp_sum(e0 + e1);
        sm.s[p][lane] = e0;
        sm.s[p][lane + 32] = e1;
        if (lane == 0) {
          sm.l[p] = sm.l[p] * al + ls;
          sm.m[p] = mnew;
          sm.alpha[p] = al;
        }
      }
    }
    __syncthreads();
    {
#pragma unroll
      for (int i = 0; i < 24; i++) acc[i] *= sm.alpha[pg * 24 + i];
      for (int j = 0; j < PK; j++) {
        float vv = bf2f(sm.v[j][dd]);
#pragma unroll
        for (int i = 0; i < 24; i++) acc[i] = __fmaf_rn(sm.s[pg * 24 + i][j], vv, acc[i]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 24; i++) {
    int p = pg * 24 + i, g = p / PQ, r = p % PQ;
    if (r >= nrow) continue;
    int t = t0 + r, h = n * 3 + g;
    float lse = sm.m[p] + logf(sm.l[p]);
    float sk = bf2f(a.sink[size_t(t) * NH + h]);
    float fct = 1.0f / (1.0f + expf(sk - lse));
    float o = (acc[i] / sm.l[p]) * fct;
    float gt = bf2f(a.gate[size_t(t) * a.gate_stride + h * HD + dd]);
    a.out[size_t(t) * 3072 + h * HD + dd] = f2bf(o * sigmoidf_(gt));
  }
}

void attn_prefill_launch(const AttnArgs& a, int rows, int q_off, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(sizeof(PrefSmem))));
    attr = true;
  }
  attn_prefill_kernel<<<dim3((rows + PQ - 1) / PQ, NKV), 256, sizeof(PrefSmem), st>>>(a, rows, q_off);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ routing
// warp per row: sel = sigmoid(lg) + bias; k argmax passes (ties -> lowest id); w = softmax(logsigmoid(chosen)) * scale
__device__ void route_warp(const float* lg, const float* bias, int k, float scale, float* w, int* ids) {
  const int lane = threadIdx.x & 31;
  float l3[3], s3[3];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    int e = lane + 32 * i;
    l3[i] = e < NE ? lg[e] : 0.f;
    s3[i] = e < NE ? 1.0f / (1.0f + expf(-l3[i])) + bias[e] : -INFINITY;
  }
  float ch[MAX_TOPK];
  for (int j = 0; j < k; j++) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 3; i++) {
      int e = lane + 32 * i;
      if (s3[i] > bv || (s3[i] == bv && e < bi)) { bv = s3[i]; bi = e; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    float cl = __shfl_sync(0xffffffffu, l3[bi >> 5], bi & 31);
    // lane (bi & 31) owns expert bi in slot bi >> 5
    if ((bi & 31) == lane) s3[bi >> 5] = -INFINITY;
    ch[j] = cl;
    if (lane == 0) ids[j] = bi;
  }
  if (lane == 0) {
    float ls[MAX_TOPK], mx = -INFINITY;
    for (int j = 0; j < k; j++) {
      ls[j] = fminf(ch[j], 0.f) - logf(1.0f + expf(-fabsf(ch[j])));
      mx = fmaxf(mx, ls[j]);
    }
    float sum = 0.f;
    for (int j = 0; j < k; j++) {
      ls[j] = expf(ls[j] - mx);
      sum += ls[j];
    }
    for (int j = 0; j < k; j++) w[j] = ls[j] / sum * scale;
  }
}

__global__ void route_plan_step_kernel(const float* logits, const float* bias, int T, int k, float scale, float* w,
                                       int* ids, int* plan) {
  const int warp = threadIdx.x >> 5;
  if (warp < T) route_warp(logits + warp * NE, bias, k, scale, w + warp * k, ids + warp * k);
  __syncthreads();
  // plan built in shared memory (first-appearance slot order), then written out in parallel
  __shared__ int s_slot[NE], s_exp[MAX_STEP_ROWS * MAX_TOPK], s_cnt[MAX_STEP_ROWS * MAX_TOPK];
  __shared__ int s_rows[MAX_STEP_ROWS * MAX_TOPK][PLAN_ROWS];
  __shared__ int s_nact;
  for (int e = threadIdx.x; e < NE; e += blockDim.x) s_slot[e] = -1;
  __syncthreads();
  if (threadIdx.x == 0) {
    int nact = 0;
    for (int a = 0; a < T * k; a++) {
      const int e = ids[a];
      int u = s_slot[e];
      if (u < 0) {
        u = s_slot[e] = nact++;
        s_exp[u] = e;
        s_cnt[u] = 0;
      }
      s_rows[u][s_cnt[u]++] = a;
    }
    s_nact = nact;
  }
  __syncthreads();
  const int nact = s_nact;
  if (threadIdx.x == 0) plan[0] = nact;
  for (int u = threadIdx.x; u < nact; u += blockDim.x) {
    plan[1 + u] = s_exp[u];
    plan[1 + PLAN_SLOTS + u] = s_cnt[u];
  }
  for (int i = threadIdx.x; i < nact * PLAN_ROWS; i += blockDim.x) {
    const int u = i / PLAN_ROWS, r = i % PLAN_ROWS;
    if (r < s_cnt[u]) plan[1 + 2 * PLAN_SLOTS + u * PLAN_ROWS + r] = s_rows[u][r];
  }
}

void route_plan_step(const float* logits, const float* bias, int T, int k, float scale, float* w, int* ids, int* plan,
                     cudaStream_t st) {
  route_plan_step_kernel<<<1, 32 * T, 0, st>>>(logits, bias, T, k, scale, w, ids, plan);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void route_rows_kernel(const float* logits, const float* bias, int R, int k, float scale, float* w,
                                  int* ids) {
  int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= R) return;
  route_warp(logits + size_t(row) * NE, bias, k, scale, w + size_t(row) * k, ids + size_t(row) * k);
}

void route_rows(const float* logits, const float* bias, int R, int k, float scale, float* w, int* ids,
                cudaStream_t st) {
  route_rows_kernel<<<(R + 3) / 4, 128, 0, st>>>(logits, bias, R, k, scale, w, ids);
  CUDA_CHECK(cudaGetLastError());
}

// counting sort of assignments by expert -> 64-row tiles (single block; A <= max_rows * k)
__global__ void __launch_bounds__(1024) plan_prefill_kernel(const int* ids, int A, int* plan, int max_tiles) {
  __shared__ int cnt[NE], off[NE];
  int* te = plan + 1;
  int* ts = plan + 1 + max_tiles;
  int* tc = plan + 1 + 2 * max_tiles;
  int* srows = plan + 1 + 3 * max_tiles;
  if (threadIdx.x < NE) cnt[threadIdx.x] = 0;
  __syncthreads();
  for (int a = threadIdx.x; a < A; a += blockDim.x) atomicAdd(&cnt[ids[a]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int o = 0, nt = 0;
    for (int e = 0; e < NE; e++) {
      off[e] = o;
      for (int s = 0; s < cnt[e]; s += 64) {
        te[nt] = e;
        ts[nt] = o + s;
        tc[nt] = min(64, cnt[e] - s);
        nt++;
      }
      o += cnt[e];
    }
    plan[0] = nt;
  }
  __syncthreads();
  // stable placement: one warp per expert scans assignments in order
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int e = warp; e < NE; e += nw) {
    int base = off[e];
    for (int a0 = 0; a0 < A; a0 += 32) {
      int a = a0 + lane;
      bool hit = a < A && ids[a] == e;
      unsigned m = __ballot_sync(0xffffffffu, hit);
      if (hit) srows[base + __popc(m & ((1u << lane) - 1))] = a;
      base += __popc(m);
    }
  }
}

// prefill experts as step-style slots: counting sort by expert (stable), each expert's rows cut into slots of <= 16
__global__ void __launch_bounds__(1024) plan_prefill_slots_kernel(const int* ids, int A, int* plan) {
  __shared__ int cnt[NE], slot0[NE];
  if (threadIdx.x < NE) cnt[threadIdx.x] = 0;
  __syncthreads();
  for (int a = threadIdx.x; a < A; a += blockDim.x) atomicAdd(&cnt[ids[a]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int ns = 0;
    for (int e = 0; e < NE; e++) {
      slot0[e] = ns;
      for (int s = 0; s < cnt[e]; s += PLAN_ROWS) {
        plan[1 + ns] = e;
        plan[1 + PLAN_SLOTS + ns] = min(PLAN_ROWS, cnt[e] - s);
        ns++;
      }
    }
    plan[0] = ns;
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int e = warp; e < NE; e += nw) {
    int p = 0;
    for (int a0 = 0; a0 < A; a0 += 32) {
      const int a = a0 + lane;
      const bool hit = a < A && ids[a] == e;
      const unsigned m = __ballot_sync(0xffffffffu, hit);
      if (hit) {
        const int q = p + __popc(m & ((1u << lane) - 1));
        plan[1 + 2 * PLAN_SLOTS + (slot0[e] + q / PLAN_ROWS) * PLAN_ROWS + q % PLAN_ROWS] = a;
      }
      p += __popc(m);
    }
  }
}
void plan_prefill_slots(const int* ids, int A, int* plan, cudaStream_t st) {
  PH_CHECK(A <= PREFILL_SLOT_MAX_A, "slot plan A=%d", A);
  plan_prefill_slots_kernel<<<1, 1024, 0, st>>>(ids, A, plan);
  CUDA_CHECK(cudaGetLastError());
}

void plan_prefill(const int* ids, int A, int* plan, int max_tiles, cudaStream_t st) {
  plan_prefill_kernel<<<1, 1024, 0, st>>>(ids, A, plan, max_tiles);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ MoE glue
__global__ void __launch_bounds__(384) moe_mid_kernel(MidArgs a) {
  const int r = blockIdx.x;
  __shared__ float row[INTER];
  __shared__ float sbuf[32];
  const bf16* h = a.h + size_t(r) * 2 * INTER;
  float xo = a.xo ? a.xo[r / a.k] : 1.0f;
  float gam = a.gam[r];
  for (int i = threadIdx.x; i < INTER; i += blockDim.x) {
    __nv_bfloat162 gu = *reinterpret_cast<const __nv_bfloat162*>(h + 2 * i);
    float g = __low2float(gu), u = __high2float(gu);
    if (a.xo) { g = g * xo; u = u * xo; }
    float sig = 1.0f / (1.0f + expf(-g));
    if (a.gate_cap > 0) g = a.gate_cap * tanhf(g / a.gate_cap);
    if (a.up_cap > 0) u = a.up_cap * tanhf(u / a.up_cap);
    row[i] = g * sig * u * gam;
  }
  __syncthreads();
  quant_row_smem(row, INTER, a.act, a.aq + size_t(r) * INTER, a.ao ? a.ao + r : nullptr, sbuf);
}

// moe_mid with the 1152-wide row spread over SPLIT blocks of 128: grid (SPLIT, A)
__global__ void __launch_bounds__(128) moe_mid_split_kernel(MidArgs a) {
  const int r = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
  __shared__ float sbuf[16];
  unsigned* ctr = g_split_ctr[CTR_MID][r];
  const bf16* h = a.h + size_t(r) * 2 * INTER;
  const float xo = a.xo ? a.xo[r / a.k] : 1.0f;
  const float gam = a.gam[r];
  __nv_bfloat162 gu = *reinterpret_cast<const __nv_bfloat162*>(h + 2 * i);
  float g = __low2float(gu), u = __high2float(gu);
  if (a.xo) { g = g * xo; u = u * xo; }
  float sig = 1.0f / (1.0f + expf(-g));
  if (a.gate_cap > 0) g = a.gate_cap * tanhf(g / a.gate_cap);
  if (a.up_cap > 0) u = a.up_cap * tanhf(u / a.up_cap);
  const float v = g * sig * u * gam;
  if (a.act == 0) {
    float am[1] = {fabsf(v)};
    split_reduce<1, true>(am, sbuf, &g_split_part[CTR_MID][r][0][0][0], ctr, SPLIT);
    const float encoder = fminf(1536.0f / am[0], FLT_MAX);
    const float decoder = 1.0f / encoder;
    const float outer = am[0] * (1.0f / 1536.0f);
    a.aq[size_t(r) * INTER + i] = f2bf(nvfp4_elem(v, encoder, decoder, outer));
    if (i == 0 && a.ao) a.ao[r] = outer;
  } else if (a.act == 1) {
    a.aq[size_t(r) * INTER + i] = f2bf(mxfp8_elem(v));
  } else {
    a.aq[size_t(r) * INTER + i] = f2bf(v);
  }
}

void moe_mid_launch(const MidArgs& a, int A, cudaStream_t st) {
  static_assert(INTER == SPLIT * 128, "mid split");
  if (A <= SPLIT_CROWS)
    moe_mid_split_kernel<<<dim3(SPLIT, A), 128, 0, st>>>(a);
  else
    moe_mid_kernel<<<A, 384, 0, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ float mlp_raw_at(const PostArgs& a, int u, int c) {
  float s = 0.f;
  for (int r = 0; r < a.k; r++) {
    int idx = u * a.k + r;
    float v = bf2f(a.d[size_t(idx) * W_ + c]);
    if (a.ao) v = v * a.ao[idx];
    s += round_bf(v);
  }
  return round_bf(s);
}

__global__ void __launch_bounds__(256) moe_post_kernel(PostArgs a) {
  const int t = blockIdx.y;
  {
    const int c = blockIdx.x * 256 + threadIdx.x;
    float xw[4];  // xw[lag]
#pragma unroll
    for (int lag = 0; lag < 4; lag++) {
      int r = t - lag;
      xw[lag] = r >= 0 ? mlp_raw_at(a, r, c) : bf2f(a.tail[(3 + r) * W_ + c]);
    }
    float acc = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; tap++) {
      float term = xw[3 - tap] * a.w4[c * 4 + tap];
      acc = tap == 0 ? term : acc + term;
    }
    float mlp = round_bf((acc + xw[0]) * 0.44721359549995793f);
    float att = bf2f(a.attn_c[size_t(t) * W_ + c]);
    float o;
    if (a.boundary) o = att + mlp;
    else o = bf2f(a.partial[size_t(t) * W_ + c]) + att + mlp;
    a.out[size_t(t) * W_ + c] = f2bf(o);
    if (a.win) {
      a.win[size_t(3 + t) * W_ + c] = f2bf(xw[0]);
      if (t == 0)
        for (int r = 0; r < 3; r++) a.win[r * W_ + c] = a.tail[r * W_ + c];
    }
    if (a.raw_out) a.raw_out[size_t(t) * W_ + c] = f2bf(xw[0]);
  }
}

void moe_post_launch(const PostArgs& a, int rows, cudaStream_t st) {
  moe_post_kernel<<<dim3(SPLIT, rows), 256, 0, st>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ conv tails
__global__ void tail_update_kernel(bf16* tail, const bf16* raw, int raw_stride, int rows, int C) {
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C; c += gridDim.x * blockDim.x) {
    bf16 nv[3];
#pragma unroll
    for (int i = 0; i < 3; i++) {
      int idx = rows + i;  // window index in (tail ++ raw)
      nv[i] = idx < 3 ? tail[idx * C + c] : raw[size_t(idx - 3) * raw_stride + c];
    }
#pragma unroll
    for (int i = 0; i < 3; i++) tail[i * C + c] = nv[i];
  }
}
void tail_update(bf16* tail, const bf16* raw, int raw_stride, int rows, int C, cudaStream_t st) {
  tail_update_kernel<<<(C + 255) / 256, 256, 0, st>>>(tail, raw, raw_stride, rows, C);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void commit_kernel(CommitArgs a, int n_keep, const int* d_n) {
  const int v = blockIdx.x, kind = blockIdx.y;
  const int n = d_n ? *d_n : n_keep;
  const int C = a.C[kind];
  bf16* tail = a.tail[kind] + size_t(v) * 3 * C;
  const bf16* win = a.win[kind] + size_t(v) * a.winrows * C;
  for (int i = threadIdx.x; i < 3 * C; i += blockDim.x) tail[i] = win[size_t(n) * C + i];
}
void commit_launch(const CommitArgs& a, int n_keep, cudaStream_t st) {
  commit_kernel<<<dim3(a.visits, 4), 256, 0, st>>>(a, n_keep, nullptr);
  CUDA_CHECK(cudaGetLastError());
}
void commit_launch_dev(const CommitArgs& a, const int* d_n, cudaStream_t st) {
  commit_kernel<<<dim3(a.visits, 4), 256, 0, st>>>(a, 0, d_n);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================ embed / argmax
__global__ void __launch_bounds__(RT) embed_kernel(Q4Mat E, const bf16* norm_w, float eps, const int* ids, int a0,
                                                   int a1, const bf16* audio, bf16* out) {
  const int t = blockIdx.x;
  __shared__ float sbuf[32];
  if (t >= a0 && t < a1) {
    for (int c = threadIdx.x; c < W_; c += RT) out[size_t(t) * W_ + c] = audio[size_t(t - a0) * W_ + c];
    return;
  }
  int id = max(ids[t], 0);
  const uint32_t* wr = E.w + size_t(id) * (W_ / 8);
  float x[EPT], ss = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; i++) {
    int c = threadIdx.x + i * RT;
    uint32_t q = (wr[c >> 3] >> (4 * (c & 7))) & 15u;
    float s = __half2float(E.s[size_t(id) * (W_ / 64) + (c >> 6)]);
    float b = __half2float(E.b[size_t(id) * (W_ / 64) + (c >> 6)]);
    x[i] = float(q) * s + b;
    ss += x[i] * x[i];
  }
  ss = block_sum(ss, sbuf);
  float r = rsqrtf(ss / float(W_) + eps);
#pragma unroll
  for (int i = 0; i < EPT; i++) {
    int c = threadIdx.x + i * RT;
    out[size_t(t) * W_ + c] = f2bf(x[i] * r * bf2f(norm_w[c]));
  }
}
void embed_launch(const Q4Mat& E, const bf16* norm_w, float eps, const int* ids, int rows, int a0, int a1,
                  const bf16* audio, bf16* out, cudaStream_t st) {
  embed_kernel<<<rows, RT, 0, st>>>(E, norm_w, eps, ids, a0, a1, audio, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(1024) argmax_kernel(const float* logits, int n, int* out, const int* banned, int nb) {
  const float* row = logits + size_t(blockIdx.x) * VOCAB_PAD;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = row[i];
    if (nb) {
      for (int j = 0; j < nb; j++)
        if (banned[j] == i) v = -1e9f;
    }
    if (v > bv) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (w == 0) {
    bv = sv[lane];
    bi = si[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out[blockIdx.x] = bi;
  }
}
void argmax_launch(const float* logits, int rows, int n, int* out, cudaStream_t st) {
  argmax_kernel<<<rows, 1024, 0, st>>>(logits, n, out, nullptr, 0);
  CUDA_CHECK(cudaGetLastError());
}
void argmax_masked_launch(const float* logits, int n, const int* banned, int nb, int* out, cudaStream_t st) {
  argmax_kernel<<<1, 1024, 0, st>>>(logits, n, out, banned, nb);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------- L2 prefetch (side stream)
// Real 16-B loads with an evict_last L2 policy, so the lines are resident when the kernel retires; the sink store
// never fires (the xor of loaded data is compared against an impossible value only to keep the loads alive).
constexpr int PF_UNROLL = 8, PF_BLOCKS = 12;
__global__ void l2_prefetch_kernel(L2Ranges r, unsigned* sink) {
  const int s = blockIdx.y;
  const char* p = (const char*)r.p[s];
  const size_t n16 = r.n[s] / 16;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  unsigned acc = 0;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  for (size_t i0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i0 < n16; i0 += stride * PF_UNROLL) {
    unsigned v[PF_UNROLL];
#pragma unroll
    for (int u = 0; u < PF_UNROLL; u++) {
      const size_t i = i0 + u * stride;
      unsigned a = 0, b = 0, c = 0, d = 0;
      if (i < n16)
        asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p + i * 16), "l"(pol));
      v[u] = a ^ b ^ c ^ d;
    }
#pragma unroll
    for (int u = 0; u < PF_UNROLL; u++) acc ^= v[u];
  }
  if (acc == 0x9E3779B9u && threadIdx.x == 1023) *sink = acc;  // never true for threadIdx < 256
}
void l2_prefetch(const L2Ranges& r, unsigned* sink, cudaStream_t st) {
  if (r.count <= 0) return;
  l2_prefetch_kernel<<<dim3(PF_BLOCKS, r.count), 256, 0, st>>>(r, sink);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ph
