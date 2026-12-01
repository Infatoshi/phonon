// phonon_cuda decoder: device helpers shared by the decoder kernels.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cfloat>

namespace ph {

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float bfbits_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bfbits_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float round_bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Deterministic block reductions (fixed tree). sbuf needs blockDim.x/32 floats. All threads get the result.
__device__ __forceinline__ float block_sum(float v, float* sbuf) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sbuf[w] = v;
  __syncthreads();
  float r = 0.f;
  if (w == 0) {
    r = lane < nw ? sbuf[lane] : 0.f;
    r = warp_sum(r);
    if (lane == 0) sbuf[0] = r;
  }
  __syncthreads();
  r = sbuf[0];
  __syncthreads();
  return r;
}
__device__ __forceinline__ float block_max(float v, float* sbuf) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) sbuf[w] = v;
  __syncthreads();
  float r = -INFINITY;
  if (w == 0) {
    r = lane < nw ? sbuf[lane] : -INFINITY;
    r = warp_max(r);
    if (lane == 0) sbuf[0] = r;
  }
  __syncthreads();
  r = sbuf[0];
  __syncthreads();
  return r;
}

// fp32 -> e4m3fn (RNE, saturate to finite) -> fp32, like torch .to(float8_e4m3fn).float() for |x| <= 448
__device__ __forceinline__ float e4m3_round(float x) {
  __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
  __half_raw h = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
  return __half2float(__half(h));
}

// NVFP4 fake-quant of one 16-element block given the row's encoder/decoder/outer (nvfp4_quantize_mantissa).
// vals: 16 fp32 inputs. Writes 16 mantissa values (exactly representable in bf16).
__device__ __forceinline__ void nvfp4_block(const float* vals, float encoder, float decoder, float outer, float* mant) {
  float bm = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) bm = fmaxf(bm, fabsf(vals[i]));
  const float grid[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float bnd[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
  float best_err = 0.f;
#pragma unroll
  for (int c = 0; c < 2; c++) {
    float inv_max = c == 0 ? (1.0f / 6.0f) : 0.25f;
    float sc = fminf(bm * (encoder * inv_max), 448.f);
    sc = e4m3_round(sc);
    float inverse = 1.0f / (sc * decoder);
    inverse = fminf(inverse, FLT_MAX);
    float m[16], e[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
      float v = vals[i] * inverse;
      float mag = fabsf(v);
      int code = 0;
#pragma unroll
      for (int b = 0; b < 7; b++) code += (bnd[b] < mag) ? 1 : 0;
      int cc = code < 6 ? code : 6;
      if (mag == bnd[cc] && (code & 1)) code += 1;
      float r = grid[code];
      if (signbit(v)) r = -r;
      m[i] = r * sc;
      e[i] = fabsf(m[i] * outer - vals[i]);
    }
#pragma unroll
    for (int w = 8; w >= 1; w >>= 1)
#pragma unroll
      for (int i = 0; i < w; i++) e[i] = e[2 * i] + e[2 * i + 1];
    if (c == 0 || e[0] < best_err) {
#pragma unroll
      for (int i = 0; i < 16; i++) mant[i] = m[i];
      best_err = e[0];
    }
  }
}

// MXFP8 fake-quant of one 32-element group (mxfp8_quantize_dequant). Writes dequantized fp32 values.
__device__ __forceinline__ void mxfp8_group(const float* vals, float* out) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(vals[i]));
  float raw = amax * (1.0f / 448.0f);
  int bits = __float_as_int(raw);
  int ex = ((bits + 0x007FFFFF) & 0x7F800000) >> 23;
  const float min_scale = 5.877471754111438e-39f;  // 2^-127
  if (raw <= min_scale) ex = 0;
  ex = ex > 254 ? 254 : ex;
  float scale = fmaxf(__int_as_float(ex << 23), min_scale);
  float inverse = ex == 0 ? 1.7014118346046923e38f : 1.0f / scale;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    float v = fminf(fmaxf(vals[i] * inverse, -448.f), 448.f);
    out[i] = e4m3_round(v) * scale;
  }
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

}  // namespace ph
