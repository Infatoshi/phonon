// phonon_android shader prelude: buffer-device-address views, bf16 helpers, push constants.
// Activations live in one float arena holding bf16-rounded values (the MLX reference runs bf16), so kernels round
// wherever the reference casts to bf16. Every accumulation chain uses explicit fma and `precise`, so a token's
// arithmetic is identical across the M=1 decode and M<=18 verify variants (lossless speculative decoding).
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
#define UNROLL [[unroll]]
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
#include "../src/shared.h"

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer H16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer UV2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer UV4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer HV4 { f16vec4 v[]; };

layout(push_constant, scalar) uniform PC { uint64_t prm, arena, ints, kv, ring, cn; } pc;

#define A (F32(pc.arena).v)
#define A4 (V4(pc.arena).v)
#define IN (I32(pc.ints).v)
#define CN (F32(pc.cn).v)

float bfr(float x) {  // round to nearest-even bf16, as float
    uint u = floatBitsToUint(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return uintBitsToFloat(u);
}
float bf(uint b) { return uintBitsToFloat(b << 16); }
uint f2bf(float x) { return floatBitsToUint(bfr(x)) >> 16; }
float h2bf(float16_t h) { return bfr(float(h)); }  // the reference casts the f16 scales / biases to bf16
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
float tanh_p(float x) {  // accurate tanh (GLSL tanh precision is implementation defined)
    float ax = abs(x);
    float r;
    if (ax < 0.3) {
        float x2 = x * x;  // odd minimax-style series (|err| < 1e-9 on |x| < 0.3)
        r = ax * (1.0 + x2 * (-0.33333334 + x2 * (0.13333334 + x2 * (-0.053968254 + x2 * (0.021869488 + x2 * (-0.008863236 + x2 * 0.0035921280))))));
    } else {
        float e = exp(-2.0 * ax);
        r = (1.0 - e) / (1.0 + e);
    }
    return x < 0.0 ? -r : r;
}
// erf, |error| < 1.2e-7 (Numerical Recipes erfc)
float erf_f(float x) {
    float z = abs(x), t = 1.0 / (1.0 + 0.5 * z);
    float r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
              t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
              t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0.0 ? 1.0 - r : r - 1.0;
}
float gelu_r(float x, bool rnd) {
    if (!rnd) return 0.5 * x * (1.0 + erf_f(x * 0.70710678118654752));
    float t = bfr(x * 0.70703125);
    float e = bfr(erf_f(t));
    float u = bfr(1.0 + e);
    return bfr((0.5 * x) * u);
}
