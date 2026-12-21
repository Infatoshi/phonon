// Native DFlash2 drafter for the pe engine: supports both Phonon's legacy G16 shape (3L, 32Q/8KV HD=64,
// FFN 1024, block 8, Q8_0, embedded 24k output head) and LiquidAI LFM3-1.7B-DFlash2 (5L, 16Q/4KV HD=128,
// FFN 6144, block 16, Q4_0 or Q8_0, shared Q4_K target output head with 48k shortlist + GPU top-16).
// Mirrors llama.cpp's src/models/dflash.cpp graph (noise-block diffusion + K/V injection).
// Matvecs use 8x8 simdgroup MMAs in fragment order YQ2 (groups of 8 token rows); G=1 (8 rows), G=2 (16 rows,
// full block-16 draft in one weight read), G=4 (32 rows, prompt KV injection).
#include <metal_stdlib>
using namespace metal;

#ifndef NSG
#define NSG 8
#endif
#define NT (NSG * 32)
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
#define H 2048
#ifndef NB
#define NB 8
#endif
#ifndef HD
#define HD 64
#endif
#ifndef NQH
#define NQH 32
#endif
#ifndef NKVH
#define NKVH 8
#endif
#define CONV_G 16     // channels per conv group
#define CONV_NG 128   // groups
#ifndef TN
#define TN 2
#endif
#define QK_K 256

#if HD == 128
typedef float4 qk_f;
typedef half4 qk_h;
#define QK_E 4u
#elif HD == 64
typedef float2 qk_f;
typedef half2 qk_h;
#define QK_E 2u
#else
#error "df.metal supports HD = 64 or 128"
#endif

inline uint frag_lane(uint r, uint c) { return 16 * (r / 4) + 8 * (c / 4) + 2 * (r % 4) + (c % 4) / 2; }
inline uint YQ(uint k, uint b) {
    const uint kl = k % 64, s4 = kl / 32, w = kl % 32;
    const uint i = 2 * (w / 8) + (w % 4) / 2;
    const uint s = 4 * s4 + 2 * ((w % 8) / 4) + w % 2;
    return (k / 64) * 512 + frag_lane(i, b) * 16 + s * 2 + b % 2;
}
inline uint YQ2(uint k, uint b, uint dim) { return (b / 8) * 8 * dim + YQ(k, b % 8); }
inline uint q_lane_row(uint l) { return (l / 16) * 4 + (l % 8) / 2; }
inline uint q_lane_col(uint l) { return ((l % 16) / 8) * 4 + (l % 2) * 2; }

// signed int8 pairs (bytes 0 and 2 of v, XOR 0x80) as exact halves: (q + 128) + 1024 - 1152
inline half2 h1152(uint v) { return as_type<half2>(v | 0x64006400u) - half2(1152.h, 1152.h); }
// unsigned 4-bit nibble pairs (0..15) as exact halves centered at -8: q + 1024 - 1032
inline half2 h1032(uint v) { return as_type<half2>(v | 0x64006400u) - half2(1032.h, 1032.h); }
// unsigned 4-bit/5-bit pairs (0..31) as exact halves: q + 1024 - 1024
inline half2 h1024(uint v) { return as_type<half2>(v | 0x64006400u) - half2(1024.h, 1024.h); }

// scale and min of Q4_K / Q5_K sub-block j (0..7) from 12 packed bytes in hdr.yzw
inline float2 sc_min(uint4 hdr, uint j) {
    const uint w0 = hdr.y, w1 = hdr.z, w2 = hdr.w;
    if (j < 4) return float2((w0 >> (8 * j)) & 63, (w1 >> (8 * j)) & 63);
    const uint k = 8 * (j - 4);
    return float2(((w2 >> k) & 0xF) | (((w0 >> (k + 6)) & 3) << 4), ((w2 >> (k + 4)) & 0xF) | (((w1 >> (k + 6)) & 3) << 4));
}

// 8*TN rows x 8*G tokens of a Q8_0 matrix (34-byte blocks of 32) over 64-column chunks.
template <int G>
inline void dot_q8m(device const uchar * w, uint rb, uint n_rows, uint c0, uint c1, uint cstep, device const float * y,
                    uint gstride, ushort lane, thread float2 * acc) {
    const uint r = q_lane_row(lane), c = q_lane_col(lane), j = c / 2;
    device const uchar * rows[TN];
    FOR_UNROLL (uint t = 0; t < TN; ++t) rows[t] = w + min(8 * t + r, n_rows - 1) * rb;
    for (uint ch = c0; ch < c1; ch += cstep) {
        half2 af[TN][8];
        float2 dd[TN];
        FOR_UNROLL (uint t = 0; t < TN; ++t) {
            device const uchar * b0 = rows[t] + 2 * ch * 34, * b1 = b0 + 34;
            dd[t] = float2((float) *(device const half *) b0, (float) *(device const half *) b1);
            device const ushort * p0 = (device const ushort *) (b0 + 2 + 8 * j);
            device const ushort * p1 = (device const ushort *) (b1 + 2 + 8 * j);
            const uint2 qa = uint2(p0[0] | ((uint) p0[1] << 16), p0[2] | ((uint) p0[3] << 16)) ^ 0x80808080u;
            const uint2 qb = uint2(p1[0] | ((uint) p1[1] << 16), p1[2] | ((uint) p1[3] << 16)) ^ 0x80808080u;
            af[t][0] = h1152(qa.x & 0x00FF00FFu); af[t][1] = h1152((qa.x >> 8) & 0x00FF00FFu);
            af[t][2] = h1152(qa.y & 0x00FF00FFu); af[t][3] = h1152((qa.y >> 8) & 0x00FF00FFu);
            af[t][4] = h1152(qb.x & 0x00FF00FFu); af[t][5] = h1152((qb.x >> 8) & 0x00FF00FFu);
            af[t][6] = h1152(qb.y & 0x00FF00FFu); af[t][7] = h1152((qb.y >> 8) & 0x00FF00FFu);
        }
        FOR_UNROLL (uint g = 0; g < G; ++g) {
            device const float4 * yq = (device const float4 *) (y + g * gstride + ch * 512 + lane * 16);
            const float4 y0 = yq[0], y1 = yq[1], y2 = yq[2], y3 = yq[3];
            simdgroup_float8x8 bm[8];
            bm[0].thread_elements()[0] = y0[0]; bm[0].thread_elements()[1] = y0[1];
            bm[1].thread_elements()[0] = y0[2]; bm[1].thread_elements()[1] = y0[3];
            bm[2].thread_elements()[0] = y1[0]; bm[2].thread_elements()[1] = y1[1];
            bm[3].thread_elements()[0] = y1[2]; bm[3].thread_elements()[1] = y1[3];
            bm[4].thread_elements()[0] = y2[0]; bm[4].thread_elements()[1] = y2[1];
            bm[5].thread_elements()[0] = y2[2]; bm[5].thread_elements()[1] = y2[3];
            bm[6].thread_elements()[0] = y3[0]; bm[6].thread_elements()[1] = y3[1];
            bm[7].thread_elements()[0] = y3[2]; bm[7].thread_elements()[1] = y3[3];
            FOR_UNROLL (uint t = 0; t < TN; ++t) {
                simdgroup_float8x8 P0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f), P1 = P0;
                simdgroup_half8x8 am;
#define DF_MMA(P, a, i) am.thread_elements()[0] = a[0]; am.thread_elements()[1] = a[1]; \
                        simdgroup_multiply_accumulate(P, am, bm[i], P);
                DF_MMA(P0, af[t][0], 0) DF_MMA(P0, af[t][1], 1) DF_MMA(P0, af[t][2], 2) DF_MMA(P0, af[t][3], 3)
                DF_MMA(P1, af[t][4], 4) DF_MMA(P1, af[t][5], 5) DF_MMA(P1, af[t][6], 6) DF_MMA(P1, af[t][7], 7)
#undef DF_MMA
                acc[t * G + g] += dd[t][0] * float2(P0.thread_elements()[0], P0.thread_elements()[1]) +
                                  dd[t][1] * float2(P1.thread_elements()[0], P1.thread_elements()[1]);
            }
        }
    }
}

// 8*TN rows x 8*G tokens of a Q4_0 matrix (18-byte blocks of 32: half d + 16 nibble bytes, low = 0..15, high = 16..31).
template <int G>
inline void dot_q40m(device const uchar * w, uint rb, uint n_rows, uint c0, uint c1, uint cstep, device const float * y,
                     uint gstride, ushort lane, thread float2 * acc) {
    const uint r = q_lane_row(lane), c = q_lane_col(lane), j = c / 2;
    const uint qoff = 2 + (j & 1) * 8;
    const uint sh = (j >> 1) * 4;
    device const uchar * rows[TN];
    FOR_UNROLL (uint t = 0; t < TN; ++t) rows[t] = w + min(8 * t + r, n_rows - 1) * rb;
    for (uint ch = c0; ch < c1; ch += cstep) {
        half2 af[TN][8];
        float2 dd[TN];
        FOR_UNROLL (uint t = 0; t < TN; ++t) {
            device const uchar * b0 = rows[t] + 2 * ch * 18, * b1 = b0 + 18;
            dd[t] = float2((float) *(device const half *) b0, (float) *(device const half *) b1);
            device const ushort * p0 = (device const ushort *) (b0 + qoff);
            device const ushort * p1 = (device const ushort *) (b1 + qoff);
            const uint2 qa = (uint2(p0[0] | ((uint) p0[1] << 16), p0[2] | ((uint) p0[3] << 16)) >> sh) & 0x0F0F0F0Fu;
            const uint2 qb = (uint2(p1[0] | ((uint) p1[1] << 16), p1[2] | ((uint) p1[3] << 16)) >> sh) & 0x0F0F0F0Fu;
            af[t][0] = h1032(qa.x & 0x00FF00FFu); af[t][1] = h1032((qa.x >> 8) & 0x00FF00FFu);
            af[t][2] = h1032(qa.y & 0x00FF00FFu); af[t][3] = h1032((qa.y >> 8) & 0x00FF00FFu);
            af[t][4] = h1032(qb.x & 0x00FF00FFu); af[t][5] = h1032((qb.x >> 8) & 0x00FF00FFu);
            af[t][6] = h1032(qb.y & 0x00FF00FFu); af[t][7] = h1032((qb.y >> 8) & 0x00FF00FFu);
        }
        FOR_UNROLL (uint g = 0; g < G; ++g) {
            device const float4 * yq = (device const float4 *) (y + g * gstride + ch * 512 + lane * 16);
            const float4 y0 = yq[0], y1 = yq[1], y2 = yq[2], y3 = yq[3];
            simdgroup_float8x8 bm[8];
            bm[0].thread_elements()[0] = y0[0]; bm[0].thread_elements()[1] = y0[1];
            bm[1].thread_elements()[0] = y0[2]; bm[1].thread_elements()[1] = y0[3];
            bm[2].thread_elements()[0] = y1[0]; bm[2].thread_elements()[1] = y1[1];
            bm[3].thread_elements()[0] = y1[2]; bm[3].thread_elements()[1] = y1[3];
            bm[4].thread_elements()[0] = y2[0]; bm[4].thread_elements()[1] = y2[1];
            bm[5].thread_elements()[0] = y2[2]; bm[5].thread_elements()[1] = y2[3];
            bm[6].thread_elements()[0] = y3[0]; bm[6].thread_elements()[1] = y3[1];
            bm[7].thread_elements()[0] = y3[2]; bm[7].thread_elements()[1] = y3[3];
            FOR_UNROLL (uint t = 0; t < TN; ++t) {
                simdgroup_float8x8 P0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f), P1 = P0;
                simdgroup_half8x8 am;
#define DF_MMA(P, a, i) am.thread_elements()[0] = a[0]; am.thread_elements()[1] = a[1]; \
                        simdgroup_multiply_accumulate(P, am, bm[i], P);
                DF_MMA(P0, af[t][0], 0) DF_MMA(P0, af[t][1], 1) DF_MMA(P0, af[t][2], 2) DF_MMA(P0, af[t][3], 3)
                DF_MMA(P1, af[t][4], 4) DF_MMA(P1, af[t][5], 5) DF_MMA(P1, af[t][6], 6) DF_MMA(P1, af[t][7], 7)
#undef DF_MMA
                acc[t * G + g] += dd[t][0] * float2(P0.thread_elements()[0], P0.thread_elements()[1]) +
                                  dd[t][1] * float2(P1.thread_elements()[0], P1.thread_elements()[1]);
            }
        }
    }
}

enum { MV_ROWS = 0, MV_YQ = 1, MV_SWIGLU = 2 };
struct DfMv {
    ulong w, w2;          // byte offsets in the weights (w2: up matrix for MV_SWIGLU)
    uint n_rows, k, y, out, mode, pad;  // y, out: float offsets in the drafter arena; pad: wtype for shared head
};

// out = W . y for 8 * G tokens; Q8_0 (is_q40 == false) or Q4_0 (is_q40 == true).
template <int G, bool IS_Q40>
kernel void df_mv_t(constant DfMv & a [[buffer(0)]], device const uchar * W [[buffer(1)]], device float * A [[buffer(2)]],
                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 scr[(G <= 2 ? 2 : 1) * NSG * TN * G * 32];
    const uint rb = (a.k / 32) * (IS_Q40 ? 18 : 34), r0 = tg * 8 * TN, nch = a.k / 64;
    float2 acc[TN * G];
    FOR_UNROLL (uint t = 0; t < TN * G; ++t) acc[t] = 0.f;
    if (IS_Q40) dot_q40m<G>(W + a.w + (ulong) r0 * rb, rb, a.n_rows - r0, sg, nch, NSG, A + a.y, 8 * a.k, lane, acc);
    else        dot_q8m<G>(W + a.w + (ulong) r0 * rb, rb, a.n_rows - r0, sg, nch, NSG, A + a.y, 8 * a.k, lane, acc);
    FOR_UNROLL (uint t = 0; t < TN * G; ++t) scr[(sg * TN * G + t) * 32 + lane] = acc[t];
    if (G <= 2 && a.mode == MV_SWIGLU) {
        FOR_UNROLL (uint t = 0; t < TN * G; ++t) acc[t] = 0.f;
        if (IS_Q40) dot_q40m<G>(W + a.w2 + (ulong) r0 * rb, rb, a.n_rows - r0, sg, nch, NSG, A + a.y, 8 * a.k, lane, acc);
        else        dot_q8m<G>(W + a.w2 + (ulong) r0 * rb, rb, a.n_rows - r0, sg, nch, NSG, A + a.y, 8 * a.k, lane, acc);
        FOR_UNROLL (uint t = 0; t < TN * G; ++t) scr[((NSG + sg) * TN * G + t) * 32 + lane] = acc[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TN * G * 32; i += NT) {
        float2 v = 0.f, u = 0.f;
        for (uint s = 0; s < NSG; ++s) v += scr[s * TN * G * 32 + i];
        const uint tg2 = i / 32, l = i % 32, t = tg2 / G, grp = tg2 % G;
        const uint row = r0 + 8 * t + q_lane_row(l), col = 8 * grp + q_lane_col(l);
        if (row >= a.n_rows) continue;
        if (a.mode == MV_ROWS) {
            A[a.out + col * a.n_rows + row] = v[0];
            A[a.out + (col + 1) * a.n_rows + row] = v[1];
        } else if (a.mode == MV_YQ) {
            A[a.out + grp * 8 * a.n_rows + YQ(row, col % 8)] = v[0];
            A[a.out + grp * 8 * a.n_rows + YQ(row, (col + 1) % 8)] = v[1];
        } else {
            for (uint s = 0; s < NSG; ++s) u += scr[(NSG + s) * TN * G * 32 + i];
            A[a.out + grp * 8 * a.n_rows + YQ(row, col % 8)] = v[0] / (1.0f + exp(-v[0])) * u[0];
            A[a.out + grp * 8 * a.n_rows + YQ(row, (col + 1) % 8)] = v[1] / (1.0f + exp(-v[1])) * u[1];
        }
    }
}
template [[host_name("df_mv_q8_1")]]  kernel void df_mv_t<1, false>(constant DfMv &, device const uchar *, device float *, uint, uint, ushort, ushort);
template [[host_name("df_mv_q8_2")]]  kernel void df_mv_t<2, false>(constant DfMv &, device const uchar *, device float *, uint, uint, ushort, ushort);
template [[host_name("df_mv_q8_4")]]  kernel void df_mv_t<4, false>(constant DfMv &, device const uchar *, device float *, uint, uint, ushort, ushort);
template [[host_name("df_mv_q40_1")]] kernel void df_mv_t<1, true>(constant DfMv &, device const uchar *, device float *, uint, uint, ushort, ushort);
template [[host_name("df_mv_q40_2")]] kernel void df_mv_t<2, true>(constant DfMv &, device const uchar *, device float *, uint, uint, ushort, ushort);
template [[host_name("df_mv_q40_4")]] kernel void df_mv_t<4, true>(constant DfMv &, device const uchar *, device float *, uint, uint, ushort, ushort);

// Shared target LM head (Q4_K or Q5_K token_embd.weight) indexed by shortlist d2t[0..n_rows-1], 8*G tokens.
template <int G>
kernel void df_head_q4k_t(constant DfMv & a [[buffer(0)]], device const uchar * TW [[buffer(1)]], device float * A [[buffer(2)]],
                          device const uint * d2t [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 scr[NSG * TN * G * 32];
    const bool q5 = a.pad == 13;
    const uint bsz = q5 ? 176 : 144, qoff = q5 ? 48 : 16;
    const uint rb = (a.k / QK_K) * bsz, r0 = tg * 8 * TN, nch = a.k / 64, gstride = 8 * a.k;
    const uint r = q_lane_row(lane), c = q_lane_col(lane);
    device const uchar * rows[TN];
    FOR_UNROLL (uint t = 0; t < TN; ++t) {
        const uint idx = min(r0 + 8 * t + r, a.n_rows - 1);
        rows[t] = TW + a.w + (ulong) d2t[idx] * rb;
    }
    float2 acc[TN * G];
    FOR_UNROLL (uint t = 0; t < TN * G; ++t) acc[t] = 0.f;
    for (uint ch = sg; ch < nch; ch += NSG) {
        const uint blk = ch / 4, p = ch % 4;
        simdgroup_float8x8 bm[G][8];
        float2 s0[G], s1[G];
        FOR_UNROLL (uint g = 0; g < G; ++g) {
            device const float4 * yq = (device const float4 *) (A + a.y + g * gstride + ch * 512 + lane * 16);
            const float4 y0 = yq[0], y1 = yq[1], y2 = yq[2], y3 = yq[3];
            bm[g][0].thread_elements()[0] = y0[0]; bm[g][0].thread_elements()[1] = y0[1];
            bm[g][1].thread_elements()[0] = y0[2]; bm[g][1].thread_elements()[1] = y0[3];
            bm[g][2].thread_elements()[0] = y1[0]; bm[g][2].thread_elements()[1] = y1[1];
            bm[g][3].thread_elements()[0] = y1[2]; bm[g][3].thread_elements()[1] = y1[3];
            bm[g][4].thread_elements()[0] = y2[0]; bm[g][4].thread_elements()[1] = y2[1];
            bm[g][5].thread_elements()[0] = y2[2]; bm[g][5].thread_elements()[1] = y2[3];
            bm[g][6].thread_elements()[0] = y3[0]; bm[g][6].thread_elements()[1] = y3[1];
            bm[g][7].thread_elements()[0] = y3[2]; bm[g][7].thread_elements()[1] = y3[3];
            s0[g] = float2(y0[0] + y0[2] + y1[0] + y1[2], y0[1] + y0[3] + y1[1] + y1[3]);
            s1[g] = float2(y2[0] + y2[2] + y3[0] + y3[2], y2[1] + y2[3] + y3[1] + y3[3]);
            s0[g] += simd_shuffle_xor(s0[g], 2); s0[g] += simd_shuffle_xor(s0[g], 4); s0[g] += simd_shuffle_xor(s0[g], 16);
            s1[g] += simd_shuffle_xor(s1[g], 2); s1[g] += simd_shuffle_xor(s1[g], 4); s1[g] += simd_shuffle_xor(s1[g], 16);
        }
        FOR_UNROLL (uint t = 0; t < TN; ++t) {
            device const uchar * b = rows[t] + blk * bsz;
            const uint4 hdr = *(device const uint4 *) b;
            const uint2 q = *(device const uint2 *) (b + qoff + 32 * p + 4 * c);
            uint2 qa = q & 0x0F0F0F0Fu, qb = (q >> 4) & 0x0F0F0F0Fu;
            if (q5) {
                const uint2 h = *(device const uint2 *) (b + 16 + 4 * c);
                qa |= ((h >> (2 * p)) & 0x01010101u) << 4;
                qb |= ((h >> (2 * p + 1)) & 0x01010101u) << 4;
            }
            const half2 a0 = h1024(qa.x & 0x00FF00FFu), a1 = h1024((qa.x >> 8) & 0x00FF00FFu);
            const half2 a2 = h1024(qa.y & 0x00FF00FFu), a3 = h1024((qa.y >> 8) & 0x00FF00FFu);
            const half2 a4 = h1024(qb.x & 0x00FF00FFu), a5 = h1024((qb.x >> 8) & 0x00FF00FFu);
            const half2 a6 = h1024(qb.y & 0x00FF00FFu), a7 = h1024((qb.y >> 8) & 0x00FF00FFu);
            const float2 dm = float2(as_type<half2>(hdr.x));
            const float2 m0 = sc_min(hdr, 2 * p), m1 = sc_min(hdr, 2 * p + 1);
            FOR_UNROLL (uint g = 0; g < G; ++g) {
                simdgroup_float8x8 P0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f), P1 = P0;
                simdgroup_half8x8 am;
#define Q4K_MMA(P, aa, i) am.thread_elements()[0] = aa[0]; am.thread_elements()[1] = aa[1]; \
                          simdgroup_multiply_accumulate(P, am, bm[g][i], P);
                Q4K_MMA(P0, a0, 0) Q4K_MMA(P0, a1, 1) Q4K_MMA(P0, a2, 2) Q4K_MMA(P0, a3, 3)
                Q4K_MMA(P1, a4, 4) Q4K_MMA(P1, a5, 5) Q4K_MMA(P1, a6, 6) Q4K_MMA(P1, a7, 7)
#undef Q4K_MMA
                acc[t * G + g] += (dm.x * m0.x) * float2(P0.thread_elements()[0], P0.thread_elements()[1])
                                - (dm.y * m0.y) * s0[g]
                                + (dm.x * m1.x) * float2(P1.thread_elements()[0], P1.thread_elements()[1])
                                - (dm.y * m1.y) * s1[g];
            }
        }
    }
    FOR_UNROLL (uint t = 0; t < TN * G; ++t) scr[(sg * TN * G + t) * 32 + lane] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TN * G * 32; i += NT) {
        float2 v = 0.f;
        for (uint s = 0; s < NSG; ++s) v += scr[s * TN * G * 32 + i];
        const uint tg2 = i / 32, l = i % 32, t = tg2 / G, grp = tg2 % G;
        const uint row = r0 + 8 * t + q_lane_row(l), col = 8 * grp + q_lane_col(l);
        if (row >= a.n_rows) continue;
        A[a.out + col * a.n_rows + row] = v[0];
        A[a.out + (col + 1) * a.n_rows + row] = v[1];
    }
}
template [[host_name("df_head_q4k_1")]] kernel void df_head_q4k_t<1>(constant DfMv &, device const uchar *, device float *, device const uint *, uint, uint, ushort, ushort);
template [[host_name("df_head_q4k_2")]] kernel void df_head_q4k_t<2>(constant DfMv &, device const uchar *, device float *, device const uint *, uint, uint, ushort, ushort);

// ---------------------------------------------------------------------------------------------
struct DfOp {
    uint x, y, z, out;    // arena float offsets (meaning per kernel)
    ulong w0, w1;         // weight byte offsets (drafter weights unless noted)
    uint pos0, n_kv, layer, side;
    uint flags, n_rows, pad0, pad1;
};

// one element of a Q4_K row (the target's token embeddings), CPU dequantize_row_q4_K arithmetic
inline float q4_K_elem(device const uchar * row, uint i) {
    device const uchar * b = row + (i / QK_K) * 144;
    const uint e = i % QK_K, j = e / 32, l = e % 32;
    device const uchar * sc = b + 4;
    uint s, m;
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
    const uchar q = b[16 + (j / 2) * 32 + l];
    const float d = (float) *(device const half *) b, dmin = (float) *(device const half *) (b + 2);
    return (d * (float) s) * (float) ((j & 1) ? (q >> 4) : (q & 0xF)) - dmin * (float) m;
}

// row sum over the threadgroup (NSG floats of scratch)
inline float tg_sum(float v, threadgroup float * red, ushort sg, ushort lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (ushort i = 0; i < NSG; ++i) s += red[i];
    return s;
}

#define DF_EMBED 1   // x = token embeddings (target Q4_K, w1 = target token_embd offset, tokens in TB)
#define DF_RESID 2   // x = in[x] + in[y] (row-major)
#define DF_OUT_YQ 4  // normalized output in YQ2 order (a matvec input), else row-major
kernel void df_norm(constant DfOp & O [[buffer(0)]], device const uchar * W [[buffer(1)]], device float * A [[buffer(2)]],
                    device const uchar * TW [[buffer(3)]], constant uint * TB [[buffer(4)]], constant float & eps [[buffer(5)]],
                    uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[NSG];
    constexpr uint E = H / NT;
    float x[E];
    float ss = 0.f;
    FOR_UNROLL (uint e = 0; e < E; ++e) {
        const uint i = tid + e * NT;
        float v;
        if (O.flags & DF_EMBED) v = q4_K_elem(TW + O.w1 + (ulong) TB[b] * (H / QK_K) * 144, i);
        else if (O.flags & DF_RESID) v = A[O.x + b * H + i] + A[O.y + b * H + i];
        else v = A[O.x + b * H + i];
        x[e] = v;
        ss += v * v;
    }
    const float scale = 1.0f / sqrt(tg_sum(ss, red, sg, lane) / H + eps);
    device const float * w = (device const float *) (W + O.w0);
    FOR_UNROLL (uint e = 0; e < E; ++e) {
        const uint i = tid + e * NT;
        if (O.flags & (DF_EMBED | DF_RESID)) A[O.z + b * H + i] = x[e];
        const float v = (x[e] * scale) * w[i];
        A[O.out + ((O.flags & DF_OUT_YQ) ? YQ2(i, b, H) : b * H + i)] = v;
    }
}

// dflash2 dynamic grouped conv over the block (kernel 2, causal within the block): out[p][c] =
//   sum_t (dyn[p][g(c) + 128 t + 256 side] + base[side][t][c]) * in[p - t][c]
// Grid: NB rows x (H / NT) groups of threads
kernel void df_conv(constant DfOp & O [[buffer(0)]], device const uchar * W [[buffer(1)]], device float * A [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint p = tg.x, c = tg.y * NT + tid, g = c / CONV_G;
    device const float * base = (device const float *) (W + O.w0);
    float s = 0.f;
    for (uint t = 0; t < 2; ++t) {
        if (p < t) continue;
        const float wgt = A[O.y + p * 512 + g + 128 * t + 256 * O.side] + base[O.side * 2 * H + t * H + c];
        s += wgt * A[O.x + ((O.flags & 8) ? YQ2(c, p - t, H) : (p - t) * H + c)];
    }
    A[O.out + ((O.flags & DF_OUT_YQ) ? YQ2(c, p, H) : p * H + c)] = s;
}

// q / k per-head RMS norm + NEOX RoPE (HD = 64 or 128, theta base in O.n_rows as float bits), K and V into the cache.
// Grid: rows x (NQH + 2 * NKVH) heads; one simdgroup (32 lanes) per (row, head), lane holds QK_E = HD/32 dims.
kernel void df_qk(constant DfOp & O [[buffer(0)]], device const uchar * W [[buffer(1)]], device float * A [[buffer(2)]],
                  device half * kc [[buffer(3)]], device half * vc [[buffer(4)]], constant uint & ctx [[buffer(5)]],
                  constant float & eps [[buffer(6)]],
                  uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, hh = tg.y, p = O.pos0 + b;
    if (p >= ctx) return;
    const ulong row = ((ulong) O.layer * ctx + p) * NKVH;
    if (hh >= NQH + NKVH) {  // v
        const uint g = hh - NQH - NKVH;
        const qk_f v = ((device const qk_f *) (A + O.z + b * NKVH * HD + g * HD))[lane];
        ((device qk_h *) (vc + (row + g) * HD))[lane] = qk_h(v);
        return;
    }
    const bool is_q = hh < NQH;
    if (is_q && (O.flags & 1)) return;
    const uint head = is_q ? hh : hh - NQH;
    device const float * src = is_q ? A + O.x + b * NQH * HD + head * HD : A + O.y + b * NKVH * HD + head * HD;
    device const float * nw = (device const float *) (W + (is_q ? O.w0 : O.w1));
    qk_f x = ((device const qk_f *) src)[lane];
    const float scale = 1.0f / sqrt(simd_sum(dot(x, x)) / (float) HD + eps);
    x = (x * scale) * ((device const qk_f *) nw)[lane];
    // NEOX: pairs (i, i + HD/2); lane l holds dims QK_E*l .. +QK_E-1, partner l ^ 16 holds +HD/2
    const qk_f partner = simd_shuffle_xor(x, 16);
    const bool lo = lane < 16;
    const float base = as_type<float>(O.n_rows);
    qk_f r;
    FOR_UNROLL (uint e = 0; e < QK_E; ++e) {
        const uint i = (lane % 16) * QK_E + e;
        const float theta = (float) p * pow(base, -2.0f * (float) i / (float) HD);
        const float cs = cos(theta), sn = sin(theta);
        const float x0 = lo ? x[e] : partner[e], x1 = lo ? partner[e] : x[e];
        r[e] = lo ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (is_q) ((device qk_f *) (A + O.out + b * NQH * HD + head * HD))[lane] = r;
    else      ((device qk_h *) (kc + (row + head) * HD))[lane] = qk_h(r);
}

// non-causal attention of the NB block rows over cache positions [0, n_kv): one simdgroup per (row, query head),
// 32 positions per step, online softmax; lane owns QK_E = HD/32 output dims. Output in YQ2 order.
kernel void df_attn(constant DfOp & O [[buffer(0)]], device float * A [[buffer(2)]],
                    device const half * kc [[buffer(3)]], device const half * vc [[buffer(4)]], constant uint & ctx [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, h = tg.y, g = h / (NQH / NKVH);
    const ulong layer = (ulong) O.layer * ctx;
    device const float4 * q4 = (device const float4 *) (A + O.x + b * NQH * HD + h * HD);
    float4 q[HD / 4];
    FOR_UNROLL (uint i = 0; i < HD / 4; ++i) q[i] = q4[i];
    const float scale = rsqrt((float) HD);
    float M = -INFINITY, L = 0.f;
    qk_f acc = 0.f;
    for (uint p0 = 0; p0 < O.n_kv; p0 += 32) {
        const uint p = p0 + lane;
        float s = -INFINITY;
        if (p < O.n_kv) {
            device const half4 * kr = (device const half4 *) (kc + ((layer + p) * NKVH + g) * HD);
            float d = 0.f;
            FOR_UNROLL (uint i = 0; i < HD / 4; ++i) d += dot(float4(kr[i]), q[i]);
            s = d * scale;
        }
        const float m = max(M, simd_max(s));
        const float e = p < O.n_kv ? exp(s - m) : 0.f;
        const float corr = exp(M - m);
        L = L * corr + simd_sum(e);
        acc *= corr;
        const uint n = min(32u, O.n_kv - p0);
        for (uint i = 0; i < n; ++i) {
            const float ei = simd_shuffle(e, (ushort) i);
            acc += ei * qk_f(((device const qk_h *) (vc + ((layer + p0 + i) * NKVH + g) * HD))[lane]);
        }
        M = m;
    }
    acc /= L;
    const uint d0 = h * HD + QK_E * lane;
    FOR_UNROLL (uint e = 0; e < QK_E; ++e) {
        A[O.out + YQ2(d0 + e, b, H)] = acc[e];
    }
}

// exact top-16 extraction per draft position b = tg + 1 (1 .. NB - 1) over logits [n_rows]:
// O.x: LOGITS float offset; O.y: TOP_VAL float offset; O.out: TOP_IDX uint offset; O.n_rows: nvd.
kernel void df_topk16(constant DfOp & O [[buffer(0)]], device float * A [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg + 1;
    device const float * lg = A + O.x + b * O.n_rows;
    float tv[16];
    uint ti[16];
    FOR_UNROLL (uint k = 0; k < 16; ++k) { tv[k] = -INFINITY; ti[k] = 0xFFFFFFFFu; }
    for (uint v = tid; v < O.n_rows; v += NT) {
        const float x = lg[v];
        if (x > tv[15]) {
            uint j = 15;
            while (j > 0 && (x > tv[j - 1] || (x == tv[j - 1] && v < ti[j - 1]))) {
                tv[j] = tv[j - 1];
                ti[j] = ti[j - 1];
                --j;
            }
            tv[j] = x;
            ti[j] = v;
        }
    }
    threadgroup float sg_v[NSG][16];
    threadgroup uint sg_i[NSG][16];
    uint ptr = 0;
    for (uint k = 0; k < 16; ++k) {
        const float cv = ptr < 16 ? tv[ptr] : -INFINITY;
        const uint ci = ptr < 16 ? ti[ptr] : 0xFFFFFFFFu;
        const float mv = simd_max(cv);
        const uint mi = simd_min(cv == mv ? ci : 0xFFFFFFFFu);
        if (cv == mv && ci == mi) ++ptr;
        if (lane == 0) { sg_v[sg][k] = mv; sg_i[sg][k] = mi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint sptr = 0;
        for (uint k = 0; k < 16; ++k) {
            const float cv = (lane < NSG && sptr < 16) ? sg_v[lane][sptr] : -INFINITY;
            const uint ci = (lane < NSG && sptr < 16) ? sg_i[lane][sptr] : 0xFFFFFFFFu;
            const float mv = simd_max(cv);
            const uint mi = simd_min(cv == mv ? ci : 0xFFFFFFFFu);
            if (lane < NSG && cv == mv && ci == mi) ++sptr;
            if (lane == 0) {
                A[O.y + b * 16 + k] = mv;
                ((device uint *) (A + O.out))[b * 16 + k] = mi;
            }
        }
    }
}

// target-layer features of up to 32 rows (row-major in the target arena, 5 layers) -> YQ2 vectors of 5 * 2048:
// TA: target arena; TO: the 5 layer offsets; O.out: drafter arena offset. Grid: rows x (5 * H / NT)
kernel void df_feat(constant DfOp & O [[buffer(0)]], device float * A [[buffer(2)]], device const float * TA [[buffer(3)]],
                    constant uint * TO [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint b = tg.x, k = tg.y * NT + tid, l = k / H, i = k % H;
    A[O.out + (b / 8) * 8 * 5 * H + YQ(k, b % 8)] = TA[TO[l] + b * O.n_rows + i];
}
