// phonon_metal decoder kernels: Inkling-2-Mini looped MoE (E=80 Q4_g64) for Phonon v6, plus the tiled GEMM the
// audio tower and the decoder prefill share. Activations live in one float arena holding bf16-rounded values (the
// MLX reference runs bf16), so every kernel rounds where the reference casts to bf16.
//
// Exactness contract: decode (1 row) and speculative verify (2..18 rows) run the same per-(row, token) arithmetic.
// Matvec lanes own fixed K chunks, chains use explicit fma, the library compiles with fast math off, and every
// row-wise kernel is one threadgroup per row, so a token's logits are bit-identical whatever the batch is. That makes
// greedy speculative decoding reproduce autoregressive decoding exactly.
//
// Buffers (decoder): 0 params, 1 weights (mmap, no copy), 2 arena (float), 3 consts (float), 4 KV cache (bf16
// bits), 5 conv ring (float), 6 ints (MoE lists, token ids, argmax).
#include <metal_stdlib>
using namespace metal;

#define FOR_UNROLL _Pragma("clang loop unroll(full)") for

inline float bfr(float x) {  // round to nearest-even bf16, as float
    uint u = as_type<uint>(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return as_type<float>(u);
}
inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort f2bf(float x) { return ushort(as_type<uint>(bfr(x)) >> 16); }
inline float h2bf(half h) { return bfr(float(h)); }  // reference casts the f16 scales / biases to bf16
inline float sigm(float x) { return 1.f / (1.f + exp(-x)); }

// erf, |error| < 1.2e-7 (W. J. Cody rational approximations as in Numerical Recipes erfc)
inline float erf_f(float x) {
    const float z = fabs(x), t = 1.f / (1.f + 0.5f * z);
    const float r = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                    t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                    t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.f ? 1.f - r : r - 1.f;
}
// GELU (erf) with the reference's bf16 rounding after every op when rnd (x is a bf16 array there)
inline float gelu_r(float x, bool rnd) {
    if (!rnd) return 0.5f * x * (1.f + erf_f(x * 0.70710678118654752f));
    const float t = bfr(x * 0.70703125f);  // 1/sqrt(2) as bf16
    const float e = bfr(erf_f(t));
    const float u = bfr(1.f + e);
    return bfr((0.5f * x) * u);
}

// ------------------------------------------------------------------------------------------------ qmm (MMA linear)
// Y[t][n] = X[t] . W[n] for up to NT*8 tokens with 8x8 simdgroup matrices: C^T (rows x tokens) = W . X^T.
// A threadgroup (4 simdgroups) owns 16 weight rows (2 row tiles); simdgroup s takes the 64-wide quant groups
// g = s, s+4, ...; the 4 partial accumulators are summed in a fixed order. Within a group, MMA step j and in-step
// position p map to k = 64g + 8p + j, so lane (fm, fn) loads one uint2 (words fn, fn+1: 16 nibbles) of its row and
// two float4 of each of its tokens. Decode, verify and MoE all run this exact code, so a token's result does not
// depend on how many tokens share the dispatch.
#define QRT (QMM_ROWS / 8)
struct QmmOut { uint mode, y_off, y_stride, round, gam_off, k; float gate_cap, up_cap; };  // mode 0 dense, 1 w13+SwiGLU, 2 w2

template <int NT>
inline void qmm_tile(device const uchar * Wt, u64 wo, u64 so, u64 bo, uint type, uint K, uint rows, uint row0,
                     device float * A, thread const uint * xo, thread const uint * dst, uint m, QmmOut O,
                     threadgroup float * red, ushort tid, ushort sg, ushort lane) {
    const ushort qid = lane / 4, fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
    simdgroup_float8x8 acc[QRT][NT];
    FOR_UNROLL (int r = 0; r < QRT; ++r) FOR_UNROLL (int t = 0; t < NT; ++t) acc[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const uint ng = K / 64;
    uint wrow[QRT];
    FOR_UNROLL (int r = 0; r < QRT; ++r) wrow[r] = min(row0 + r * 8 + fm, rows - 1);
    for (uint g = sg; g < ng; g += 4) {
        float s[QRT], b[QRT];
        uint w0[QRT][2], w1[QRT][2];  // Q4: (lo, hi) = words fn, fn+1; bf16: unused
        float bw[QRT][2][8];
        FOR_UNROLL (int r = 0; r < QRT; ++r) {
            if (type == SEG_Q4) {
                const uint2 w = ((device const uint2 *) (Wt + wo + (ulong) wrow[r] * (K / 2)))[g * 4 + fn / 2];
                w0[r][0] = w.x; w1[r][0] = w.y;
                s[r] = h2bf(((device const half *) (Wt + so))[(ulong) wrow[r] * ng + g]);
                b[r] = h2bf(((device const half *) (Wt + bo))[(ulong) wrow[r] * ng + g]);
            } else {
                device const uint4 * wr = (device const uint4 *) ((device const ushort *) (Wt + wo) + (ulong) wrow[r] * K + g * 64);
                const uint4 u0 = wr[fn], u1 = wr[fn + 1];
                const uint a0[4] = { u0.x, u0.y, u0.z, u0.w }, a1[4] = { u1.x, u1.y, u1.z, u1.w };
                FOR_UNROLL (int i = 0; i < 4; ++i) {
                    bw[r][0][2 * i] = as_type<float>(a0[i] << 16); bw[r][0][2 * i + 1] = as_type<float>(a0[i] & 0xFFFF0000u);
                    bw[r][1][2 * i] = as_type<float>(a1[i] << 16); bw[r][1][2 * i + 1] = as_type<float>(a1[i] & 0xFFFF0000u);
                }
            }
        }
        float4 xv[NT][2][2];
        FOR_UNROLL (int t = 0; t < NT; ++t) FOR_UNROLL (int c = 0; c < 2; ++c) {
            const uint tok = t * 8 + fn + c;
            if (tok < m) {
                device const float4 * xp = (device const float4 *) (A + xo[tok] + g * 64 + fm * 8);
                xv[t][c][0] = xp[0]; xv[t][c][1] = xp[1];
            } else {
                xv[t][c][0] = 0.f; xv[t][c][1] = 0.f;
            }
        }
        // MLX qmv algebra per quant group: y += s * (q . x) + b * sum(x), with q . x on the MMA unit (q exact in f32)
        simdgroup_float8x8 dg[QRT][NT];
        FOR_UNROLL (int r = 0; r < QRT; ++r) FOR_UNROLL (int t = 0; t < NT; ++t) dg[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        FOR_UNROLL (int j = 0; j < 8; ++j) {
            simdgroup_float8x8 bm[NT];
            FOR_UNROLL (int t = 0; t < NT; ++t) {
                bm[t].thread_elements()[0] = xv[t][0][j / 4][j % 4];
                bm[t].thread_elements()[1] = xv[t][1][j / 4][j % 4];
            }
            FOR_UNROLL (int r = 0; r < QRT; ++r) {
                simdgroup_float8x8 am;
                if (type == SEG_Q4) {
                    am.thread_elements()[0] = float((w0[r][0] >> (4 * j)) & 15u);
                    am.thread_elements()[1] = float((w1[r][0] >> (4 * j)) & 15u);
                } else {
                    am.thread_elements()[0] = bw[r][0][j];
                    am.thread_elements()[1] = bw[r][1][j];
                }
                FOR_UNROLL (int t = 0; t < NT; ++t) simdgroup_multiply_accumulate(dg[r][t], am, bm[t], dg[r][t]);
            }
        }
        if (type == SEG_Q4) {
            // sum(x) of the group for this lane's tokens fn, fn+1: own 8 k, then across the 8 fm lanes (bits 1, 2, 4)
            float xs[NT][2];
            FOR_UNROLL (int t = 0; t < NT; ++t) FOR_UNROLL (int c = 0; c < 2; ++c) {
                const float4 v = xv[t][c][0] + xv[t][c][1];
                float a = (v.x + v.y) + (v.z + v.w);
                a += simd_shuffle_xor(a, 2);
                a += simd_shuffle_xor(a, 4);
                a += simd_shuffle_xor(a, 16);
                xs[t][c] = a;
            }
            FOR_UNROLL (int r = 0; r < QRT; ++r) FOR_UNROLL (int t = 0; t < NT; ++t) FOR_UNROLL (int c = 0; c < 2; ++c) {
                float a = acc[r][t].thread_elements()[c];
                a = fma(s[r], dg[r][t].thread_elements()[c], a);
                a = fma(b[r], xs[t][c], a);
                acc[r][t].thread_elements()[c] = a;
            }
        } else {
            FOR_UNROLL (int r = 0; r < QRT; ++r) FOR_UNROLL (int t = 0; t < NT; ++t) FOR_UNROLL (int c = 0; c < 2; ++c)
                acc[r][t].thread_elements()[c] += dg[r][t].thread_elements()[c];
        }
    }
    // split-K reduction in fixed order, C tile (16 rows x NT*8 tokens) into red
    threadgroup float * part = red + QMM_ROWS * NT * 8;
    FOR_UNROLL (int r = 0; r < QRT; ++r) FOR_UNROLL (int t = 0; t < NT; ++t) FOR_UNROLL (int e = 0; e < 2; ++e)
        part[((sg * QRT + r) * NT + t) * 64 + lane * 2 + e] = acc[r][t].thread_elements()[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < QRT * NT * 64; i += 128) {
        const uint rt = i / (NT * 64), t = (i / 64) % NT, l = (i % 64) / 2, e = i % 2;
        const uint q = l / 4, rr = (q & 4) + ((l / 2) % 4), cc = (q & 2) * 2 + (l % 2) * 2 + e;
        const uint stride = QRT * NT * 64;
        const float v = ((part[i] + part[i + stride]) + part[i + 2 * stride]) + part[i + 3 * stride];
        red[(rt * 8 + rr) * (NT * 8) + t * 8 + cc] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // epilogue
    if (O.mode == 1) {  // 8 (gate, up) pairs x tokens
        for (uint i = tid; i < (QMM_ROWS / 2) * NT * 8; i += 128) {
            const uint pr = i / (NT * 8), tok = i % (NT * 8);
            if (tok >= m || row0 + 2 * pr >= rows) continue;
            const float g = bfr(red[(2 * pr) * (NT * 8) + tok]), u = bfr(red[(2 * pr + 1) * (NT * 8) + tok]);
            const float a = O.gate_cap * precise::tanh(g / O.gate_cap) * sigm(g) * (O.up_cap * precise::tanh(u / O.up_cap)) * A[O.gam_off + dst[tok]];
            A[O.y_off + dst[tok] * O.y_stride + row0 / 2 + pr] = bfr(a);
        }
    } else {
        for (uint i = tid; i < QMM_ROWS * NT * 8; i += 128) {
            const uint rr = i / (NT * 8), tok = i % (NT * 8);
            if (tok >= m || row0 + rr >= rows) continue;
            const float v = red[rr * (NT * 8) + tok];
            A[O.y_off + dst[tok] * O.y_stride + row0 + rr] = O.round ? bfr(v) : v;
        }
    }
}

// dense multi-segment linear on the MMA path: grid.x = segment row blocks of 16, grid.y = token blocks of NT*8
template <int NT>
kernel void qmm(constant LinP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[QMM_ROWS * NT * 8 + 4 * QRT * NT * 64];
    uint s = 0;
    while (s + 1 < P.nseg && tg.x >= P.tg_start[s + 1]) ++s;
    constant Seg & G = P.seg[s];
    const uint row0 = (tg.x - P.tg_start[s]) * QMM_ROWS, t0 = tg.y * NT * 8;
    if (t0 >= P.m) return;
    const uint m = min((uint) NT * 8, P.m - t0);
    uint xo[NT * 8], dst[NT * 8];
    FOR_UNROLL (int t = 0; t < NT * 8; ++t) { xo[t] = G.x_off + (t0 + t) * G.x_stride; dst[t] = t0 + t; }
    QmmOut O = { 0, G.y_off, G.y_stride, G.round, 0, 0, 0.f, 0.f };
    qmm_tile<NT>(Wt, G.w, G.s, G.b, G.type, G.K, G.rows, row0, A, xo, dst, m, O, red, tid, sg, lane);
}
template [[host_name("qmm_1")]] kernel void qmm<1>(constant LinP &, device const uchar *, device float *, uint2, ushort, ushort, ushort);
template [[host_name("qmm_4")]] kernel void qmm<4>(constant LinP &, device const uchar *, device float *, uint2, ushort, ushort, ushort);

// MoE on the MMA path over the expert work list (indirect grid: x = row blocks of 16, y = work items)
template <int NT>
kernel void moe_qmm(constant MoeP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                    device const int * I [[buffer(6)]], device const SlotPtr * Tab [[buffer(7)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[QMM_ROWS * NT * 8 + 4 * QRT * NT * 64];
    const uint wk = (uint) I[P.work_off + tg.y], e = wk >> 16, tile = wk & 0xFFFFu;
    const uint cnt = (uint) I[I_CNT + e], t0 = tile * NT * 8;
    const uint row0 = tg.x * QMM_ROWS;
    if (t0 >= cnt) return;
    const uint m = min((uint) NT * 8, cnt - t0), lbase = I_LIST + (uint) I[I_OFF + e] + t0;
    uint xo[NT * 8], dst[NT * 8];
    FOR_UNROLL (int t = 0; t < NT * 8; ++t) {
        const uint p = (uint) I[lbase + min((uint) t, m - 1)];
        dst[t] = p;
        xo[t] = P.x_off + (P.w13 ? p / P.k : p) * P.x_stride;
    }
    QmmOut O = { P.w13 ? 1u : 2u, P.y_off, P.y_stride, 1, P.gam_off, P.k, P.gate_cap, P.up_cap };
    device const uchar * Wb = Wt;
    u64 eo = e;
    if (P.paged) { Wb = Tab[I[I_SLOT + e]].p; eo = 0; }
    qmm_tile<NT>(Wb, P.w + eo * P.w_es, P.s + eo * P.s_es, P.b + eo * P.s_es, SEG_Q4, P.K, P.N, row0, A, xo, dst, m, O,
                 red, tid, sg, lane);
}
template [[host_name("moe_qmm_1")]] kernel void moe_qmm<1>(constant MoeP &, device const uchar *, device float *, device const int *, device const SlotPtr *, uint2, ushort, ushort, ushort);
template [[host_name("moe_qmm_2")]] kernel void moe_qmm<2>(constant MoeP &, device const uchar *, device float *, device const int *, device const SlotPtr *, uint2, ushort, ushort, ushort);

// ------------------------------------------------------------------------------------------------ row reductions
// threadgroup-wide sum of NV values per thread (256 threads = 8 simdgroups)
template <int NV>
inline void tg_sum(thread float * v, threadgroup float * red, ushort sg, ushort lane) {
    FOR_UNROLL (int i = 0; i < NV; ++i) v[i] = simd_sum(v[i]);
    if (lane == 0) FOR_UNROLL (int i = 0; i < NV; ++i) red[sg * NV + i] = v[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (int i = 0; i < NV; ++i) {
        float s = 0.f;
        FOR_UNROLL (int j = 0; j < 8; ++j) s += red[j * NV + i];
        v[i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DW 2304u
#define PER (DW / 256u)

// attn_res: depth attention over up to 6 residual sources with up to 3 pre-scaled queries; optional fused RMSNorm
kernel void attn_res(constant ResP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                     device const float * Cn [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    // every loop is fully unrolled over the static bounds (6 sources, 3 queries) with runtime guards, so the
    // per-thread arrays stay in registers; the arithmetic order is the plain n, j, q order
    threadgroup float red[8 * 24];
    const uint base = (P.row0 + row) * P.stride;
    const uint ns = P.n, nq = P.nq;
    float vals[6][PER];
    float part[24];
    FOR_UNROLL (int i = 0; i < 24; ++i) part[i] = 0.f;
    float qv[3][PER];
    FOR_UNROLL (uint q = 0; q < 3; ++q) if (q < nq) FOR_UNROLL (uint j = 0; j < PER; ++j) qv[q][j] = Cn[P.q_off + q * DW + tid + 256 * j];
    FOR_UNROLL (uint n = 0; n < 6; ++n) {
        if (n >= ns) break;
        const bool add = P.has_add && n == ns - 1;
        FOR_UNROLL (uint j = 0; j < PER; ++j) {
            const uint i = tid + 256 * j;
            float v = A[P.src[n] + base + i];
            if (add) v += A[P.add + base + i];
            vals[n][j] = v;
            part[n * 4] = fma(v, v, part[n * 4]);
            FOR_UNROLL (uint q = 0; q < 3; ++q) if (q < nq) part[n * 4 + 1 + q] = fma(v, qv[q][j], part[n * 4 + 1 + q]);
        }
    }
    tg_sum<24>(part, red, sg, lane);
    float coef[6][3];
    float rstd[6];
    FOR_UNROLL (uint n = 0; n < 6; ++n) if (n < ns) rstd[n] = rsqrt(part[n * 4] / float(DW) + 1e-6f);
    FOR_UNROLL (uint q = 0; q < 3; ++q) {
        if (q >= nq) break;
        float mx = -INFINITY;
        FOR_UNROLL (uint n = 0; n < 6; ++n) if (n < ns) mx = max(mx, part[n * 4 + 1 + q] * rstd[n]);
        float s = 0.f;
        float ex[6];
        FOR_UNROLL (uint n = 0; n < 6; ++n) if (n < ns) { ex[n] = exp(part[n * 4 + 1 + q] * rstd[n] - mx); s += ex[n]; }
        FOR_UNROLL (uint n = 0; n < 6; ++n) if (n < ns) coef[n][q] = ex[n] / s * rstd[n];
    }
    float out[3][PER];
    FOR_UNROLL (uint q = 0; q < 3; ++q) FOR_UNROLL (uint j = 0; j < PER; ++j) out[q][j] = 0.f;
    FOR_UNROLL (uint n = 0; n < 6; ++n) {
        if (n >= ns) break;
        FOR_UNROLL (uint j = 0; j < PER; ++j)
            FOR_UNROLL (uint q = 0; q < 3; ++q) if (q < nq) out[q][j] = fma(coef[n][q], vals[n][j], out[q][j]);
    }
    float ss[3] = { 0.f, 0.f, 0.f };
    FOR_UNROLL (uint q = 0; q < 3; ++q) {
        if (q >= nq) break;
        if (P.out[q] != ~0u) FOR_UNROLL (uint j = 0; j < PER; ++j) A[P.out[q] + base + tid + 256 * j] = out[q][j];
        FOR_UNROLL (uint j = 0; j < PER; ++j) ss[q] = fma(out[q][j], out[q][j], ss[q]);
    }
    if (P.norm_out[0] == ~0u) return;
    tg_sum<3>(ss, red, sg, lane);
    FOR_UNROLL (uint q = 0; q < 3; ++q) {
        if (q >= nq) break;
        if (P.norm_out[q] == ~0u) continue;
        const float r = rsqrt(ss[q] / float(DW) + P.eps);
        device const ushort * w = (device const ushort *) (Wt + P.norm_w[q]);
        FOR_UNROLL (uint j = 0; j < PER; ++j) {
            const uint i = tid + 256 * j;
            float y = out[q][j] * r;
            if (P.norm_w[q]) y *= bf(w[i]);
            A[P.norm_out[q] + base + i] = bfr(y);
        }
    }
}

// RMSNorm jobs (dim <= 4608, 256 threads per row)
kernel void rmsnorm(constant NormP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8 * 3];
    const uint base = (P.row0 + row) * P.stride;
    float ss[3] = { 0.f, 0.f, 0.f };
    for (uint j = 0; j < P.njob; ++j)
        for (uint i = tid; i < P.dim; i += 256) { const float v = A[P.job[j].in + base + i]; ss[j] = fma(v, v, ss[j]); }
    tg_sum<3>(ss, red, sg, lane);
    for (uint j = 0; j < P.njob; ++j) {
        const float r = rsqrt(ss[j] / float(P.dim) + P.eps);
        for (uint i = tid; i < P.dim; i += 256) {
            float y = A[P.job[j].in + base + i] * r;
            if (P.job[j].w) y *= P.wmode ? ((device const float *) (Wt + P.job[j].w))[i] : bf(((device const ushort *) (Wt + P.job[j].w))[i]);
            A[P.job[j].out + base + i] = P.round ? bfr(y) : y;
        }
    }
}

// loop controller, down projection: hid[j] = bf16(cat(rms(dest), rms(msg)) . down[j]); grid (8, T), simdgroup sg
// of threadgroup x computes output 8x + sg as one lane-strided fma chain then simd_sum (this exact order keeps the
// reference transcripts; a tree order flips near-tie tokens). STAGE: the normalized row is staged once in threadgroup
// memory (decode / verify); otherwise each lane normalizes on the fly (same values; keeps occupancy for prefill).
template <bool STAGE>
kernel void ctrl_down(constant CtrlP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8 * 2];
    threadgroup float xn[STAGE ? 2 * DW : 1];
    const uint base = tg.y * P.stride;
    device const float * d = A + P.dest + base;
    device const float * g = A + P.msg + base;
    float dv[PER], gv[PER];
    float ss[2] = { 0.f, 0.f };
    FOR_UNROLL (uint k = 0; k < PER; ++k) {
        dv[k] = d[tid + 256 * k]; gv[k] = g[tid + 256 * k];
        ss[0] = fma(dv[k], dv[k], ss[0]); ss[1] = fma(gv[k], gv[k], ss[1]);
    }
    tg_sum<2>(ss, red, sg, lane);
    const float rd = rsqrt(ss[0] / float(DW) + 1e-6f), rm = rsqrt(ss[1] / float(DW) + 1e-6f);
    const uint j = tg.x * 8 + sg;
    device const ushort * w = (device const ushort *) (Wt + P.down) + (ulong) j * 2 * DW;
    float acc = 0.f;
    if (STAGE) {
        FOR_UNROLL (uint k = 0; k < PER; ++k) { xn[tid + 256 * k] = bfr(dv[k] * rd); xn[DW + tid + 256 * k] = bfr(gv[k] * rm); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll_count(16)") for (uint k = 0; k < 2 * DW / 32; ++k) acc = fma(xn[lane + 32 * k], bf(w[lane + 32 * k]), acc);
    } else {
        for (uint i = lane; i < 2 * DW; i += 32) acc = fma(i < DW ? bfr(d[i] * rd) : bfr(g[i - DW] * rm), bf(w[i]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) A[P.hid + base + j] = bfr(acc);
}
template [[host_name("ctrl_down")]] kernel void ctrl_down<true>(constant CtrlP &, device const uchar *, device float *, uint2, ushort, ushort, ushort);
template [[host_name("ctrl_down_big")]] kernel void ctrl_down<false>(constant CtrlP &, device const uchar *, device float *, uint2, ushort, ushort, ushort);

// loop controller, mix: out = (1 - tanh(hid . forget[c])) * dest + tanh(hid . gain[c]) * msg  (f32)
kernel void ctrl_out(constant CtrlP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, base = gid.y * P.stride;
    if (c >= P.W) return;
    device const ushort * gw = (device const ushort *) (Wt + P.gain) + c * 64;
    device const ushort * fw = (device const ushort *) (Wt + P.forget) + c * 64;
    float gs = 0.f, fs = 0.f;
    for (uint j = 0; j < 64; ++j) {
        const float h = A[P.hid + base + j];
        gs = fma(h, bf(gw[j]), gs);
        fs = fma(h, bf(fw[j]), fs);
    }
    A[P.out + base + c] = (1.f - precise::tanh(fs)) * A[P.dest + base + c] + precise::tanh(gs) * A[P.msg + base + c];
}

// ------------------------------------------------------------------------------------------------ short convolutions
// One thread per (channel, row, job). Inputs of earlier rows in the same pass come from the pass buffer; older
// positions from the per-visit ring (R slots, position % R). Rows t >= wmin store their input into the ring.
inline float conv_x(constant ConvJob & J, device const float * A, uint t, uint c, uint k) {
    if (J.in_mode == CONV_IN_MOESUM) {
        float s = A[J.x_off + (t * k) * J.x_stride + c];
        for (uint j = 1; j < k; ++j) s += A[J.x_off + (t * k + j) * J.x_stride + c];
        return bfr(s);
    }
    return A[J.x_off + t * J.x_stride + c];
}

kernel void sconv(constant ConvP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                  device float * Rg [[buffer(5)]], uint3 gid [[thread_position_in_grid]]) {
    constant ConvJob & J = P.job[gid.z];
    const uint c = gid.x, t = gid.y;
    if (c >= J.C) return;
    const uint p = P.pos0 + t;
    if (P.store_only) {
        if (t >= P.wmin) Rg[J.ring_off + (p % P.R) * J.C + c] = conv_x(J, A, t, c, J.k);
        return;
    }
    float x[4];
    FOR_UNROLL (uint i = 0; i < 4; ++i) {
        if (i <= t) x[i] = conv_x(J, A, t - i, c, J.k);
        else if (p >= i) x[i] = Rg[J.ring_off + ((p - i) % P.R) * J.C + c];
        else x[i] = 0.f;
    }
    device const ushort * w = (device const ushort *) (Wt + J.w);
    float acc;
    if (!J.dynamic) {  // w [C][4]: lag i uses w[c][3 - i]
        acc = x[0] * bf(w[c * 4 + 3]);
        FOR_UNROLL (uint i = 1; i < 4; ++i) acc = acc + x[i] * bf(w[c * 4 + 3 - i]);
    } else {           // static_w [4][C] + dyn[t][head][4]
        const uint h = c / (J.C / J.heads);
        device const float * dy = A + J.dyn_off + t * J.dyn_stride + h * 4;
        acc = x[0] * (bf(w[c]) + dy[0]);
        FOR_UNROLL (uint i = 1; i < 4; ++i) acc = acc + x[i] * (bf(w[i * J.C + c]) + dy[i]);
    }
    float y = bfr((acc + x[0]) * J.scale);
    if (t >= P.wmin) Rg[J.ring_off + (p % P.R) * J.C + c] = x[0];
    if (J.res_mode == 1) y = bfr(A[J.res_a + t * P.stride + c] + y);
    else if (J.res_mode == 2) y = bfr(A[J.res_p + t * P.stride + c] + A[J.res_a + t * P.stride + c] + y);
    A[(J.res_mode ? J.res_out + t * P.stride : J.y_off + t * J.y_stride) + c] = y;
}

// ------------------------------------------------------------------------------------------------ q / k / v / rel
// one threadgroup per row: 24 q heads (l2 clip, scale, tau), 8 k heads (l2 clip) and 8 v heads (RMS) into the KV
// cache at position pos0 + t, 24 rel heads (16 wide, l2 clip, scale, tau)
#define NH 24u
#define NKV 8u
#define HD 128u
#define DR 16u
kernel void qk_post(constant QkP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                    device ushort * KV [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint p = P.pos0 + t;
    const float tau = 1.f + P.alpha * log(max(float(p + 1) / P.n_floor, 1.f));
    device const ushort * qs = (device const ushort *) (Wt + P.q_scale);
    device const ushort * rs = (device const ushort *) (Wt + P.rel_scale);
    for (uint job = sg; job < NH + 2 * NKV + NH; job += 8) {
        if (job < NH) {  // q
            float v[4], ss = 0.f;
            FOR_UNROLL (uint i = 0; i < 4; ++i) {
                const uint d = lane * 4 + i;
                v[i] = A[P.q_in + t * P.stride_in + job * HD + d] * bf(qs[job * HD + d]);
                ss = fma(v[i], v[i], ss);
            }
            const float f = min(P.qk_thr / (sqrt(simd_sum(ss)) + 1e-6f), 1.f);
            FOR_UNROLL (uint i = 0; i < 4; ++i) {
                float y = v[i] * f;
                if (P.global_) y = bfr(y) * tau;
                A[P.q_out + t * NH * HD + job * HD + lane * 4 + i] = bfr(y);
            }
        } else if (job < NH + NKV) {  // k
            const uint h = job - NH;
            float v[4], ss = 0.f;
            FOR_UNROLL (uint i = 0; i < 4; ++i) { v[i] = A[P.k_in + t * P.kv_stride_in + h * HD + lane * 4 + i]; ss = fma(v[i], v[i], ss); }
            const float f = min(P.qk_thr / (sqrt(simd_sum(ss)) + 1e-6f), 1.f);
            FOR_UNROLL (uint i = 0; i < 4; ++i) KV[P.kc_off + (p * NKV + h) * HD + lane * 4 + i] = f2bf(v[i] * f);
        } else if (job < NH + 2 * NKV) {  // v
            const uint h = job - NH - NKV;
            float v[4], ss = 0.f;
            FOR_UNROLL (uint i = 0; i < 4; ++i) { v[i] = A[P.v_in + t * P.kv_stride_in + h * HD + lane * 4 + i]; ss = fma(v[i], v[i], ss); }
            const float r = rsqrt(simd_sum(ss) / float(HD) + 1e-6f);
            FOR_UNROLL (uint i = 0; i < 4; ++i) KV[P.vc_off + (p * NKV + h) * HD + lane * 4 + i] = f2bf(v[i] * r);
        } else {  // rel
            const uint h = job - NH - 2 * NKV;
            const float v = lane < DR ? A[P.r_in + t * P.stride_in + h * DR + lane] * bf(rs[h * DR + lane]) : 0.f;
            const float f = min(P.rel_thr / (sqrt(simd_sum(v * v)) + 1e-6f), 1.f);
            float y = v * f;
            if (P.global_) y = bfr(y) * tau;
            if (lane < DR) A[P.r_out + t * NH * DR + h * DR + lane] = bfr(y);
        }
    }
}

// ------------------------------------------------------------------------------------------------ attention
// one simdgroup per (head, row): scores over the cached keys (lanes over keys) + relative bias (bf16(r . P[:, dist])),
// causal (+ sliding window on local layers), softmax, lse sink gate, output gate; o -> bf16
#define MAXCTX 1024u
kernel void attn(constant AttnP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                 device const ushort * KV [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                 ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]]) {
    // one threadgroup (8 simdgroups) per (head, row); key j belongs to thread j % 256 for the scores and to
    // simdgroup j % 8 for the value sum; partials combine in a fixed order, so a row's result depends only on its
    // position, never on how many rows share the pass
    threadgroup float qs[HD];
    threadgroup float sc[MAXCTX];
    threadgroup float red[8 * HD];
    const uint h = tg.x, t = tg.y, kvh = h / (NH / NKV), p = P.pos0 + t;
    if (tid < HD) qs[tid] = A[P.q_off + t * NH * HD + h * HD + tid];
    float r[DR];
    FOR_UNROLL (uint i = 0; i < DR; ++i) r[i] = A[P.r_off + t * NH * DR + h * DR + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lo = (P.local && p > P.window) ? p - P.window : 0;
    const uint n = p - lo + 1;
    device const ushort * Pr = (device const ushort *) (Wt + P.rel_proj);
    float mx = -INFINITY;
    for (uint j = tid; j < n; j += 256) {
        const uint key = lo + j;
        device const ushort4 * kp = (device const ushort4 *) (KV + P.kc_off + (key * NKV + kvh) * HD);
        float s = 0.f;
        for (uint d4 = 0; d4 < HD / 4; ++d4) {
            const ushort4 k4 = kp[d4];
            s = fma(qs[d4 * 4 + 0], bf(k4.x), s);
            s = fma(qs[d4 * 4 + 1], bf(k4.y), s);
            s = fma(qs[d4 * 4 + 2], bf(k4.z), s);
            s = fma(qs[d4 * 4 + 3], bf(k4.w), s);
        }
        s = s * 0.08838834764831845f;
        const uint dist = p - key;
        if (dist < P.extent) {
            float b = 0.f;
            FOR_UNROLL (uint i = 0; i < DR; ++i) b = fma(r[i], bf(Pr[i * P.extent + dist]), b);
            s = s + bfr(b);
        }
        sc[j] = s;
        mx = max(mx, s);
    }
    float mxa[1] = { mx };
    mxa[0] = simd_max(mxa[0]);
    if (lane == 0) red[sg] = mxa[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    FOR_UNROLL (uint i = 1; i < 8; ++i) mx = max(mx, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // softmax denominator in the lane-strided order of simdgroup 0 (j = lane, lane + 32, ...), then simd_sum
    if (sg == 0) {
        float la = 0.f;
        for (uint j = lane; j < n; j += 32) { const float e = exp(sc[j] - mx); sc[j] = e; la += e; }
        la = simd_sum(la);
        if (lane == 0) red[8] = la;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float l = red[8];
    // value sum: thread d < 128 runs one fma chain over the keys in order (the order of the reference-matched
    // single-simdgroup kernel; splitting the chain flips near-tie tokens)
    if (tid >= HD) return;
    float ov = 0.f;
    device const ushort * vp = KV + P.vc_off + (lo * NKV + kvh) * HD + tid;
    for (uint j = 0; j < n; ++j) ov = fma(sc[j] / l, bf(vp[j * NKV * HD]), ov);
    const float lse = mx + log(l);
    const float f = sigm(lse - A[P.sink_off + t * P.sink_stride + h]);
    const uint d = h * HD + tid;
    A[P.o_off + t * NH * HD + d] = bfr((ov * f) * sigm(A[P.gate_off + t * P.gate_stride + d]));
}

// ------------------------------------------------------------------------------------------------ MoE routing
// one threadgroup: per-row sigmoid(+bias) top-k, gates softmax(log sigmoid(logit)) * route_scale, then expert
// lists in pair order and the two work lists (gemm / matvec tiles) with their indirect dispatch sizes
#define TM_ROUTE 256u   // max rows per forward (decoder TM); k <= 8
kernel void route(constant RouteP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                  device int * I [[buffer(6)]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // phase 1: one simdgroup per row; lane owns experts lane, lane + 32, lane + 64. Each pick is the highest
    // score with ties to the lowest expert id (the serial strict-greater scan)
    threadgroup int tids[TM_ROUTE * 8];
    threadgroup uint cnt[128], off[128], w13o[128], w2o[128];
    device const float * bias = (device const float *) (Wt + P.bias);
    for (uint t = sg; t < P.T; t += 8) {
        device const float * lg = A + P.logit_off + t * P.E;
        float sc[3];
        FOR_UNROLL (uint i = 0; i < 3; ++i) {
            const uint e = lane + 32 * i;
            sc[i] = e < P.E ? sigm(lg[e]) + bias[e] : -INFINITY;
        }
        float ch[8];
        int ids[8];
        for (uint j = 0; j < P.k; ++j) {
            float bv = -INFINITY;
            uint bi = 0xFFFFu;
            FOR_UNROLL (uint i = 0; i < 3; ++i) if (sc[i] > bv) { bv = sc[i]; bi = lane + 32 * i; }
            const float m = simd_max(bv);
            const uint e = simd_min(bv == m ? bi : 0xFFFFu);
            ids[j] = (int) e;
            ch[j] = log(sigm(lg[e]));
            if (e % 32 == lane) sc[e / 32] = -INFINITY;
        }
        float mx = -INFINITY;
        for (uint j = 0; j < P.k; ++j) mx = max(mx, ch[j]);
        float s = 0.f;
        for (uint j = 0; j < P.k; ++j) { ch[j] = exp(ch[j] - mx); s += ch[j]; }
        if (lane == 0)
            for (uint j = 0; j < P.k; ++j) {
                I[I_IDS + t * P.k + j] = ids[j];
                tids[t * P.k + j] = ids[j];
                A[P.gam_out + t * P.k + j] = ch[j] / s * P.route_scale;
            }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase 2: thread e counts and lists expert e (pairs in ascending order); thread 0 does the 80-entry scans
    const uint np = P.T * P.k;
    if (tid < P.E) {
        uint c = 0;
        for (uint i = 0; i < np; ++i) c += tids[i] == (int) tid;
        cnt[tid] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint o = 0, w13 = 0, w2 = 0;
        for (uint e = 0; e < P.E; ++e) {
            off[e] = o; w13o[e] = w13; w2o[e] = w2;
            o += cnt[e];
            w13 += (cnt[e] + P.tile13 - 1) / P.tile13;
            w2 += (cnt[e] + P.tile2 - 1) / P.tile2;
        }
        I[I_IND + 0] = (int) P.rb13; I[I_IND + 1] = (int) w13; I[I_IND + 2] = 1;
        I[I_IND + 3] = (int) P.rb2;  I[I_IND + 4] = (int) w2;  I[I_IND + 5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P.E) {
        const uint e = tid, c = cnt[e];
        I[I_CNT + e] = (int) c;
        I[I_OFF + e] = (int) off[e];
        for (uint t0 = 0, w = w13o[e]; t0 < c; t0 += P.tile13) I[I_WORK13 + w++] = (int) ((e << 16) | (t0 / P.tile13));
        for (uint t0 = 0, w = w2o[e]; t0 < c; t0 += P.tile2) I[I_WORK2 + w++] = (int) ((e << 16) | (t0 / P.tile2));
        uint at = I_LIST + off[e];
        for (uint i = 0; i < np && at < I_LIST + off[e] + c; ++i)
            if (tids[i] == (int) e) I[at++] = (int) i;
    }
}

// ------------------------------------------------------------------------------------------------ embedding
kernel void embed(constant EmbP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                  device const int * I [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                  ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device float * out = A + P.out + t * P.stride;
    if (t >= P.aud_start && t < P.aud_start + P.n_aud) {
        for (uint i = tid; i < P.W; i += 256) out[i] = A[P.aud_off + (t - P.aud_start) * P.W + i];
        return;
    }
    const uint id = (uint) I[P.tok_off + t];
    device const uint * w = (device const uint *) (Wt + P.w) + (ulong) id * (P.W / 8);
    device const half * s = (device const half *) (Wt + P.s) + (ulong) id * (P.W / 64);
    device const half * b = (device const half *) (Wt + P.b) + (ulong) id * (P.W / 64);
    float e[PER];
    float ss[1] = { 0.f };
    FOR_UNROLL (uint j = 0; j < PER; ++j) {
        const uint i = tid + 256 * j;
        const float q = float((w[i / 8] >> (4 * (i % 8))) & 15u);
        e[j] = bfr(q * h2bf(s[i / 64]) + h2bf(b[i / 64]));
        ss[0] = fma(e[j], e[j], ss[0]);
    }
    tg_sum<1>(ss, red, sg, lane);
    const float r = rsqrt(ss[0] / float(P.W) + P.eps);
    device const ushort * nw = (device const ushort *) (Wt + P.norm_w);
    FOR_UNROLL (uint j = 0; j < PER; ++j) {
        const uint i = tid + 256 * j;
        out[i] = bfr(e[j] * r * bf(nw[i]));
    }
}

// ------------------------------------------------------------------------------------------------ argmax
// stage 1: per (chunk, row) best softcapped logit, ties to the lower id, banned ids skipped
kernel void argmax1(constant ArgP & P [[buffer(0)]], device float * A [[buffer(2)]], device int * I [[buffer(6)]],
                    uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup uint bi[8];
    const uint row = tg.y, c0 = tg.x * P.chunk, c1 = min(P.V, c0 + P.chunk);
    device float * lg = A + P.logit_off + row * P.logit_stride;
    device const int * ban = I + I_BAN + row * BAN_STRIDE;
    const int nb = ban[0];
    float best = -INFINITY;
    uint bidx = 0xFFFFFFFFu;
    for (uint i = c0 + tid; i < c1; i += 256) {
        const float v = P.softcap * precise::tanh(lg[i] / P.softcap);
        if (P.write_capped) lg[i] = v;
        bool banned = false;
        for (int b = 0; b < nb; ++b) banned = banned || ban[1 + b] == (int) i;
        if (!banned && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }
    }
    const float m = simd_max(best);
    uint cand = best == m ? bidx : 0xFFFFFFFFu;
    cand = simd_min(cand);
    if (lane == 0) { bv[sg] = m; bi[sg] = cand; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = bv[0];
        uint x = bi[0];
        for (uint s = 1; s < 8; ++s) if (bv[s] > b || (bv[s] == b && bi[s] < x)) { b = bv[s]; x = bi[s]; }
        I[I_PART + (row * P.nchunk + tg.x) * 2] = as_type<int>(b);
        I[I_PART + (row * P.nchunk + tg.x) * 2 + 1] = (int) x;
    }
}
kernel void argmax2(constant ArgP & P [[buffer(0)]], device int * I [[buffer(6)]], uint row [[thread_position_in_grid]]) {
    if (row >= P.rows) return;
    float b = -INFINITY;
    uint x = 0xFFFFFFFFu;
    for (uint c = 0; c < P.nchunk; ++c) {
        const float v = as_type<float>(I[I_PART + (row * P.nchunk + c) * 2]);
        const uint i = (uint) I[I_PART + (row * P.nchunk + c) * 2 + 1];
        if (v > b || (v == b && i < x)) { b = v; x = i; }
    }
    I[I_ARGMAX + row] = (int) x;
}

kernel void zero(constant uint2 & P [[buffer(0)]], device float * A [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < P.y) A[P.x + i] = 0.f;
}

// ------------------------------------------------------------------------------------------------ tiled GEMM
// C tile GEMM_BM x GEMM_BN (64 x 64) per threadgroup of 4 simdgroups, each a 32 x 32 quadrant (4 x 4 MMA tiles), K
// steps of 32 through threadgroup memory (float, 16 KB). A rows come from the arena (dense / tap-major conv im2col /
// mel chunks / conv_out gather); B rows are Q4_g64, bf16 or f32 weights (up to 3 row segments, e.g. q|k|v),
// dequantized exactly into float tiles. The k sum runs in ascending 8-wide MMA steps.
#define GBM GEMM_BM
#define GBN GEMM_BN
#define GBK 32u

inline float gemm_a(constant GemmP & P, device const float * A, uint row, uint k) {
    if (row >= P.M || k >= P.K) return 0.f;
    switch (P.amode) {
    case AM_DENSE: return A[P.a_off + row * P.a_stride + k];
    case AM_CONVT: {  // 3x3 stride-2 pad-1 conv over NHWC input, k = (kh*3 + kw)*Cin + c
        const uint wo = row % P.Wout, ho = (row / P.Wout) % P.Hout, c = row / (P.Wout * P.Hout);
        const uint tap = k / P.Cin, ci = k % P.Cin;
        const int hi = int(2 * ho + tap / 3) - 1, wi = int(2 * wo + tap % 3) - 1;
        if (hi < 0 || wi < 0 || hi >= int(P.Hin) || wi >= int(P.Win)) return 0.f;
        return A[P.a_off + ((c * P.Hin + hi) * P.Win + wi) * P.Cin + ci];
    }
    case AM_MEL: {  // Cin = 1, input (nc, 128, chunk) from mel [128][Tm], rounded to bf16 like the reference
        const uint wo = row % P.Wout, ho = (row / P.Wout) % P.Hout, c = row / (P.Wout * P.Hout);
        const uint kh = k / 3, kw = k % 3;
        const int hi = int(2 * ho + kh) - 1, wi = int(2 * wo + kw) - 1;
        if (hi < 0 || wi < 0 || hi >= int(P.Hin) || wi >= int(P.Win)) return 0.f;
        const uint tt = c * P.chunk + wi;
        return tt < P.Tm ? bfr(A[P.a_off + hi * P.Tm + tt]) : 0.f;
    }
    default: {      // AM_CONVOUT: row (c, ts), k = ch * F + f, input NHWC (nc, F=Hin, Ts=Win, C=Cin)
        const uint ts = row % P.Win, c = row / P.Win, ch = k / P.Hin, f = k % P.Hin;
        return A[P.a_off + ((c * P.Hin + f) * P.Win + ts) * P.Cin + ch];
    }
    }
}

// bf16 rounding (round), bias, GELU, residual / positional add, then the store (conv_out drops padded rows)
inline void gemm_epilogue(constant GemmP & P, device const uchar * Wt, device float * A, device const float * Cn,
                          uint row, uint col, float v) {
    if (P.out_mode == 1 && row / P.Win == P.nc - 1 && row % P.Win >= P.n_valid_last) return;
    const bool rnd = P.round != 0;
    if (rnd) v = bfr(v);
    if (P.bias_mode) {
        uint bs = 0, bn = col;
        if (P.seg_rows) { bs = min(col / P.seg_rows, 2u); bn = col - bs * P.seg_rows; }
        const float b = P.bias_mode == 1 ? bf(((device const ushort *) (Wt + P.bias_off[bs]))[bn])
                                         : ((device const float *) (Wt + P.bias_off[bs]))[bn];
        v = v + b;
        if (rnd) v = bfr(v);
    }
    if (P.gelu) v = gelu_r(v, rnd);
    if (P.res_mode == 1) { v = A[P.res_off + row * P.res_stride + col] + v; if (rnd) v = bfr(v); }
    else if (P.res_mode == 2) { v = v + Cn[P.res_off + (row % P.Win) * P.N + col]; if (rnd) v = bfr(v); }
    A[P.c_off + row * P.c_stride + col] = v;
}

kernel void gemm(constant GemmP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                 device const float * Cn [[buffer(3)]], device const uchar * Wb [[buffer(7)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[GBM * GBK + GBN * GBK];  // A and B tiles; reused as the 64 x 64 C tile
    const uint kbeg = P.ksplit > 1 ? tg.z * P.kchunk : 0, kend = P.ksplit > 1 ? min(P.K, kbeg + P.kchunk) : P.K;
    threadgroup float * As = sm;
    threadgroup float * Bs = sm + GBM * GBK;
    const uint n0 = tg.x * GBN, m0 = tg.y * GBM, mloc = min(GBM, P.M - m0);
    const uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;  // this simdgroup's quadrant
    simdgroup_float8x8 acc[4][4];
    FOR_UNROLL (uint i = 0; i < 4; ++i) FOR_UNROLL (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const uint lr = tid / 2, lk = (tid % 2) * 16;  // loaders: row lr of the A and B tiles, 16 k from lk
    const uint n = n0 + lr;
    uint seg = 0, nn = n;
    if (P.seg_rows) { seg = min(n / P.seg_rows, 2u); nn = n - seg * P.seg_rows; }
    device const uchar * Wsrc = P.wsplit ? Wb : Wt;
    for (uint k0 = kbeg; k0 < kend; k0 += GBK) {
        const uint k = k0 + lk;
        // A tile
        threadgroup float4 * a4 = (threadgroup float4 *) &As[lr * GBK + lk];
        if (P.amode == AM_DENSE && lr < mloc && k + 16 <= P.K) {
            device const float4 * src = (device const float4 *) (A + P.a_off + (m0 + lr) * P.a_stride + k);
            FOR_UNROLL (uint i = 0; i < 4; ++i) a4[i] = src[i];
        } else if (P.amode == AM_CONVT) {  // Cin % 16 == 0: the 16 k share one tap -> 4 float4 of channels
            const uint row = m0 + lr;
            const uint wo = row % P.Wout, ho = (row / P.Wout) % P.Hout, c = row / (P.Wout * P.Hout);
            const uint tap = k / P.Cin, ci = k % P.Cin;
            const int hi = int(2 * ho + tap / 3) - 1, wi = int(2 * wo + tap % 3) - 1;
            if (row < P.M && k < P.K && hi >= 0 && wi >= 0 && hi < int(P.Hin) && wi < int(P.Win)) {
                device const float4 * src = (device const float4 *) (A + P.a_off + ((c * P.Hin + hi) * P.Win + wi) * P.Cin + ci);
                FOR_UNROLL (uint i = 0; i < 4; ++i) a4[i] = src[i];
            } else {
                FOR_UNROLL (uint i = 0; i < 4; ++i) a4[i] = 0.f;
            }
        } else {
            FOR_UNROLL (uint i = 0; i < 16; ++i) As[lr * GBK + lk + i] = gemm_a(P, A, m0 + lr, k + i);
        }
        // B tile
        threadgroup float * bd = &Bs[lr * GBK + lk];
        if (n >= P.N) {
            FOR_UNROLL (uint i = 0; i < 16; ++i) bd[i] = 0.f;
        } else if (P.bmode == BM_Q4) {  // K % 64 == 0
            const uint K8 = P.K / 8, K64 = P.K / 64;
            const uint2 u = *((device const uint2 *) ((device const uint *) (Wsrc + P.b_off[seg]) + (ulong) nn * K8 + k / 8));
            const float s = h2bf(((device const half *) (Wsrc + P.s_off[seg]))[(ulong) nn * K64 + k / 64]);
            const float z = h2bf(((device const half *) (Wsrc + P.z_off[seg]))[(ulong) nn * K64 + k / 64]);
            FOR_UNROLL (uint i = 0; i < 8; ++i) {
                bd[i] = fma(float((u.x >> (4 * i)) & 15u), s, z);
                bd[8 + i] = fma(float((u.y >> (4 * i)) & 15u), s, z);
            }
        } else if (P.bmode == BM_BF16) {
            device const ushort * w = (device const ushort *) (Wsrc + P.b_off[seg]) + (ulong) nn * P.K;
            if (k + 16 <= P.K && (P.K % 8) == 0) {
                device const uint4 * w4 = (device const uint4 *) (w + k);
                FOR_UNROLL (uint j = 0; j < 2; ++j) {
                    const uint4 u = w4[j];
                    const uint uu[4] = { u.x, u.y, u.z, u.w };
                    FOR_UNROLL (uint i = 0; i < 4; ++i) {
                        bd[j * 8 + 2 * i] = as_type<float>(uu[i] << 16);
                        bd[j * 8 + 2 * i + 1] = as_type<float>(uu[i] & 0xFFFF0000u);
                    }
                }
            } else {
                FOR_UNROLL (uint i = 0; i < 16; ++i) bd[i] = k + i < P.K ? bf(w[k + i]) : 0.f;
            }
        } else {
            device const float * w = (device const float *) (Wsrc + P.b_off[seg]) + (ulong) nn * P.K;
            if (k + 16 <= P.K && (P.K % 4) == 0) {
                FOR_UNROLL (uint i = 0; i < 4; ++i) ((threadgroup float4 *) bd)[i] = ((device const float4 *) (w + k))[i];
            } else {
                FOR_UNROLL (uint i = 0; i < 16; ++i) bd[i] = k + i < P.K ? w[k + i] : 0.f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (uint kk = 0; kk < GBK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            FOR_UNROLL (uint i = 0; i < 4; ++i) simdgroup_load(a[i], &As[(sr + i * 8) * GBK + kk], GBK);
            FOR_UNROLL (uint j = 0; j < 4; ++j) simdgroup_load(b[j], &Bs[(sc + j * 8) * GBK + kk], GBK, ulong2(0, 0), true);
            FOR_UNROLL (uint i = 0; i < 4; ++i) FOR_UNROLL (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float * Cs = sm;  // 64 x 64
    FOR_UNROLL (uint i = 0; i < 4; ++i) FOR_UNROLL (uint j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &Cs[(sr + i * 8) * GBN + sc + j * 8], GBN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < GBM * GBN; idx += 128) {
        const uint i = idx / GBN, j = idx % GBN, row = m0 + i, col = n0 + j;
        if (i >= mloc || col >= P.N) continue;
        if (P.ksplit > 1) A[P.part_off + (tg.z * P.M + row) * P.N + col] = Cs[i * GBN + j];
        else gemm_epilogue(P, Wt, A, Cn, row, col, Cs[i * GBN + j]);
    }
}

// split-K finish: one thread per output, partial sums added in slice order, then the epilogue
kernel void gemm_reduce(constant GemmP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                        device const float * Cn [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x, row = gid.y;
    if (col >= P.N || row >= P.M) return;
    float v = A[P.part_off + row * P.N + col];
    for (uint z = 1; z < P.ksplit; ++z) v += A[P.part_off + (z * P.M + row) * P.N + col];
    gemm_epilogue(P, Wt, A, Cn, row, col, v);
}
