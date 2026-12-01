#version 460
// Tiled GEMM: C tile 32 x 64 per workgroup (128 threads, 4x4 outputs each), K steps of 64 through shared memory.
// A rows from the arena (dense / conv im2col / mel chunks / conv_out gather / MoE pair gather); B rows are Q4_g64,
// bf16 or f32 weights (up to 3 row segments, e.g. q|k|v), dequantized exactly into float tiles.
#include "common.glsl"
#define GBM 32u
#define GBN 64u
#define GBK 64u
#define LDA 65u
layout(local_size_x = 128) in;
layout(buffer_reference, scalar) readonly buffer PR { GemmP p; };
shared float As[GBM * LDA];
shared float Bs[GBN * LDA];

float gemm_a(PR P, uint row, uint k, uint mloc, uint lbase) {
    if (row >= mloc || k >= P.p.K) return 0.0;
    const uint am = P.p.amode;
    if (am == AM_DENSE) return A[P.p.a_off + row * P.p.a_stride + k];
    if (am == AM_GATHER) return A[P.p.a_off + (uint(IN[lbase + row]) / P.p.div) * P.p.a_stride + k];
    if (am == AM_CONV) {
        const uint Wout = P.p.Wout, Hout = P.p.Hout;
        const uint wo = row % Wout, ho = (row / Wout) % Hout, c = row / (Wout * Hout);
        const uint ci = k / 9, kh = (k % 9) / 3, kw = k % 3;
        const int hi = int(2 * ho + kh) - 1, wi = int(2 * wo + kw) - 1;
        if (hi < 0 || wi < 0 || hi >= int(P.p.Hin) || wi >= int(P.p.Win)) return 0.0;
        return A[P.p.a_off + ((c * P.p.Hin + uint(hi)) * P.p.Win + uint(wi)) * P.p.Cin + ci];
    }
    if (am == AM_MEL) {
        const uint Wout = P.p.Wout, Hout = P.p.Hout;
        const uint wo = row % Wout, ho = (row / Wout) % Hout, c = row / (Wout * Hout);
        const uint kh = k / 3, kw = k % 3;
        const int hi = int(2 * ho + kh) - 1, wi = int(2 * wo + kw) - 1;
        if (hi < 0 || wi < 0 || hi >= int(P.p.Hin) || wi >= int(P.p.Win)) return 0.0;
        const uint tt = c * P.p.chunk + uint(wi);
        return tt < P.p.Tm ? bfr(A[P.p.a_off + uint(hi) * P.p.Tm + tt]) : 0.0;
    }
    // AM_CONVOUT: row (c, ts), k = ch * F + f, input NHWC (nc, F=Hin, Ts=Win, C=Cin)
    const uint ts = row % P.p.Win, c = row / P.p.Win, ch = k / P.p.Hin, f = k % P.p.Hin;
    return A[P.p.a_off + ((c * P.p.Hin + f) * P.p.Win + ts) * P.p.Cin + ch];
}

void main() {
    PR P = PR(pc.prm);
    const uint tid = gl_LocalInvocationID.x;
    const uint n0 = gl_WorkGroupID.x * GBN;
    const uint amode = P.p.amode, Kd = P.p.K, Nd = P.p.N;
    uint m0 = 0, mloc, lbase = 0;
    uint64_t bw[3], bs[3], bz[3];
    for (int i = 0; i < 3; ++i) { bw[i] = P.p.b_off[i]; bs[i] = P.p.s_off[i]; bz[i] = P.p.z_off[i]; }
    if (amode == AM_GATHER) {
        const MoeWork wk = P.p.work[gl_WorkGroupID.y];
        mloc = wk.cnt;
        lbase = wk.list_off;
        bw[0] = wk.w; bs[0] = wk.s; bz[0] = wk.b;
    } else {
        m0 = gl_WorkGroupID.y * GBM;
        mloc = min(GBM, P.p.M - m0);
    }
    const uint arow0 = amode == AM_GATHER ? 0 : m0;
    const uint ty = tid / 16, tx = tid % 16;
    precise float acc[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = 0.0;
    const uint ar = tid / 4, ak = (tid % 4) * 16;
    const uint br = tid / 2, bk = (tid % 2) * 32;
    const uint n = n0 + br;
    uint seg = 0, nn = n;
    if (P.p.seg_rows != 0) { seg = min(n / P.p.seg_rows, 2u); nn = n - seg * P.p.seg_rows; }
    const uint bmode = P.p.bmode;
    for (uint k0 = 0; k0 < Kd; k0 += GBK) {
        if (amode == AM_DENSE && ar < mloc && k0 + GBK <= Kd) {
            V4 src = V4(pc.arena + uint64_t(P.p.a_off + (arow0 + ar) * P.p.a_stride + k0 + ak) * 4ul);
            for (uint i = 0; i < 4; ++i) {
                const vec4 v = src.v[i];
                As[ar * LDA + ak + 4 * i] = v.x; As[ar * LDA + ak + 4 * i + 1] = v.y;
                As[ar * LDA + ak + 4 * i + 2] = v.z; As[ar * LDA + ak + 4 * i + 3] = v.w;
            }
        } else {
            for (uint i = 0; i < 16; ++i)
                As[ar * LDA + ak + i] = amode == AM_GATHER ? gemm_a(P, ar, k0 + ak + i, mloc, lbase)
                                                           : gemm_a(P, arow0 + ar, k0 + ak + i, P.p.M, 0);
        }
        const uint bd = br * LDA + bk;
        if (n >= Nd) {
            for (uint i = 0; i < 32; ++i) Bs[bd + i] = 0.0;
        } else if (bmode == BM_Q4) {
            const uint K8 = Kd / 8, K64 = Kd / 64;
            const uvec4 u = UV4(bw[seg] + (uint64_t(nn) * K8 + (k0 + bk) / 8) * 4ul).v[0];
            const float s = h2bf(H16(bs[seg]).v[nn * K64 + k0 / 64]);
            const float z = h2bf(H16(bz[seg]).v[nn * K64 + k0 / 64]);
            const uint uu[4] = uint[4](u.x, u.y, u.z, u.w);
            for (uint j = 0; j < 4; ++j) for (uint i = 0; i < 8; ++i) Bs[bd + j * 8 + i] = fma(float((uu[j] >> (4 * i)) & 15u), s, z);
        } else if (bmode == BM_BF16) {
            const uint64_t wb = bw[seg] + uint64_t(nn) * Kd * 2ul;
            if (k0 + bk + 32 <= Kd && (Kd % 8) == 0) {
                UV4 w4 = UV4(wb + uint64_t(k0 + bk) * 2ul);
                for (uint j = 0; j < 4; ++j) {
                    const uvec4 u = w4.v[j];
                    const uint uu[4] = uint[4](u.x, u.y, u.z, u.w);
                    for (uint i = 0; i < 4; ++i) {
                        Bs[bd + j * 8 + 2 * i] = uintBitsToFloat(uu[i] << 16);
                        Bs[bd + j * 8 + 2 * i + 1] = uintBitsToFloat(uu[i] & 0xFFFF0000u);
                    }
                }
            } else {
                U16 w = U16(wb);
                for (uint i = 0; i < 32; ++i) { const uint k = k0 + bk + i; Bs[bd + i] = k < Kd ? bf(uint(w.v[k])) : 0.0; }
            }
        } else {
            F32 w = F32(bw[seg] + uint64_t(nn) * Kd * 4ul);
            for (uint i = 0; i < 32; ++i) { const uint k = k0 + bk + i; Bs[bd + i] = k < Kd ? w.v[k] : 0.0; }
        }
        barrier();
        for (uint kk = 0; kk < GBK; ++kk) {
            float a[4], b[4];
            for (uint i = 0; i < 4; ++i) a[i] = As[(ty * 4 + i) * LDA + kk];
            for (uint j = 0; j < 4; ++j) b[j] = Bs[(tx * 4 + j) * LDA + kk];
            for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier();
    }
    // C tile (32 x 64) through shared memory (Bs reused)
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) Bs[(ty * 4 + i) * GBN + tx * 4 + j] = acc[i][j];
    barrier();
    const bool rnd = P.p.rnd != 0;
    if (amode == AM_GATHER) {
        if (P.p.swiglu != 0) {
            for (uint idx = tid; idx < GBM * GBN / 2; idx += 128) {
                const uint i = idx / (GBN / 2), j = idx % (GBN / 2);
                if (i >= mloc || n0 + 2 * j >= Nd) continue;
                const uint p = uint(IN[lbase + i]);
                const float g = bfr(Bs[i * GBN + 2 * j]), u = bfr(Bs[i * GBN + 2 * j + 1]);
                const float a = P.p.gate_cap * tanh_p(g / P.p.gate_cap) * sigm(g) * (P.p.up_cap * tanh_p(u / P.p.up_cap)) * A[P.p.gam_off + p];
                A[P.p.c_off + p * P.p.c_stride + n0 / 2 + j] = bfr(a);
            }
        } else {
            for (uint idx = tid; idx < GBM * GBN; idx += 128) {
                const uint i = idx / GBN, j = idx % GBN;
                if (i >= mloc || n0 + j >= Nd) continue;
                const uint p = uint(IN[lbase + i]);
                A[P.p.c_off + p * P.p.c_stride + n0 + j] = bfr(Bs[i * GBN + j]);
            }
        }
        return;
    }
    for (uint idx = tid; idx < GBM * GBN; idx += 128) {
        const uint i = idx / GBN, j = idx % GBN, row = m0 + i, col = n0 + j;
        if (i >= mloc || col >= Nd) continue;
        if (P.p.out_mode == 1 && row / P.p.Win == P.p.nc - 1 && row % P.p.Win >= P.p.n_valid_last) continue;
        float v = Bs[i * GBN + j];
        if (rnd) v = bfr(v);
        if (P.p.bias_mode != 0) {
            uint bsg = 0, bn = col;
            if (P.p.seg_rows != 0) { bsg = min(col / P.p.seg_rows, 2u); bn = col - bsg * P.p.seg_rows; }
            const float b = P.p.bias_mode == 1 ? bf(uint(U16(P.p.bias_off[bsg]).v[bn])) : F32(P.p.bias_off[bsg]).v[bn];
            v = v + b;
            if (rnd) v = bfr(v);
        }
        if (P.p.gelu != 0) v = gelu_r(v, rnd);
        if (P.p.res_mode == 1) { v = A[P.p.res_off + row * P.p.res_stride + col] + v; if (rnd) v = bfr(v); }
        else if (P.p.res_mode == 2) { v = v + CN[P.p.res_off + (row % P.p.Win) * Nd + col]; if (rnd) v = bfr(v); }
        A[P.p.c_off + row * P.p.c_stride + col] = v;
    }
}
