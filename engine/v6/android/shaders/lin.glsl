#version 460
// Multi-segment linear (matvec family): y[t][r] = x[t] . W[r] for up to MT tokens and NR rows per subgroup.
// Lane l of a 16-wide subgroup owns the 16-element K chunks l, l+16, ...; per chunk d = sum q_i x_i (fma chain),
// acc = fma(scale, d, acc), acc = fma(bias, sum x_i, acc); then subgroupAdd. Q4_g64 rows: K/8 u32 (8 LSB-first
// nibbles), K/64 f16 scales and biases, w = q * scale + bias. grid.x walks the segments' row blocks, grid.y token
// tiles of MT. The per-token arithmetic does not depend on MT or NR, so every variant is bit-identical per token.
// DQ (prefill): MLX qmm numerics, weights dequantized to bf16 first (w = bf16(bf16(q*s) + z)), then x.w ascending.
#include "common.glsl"
layout(local_size_x = 64) in;
layout(buffer_reference, scalar) readonly buffer LinPR { LinP p; };

void main() {
    LinPR P = LinPR(pc.prm);
    const uint tgx = gl_WorkGroupID.x, tgy = gl_WorkGroupID.y;
    const uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint nseg = P.p.nseg;
    uint s = 0;
    while (s + 1 < nseg && tgx >= P.p.tg_start[s + 1]) ++s;
    const Seg G = P.p.seg[s];
    const uint row0 = ((tgx - P.p.tg_start[s]) * 4u + sg) * NR;
    const uint t0 = tgy * MT;
    if (row0 >= G.rows || t0 >= P.p.m) return;
    const uint m = min(uint(MT), P.p.m - t0);
    precise float acc[NR * MT];
    UNROLL for (int i = 0; i < NR * MT; ++i) acc[i] = 0.0;
    const uint K = G.K, nch = K >> 4;
    const uint xbase = G.x_off + t0 * G.x_stride, xstr = G.x_stride;
    if (G.type == SEG_Q4) {
        const uint ng = K >> 6;
        UV2 W = UV2(G.w);
        H16 S = H16(G.s), B = H16(G.b);
        for (uint c = lane; c < nch; c += 16) {
            const uint g = c >> 2;
            float q[NR][16];
            float sc[NR], bi[NR];
            UNROLL for (int r = 0; r < NR; ++r) {
                const uint rr = min(row0 + r, G.rows - 1);
                const uvec2 w = W.v[rr * nch + c];
                UNROLL for (int i = 0; i < 8; ++i) {
                    q[r][i] = float((w.x >> (4 * i)) & 15u);
                    q[r][8 + i] = float((w.y >> (4 * i)) & 15u);
                }
                sc[r] = h2bf(S.v[rr * ng + g]);
                bi[r] = h2bf(B.v[rr * ng + g]);
#ifdef DQ
                UNROLL for (int i = 0; i < 16; ++i) q[r][i] = bfr(bfr(q[r][i] * sc[r]) + bi[r]);
#endif
            }
            UNROLL for (int t = 0; t < MT; ++t) {
                if (t < int(m)) {
                    const uint xo = xbase + t * xstr + c * 16;
                    const vec4 x0 = A4[xo >> 2], x1 = A4[(xo >> 2) + 1], x2 = A4[(xo >> 2) + 2], x3 = A4[(xo >> 2) + 3];
                    const float xv[16] = float[16](x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                                   x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w);
#ifdef DQ
                    UNROLL for (int r = 0; r < NR; ++r) {
                        precise float a = acc[r * MT + t];
                        UNROLL for (int i = 0; i < 16; ++i) a = fma(xv[i], q[r][i], a);
                        acc[r * MT + t] = a;
                    }
#else
                    precise float xs = xv[0];
                    UNROLL for (int i = 1; i < 16; ++i) xs += xv[i];
                    UNROLL for (int r = 0; r < NR; ++r) {
                        precise float d = 0.0;
                        UNROLL for (int i = 0; i < 16; ++i) d = fma(xv[i], q[r][i], d);
                        precise float a = acc[r * MT + t];
                        a = fma(sc[r], d, a);
                        a = fma(bi[r], xs, a);
                        acc[r * MT + t] = a;
                    }
#endif
                }
            }
        }
    } else {
        UV4 W = UV4(G.w);
        for (uint c = lane; c < nch; c += 16) {
            float w[NR][16];
            UNROLL for (int r = 0; r < NR; ++r) {
                const uint rr = min(row0 + r, G.rows - 1);
                const uvec4 a = W.v[rr * (K >> 3) + 2 * c], b = W.v[rr * (K >> 3) + 2 * c + 1];
                const uint u[8] = uint[8](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
                UNROLL for (int i = 0; i < 8; ++i) {
                    w[r][2 * i] = uintBitsToFloat(u[i] << 16);
                    w[r][2 * i + 1] = uintBitsToFloat(u[i] & 0xFFFF0000u);
                }
            }
            UNROLL for (int t = 0; t < MT; ++t) {
                if (t < int(m)) {
                    const uint xo = xbase + t * xstr + c * 16;
                    const vec4 x0 = A4[xo >> 2], x1 = A4[(xo >> 2) + 1], x2 = A4[(xo >> 2) + 2], x3 = A4[(xo >> 2) + 3];
                    const float xv[16] = float[16](x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                                   x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w);
                    UNROLL for (int r = 0; r < NR; ++r) {
                        precise float d = 0.0;
                        UNROLL for (int i = 0; i < 16; ++i) d = fma(xv[i], w[r][i], d);
                        acc[r * MT + t] += d;
                    }
                }
            }
        }
    }
    UNROLL for (int r = 0; r < NR; ++r) {
        UNROLL for (int t = 0; t < MT; ++t) {
            const float v = subgroupAdd(acc[r * MT + t]);
            if (lane == 0 && t < int(m) && row0 + r < G.rows)
                A[G.y_off + (t0 + t) * G.y_stride + row0 + r] = G.rnd != 0 ? bfr(v) : v;
        }
    }
}
