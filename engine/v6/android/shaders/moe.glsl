#version 460
// MoE matvec over the CPU-built expert work list (grid: x = row blocks of 8, y = work items). Each work item is
// one resident expert (LRU slot addresses) with up to MT of its (token, k) pairs. w13 (fused SwiGLU): 2 rows
// (gate 2i, up 2i+1) -> a[pair][i]; w2: d[pair][row]. Same per-token arithmetic as lin.glsl.
#include "common.glsl"
layout(local_size_x = 64) in;
layout(buffer_reference, scalar) readonly buffer MoePR { MoeP p; };

void main() {
    MoePR P = MoePR(pc.prm);
    const uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const MoeWork wk = P.p.work[gl_WorkGroupID.y];
    const uint row0 = (gl_WorkGroupID.x * 4u + sg) * 2u;
    const uint N = P.p.N, K = P.p.K, kk = P.p.k, w13 = P.p.w13;
    if (row0 >= N) return;
    const uint m = min(uint(MT), wk.cnt);
    uint xo[MT];
    uint pr[MT];
    for (int t = 0; t < MT; ++t) {
        const uint p = uint(IN[wk.list_off + min(uint(t), m - 1)]);
        pr[t] = p;
        xo[t] = P.p.x_off + (w13 != 0 ? p / kk : p) * P.p.x_stride;
    }
    precise float acc[2 * MT];
    for (int i = 0; i < 2 * MT; ++i) acc[i] = 0.0;
    const uint nch = K >> 4, ng = K >> 6;
    UV2 W = UV2(wk.w);
    H16 S = H16(wk.s), B = H16(wk.b);
    for (uint c = lane; c < nch; c += 16) {
        const uint g = c >> 2;
        float q[2][16];
        float sc[2], bi[2];
        for (int r = 0; r < 2; ++r) {
            const uint rr = row0 + r;
            const uvec2 w = W.v[rr * nch + c];
            for (int i = 0; i < 8; ++i) {
                q[r][i] = float((w.x >> (4 * i)) & 15u);
                q[r][8 + i] = float((w.y >> (4 * i)) & 15u);
            }
            sc[r] = h2bf(S.v[rr * ng + g]);
            bi[r] = h2bf(B.v[rr * ng + g]);
#ifdef DQ
            for (int i = 0; i < 16; ++i) q[r][i] = bfr(bfr(q[r][i] * sc[r]) + bi[r]);
#endif
        }
        for (int t = 0; t < MT; ++t) {
            if (t < int(m)) {
                V4 xp = V4(pc.arena + uint64_t(xo[t] + c * 16) * 4ul);
                const vec4 x0 = xp.v[0], x1 = xp.v[1], x2 = xp.v[2], x3 = xp.v[3];
                const float xv[16] = float[16](x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                               x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w);
#ifdef DQ  // prefill numerics: dequantize first (w = q*s + z), then ascending fma (as the tiled gemm)
                for (int r = 0; r < 2; ++r) {
                    precise float a = acc[r * MT + t];
                    for (int i = 0; i < 16; ++i) a = fma(xv[i], q[r][i], a);
                    acc[r * MT + t] = a;
                }
#else
                precise float xs = xv[0];
                for (int i = 1; i < 16; ++i) xs += xv[i];
                for (int r = 0; r < 2; ++r) {
                    precise float d = 0.0;
                    for (int i = 0; i < 16; ++i) d = fma(xv[i], q[r][i], d);
                    precise float a = acc[r * MT + t];
                    a = fma(sc[r], d, a);
                    a = fma(bi[r], xs, a);
                    acc[r * MT + t] = a;
                }
#endif
            }
        }
    }
    for (int t = 0; t < MT; ++t) {
        const float v0 = subgroupAdd(acc[t]), v1 = subgroupAdd(acc[MT + t]);
        if (lane == 0 && t < int(m)) {
            const uint p = pr[t];
            if (w13 != 0) {
                const float g = bfr(v0), u = bfr(v1);
                const float a = P.p.gate_cap * tanh_p(g / P.p.gate_cap) * sigm(g) * (P.p.up_cap * tanh_p(u / P.p.up_cap)) * A[P.p.gam_off + p];
                A[P.p.y_off + p * P.p.y_stride + row0 / 2] = bfr(a);
            } else {
                A[P.p.y_off + p * P.p.y_stride + row0] = bfr(v0);
                A[P.p.y_off + p * P.p.y_stride + row0 + 1] = bfr(v1);
            }
        }
    }
}
