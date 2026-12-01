#version 460
// Kernel micro-benchmarks over one Q4_g64 matrix (rows x K): the read roofline and the naive baselines.
// The production kernels (lin_*, moe_*) are benchmarked directly by the host.
#include "common.glsl"
layout(buffer_reference, scalar) readonly buffer PR { BenchP p; };

#ifdef K_READ
// pure streaming read of rows*K/2 bytes as uvec4 (XOR-folded so nothing is optimized away)
layout(local_size_x = 256) in;
void main() {
    PR P = PR(pc.prm);
    const uint n16 = P.p.rows * (P.p.K / 32);  // uvec4 count
    UV4 W = UV4(P.p.w);
    uvec4 acc = uvec4(0);
    for (uint i = gl_GlobalInvocationID.x; i < n16; i += gl_NumWorkGroups.x * 256u) acc ^= W.v[i];
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9E3779B9u) A[P.p.y_off] = 1.0;
}
#endif

#ifdef K_NAIVE
// naive baseline: one thread per output row, scalar u32 loads (8 nibbles), up to 16 tokens
layout(local_size_x = 64) in;
void main() {
    PR P = PR(pc.prm);
    const uint row = gl_GlobalInvocationID.x;
    if (row >= P.p.rows) return;
    const uint K = P.p.K, m = P.p.m;
    U32 W = U32(P.p.w);
    H16 S = H16(P.p.s), B = H16(P.p.b);
    float acc[16];
    for (int t = 0; t < 16; ++t) acc[t] = 0.0;
    for (uint g = 0; g < K / 64; ++g) {
        const float s = float(S.v[row * (K / 64) + g]), b = float(B.v[row * (K / 64) + g]);
        for (uint j = 0; j < 8; ++j) {
            const uint w = W.v[row * (K / 8) + g * 8 + j];
            for (uint i = 0; i < 8; ++i) {
                const float wv = float((w >> (4 * i)) & 15u) * s + b;
                const uint k = g * 64 + j * 8 + i;
                for (uint t = 0; t < m; ++t) acc[t] += wv * A[P.p.x_off + t * K + k];
            }
        }
    }
    for (uint t = 0; t < m; ++t) A[P.p.y_off + t * P.p.rows + row] = acc[t];
}
#endif

#ifdef K_GEMV_R
// M=1 candidate: subgroup per NRV rows, lane owns 16-wide K chunks (uvec2), x chunk loaded once and reused across
// rows, weights unpacked on the fly (no materialized dequant arrays -> low register pressure, high occupancy)
layout(local_size_x = 64) in;
void main() {
    PR P = PR(pc.prm);
    const uint lane = gl_SubgroupInvocationID;
    const uint row0 = (gl_WorkGroupID.x * 4u + gl_SubgroupID) * NRV;
    const uint K = P.p.K, nch = K >> 4, ng = K >> 6, rows = P.p.rows;
    if (row0 >= rows) return;
    UV2 W = UV2(P.p.w);
    H16 S = H16(P.p.s), B = H16(P.p.b);
    precise float acc[NRV];
    for (int r = 0; r < NRV; ++r) acc[r] = 0.0;
    for (uint c = lane; c < nch; c += 16) {
        V4 xp = V4(pc.arena + uint64_t(P.p.x_off + c * 16) * 4ul);
        const vec4 x0 = xp.v[0], x1 = xp.v[1], x2 = xp.v[2], x3 = xp.v[3];
        const float xv[16] = float[16](x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                       x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w);
        precise float xs = xv[0];
        for (int i = 1; i < 16; ++i) xs += xv[i];
        const uint g = c >> 2;
        uvec2 w[NRV];
        for (int r = 0; r < NRV; ++r) w[r] = W.v[min(row0 + r, rows - 1) * nch + c];
        for (int r = 0; r < NRV; ++r) {
            const uint rr = min(row0 + r, rows - 1);
            precise float d = 0.0;
            for (int i = 0; i < 8; ++i) d = fma(xv[i], float((w[r].x >> (4 * i)) & 15u), d);
            for (int i = 0; i < 8; ++i) d = fma(xv[8 + i], float((w[r].y >> (4 * i)) & 15u), d);
            precise float a = acc[r];
            a = fma(h2bf(S.v[rr * ng + g]), d, a);
            a = fma(h2bf(B.v[rr * ng + g]), xs, a);
            acc[r] = a;
        }
    }
    for (int r = 0; r < NRV; ++r) {
        const float v = subgroupAdd(acc[r]);
        if (lane == 0 && row0 + r < rows) A[P.p.y_off + row0 + r] = bfr(v);
    }
}
#endif

#ifdef K_GEMV_V4
// M=1 candidate: lane owns 32-wide K chunks (uvec4 128-bit loads), NRV rows per subgroup
layout(local_size_x = 64) in;
void main() {
    PR P = PR(pc.prm);
    const uint lane = gl_SubgroupInvocationID;
    const uint row0 = (gl_WorkGroupID.x * 4u + gl_SubgroupID) * NRV;
    const uint K = P.p.K, nch = K >> 5, ng = K >> 6, rows = P.p.rows;
    if (row0 >= rows) return;
    UV4 W = UV4(P.p.w);
    H16 S = H16(P.p.s), B = H16(P.p.b);
    precise float acc[NRV];
    for (int r = 0; r < NRV; ++r) acc[r] = 0.0;
    for (uint c = lane; c < nch; c += 16) {
        V4 xp = V4(pc.arena + uint64_t(P.p.x_off + c * 32) * 4ul);
        float xv[32];
        for (int j = 0; j < 8; ++j) { const vec4 t = xp.v[j]; xv[4 * j] = t.x; xv[4 * j + 1] = t.y; xv[4 * j + 2] = t.z; xv[4 * j + 3] = t.w; }
        precise float xs = xv[0];
        for (int i = 1; i < 32; ++i) xs += xv[i];
        const uint g = c >> 1;
        for (int r = 0; r < NRV; ++r) {
            const uint rr = min(row0 + r, rows - 1);
            const uvec4 w = W.v[rr * nch + c];
            precise float d = 0.0;
            for (int i = 0; i < 8; ++i) d = fma(xv[i], float((w.x >> (4 * i)) & 15u), d);
            for (int i = 0; i < 8; ++i) d = fma(xv[8 + i], float((w.y >> (4 * i)) & 15u), d);
            for (int i = 0; i < 8; ++i) d = fma(xv[16 + i], float((w.z >> (4 * i)) & 15u), d);
            for (int i = 0; i < 8; ++i) d = fma(xv[24 + i], float((w.w >> (4 * i)) & 15u), d);
            precise float a = acc[r];
            a = fma(h2bf(S.v[rr * ng + g]), d, a);
            a = fma(h2bf(B.v[rr * ng + g]), xs, a);
            acc[r] = a;
        }
    }
    for (int r = 0; r < NRV; ++r) {
        const float v = subgroupAdd(acc[r]);
        if (lane == 0 && row0 + r < rows) A[P.p.y_off + row0 + r] = bfr(v);
    }
}
#endif
