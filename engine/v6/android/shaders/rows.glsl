#version 460
// Row kernels (256 threads = 16 subgroups of 16): attn_res, rmsnorm, ctrl_down, ctrl_out, layernorm.
// Built once per entry with -DK_<NAME>.
#include "common.glsl"
#define DW 2304u
#define PER 9u  // DW / 256

shared float red[16 * 24];

// workgroup-wide sums of NV values per thread
#define TG_SUM(v, NV)                                                         \
    {                                                                         \
        for (int i_ = 0; i_ < NV; ++i_) v[i_] = subgroupAdd(v[i_]);           \
        if (gl_SubgroupInvocationID == 0)                                     \
            for (int i_ = 0; i_ < NV; ++i_) red[gl_SubgroupID * NV + i_] = v[i_]; \
        barrier();                                                            \
        for (int i_ = 0; i_ < NV; ++i_) {                                     \
            precise float s_ = 0.0;                                           \
            for (int j_ = 0; j_ < 16; ++j_) s_ += red[j_ * NV + i_];          \
            v[i_] = s_;                                                       \
        }                                                                     \
        barrier();                                                            \
    }

layout(local_size_x = 256) in;

#ifdef K_ATTN_RES
layout(buffer_reference, scalar) readonly buffer PR { ResP p; };
void main() {
    PR P = PR(pc.prm);
    const uint tid = gl_LocalInvocationID.x;
    const uint row = gl_WorkGroupID.x;
    const uint n = P.p.n, nq = P.p.nq;
    const bool has_add = P.p.has_add != 0;
    const uint base = (P.p.row0 + row) * P.p.stride;
    precise float part[24];
    for (int i = 0; i < 24; ++i) part[i] = 0.0;
    for (uint s = 0; s < n; ++s) {
        const bool add = has_add && s == n - 1;
        const uint src = P.p.src[s];
        for (uint j = 0; j < PER; ++j) {
            const uint i = tid + 256 * j;
            precise float v = A[src + base + i];
            if (add) v += A[P.p.add + base + i];
            part[s * 4] = fma(v, v, part[s * 4]);
            for (uint q = 0; q < nq; ++q) part[s * 4 + 1 + q] = fma(v, CN[P.p.q_off + q * DW + i], part[s * 4 + 1 + q]);
        }
    }
    TG_SUM(part, 24);
    float coef[6][3];
    float rstd[6];
    for (uint s = 0; s < n; ++s) rstd[s] = inversesqrt(part[s * 4] / float(DW) + 1e-6);
    for (uint q = 0; q < nq; ++q) {
        float mx = -1.0 / 0.0;
        for (uint s = 0; s < n; ++s) mx = max(mx, part[s * 4 + 1 + q] * rstd[s]);
        float sum = 0.0;
        float ex[6];
        for (uint s = 0; s < n; ++s) { ex[s] = exp(part[s * 4 + 1 + q] * rstd[s] - mx); sum += ex[s]; }
        for (uint s = 0; s < n; ++s) coef[s][q] = ex[s] / sum * rstd[s];
    }
    precise float o[3][PER];
    for (uint q = 0; q < 3; ++q) for (uint j = 0; j < PER; ++j) o[q][j] = 0.0;
    for (uint s = 0; s < n; ++s) {
        const bool add = has_add && s == n - 1;
        const uint src = P.p.src[s];
        for (uint j = 0; j < PER; ++j) {
            const uint i = tid + 256 * j;
            precise float v = A[src + base + i];
            if (add) v += A[P.p.add + base + i];
            for (uint q = 0; q < nq; ++q) o[q][j] = fma(coef[s][q], v, o[q][j]);
        }
    }
    precise float ss[3] = float[3](0.0, 0.0, 0.0);
    for (uint q = 0; q < nq; ++q) {
        if (P.p.sout[q] != ~0u) for (uint j = 0; j < PER; ++j) A[P.p.sout[q] + base + tid + 256 * j] = o[q][j];
        for (uint j = 0; j < PER; ++j) ss[q] = fma(o[q][j], o[q][j], ss[q]);
    }
    if (P.p.norm_out[0] == ~0u) return;
    TG_SUM(ss, 3);
    for (uint q = 0; q < nq; ++q) {
        if (P.p.norm_out[q] == ~0u) continue;
        const float r = inversesqrt(ss[q] / float(DW) + P.p.eps);
        const uint64_t nw = P.p.norm_w[q];
        for (uint j = 0; j < PER; ++j) {
            const uint i = tid + 256 * j;
            float y = o[q][j] * r;
            if (nw != 0ul) y *= bf(uint(U16(nw).v[i]));
            A[P.p.norm_out[q] + base + i] = bfr(y);
        }
    }
}
#endif

#ifdef K_RMSNORM
layout(buffer_reference, scalar) readonly buffer PR { NormP p; };
void main() {
    PR P = PR(pc.prm);
    const uint tid = gl_LocalInvocationID.x;
    const uint base = (P.p.row0 + gl_WorkGroupID.x) * P.p.stride;
    const uint dim = P.p.dim, nj = P.p.njob;
    precise float ss[3] = float[3](0.0, 0.0, 0.0);
    for (uint j = 0; j < nj; ++j) {
        const uint src = P.p.job[j].src;
        for (uint i = tid; i < dim; i += 256) { const float v = A[src + base + i]; ss[j] = fma(v, v, ss[j]); }
    }
    TG_SUM(ss, 3);
    for (uint j = 0; j < nj; ++j) {
        const float r = inversesqrt(ss[j] / float(dim) + P.p.eps);
        const NormJob J = P.p.job[j];
        for (uint i = tid; i < dim; i += 256) {
            float y = A[J.src + base + i] * r;
            if (J.w != 0ul) y *= P.p.wmode != 0 ? F32(J.w).v[i] : bf(uint(U16(J.w).v[i]));
            A[J.dst + base + i] = P.p.rnd != 0 ? bfr(y) : y;
        }
    }
}
#endif

#ifdef K_CTRL_DOWN
// hid[j] = bf16(cat(rms(dest), rms(msg)) . down[j]); 16 outputs per workgroup (one per subgroup)
layout(buffer_reference, scalar) readonly buffer PR { CtrlP p; };
void main() {
    PR P = PR(pc.prm);
    const uint tid = gl_LocalInvocationID.x, lane = gl_SubgroupInvocationID, sg = gl_SubgroupID;
    const uint base = gl_WorkGroupID.y * P.p.stride, Wd = P.p.W;
    const uint d0 = P.p.dest + base, g0 = P.p.msg + base;
    precise float ss[2] = float[2](0.0, 0.0);
    for (uint i = tid; i < Wd; i += 256) { const float a = A[d0 + i], b = A[g0 + i]; ss[0] = fma(a, a, ss[0]); ss[1] = fma(b, b, ss[1]); }
    TG_SUM(ss, 2);
    const float rd = inversesqrt(ss[0] / float(Wd) + 1e-6), rm = inversesqrt(ss[1] / float(Wd) + 1e-6);
    const uint j = gl_WorkGroupID.x * 16 + sg;
    U16 w = U16(P.p.down + uint64_t(j) * 2ul * Wd * 2ul);
    precise float acc = 0.0;
    for (uint i = lane; i < 2 * Wd; i += 16) {
        const float x = i < Wd ? bfr(A[d0 + i] * rd) : bfr(A[g0 + i - Wd] * rm);
        acc = fma(x, bf(uint(w.v[i])), acc);
    }
    acc = subgroupAdd(acc);
    if (lane == 0) A[P.p.hid + base + j] = bfr(acc);
}
#endif

#ifdef K_CTRL_OUT
// out = (1 - tanh(hid . forget[c])) * dest + tanh(hid . gain[c]) * msg  (f32); one thread per (c, row)
layout(buffer_reference, scalar) readonly buffer PR { CtrlP p; };
void main() {
    PR P = PR(pc.prm);
    const uint c = gl_GlobalInvocationID.x, base = gl_WorkGroupID.y * P.p.stride;
    if (c >= P.p.W) return;
    U16 gw = U16(P.p.gain + uint64_t(c) * 128ul), fw = U16(P.p.forget + uint64_t(c) * 128ul);
    precise float gs = 0.0, fs = 0.0;
    for (uint j = 0; j < 64; ++j) {
        const float h = A[P.p.hid + base + j];
        gs = fma(h, bf(uint(gw.v[j])), gs);
        fs = fma(h, bf(uint(fw.v[j])), fs);
    }
    A[P.p.dst + base + c] = (1.0 - tanh_p(fs)) * A[P.p.dest + base + c] + tanh_p(gs) * A[P.p.msg + base + c];
}
#endif

#ifdef K_LAYERNORM
layout(buffer_reference, scalar) readonly buffer PR { LnP p; };
void main() {
    PR P = PR(pc.prm);
    const uint tid = gl_LocalInvocationID.x, row = gl_WorkGroupID.x, dim = P.p.dim;
    const uint x0 = P.p.in_off + row * P.p.stride;
    precise float s[1] = float[1](0.0);
    for (uint i = tid; i < dim; i += 256) s[0] += A[x0 + i];
    TG_SUM(s, 1);
    const float mean = s[0] / float(dim);
    precise float v[1] = float[1](0.0);
    for (uint i = tid; i < dim; i += 256) { const float d = A[x0 + i] - mean; v[0] = fma(d, d, v[0]); }
    TG_SUM(v, 1);
    const float r = inversesqrt(v[0] / float(dim) + P.p.eps);
    U16 w = U16(P.p.w), b = U16(P.p.b);
    for (uint i = tid; i < dim; i += 256)
        A[P.p.out_off + row * P.p.stride + i] = bfr((A[x0 + i] - mean) * r * bf(uint(w.v[i])) + bf(uint(b.v[i])));
}
#endif
