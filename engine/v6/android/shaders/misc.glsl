#version 460
// sconv, qk_post, attn, argmax1, argmax2, copy, tower_attn (built once per entry with -DK_<NAME>)
#include "common.glsl"
#define NH 24u
#define NKV 8u
#define HD 128u
#define DR 16u

#ifdef K_SCONV
// short convolutions: one thread per (channel, row, job). Earlier rows of the same pass come from the pass buffer,
// older positions from the per-visit ring (R slots, position % R); rows t >= wmin store their input in the ring.
layout(local_size_x = 256) in;
layout(buffer_reference, scalar) readonly buffer PR { ConvP p; };
float conv_x(const ConvJob J, uint t, uint c) {
    if (J.in_mode == CONV_IN_MOESUM) {
        precise float s = A[J.x_off + (t * J.k) * J.x_stride + c];
        for (uint j = 1; j < J.k; ++j) s += A[J.x_off + (t * J.k + j) * J.x_stride + c];
        return bfr(s);
    }
    return A[J.x_off + t * J.x_stride + c];
}
void main() {
    PR P = PR(pc.prm);
    const ConvJob J = P.p.job[gl_GlobalInvocationID.z];
    const uint c = gl_GlobalInvocationID.x, t = gl_GlobalInvocationID.y;
    if (c >= J.C) return;
    F32 Rg = F32(pc.ring);
    const uint p = P.p.pos0 + t, R = P.p.R;
    if (P.p.store_only != 0) {
        if (t >= P.p.wmin) Rg.v[J.ring_off + (p % R) * J.C + c] = conv_x(J, t, c);
        return;
    }
    float x[4];
    for (uint i = 0; i < 4; ++i) {
        if (i <= t) x[i] = conv_x(J, t - i, c);
        else if (p >= i) x[i] = Rg.v[J.ring_off + ((p - i) % R) * J.C + c];
        else x[i] = 0.0;
    }
    U16 w = U16(J.w);
    precise float acc;
    if (J.dynamic_ == 0) {  // w [C][4]: lag i uses w[c][3 - i]
        acc = x[0] * bf(uint(w.v[c * 4 + 3]));
        for (uint i = 1; i < 4; ++i) acc = acc + x[i] * bf(uint(w.v[c * 4 + 3 - i]));
    } else {                // static_w [4][C] + dyn[t][head][4]
        const uint h = c / (J.C / J.heads);
        const uint dy = J.dyn_off + t * J.dyn_stride + h * 4;
        acc = x[0] * (bf(uint(w.v[c])) + A[dy]);
        for (uint i = 1; i < 4; ++i) acc = acc + x[i] * (bf(uint(w.v[i * J.C + c])) + A[dy + i]);
    }
    float y = bfr((acc + x[0]) * J.scale);
    if (t >= P.p.wmin) Rg.v[J.ring_off + (p % R) * J.C + c] = x[0];
    if (J.res_mode == 1) y = bfr(A[J.res_a + t * P.p.stride + c] + y);
    else if (J.res_mode == 2) y = bfr(A[J.res_p + t * P.p.stride + c] + A[J.res_a + t * P.p.stride + c] + y);
    A[(J.res_mode != 0 ? J.res_out + t * P.p.stride : J.y_off + t * J.y_stride) + c] = y;
}
#endif

#ifdef K_QK_POST
// one workgroup (4 subgroups of 16) per row: 24 q heads (l2 clip, scale, tau), 8 k heads (l2 clip) and 8 v heads
// (RMS) into the KV cache at position pos0 + t, 24 rel heads (16 wide, l2 clip, scale, tau). Lane owns 8 dims.
layout(local_size_x = 64) in;
layout(buffer_reference, scalar) readonly buffer PR { QkP p; };
void main() {
    PR P = PR(pc.prm);
    const uint t = gl_WorkGroupID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint p = P.p.pos0 + t;
    const float tau = 1.0 + P.p.alpha * log(max(float(p + 1) / P.p.n_floor, 1.0));
    U16 qs = U16(P.p.q_scale), rs = U16(P.p.rel_scale), KV = U16(pc.kv);
    const bool glob = P.p.global_ != 0;
    for (uint job = sg; job < NH + 2 * NKV + NH; job += 4) {
        if (job < NH) {
            float v[8];
            precise float ss = 0.0;
            for (uint i = 0; i < 8; ++i) {
                const uint d = lane * 8 + i;
                v[i] = A[P.p.q_in + t * P.p.stride_in + job * HD + d] * bf(uint(qs.v[job * HD + d]));
                ss = fma(v[i], v[i], ss);
            }
            const float f = min(P.p.qk_thr / (sqrt(subgroupAdd(ss)) + 1e-6), 1.0);
            for (uint i = 0; i < 8; ++i) {
                float y = v[i] * f;
                if (glob) y = bfr(y) * tau;
                A[P.p.q_out + t * NH * HD + job * HD + lane * 8 + i] = bfr(y);
            }
        } else if (job < NH + NKV) {
            const uint h = job - NH;
            float v[8];
            precise float ss = 0.0;
            for (uint i = 0; i < 8; ++i) { v[i] = A[P.p.k_in + t * P.p.kv_stride_in + h * HD + lane * 8 + i]; ss = fma(v[i], v[i], ss); }
            const float f = min(P.p.qk_thr / (sqrt(subgroupAdd(ss)) + 1e-6), 1.0);
            for (uint i = 0; i < 8; ++i) KV.v[P.p.kc_off + (p * NKV + h) * HD + lane * 8 + i] = uint16_t(f2bf(v[i] * f));
        } else if (job < NH + 2 * NKV) {
            const uint h = job - NH - NKV;
            float v[8];
            precise float ss = 0.0;
            for (uint i = 0; i < 8; ++i) { v[i] = A[P.p.v_in + t * P.p.kv_stride_in + h * HD + lane * 8 + i]; ss = fma(v[i], v[i], ss); }
            const float r = inversesqrt(subgroupAdd(ss) / float(HD) + 1e-6);
            for (uint i = 0; i < 8; ++i) KV.v[P.p.vc_off + (p * NKV + h) * HD + lane * 8 + i] = uint16_t(f2bf(v[i] * r));
        } else {
            const uint h = job - NH - 2 * NKV;
            const float v = A[P.p.r_in + t * P.p.stride_in + h * DR + lane] * bf(uint(rs.v[h * DR + lane]));
            const float f = min(P.p.rel_thr / (sqrt(subgroupAdd(v * v)) + 1e-6), 1.0);
            float y = v * f;
            if (glob) y = bfr(y) * tau;
            A[P.p.r_out + t * NH * DR + h * DR + lane] = bfr(y);
        }
    }
}
#endif

#ifdef K_ATTN
// one subgroup per (head, row): scores over cached keys (lanes over keys) + relative bias, causal (+ sliding window
// on local layers), softmax, lse sink gate, output gate; o -> bf16. Keys: [pos][KVH][D] bf16.
#define MAXCTX 1024u
layout(local_size_x = 16) in;
layout(buffer_reference, scalar) readonly buffer PR { AttnP p; };
shared float qsh[HD];
shared float sc[MAXCTX];
void main() {
    PR P = PR(pc.prm);
    const uint lane = gl_LocalInvocationID.x;
    const uint h = gl_WorkGroupID.x, t = gl_WorkGroupID.y, kvh = h / (NH / NKV), p = P.p.pos0 + t;
    for (uint i = 0; i < 8; ++i) qsh[lane * 8 + i] = A[P.p.q_off + t * NH * HD + h * HD + lane * 8 + i];
    float r[DR];
    for (uint i = 0; i < DR; ++i) r[i] = A[P.p.r_off + t * NH * DR + h * DR + i];
    barrier();
    const uint lo = (P.p.local_ != 0 && p > P.p.window) ? p - P.p.window : 0;
    const uint n = p - lo + 1;
    U16 Pr = U16(P.p.rel_proj);
    const uint64_t kvb = pc.kv;
    const uint extent = P.p.extent;
    float mx = -1.0 / 0.0;
    for (uint j = lane; j < n; j += 16) {
        const uint key = lo + j;
        UV4 kp = UV4(kvb + uint64_t(P.p.kc_off + (key * NKV + kvh) * HD) * 2ul);
        precise float s = 0.0;
        for (uint d8 = 0; d8 < HD / 8; ++d8) {
            const uvec4 k8 = kp.v[d8];
            const uint u[4] = uint[4](k8.x, k8.y, k8.z, k8.w);
            for (uint i = 0; i < 4; ++i) {
                s = fma(qsh[d8 * 8 + 2 * i], uintBitsToFloat(u[i] << 16), s);
                s = fma(qsh[d8 * 8 + 2 * i + 1], uintBitsToFloat(u[i] & 0xFFFF0000u), s);
            }
        }
        s = s * 0.08838834764831845;
        const uint dist = p - key;
        if (dist < extent) {
            precise float b = 0.0;
            for (uint i = 0; i < DR; ++i) b = fma(r[i], bf(uint(Pr.v[i * extent + dist])), b);
            s = s + bfr(b);
        }
        sc[j] = s;
        mx = max(mx, s);
    }
    mx = subgroupMax(mx);
    precise float l = 0.0;
    for (uint j = lane; j < n; j += 16) l += exp(sc[j] - mx);
    l = subgroupAdd(l);
    for (uint j = lane; j < n; j += 16) sc[j] = exp(sc[j] - mx) / l;
    barrier();
    precise float o[8];
    for (uint i = 0; i < 8; ++i) o[i] = 0.0;
    for (uint j = 0; j < n; ++j) {
        const uvec4 v8 = UV4(kvb + uint64_t(P.p.vc_off + ((lo + j) * NKV + kvh) * HD + lane * 8) * 2ul).v[0];
        const float pj = sc[j];
        const uint u[4] = uint[4](v8.x, v8.y, v8.z, v8.w);
        for (uint i = 0; i < 4; ++i) {
            o[2 * i] = fma(pj, uintBitsToFloat(u[i] << 16), o[2 * i]);
            o[2 * i + 1] = fma(pj, uintBitsToFloat(u[i] & 0xFFFF0000u), o[2 * i + 1]);
        }
    }
    const float lse = mx + log(l);
    const float f = sigm(lse - A[P.p.sink_off + t * P.p.sink_stride + h]);
    for (uint i = 0; i < 8; ++i) {
        const uint d = h * HD + lane * 8 + i;
        A[P.p.o_off + t * NH * HD + d] = bfr((o[i] * f) * sigm(A[P.p.gate_off + t * P.p.gate_stride + d]));
    }
}
#endif

#ifdef K_ARGMAX1
// per (chunk, row) best softcapped logit, ties to the lower id, banned ids skipped
layout(local_size_x = 256) in;
layout(buffer_reference, scalar) readonly buffer PR { ArgP p; };
shared float bv[16];
shared uint bi[16];
void main() {
    PR P = PR(pc.prm);
    const uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint row = gl_WorkGroupID.y, c0 = gl_WorkGroupID.x * P.p.chunk, c1 = min(P.p.V, c0 + P.p.chunk);
    const uint lg = P.p.logit_off + row * P.p.logit_stride;
    const uint ban = I_BAN + row * BAN_STRIDE;
    const int nb = IN[ban];
    const float cap = P.p.softcap;
    float best = -1.0 / 0.0;
    uint bidx = 0xFFFFFFFFu;
    for (uint i = c0 + tid; i < c1; i += 256) {
        const float v = cap * tanh_p(A[lg + i] / cap);
        if (P.p.write_capped != 0) A[lg + i] = v;
        bool banned = false;
        for (int b = 0; b < nb; ++b) banned = banned || IN[ban + 1 + b] == int(i);
        if (!banned && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }
    }
    const float m = subgroupMax(best);
    uint cand = best == m ? bidx : 0xFFFFFFFFu;
    cand = subgroupMin(cand);
    if (lane == 0) { bv[sg] = m; bi[sg] = cand; }
    barrier();
    if (tid == 0) {
        float b = bv[0];
        uint x = bi[0];
        for (uint s = 1; s < 16; ++s) if (bv[s] > b || (bv[s] == b && bi[s] < x)) { b = bv[s]; x = bi[s]; }
        IN[I_PART + (row * P.p.nchunk + gl_WorkGroupID.x) * 2] = floatBitsToInt(b);
        IN[I_PART + (row * P.p.nchunk + gl_WorkGroupID.x) * 2 + 1] = int(x);
    }
}
#endif

#ifdef K_ARGMAX2
layout(local_size_x = 32) in;
layout(buffer_reference, scalar) readonly buffer PR { ArgP p; };
void main() {
    PR P = PR(pc.prm);
    const uint row = gl_GlobalInvocationID.x;
    if (row >= P.p.rows) return;
    float b = -1.0 / 0.0;
    uint x = 0xFFFFFFFFu;
    for (uint c = 0; c < P.p.nchunk; ++c) {
        const float v = intBitsToFloat(IN[I_PART + (row * P.p.nchunk + c) * 2]);
        const uint i = uint(IN[I_PART + (row * P.p.nchunk + c) * 2 + 1]);
        if (v > b || (v == b && i < x)) { b = v; x = i; }
    }
    IN[I_ARGMAX + row] = int(x);
}
#endif

#ifdef K_COPY
layout(local_size_x = 256) in;
layout(buffer_reference, scalar) readonly buffer PR { CopyP p; };
void main() {
    PR P = PR(pc.prm);
    const uint i = gl_GlobalInvocationID.x;
    if (i < P.p.n) A[P.p.dst + i] = A[P.p.src + i];
}
#endif

#ifdef K_TOWER_ATTN
// windowed bidirectional attention: one subgroup per (query, head, window); keys past N are masked
layout(local_size_x = 16) in;
layout(buffer_reference, scalar) readonly buffer PR { TAttP p; };
shared float qsh[64];
shared float sc[128];
void main() {
    PR P = PR(pc.prm);
    const uint lane = gl_LocalInvocationID.x;
    const uint i = gl_WorkGroupID.x, h = gl_WorkGroupID.y, w = gl_WorkGroupID.z;
    const uint hd = P.p.hd, D = P.p.heads * hd, q = w * P.p.win + i, qkv = P.p.qkv_off;
    for (uint d = lane; d < hd; d += 16) qsh[d] = A[qkv + q * 3 * D + h * hd + d] * P.p.scale;
    barrier();
    const uint k0 = w * P.p.win, nk = min(P.p.win, P.p.N > k0 ? P.p.N - k0 : 0u);
    float mx = -1.0 / 0.0;
    for (uint j = lane; j < nk; j += 16) {
        const uint kp = qkv + (k0 + j) * 3 * D + D + h * hd;
        precise float s = 0.0;
        for (uint d = 0; d < hd; ++d) s = fma(qsh[d], A[kp + d], s);
        sc[j] = s;
        mx = max(mx, s);
    }
    mx = subgroupMax(mx);
    precise float l = 0.0;
    for (uint j = lane; j < nk; j += 16) { const float e = exp(sc[j] - mx); sc[j] = e; l += e; }
    l = subgroupAdd(l);
    barrier();
    for (uint d = lane; d < hd; d += 16) {
        precise float o = 0.0;
        for (uint j = 0; j < nk; ++j) o = fma(sc[j], A[qkv + (k0 + j) * 3 * D + 2 * D + h * hd + d], o);
        A[P.p.o_off + q * D + h * hd + d] = bfr(o / l);
    }
}
#endif
