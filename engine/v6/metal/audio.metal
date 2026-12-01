// phonon_metal audio front end: 400-point Hann STFT power spectrum, 128 Slaney mel bins, log10 with the
// Qwen3-ASR dynamic floor (max - 8), then the tower's LayerNorm and windowed attention. The convolutions and
// linears run on the shared tiled GEMM (v6.metal). Buffers: 0 params, 1 weights, 2 arena, 3 consts.
// consts layout (floats): [0, 400) Hann window, [400, 800) cos table, [800, 1200) sin table, [1200, 1200 + 201*128)
// mel filters (n_freq, n_mels), then the positional table.
#define C_WIN 0u
#define C_COS 400u
#define C_SIN 800u
#define C_FB 1200u

// power[f][k] = |sum_n x[f*160 + n - 200] w[n] e^{-2 pi i k n / 400}|^2 with reflect padding; one thread per (k, f)
kernel void mel_pow(constant MelP & P [[buffer(0)]], device float * A [[buffer(2)]], device const float * Cn [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const uint k = gid.x, f = gid.y;
    if (k >= 201 || f >= P.n_frames) return;
    device const float * x = A + P.smp_off;
    const int L = (int) P.n_samples;
    float re = 0.f, im = 0.f;
    uint idx = 0;  // (k * n) % 400
    for (uint n = 0; n < 400; ++n) {
        int j = int(f * 160 + n) - 200;
        if (j < 0) j = -j;
        if (j >= L) j = 2 * L - 2 - j;
        const float v = x[j] * Cn[C_WIN + n];
        re = fma(v, Cn[C_COS + idx], re);
        im = fma(v, Cn[C_SIN + idx], im);
        idx += k;
        if (idx >= 400) idx -= 400;
    }
    A[P.pow_off + f * 201 + k] = re * re + im * im;
}

// lm[m][f] = log10(max(sum_k fb[k][m] power[f][k], 1e-10)); one thread per (m, f)
kernel void mel_fb(constant MelP & P [[buffer(0)]], device float * A [[buffer(2)]], device const float * Cn [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]]) {
    const uint m = gid.x, f = gid.y;
    if (m >= 128 || f >= P.n_frames) return;
    device const float * pw = A + P.pow_off + f * 201;
    float s = 0.f;
    for (uint k = 0; k < 201; ++k) s = fma(Cn[C_FB + k * 128 + m], pw[k], s);
    A[P.lm_off + m * P.n_frames + f] = log10(max(s, 1e-10f));
}

// global max, then (max(lm, max - 8) + 4) / 4 into mel [128][Tm]; one threadgroup of 1024
kernel void mel_norm(constant MelP & P [[buffer(0)]], device float * A [[buffer(2)]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[32];
    device const float * lm = A + P.lm_off;
    const uint n = 128 * P.n_frames;
    float mx = -INFINITY;
    for (uint i = tid; i < n; i += 1024) mx = max(mx, lm[i]);
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (uint i = 1; i < 32; ++i) mx = max(mx, red[i]);
    device float * out = A + P.mel_off;
    for (uint i = tid; i < n; i += 1024) out[i] = (max(lm[i], mx - 8.f) + 4.f) * 0.25f;
}

// LayerNorm per row (256 threads), bf16 or f32 weights, output rounded to bf16
kernel void layernorm(constant LnP & P [[buffer(0)]], device const uchar * Wt [[buffer(1)]], device float * A [[buffer(2)]],
                      uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const float * x = A + P.in_off + row * P.stride;
    float s[1] = { 0.f };
    for (uint i = tid; i < P.dim; i += 256) s[0] += x[i];
    tg_sum<1>(s, red, sg, lane);
    const float mean = s[0] / float(P.dim);
    float v[1] = { 0.f };
    for (uint i = tid; i < P.dim; i += 256) { const float d = x[i] - mean; v[0] = fma(d, d, v[0]); }
    tg_sum<1>(v, red, sg, lane);
    const float r = rsqrt(v[0] / float(P.dim) + P.eps);
    device const ushort * w = (device const ushort *) (Wt + P.w);
    device const ushort * b = (device const ushort *) (Wt + P.b);
    for (uint i = tid; i < P.dim; i += 256) A[P.out_off + row * P.stride + i] = bfr((x[i] - mean) * r * bf(w[i]) + bf(b[i]));
}

// windowed bidirectional attention (window <= 104, head dim 64): threadgroup (query block, head, window) of 8
// simdgroups stages the window's K and V once in threadgroup memory as bf16 bits (the qkv rows are bf16-rounded,
// so this is exact); simdgroup s takes queries s, s + 8, ... of the block; keys past N are masked
#define TW_MAX 104u
#define TW_HD 64u
kernel void tower_attn(constant TAttP & P [[buffer(0)]], device float * A [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort ks[TW_MAX * TW_HD], vs[TW_MAX * TW_HD];
    threadgroup float qs[8][TW_HD];
    threadgroup float sc[8][TW_MAX];
    const uint h = tg.y, w = tg.z, D = P.heads * P.hd, k0 = w * P.win;
    const uint nk = min(P.win, P.N > k0 ? P.N - k0 : 0u);
    const uint qpb = (P.win + TOWER_QB - 1) / TOWER_QB, qa = tg.x * qpb, qb = min(P.win, qa + qpb);
    device const float * qkv = A + P.qkv_off;
    for (uint e = tid; e < nk * TW_HD; e += 256) {
        const uint j = e / TW_HD, d = e % TW_HD;
        ks[e] = ushort(as_type<uint>(qkv[(k0 + j) * 3 * D + D + h * TW_HD + d]) >> 16);
        vs[e] = ushort(as_type<uint>(qkv[(k0 + j) * 3 * D + 2 * D + h * TW_HD + d]) >> 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = qa + sg; i < qb; i += 8) {
        const uint q = k0 + i;
        if (q >= P.N) break;  // window padding rows are never read
        for (uint d = lane; d < TW_HD; d += 32) qs[sg][d] = qkv[q * 3 * D + h * TW_HD + d] * P.scale;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float mx = -INFINITY;
        for (uint j = lane; j < nk; j += 32) {
            float s = 0.f;
            for (uint d = 0; d < TW_HD; ++d) s = fma(qs[sg][d], bf(ks[j * TW_HD + d]), s);
            sc[sg][j] = s;
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        float l = 0.f;
        for (uint j = lane; j < nk; j += 32) { const float e = exp(sc[sg][j] - mx); sc[sg][j] = e; l += e; }
        l = simd_sum(l);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = lane; d < TW_HD; d += 32) {
            float o = 0.f;
            for (uint j = 0; j < nk; ++j) o = fma(sc[sg][j], bf(vs[j * TW_HD + d]), o);
            A[P.o_off + q * D + h * TW_HD + d] = bfr(o / l);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
