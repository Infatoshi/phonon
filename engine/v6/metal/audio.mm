// phonon_metal audio front end (mirrors ml/phonon_q4_mlx.py load_wav / log_mel / AudioTower / AudioProjector)
#include "audio.hpp"

#include <cfloat>
#include <cmath>
#include <numeric>

namespace pm {

// ---------------------------------------------------------------------------------------------------- WAV
static double bessel_i0(double x) {
    double s = 1, t = 1;
    for (int k = 1; k < 60; ++k) { t *= (x / (2 * k)) * (x / (2 * k)); s += t; }
    return s;
}

// scipy.signal.resample_poly(x, up, down) with its default Kaiser(5.0) FIR
static std::vector<float> resample_poly(const std::vector<float> & x, int up, int down) {
    const int g = std::gcd(up, down);
    up /= g; down /= g;
    if (up == 1 && down == 1) return x;
    const int max_rate = std::max(up, down), half_len = 10 * max_rate, nh = 2 * half_len + 1;
    const double fc = 1.0 / max_rate, beta = 5.0;
    std::vector<double> h(nh);
    double sum = 0;
    for (int i = 0; i < nh; ++i) {
        const double m = i - half_len, a = fc * m;
        const double sinc = a == 0 ? 1.0 : std::sin(M_PI * a) / (M_PI * a);
        const double r = 2.0 * i / (nh - 1) - 1.0;
        h[i] = fc * sinc * bessel_i0(beta * std::sqrt(std::max(0.0, 1 - r * r))) / bessel_i0(beta);
        sum += h[i];
    }
    for (double & v : h) v = v / sum * up;
    const long nx = (long) x.size();
    const long n_out = (nx * up) / down + ((nx * up) % down ? 1 : 0);
    const long n_pre_pad = down - half_len % down;
    const long n_pre_remove = (half_len + n_pre_pad) / down;
    std::vector<double> hp(n_pre_pad, 0.0);
    hp.insert(hp.end(), h.begin(), h.end());
    std::vector<float> y(n_out);
    // upfirdn: y[j] = sum_k hp[k] * xu[(j + n_pre_remove) * down - k], xu = x upsampled by up (zeros between)
    for (long j = 0; j < n_out; ++j) {
        const long n = (j + n_pre_remove) * down;
        double acc = 0;
        for (long k = n % up; k < (long) hp.size() && k <= n; k += up) {
            const long xi = (n - k) / up;
            if (xi < nx) acc += hp[k] * x[xi];
        }
        y[j] = (float) acc;
    }
    return y;
}

bool decode_wav(const uint8_t * d, size_t n, std::vector<float> & out, std::string * err) {
    if (n < 12 || memcmp(d, "RIFF", 4) || memcmp(d + 8, "WAVE", 4)) { *err = "not a RIFF/WAVE file"; return false; }
    int fmt = 0, ch = 0, sr = 0, bits = 0;
    const uint8_t * pcm = nullptr;
    size_t pcm_n = 0;
    for (size_t p = 12; p + 8 <= n;) {
        uint32_t len;
        memcpy(&len, d + p + 4, 4);
        const uint8_t * c = d + p + 8;
        const size_t avail = std::min<size_t>(len, n - p - 8);
        if (!memcmp(d + p, "fmt ", 4) && avail >= 16) {
            fmt = c[0] | c[1] << 8; ch = c[2] | c[3] << 8;
            memcpy(&sr, c + 4, 4);
            bits = c[14] | c[15] << 8;
            if (fmt == 0xFFFE && avail >= 26) fmt = c[24] | c[25] << 8;
        } else if (!memcmp(d + p, "data", 4)) {
            pcm = c; pcm_n = avail;
        }
        p += 8 + len + (len & 1);
    }
    if (!pcm || ch <= 0 || sr <= 0) { *err = "WAV without fmt/data"; return false; }
    const int bps = bits / 8;
    const size_t frames = pcm_n / (size_t) (bps * ch);
    std::vector<float> x(frames, 0.f);
    for (size_t i = 0; i < frames; ++i) {
        double s = 0;
        for (int c = 0; c < ch; ++c) {
            const uint8_t * q = pcm + (i * ch + c) * bps;
            float v;
            if (fmt == 3 && bits == 32) memcpy(&v, q, 4);
            else if (fmt == 3 && bits == 64) { double dv; memcpy(&dv, q, 8); v = (float) dv; }
            else if (bits == 16) { int16_t s16; memcpy(&s16, q, 2); v = (float) s16 / 32768.f; }
            else if (bits == 32) { int32_t s32; memcpy(&s32, q, 4); v = (float) s32 / 2147483648.f; }
            else if (bits == 24) { const int32_t s24 = (int32_t) ((uint32_t) q[0] << 8 | (uint32_t) q[1] << 16 | (uint32_t) q[2] << 24) >> 8; v = (float) s24 / 8388608.f; }
            else if (bits == 8) v = ((float) q[0] - 128.f) / 128.f;
            else { *err = "unsupported WAV sample format"; return false; }
            s += v;
        }
        x[i] = ch == 1 ? (float) s : (float) (s / ch);
    }
    out = sr == 16000 ? std::move(x) : resample_poly(x, 16000, sr);
    return true;
}

bool load_wav(const std::string & path, std::vector<float> & out, std::string * err) {
    NSData * d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!d) { *err = "cannot read " + path; return false; }
    return decode_wav((const uint8_t *) d.bytes, d.length, out, err);
}

int post_cnn_len(int n) {
    for (int i = 0; i < 3; ++i) n = n > 0 ? (n - 1) / 2 + 1 : 0;
    return n;
}

// ---------------------------------------------------------------------------------------------------- tower
static double hz_to_mel(double f) { return f >= 1000.0 ? 15.0 + std::log(std::max(f, 1e-10) / 1000.0) * (27.0 / std::log(6.4)) : 3.0 * f / 200.0; }
static double mel_to_hz(double m) { return m >= 15.0 ? 1000.0 * std::exp(std::log(6.4) / 27.0 * (m - 15.0)) : 200.0 * m / 3.0; }

bool AudioTower::load(Gpu * gpu, Decoder * d, const std::string & dir, std::string * err) {
    g = gpu;
    dec = d;
    if (!tw.open(dir + "/audio_tower.safetensors", g->dev, err)) return false;
    if (!pj.open(dir + "/projector.safetensors", g->dev, err)) return false;
    std::vector<float> c(1200 + 201 * 128);
    for (int n = 0; n < 400; ++n) {
        c[n] = (float) (0.5 - 0.5 * std::cos(2.0 * M_PI * n / 400.0));
        c[400 + n] = (float) std::cos(2.0 * M_PI * n / 400.0);
        c[800 + n] = (float) std::sin(2.0 * M_PI * n / 400.0);
    }
    // transformers mel_filter_bank(norm='slaney', mel_scale='slaney'), (n_freq=201, n_mels=128)
    double filt[130];
    const double m0 = hz_to_mel(0.0), m1 = hz_to_mel(8000.0);
    for (int i = 0; i < 130; ++i) filt[i] = mel_to_hz(m0 + (m1 - m0) * i / 129.0);
    for (int k = 0; k < 201; ++k) {
        const double f = 8000.0 * k / 200.0;
        for (int m = 0; m < 128; ++m) {
            const double down = -(filt[m] - f) / (filt[m + 1] - filt[m]);
            const double up = (filt[m + 2] - f) / (filt[m + 2] - filt[m + 1]);
            const double v = std::max(0.0, std::min(down, up)) * (2.0 / (filt[m + 2] - filt[m]));
            c[1200 + k * 128 + m] = (float) v;
        }
    }
    // SinusoidsPositionEmbedding(13, 1024) rounded to bf16
    c_pos = (uint32_t) c.size();
    const int half = 512;
    for (int t = 0; t < 13; ++t)
        for (int i = 0; i < 1024; ++i) {
            const int j = i % half;
            const double a = t * std::exp(-std::log(10000.0) / (half - 1) * j);
            c.push_back(bf16_round((float) (i < half ? std::sin(a) : std::cos(a))));
        }
    cbuf = g->buffer(c.size() * 4);
    memcpy(cbuf.contents, c.data(), c.size() * 4);
    // conv2d2 / conv2d3: (480, 480, 3, 3) bf16 -> (480, 3, 3, 480)
    const size_t per = (size_t) 480 * 480 * 9;
    convw = g->buffer(2 * per * 2);
    uint16_t * dst = (uint16_t *) convw.contents;
    for (int i = 0; i < 2; ++i) {
        const std::string name = "model.audio_tower.conv2d" + std::to_string(i + 2) + ".weight";
        const Tensor & t = tw.get(name);
        if (t.dtype != "BF16" || t.shape != std::vector<int64_t>{ 480, 480, 3, 3 }) {
            if (err) *err = name + ": unexpected dtype or shape";
            return false;
        }
        const uint16_t * src = (const uint16_t *) tw.ptr(name);
        uint16_t * o = dst + i * per;
        for (int co = 0; co < 480; ++co)
            for (int ci = 0; ci < 480; ++ci)
                for (int tap = 0; tap < 9; ++tap) o[((size_t) co * 9 + tap) * 480 + ci] = src[((size_t) co * 480 + ci) * 9 + tap];
        convw_off[i] = (uint64_t) i * per * 2;
    }
    return true;
}

int AudioTower::encode(Enc & E, const std::vector<float> & wav_in) {
    std::vector<float> wav = wav_in;
    if (wav.size() < 8000) wav.resize(8000, 0.f);
    const int L = (int) wav.size(), Tm = L / 160;
    const int chunk = 100, nc = (Tm + chunk - 1) / chunk;
    const int lens_last = post_cnn_len(Tm - (nc - 1) * chunk);
    const int N = (nc - 1) * 13 + lens_last, win = 104, nw = (N + win - 1) / win, Np = nw * win;
    if (N > CTX - 64) die("audio too long: %d audio tokens (cap %d)", N, CTX - 64);
    n_frames = (uint32_t) Tm;

    uint32_t off = dec->o_end;
    auto take = [&](size_t n) { const uint32_t o = off; off += (uint32_t) ((n + 63) / 64 * 64); return o; };
    const uint32_t smp = take(L), pw = take((size_t) Tm * 201), lm = take((size_t) 128 * Tm), mel = take((size_t) 128 * Tm);
    const uint32_t c1 = take((size_t) nc * 64 * 50 * 480), c2 = take((size_t) nc * 32 * 25 * 480), c3 = take((size_t) nc * 16 * 13 * 480);
    const uint32_t h = take((size_t) Np * 1024), y = take((size_t) Np * 1024), qkv = take((size_t) Np * 3072),
                   att = take((size_t) Np * 1024), ff = take((size_t) Np * 4096), p1 = take((size_t) N * 1024),
                   tout = take((size_t) N * 2048), n1 = take((size_t) N * 2048), f1 = take((size_t) N * 2304),
                   f2 = take((size_t) N * 2304);
    // split-K partials: only grids under SPLIT_TG threadgroups split, into at most 8 slices
    constexpr u32 SPLIT_TG = 120, SPLIT_MAX = 8;
    const uint32_t part = take((size_t) SPLIT_MAX * SPLIT_TG * GEMM_BM * GEMM_BN);
    if (off > dec->arena_floats) {  // grow the shared arena (its contents are per-forward scratch)
        dec->arena_floats = off;
        dec->arena = g->buffer((size_t) off * 4);
    }
    o_mel = mel;
    o_tower = tout;
    memcpy((float *) dec->arena.contents + smp, wav.data(), (size_t) L * 4);

    E.buf(1, tw.buf);
    E.buf(2, dec->arena);
    E.buf(3, cbuf);
    E.buf(6, dec->ints);
    E.buf(7, convw);
    MelP mp = {};
    mp.n_samples = (u32) L; mp.n_frames = (u32) Tm; mp.pow_off = pw; mp.lm_off = lm; mp.mel_off = mel; mp.smp_off = smp;
    E.run_threads("mel_pow", mp, sz(201, Tm), sz(64, 4));
    E.run_threads("mel_fb", mp, sz(128, Tm), sz(64, 4));
    E.run("mel_norm", mp, sz(1), sz(1024));

    // tiled GEMM; grids too small to fill the GPU (the ~100-row tower linears) split K into slices of >= 512 and
    // finish with gemm_reduce (deterministic slice order)
    auto gemm = [&](GemmP & q) {
        const MTLSize g2 = gemm_grid(q.N, q.M);
        const u32 tgs = (u32) (g2.width * g2.height);
        u32 s = tgs < SPLIT_TG ? std::min<u32>({ SPLIT_MAX, (2 * SPLIT_TG + tgs - 1) / tgs, q.K / 512 }) : 1;
        if (s > 1) {
            q.kchunk = (q.K + s - 1) / s;
            q.kchunk = (q.kchunk + 63) / 64 * 64;
            s = (q.K + q.kchunk - 1) / q.kchunk;
        }
        q.ksplit = s;
        q.part_off = part;
        E.run("gemm", q, sz(g2.width, g2.height, s), sz(128));
        if (s > 1) E.run_threads("gemm_reduce", q, sz(q.N, q.M), sz(64, 4));
    };
    const std::string p = "model.audio_tower.";
    auto conv = [&](int i, uint32_t amode, uint32_t a_off, int Hin, int Win, int Cin, uint32_t c_off) {
        GemmP q = {};
        const int Hout = (Hin - 1) / 2 + 1, Wout = (Win - 1) / 2 + 1;
        q.M = (u32) (nc * Hout * Wout); q.N = 480; q.K = (u32) (Cin * 9); q.amode = amode;
        q.a_off = a_off; q.c_off = c_off; q.c_stride = 480;
        q.nc = (u32) nc; q.Hin = (u32) Hin; q.Win = (u32) Win; q.Cin = (u32) Cin; q.Hout = (u32) Hout; q.Wout = (u32) Wout;
        q.Tm = (u32) Tm; q.chunk = (u32) chunk;
        q.bmode = BM_BF16; q.b_off[0] = tw.off(p + "conv2d" + std::to_string(i) + ".weight");
        q.bias_mode = 1; q.bias_off[0] = tw.off(p + "conv2d" + std::to_string(i) + ".bias"); q.gelu = 1; q.round = 1;
        if (amode == AM_CONVT) {  // tap-major weights live in convw; biases stay in the tower file
            q.wsplit = 1;
            q.b_off[0] = convw_off[i - 2];
        }
        g_prof.label = ":conv" + std::to_string(i);
        gemm(q);
        g_prof.label.clear();
    };
    conv(1, AM_MEL, mel, 128, chunk, 1, c1);
    conv(2, AM_CONVT, c1, 64, 50, 480, c2);
    conv(3, AM_CONVT, c2, 32, 25, 480, c3);
    {
        const u32 z[2] = { h, (u32) ((size_t) Np * 1024) };
        E.run_threads("zero", z, sz(Np * 1024), sz(256));
        GemmP q = {};
        q.M = (u32) (nc * 13); q.N = 1024; q.K = 7680; q.amode = AM_CONVOUT; q.a_off = c3;
        q.nc = (u32) nc; q.Hin = 16; q.Win = 13; q.Cin = 480; q.c_off = h; q.c_stride = 1024;
        q.bmode = BM_BF16; q.b_off[0] = tw.off(p + "conv_out.weight"); q.round = 1;
        q.res_mode = 2; q.res_off = c_pos; q.out_mode = 1; q.n_valid_last = (u32) lens_last;
        g_prof.label = ":convout";
        gemm(q);
        g_prof.label.clear();
    }
    auto ln = [&](const std::string & name, uint32_t in, uint32_t out, int rows) {
        LnP q = {};
        q.rows = (u32) rows; q.dim = 1024; q.in_off = in; q.out_off = out; q.stride = 1024; q.eps = 1e-5f;
        q.w = tw.off(name + ".weight"); q.b = tw.off(name + ".bias");
        E.run("layernorm", q, sz(rows), sz(256));
    };
    auto lin = [&](uint32_t a, int K, int rows, const std::string w0, const std::string w1, const std::string w2, int N,
                   uint32_t c, bool gelu, bool res) {
        GemmP q = {};
        q.M = (u32) rows; q.N = (u32) N; q.K = (u32) K; q.amode = AM_DENSE; q.a_off = a; q.a_stride = (u32) K;
        q.c_off = c; q.c_stride = (u32) N; q.bmode = BM_BF16; q.round = 1; q.gelu = gelu; q.bias_mode = 1;
        q.b_off[0] = tw.off(w0 + ".weight"); q.bias_off[0] = tw.off(w0 + ".bias");
        if (!w1.empty()) {
            q.seg_rows = (u32) (N / 3);
            q.b_off[1] = tw.off(w1 + ".weight"); q.bias_off[1] = tw.off(w1 + ".bias");
            q.b_off[2] = tw.off(w2 + ".weight"); q.bias_off[2] = tw.off(w2 + ".bias");
        }
        if (res) { q.res_mode = 1; q.res_off = c; q.res_stride = (u32) N; }
        g_prof.label = ":lin" + std::to_string(N) + "x" + std::to_string(K);
        gemm(q);
        g_prof.label.clear();
    };
    // every op is row-wise except the windowed attention, which masks keys >= N, so only the N real rows are
    // computed (the window padding up to Np is never read)
    for (int i = 0; i < 24; ++i) {
        const std::string q = p + "layers." + std::to_string(i) + ".";
        ln(q + "self_attn_layer_norm", h, y, N);
        lin(y, 1024, N, q + "self_attn.q_proj", q + "self_attn.k_proj", q + "self_attn.v_proj", 3072, qkv, false, false);
        TAttP ta = {};
        ta.N = (u32) N; ta.win = (u32) win; ta.heads = 16; ta.hd = 64; ta.qkv_off = qkv; ta.o_off = att; ta.scale = 0.125f;
        E.run("tower_attn", ta, sz(TOWER_QB, 16, nw), sz(256));
        lin(att, 1024, N, q + "self_attn.out_proj", "", "", 1024, h, false, true);
        ln(q + "final_layer_norm", h, y, N);
        lin(y, 1024, N, q + "fc1", "", "", 4096, ff, true, false);
        lin(ff, 4096, N, q + "fc2", "", "", 1024, h, false, true);
    }
    ln(p + "ln_post", h, y, N);
    const std::string m = "model.multi_modal_projector.";
    lin(y, 1024, N, m + "linear_1", "", "", 1024, p1, true, false);
    lin(p1, 1024, N, m + "linear_2", "", "", 2048, tout, false, false);

    // AudioProjector in f32: rms(eps = f32 eps) * in_norm -> fc1 -> GELU -> fc2 -> rms * out_norm -> bf16
    E.buf(1, pj.buf);
    NormP np = {};
    np.njob = 1; np.dim = 2048; np.stride = 2048; np.eps = FLT_EPSILON; np.wmode = 1; np.round = 0;
    np.job[0] = { tout, n1, pj.off("in_norm.weight") };
    E.run("rmsnorm", np, sz(N), sz(256));
    auto flin = [&](uint32_t a, int K, const char * w, uint32_t c, bool gelu) {
        GemmP q = {};
        q.M = (u32) N; q.N = 2304; q.K = (u32) K; q.amode = AM_DENSE; q.a_off = a; q.a_stride = (u32) K;
        q.c_off = c; q.c_stride = 2304; q.bmode = BM_F32; q.round = 0; q.gelu = gelu; q.bias_mode = 2;
        q.b_off[0] = pj.off(std::string(w) + ".weight"); q.bias_off[0] = pj.off(std::string(w) + ".bias");
        g_prof.label = ":proj";
        gemm(q);
        g_prof.label.clear();
    };
    flin(n1, 2048, "fc1", f1, true);
    flin(f1, 2304, "fc2", f2, false);
    np.dim = 2304; np.stride = 2304; np.round = 1;
    np.job[0] = { f2, dec->o_aud, pj.off("out_norm.weight") };
    E.run("rmsnorm", np, sz(N), sz(256));
    return N;
}

}  // namespace pm
