// phonon_android audio front end (mirrors ml/phonon_q4_mlx.py load_wav / log_mel / AudioTower / AudioProjector and
// engine/v6/metal/audio.mm)
#include "audio.hpp"

#include <arm_neon.h>
#include <fcntl.h>

#include <cfloat>
#include <cmath>
#include <numeric>
#include <thread>

namespace pa {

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

bool load_wav(const std::string & path, std::vector<float> & out, std::string * err) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { *err = "cannot read " + path; return false; }
    std::vector<uint8_t> d;
    uint8_t buf[65536];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + r);
    fclose(f);
    const size_t n = d.size();
    if (n < 12 || memcmp(d.data(), "RIFF", 4) || memcmp(d.data() + 8, "WAVE", 4)) { *err = "not a RIFF/WAVE file"; return false; }
    int fmt = 0, ch = 0, sr = 0, bits = 0;
    const uint8_t * pcm = nullptr;
    size_t pcm_n = 0;
    for (size_t p = 12; p + 8 <= n;) {
        uint32_t len;
        memcpy(&len, d.data() + p + 4, 4);
        const uint8_t * c = d.data() + p + 8;
        const size_t avail = std::min<size_t>(len, n - p - 8);
        if (!memcmp(d.data() + p, "fmt ", 4) && avail >= 16) {
            fmt = c[0] | c[1] << 8; ch = c[2] | c[3] << 8;
            memcpy(&sr, c + 4, 4);
            bits = c[14] | c[15] << 8;
            if (fmt == 0xFFFE && avail >= 26) fmt = c[24] | c[25] << 8;
        } else if (!memcmp(d.data() + p, "data", 4)) {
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

int post_cnn_len(int n) {
    for (int i = 0; i < 3; ++i) n = n > 0 ? (n - 1) / 2 + 1 : 0;
    return n;
}

// ---------------------------------------------------------------------------------------------------- log-mel
static double hz_to_mel(double f) { return f >= 1000.0 ? 15.0 + std::log(std::max(f, 1e-10) / 1000.0) * (27.0 / std::log(6.4)) : 3.0 * f / 200.0; }
static double mel_to_hz(double m) { return m >= 15.0 ? 1000.0 * std::exp(std::log(6.4) / 27.0 * (m - 15.0)) : 200.0 * m / 3.0; }

std::vector<float> log_mel(const std::vector<float> & wav_in, int * n_frames) {
    static std::vector<double> C, S, win;   // DFT basis (201 x 400) and periodic Hann window
    static std::vector<float> fb;           // mel filters (128 x 201), Slaney
    if (C.empty()) {
        C.resize(201 * 400); S.resize(201 * 400); win.resize(400);
        for (int n = 0; n < 400; ++n) win[n] = 0.5 - 0.5 * std::cos(2.0 * M_PI * n / 400.0);
        for (int k = 0; k < 201; ++k)
            for (int n = 0; n < 400; ++n) {
                const double a = 2.0 * M_PI * (double) ((k * n) % 400) / 400.0;
                C[k * 400 + n] = std::cos(a);
                S[k * 400 + n] = std::sin(a);
            }
        double filt[130];
        const double m0 = hz_to_mel(0.0), m1 = hz_to_mel(8000.0);
        for (int i = 0; i < 130; ++i) filt[i] = mel_to_hz(m0 + (m1 - m0) * i / 129.0);
        fb.assign(128 * 201, 0.f);
        for (int k = 0; k < 201; ++k) {
            const double f = 8000.0 * k / 200.0;
            for (int m = 0; m < 128; ++m) {
                const double down = -(filt[m] - f) / (filt[m + 1] - filt[m]);
                const double up = (filt[m + 2] - f) / (filt[m + 2] - filt[m + 1]);
                fb[m * 201 + k] = (float) (std::max(0.0, std::min(down, up)) * (2.0 / (filt[m + 2] - filt[m])));
            }
        }
    }
    std::vector<float> wav = wav_in;
    if (wav.size() < 8000) wav.resize(8000, 0.f);
    const int L = (int) wav.size(), Tm = L / 160;
    *n_frames = Tm;
    std::vector<float> power((size_t) Tm * 201);
    double fr[400] __attribute__((aligned(16)));
    for (int f = 0; f < Tm; ++f) {
        for (int n = 0; n < 400; ++n) {
            int j = f * 160 + n - 200;
            if (j < 0) j = -j;
            if (j >= L) j = 2 * L - 2 - j;
            fr[n] = (double) wav[j] * win[n];
        }
        for (int k = 0; k < 201; ++k) {  // NEON f64 dot products against the DFT basis rows
            const double * c = &C[k * 400];
            const double * s = &S[k * 400];
            float64x2_t re0 = vdupq_n_f64(0), re1 = vdupq_n_f64(0), im0 = vdupq_n_f64(0), im1 = vdupq_n_f64(0);
            for (int n = 0; n < 400; n += 4) {
                const float64x2_t x0 = vld1q_f64(fr + n), x1 = vld1q_f64(fr + n + 2);
                re0 = vfmaq_f64(re0, x0, vld1q_f64(c + n));
                re1 = vfmaq_f64(re1, x1, vld1q_f64(c + n + 2));
                im0 = vfmaq_f64(im0, x0, vld1q_f64(s + n));
                im1 = vfmaq_f64(im1, x1, vld1q_f64(s + n + 2));
            }
            const double re = vaddvq_f64(vaddq_f64(re0, re1)), im = vaddvq_f64(vaddq_f64(im0, im1));
            power[(size_t) f * 201 + k] = (float) (re * re + im * im);
        }
    }
    std::vector<float> lm((size_t) 128 * Tm);
    float mx = -INFINITY;
    for (int m = 0; m < 128; ++m) {
        const float * w = &fb[m * 201];
        for (int f = 0; f < Tm; ++f) {
            const float * p = &power[(size_t) f * 201];
            float32x4_t a = vdupq_n_f32(0);
            int k = 0;
            for (; k + 4 <= 201; k += 4) a = vfmaq_f32(a, vld1q_f32(w + k), vld1q_f32(p + k));
            float s = vaddvq_f32(a);
            for (; k < 201; ++k) s += w[k] * p[k];
            const float v = std::log10(std::max(s, 1e-10f));
            lm[(size_t) m * Tm + f] = v;
            mx = std::max(mx, v);
        }
    }
    for (auto & v : lm) v = (std::max(v, mx - 8.f) + 4.f) * 0.25f;
    return lm;
}

// ---------------------------------------------------------------------------------------------------- tower
int AudioTower::encode(Gpu & g, Decoder & dec, const std::vector<float> & wav, EncStats * es, std::vector<float> * mel_out) {
    const double t0 = now_ms();
    int Tm = 0;
    const std::vector<float> mel = log_mel(wav, &Tm);
    if (mel_out) *mel_out = mel;
    const double t1 = now_ms();
    const int chunk = 100, nc = (Tm + chunk - 1) / chunk;
    const int lens_last = post_cnn_len(Tm - (nc - 1) * chunk);
    const int N = (nc - 1) * 13 + lens_last, win = 104, nw = (N + win - 1) / win, Np = nw * win;
    if (N > CTX - 96) die("audio too long: %d audio tokens (cap %d)", N, CTX - 96);

    STFile tw;
    tw.open(dir + "/audio_tower.safetensors");
    const std::string p = "model.audio_tower.";
    Resident R;  // stem + ln_post + multi_modal_projector only; the 24 layers stream through two slabs
    R.load(g, tw, { p + "layers." });
    std::vector<std::pair<std::string, size_t>> lay;  // layer tensor suffix -> slab offset (same for every layer)
    size_t slab_bytes = 0;
    for (auto & kv : tw.t) {
        const std::string pre = p + "layers.0.";
        if (kv.first.rfind(pre, 0) != 0) continue;
        lay.push_back({ kv.first.substr(pre.size()), slab_bytes });
        slab_bytes += (kv.second.bytes + 63) / 64 * 64;
    }
    Buf slab[2] = { g.alloc(slab_bytes), g.alloc(slab_bytes) };
    auto load_layer = [&](int i) {
        const std::string pre = p + "layers." + std::to_string(i) + ".";
        for (auto & e : lay) {
            tw.read(pre + e.first, slab[i & 1].p + e.second);
            const STensor & t = tw.get(pre + e.first);
            posix_fadvise(tw.fd, (off_t) t.off, (off_t) t.bytes, POSIX_FADV_DONTNEED);
        }
    };
    int cur = -1;
    auto WA = [&](const std::string & name) -> uint64_t {  // weight address (current layer slab or resident stem)
        const std::string pre = p + "layers." + std::to_string(cur) + ".";
        if (cur >= 0 && name.rfind(pre, 0) == 0) {
            const std::string suf = name.substr(pre.size());
            for (auto & e : lay) if (e.first == suf) return slab[cur & 1].addr + e.second;
            die("missing tower tensor %s", name.c_str());
        }
        return R.at(name);
    };
    STFile pjf;
    pjf.open(dir + "/projector.safetensors");
    Resident PJ;
    PJ.load(g, pjf, {});
    const double t2 = now_ms();

    // scratch arena: [0, 13*1024) positional table (consts), then the activations
    uint32_t off = 0;
    auto take = [&](size_t n) { const uint32_t o = off; off += (uint32_t) ((n + 63) / 64 * 64); return o; };
    const uint32_t c_pos = take(13 * 1024);
    const uint32_t mel_o = take((size_t) 128 * Tm);
    const uint32_t c1 = take((size_t) nc * 64 * 50 * 480), c2 = take((size_t) nc * 32 * 25 * 480), c3 = take((size_t) nc * 16 * 13 * 480);
    const uint32_t h = take((size_t) Np * 1024), y = take((size_t) Np * 1024), qkv = take((size_t) Np * 3072),
                   att = take((size_t) Np * 1024), ff = take((size_t) Np * 4096), p1 = take((size_t) N * 1024),
                   tout = take((size_t) N * 2048), n1 = take((size_t) N * 2048), f1 = take((size_t) N * 2304),
                   f2 = take((size_t) N * 2304), aud = take((size_t) N * 2304);
    Buf scr = g.alloc((size_t) off * 4);
    float * S = (float *) scr.p;
    const int half = 512;
    for (int t = 0; t < 13; ++t)
        for (int i = 0; i < 1024; ++i) {
            const int j = i % half;
            const double a = t * std::exp(-std::log(10000.0) / (half - 1) * j);
            S[c_pos + t * 1024 + i] = bf16_round((float) (i < half ? std::sin(a) : std::cos(a)));
        }
    memcpy(S + mel_o, mel.data(), mel.size() * 4);
    memset(S + h, 0, (size_t) Np * 1024 * 4);
    const PC saved = g.base;
    g.base.arena = scr.addr;
    g.base.cn = scr.addr;

    g.begin();
    auto conv = [&](int i, uint32_t amode, uint32_t a_off, int Hin, int Win, int Cin, uint32_t c_off) {
        GemmP q = {};
        const int Hout = (Hin - 1) / 2 + 1, Wout = (Win - 1) / 2 + 1;
        q.M = (u32) (nc * Hout * Wout); q.N = 480; q.K = (u32) (Cin * 9); q.amode = amode;
        q.a_off = a_off; q.c_off = c_off; q.c_stride = 480;
        q.nc = (u32) nc; q.Hin = (u32) Hin; q.Win = (u32) Win; q.Cin = (u32) Cin; q.Hout = (u32) Hout; q.Wout = (u32) Wout;
        q.Tm = (u32) Tm; q.chunk = (u32) chunk;
        q.bmode = BM_BF16; q.b_off[0] = WA(p + "conv2d" + std::to_string(i) + ".weight");
        q.bias_mode = 1; q.bias_off[0] = WA(p + "conv2d" + std::to_string(i) + ".bias"); q.gelu = 1; q.rnd = 1;
        g.dispatch("gemm", g.param(q), (480 + 63) / 64, (q.M + 31) / 32);
    };
    conv(1, AM_MEL, mel_o, 128, chunk, 1, c1);
    conv(2, AM_CONV, c1, 64, 50, 480, c2);
    conv(3, AM_CONV, c2, 32, 25, 480, c3);
    {
        GemmP q = {};
        q.M = (u32) (nc * 13); q.N = 1024; q.K = 7680; q.amode = AM_CONVOUT; q.a_off = c3;
        q.nc = (u32) nc; q.Hin = 16; q.Win = 13; q.Cin = 480; q.c_off = h; q.c_stride = 1024;
        q.bmode = BM_BF16; q.b_off[0] = WA(p + "conv_out.weight"); q.rnd = 1;
        q.res_mode = 2; q.res_off = c_pos; q.out_mode = 1; q.n_valid_last = (u32) lens_last;
        g.dispatch("gemm", g.param(q), 1024 / 64, (q.M + 31) / 32);
    }
    auto ln = [&](const std::string & name, uint32_t in, uint32_t out, int rows) {
        LnP q = {};
        q.rows = (u32) rows; q.dim = 1024; q.in_off = in; q.out_off = out; q.stride = 1024; q.eps = 1e-5f;
        q.w = WA(name + ".weight"); q.b = WA(name + ".bias");
        g.dispatch("layernorm", g.param(q), rows);
    };
    auto lin = [&](uint32_t a, int K, int rows, const std::string & w0, const std::string & w1, const std::string & w2,
                   int Nn, uint32_t c, bool gelu, bool res) {
        GemmP q = {};
        q.M = (u32) rows; q.N = (u32) Nn; q.K = (u32) K; q.amode = AM_DENSE; q.a_off = a; q.a_stride = (u32) K;
        q.c_off = c; q.c_stride = (u32) Nn; q.bmode = BM_BF16; q.rnd = 1; q.gelu = gelu; q.bias_mode = 1;
        q.b_off[0] = WA(w0 + ".weight"); q.bias_off[0] = WA(w0 + ".bias");
        if (!w1.empty()) {
            q.seg_rows = (u32) (Nn / 3);
            q.b_off[1] = WA(w1 + ".weight"); q.bias_off[1] = WA(w1 + ".bias");
            q.b_off[2] = WA(w2 + ".weight"); q.bias_off[2] = WA(w2 + ".bias");
        }
        if (res) { q.res_mode = 1; q.res_off = c; q.res_stride = (u32) Nn; }
        g.dispatch("gemm", g.param(q), (Nn + 63) / 64, (rows + 31) / 32);
    };
    double gms = g.submit();
    load_layer(0);
    for (int i = 0; i < 24; ++i) {
        std::thread next;
        if (i + 1 < 24) next = std::thread([&, i] { pin_to_cpu(4); load_layer(i + 1); });
        cur = i;
        g.begin();
        const std::string q = p + "layers." + std::to_string(i) + ".";
        ln(q + "self_attn_layer_norm", h, y, Np);
        lin(y, 1024, Np, q + "self_attn.q_proj", q + "self_attn.k_proj", q + "self_attn.v_proj", 3072, qkv, false, false);
        TAttP ta = {};
        ta.N = (u32) N; ta.win = (u32) win; ta.heads = 16; ta.hd = 64; ta.qkv_off = qkv; ta.o_off = att; ta.scale = 0.125f;
        g.dispatch("tower_attn", g.param(ta), win, 16, nw);
        lin(att, 1024, Np, q + "self_attn.out_proj", "", "", 1024, h, false, true);
        ln(q + "final_layer_norm", h, y, Np);
        lin(y, 1024, Np, q + "fc1", "", "", 4096, ff, true, false);
        lin(ff, 4096, Np, q + "fc2", "", "", 1024, h, false, true);
        gms += g.submit();
        if (next.joinable()) next.join();
        VLOG("tower layer %d done", i);
    }
    cur = -1;
    g.begin();
    ln(p + "ln_post", h, y, N);
    const std::string m = "model.multi_modal_projector.";
    lin(y, 1024, N, m + "linear_1", "", "", 1024, p1, true, false);
    lin(p1, 1024, N, m + "linear_2", "", "", 2048, tout, false, false);
    // AudioProjector in f32: rms(eps = f32 eps) * in_norm -> fc1 -> GELU -> fc2 -> rms * out_norm -> bf16
    NormP np = {};
    np.njob = 1; np.dim = 2048; np.stride = 2048; np.eps = FLT_EPSILON; np.wmode = 1; np.rnd = 0;
    np.job[0].w = PJ.at("in_norm.weight"); np.job[0].src = tout; np.job[0].dst = n1;
    g.dispatch("rmsnorm", g.param(np), N);
    auto flin = [&](uint32_t a, int K, const char * w, uint32_t c, bool gelu) {
        GemmP q = {};
        q.M = (u32) N; q.N = 2304; q.K = (u32) K; q.amode = AM_DENSE; q.a_off = a; q.a_stride = (u32) K;
        q.c_off = c; q.c_stride = 2304; q.bmode = BM_F32; q.rnd = 0; q.gelu = gelu; q.bias_mode = 2;
        q.b_off[0] = PJ.at(std::string(w) + ".weight"); q.bias_off[0] = PJ.at(std::string(w) + ".bias");
        g.dispatch("gemm", g.param(q), 2304 / 64, (N + 31) / 32);
    };
    flin(n1, 2048, "fc1", f1, true);
    flin(f1, 2304, "fc2", f2, false);
    np.dim = 2304; np.stride = 2304; np.rnd = 1;
    np.job[0].w = PJ.at("out_norm.weight"); np.job[0].src = f2; np.job[0].dst = aud;
    g.dispatch("rmsnorm", g.param(np), N);
    gms += g.submit();
    g.base = saved;
    memcpy((float *) dec.arena.p + dec.o_aud, S + aud, (size_t) N * 2304 * 4);
    if (es) {
        es->tower_bytes = R.bytes + PJ.bytes + 2 * slab_bytes;
        es->mel_ms = t1 - t0;
        es->load_ms = t2 - t1;
        es->gpu_ms = gms;
    }
    g.free(scr);
    g.free(slab[0]);
    g.free(slab[1]);
    R.release(g);
    PJ.release(g);
    tw.close();
    pjf.close();
    if (es) es->wall_ms = now_ms() - t0;
    return N;
}

}  // namespace pa
