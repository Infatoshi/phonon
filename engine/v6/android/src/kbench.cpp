// phonon_android kernel micro-benchmarks on the real unembed matrix (201024 x 2304 Q4_g64, resident):
// streaming-read roofline, naive one-thread-per-row baseline, and the production matvec family at M = 1, 8, 12, 16.
// Throughput: GB/s counts packed 4-bit weight bytes (rows * K / 2, the convention of the 10.59 GB/s baseline);
// GOPS = 2 * rows * K * M / time. Each timed dispatch is its own submit (median of iters GPU timestamps).
#include <algorithm>
#include <cmath>

#include "engine.hpp"

namespace pa {

static double g_mhz = 0;  // mean Mali clock over the timed iterations of the last time_kernel

static double gpu_mhz() {
    double mhz = 0;
    if (FILE * f = fopen("/sys/class/misc/mali0/device/cur_freq", "r")) {
        long khz = 0;
        if (fscanf(f, "%ld", &khz) == 1) mhz = khz / 1e3;
        fclose(f);
    }
    return mhz;
}

// warm up for >= 300 ms of GPU time (lets DVFS settle), then the median of iters single-dispatch submits
template <class P>
static double time_kernel(Gpu & g, const char * k, const P & p, uint32_t gx, uint32_t gy, int iters) {
    std::vector<double> t;
    double warm = 0, mhz = 0;
    for (int i = 0; warm < 300 || i < 2; ++i) {
        g.begin();
        g.dispatch(k, g.param(p), gx, gy);
        warm += g.submit();
    }
    for (int i = 0; i < iters; ++i) {
        g.begin();
        g.dispatch(k, g.param(p), gx, gy);
        t.push_back(g.submit());
        mhz += gpu_mhz();
    }
    g_mhz = mhz / iters;
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int kbench(Engine & eng, int iters) {
    Gpu & g = eng.gpu;
    Decoder & d = eng.dec;
    const QW & U = d.unembed;
    const uint32_t rows = (uint32_t) U.rows, K = (uint32_t) U.K;
    const double wbytes = (double) rows * K / 2, allbytes = wbytes + 2.0 * rows * (K / 64) * 2;
    float * A = (float *) d.arena.p;
    const uint32_t xo = d.slot(0), yo = d.slot(2);
    for (int t = 0; t < 16; ++t)
        for (uint32_t i = 0; i < K; ++i) A[xo + t * K + i] = bf16_round(std::sin(0.001f * (i + 1) * (t + 1)));
    printf("kbench on %s: unembed %u x %u Q4_g64 (%.1f MB packed weights, %.1f MB incl. scales+biases), median of %d\n",
           g.name.c_str(), rows, K, wbytes / 1e6, allbytes / 1e6, iters);
    printf("%-30s %4s %9s %9s %9s %6s\n", "kernel", "M", "ms", "GB/s(w)", "GOPS", "MHz");
    auto report = [&](const std::string & name, int m, double ms) {
        printf("%-30s %4d %9.2f %9.2f %9.1f %6.0f\n", name.c_str(), m, ms, wbytes / 1e6 / ms, 2.0 * rows * K * m / 1e6 / ms,
               g_mhz);
        fflush(stdout);
    };
    BenchP p = {};
    p.w = U.w; p.s = U.s; p.b = U.b; p.rows = rows; p.K = K; p.x_off = xo; p.y_off = yo;
    {
        const double rd = time_kernel(g, "kb_read", p, 7 * 64, 1, iters);
        printf("%-30s %4s %9.2f %9.2f %9s   (all bytes %.2f GB/s)\n", "read roofline (uvec4 stream)", "-", rd,
               wbytes / 1e6 / rd, "-", allbytes / 1e6 / rd);
    }
    for (int m : { 1, 16 }) {
        p.m = (u32) m;
        report("naive (thread/row, u32)", m, time_kernel(g, "kb_naive", p, (rows + 63) / 64, 1, std::min(iters, 5)));
    }
    p.m = 1;
    for (auto kv : std::vector<std::pair<const char *, int>>{ { "kb_gemv_r2", 2 }, { "kb_gemv_r4", 4 }, { "kb_gemv_r8", 8 },
                                                            { "kb_gemv_v4_2", 2 }, { "kb_gemv_v4_4", 4 } })
        report(kv.first, 1, time_kernel(g, kv.first, p, (rows + 4 * kv.second - 1) / (4 * kv.second), 1, iters));
    struct V { const char * k; int nr, mt; const char * label; };
    const std::vector<V> vs = { { "lin_4_1", 4, 1, "decode lin_4_1" },     { "lin_2_4", 2, 4, "verify lin_2_4" },
                                { "lin_2_8", 2, 8, "verify lin_2_8" },     { "lin_2_16", 2, 16, "verify lin_2_16" },
                                { "lin_4_4", 4, 4, "verify lin_4_4" },     { "lin_4_8", 4, 8, "verify lin_4_8" },
                                { "dq_1_8", 1, 8, "prefill dq_1_8" },      { "dq_2_4", 2, 4, "prefill dq_2_4" },
                                { "dq_2_8", 2, 8, "prefill dq_2_8" },      { "dq_4_2", 4, 2, "prefill dq_4_2" },
                                { "dq_4_4", 4, 4, "prefill dq_4_4" },      { "lin_dq", 4, 8, "prefill dq_4_8" } };
    for (int m : { 1, 8, 12, 16 })
        for (const V & v : vs) {
            if ((m == 1) != (v.mt == 1)) continue;
            LinP lp = {};
            lp.nseg = 1; lp.m = (u32) m; lp.tg_rows = (u32) (4 * v.nr);
            Seg s = {};
            s.w = U.w; s.s = U.s; s.b = U.b; s.type = SEG_Q4; s.rows = rows; s.K = K; s.rnd = 1;
            s.x_off = xo; s.x_stride = K; s.y_off = yo; s.y_stride = rows;
            lp.seg[0] = s;
            lp.tg_start[1] = (rows + lp.tg_rows - 1) / lp.tg_rows;
            report(v.label, m, time_kernel(g, v.k, lp, lp.tg_start[1], (m + v.mt - 1) / v.mt, iters));
        }
    return 0;
}

}  // namespace pa
