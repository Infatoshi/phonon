// phonon_metal --kbench: decode-shape kernels in isolation, 48 back-to-back dispatches (one per visit, real
// weights of each layer so nothing stays cached) in one command buffer; prints us per dispatch and GB/s
#include "bench.hpp"

namespace pm {

static double time_cb(Gpu & g, const std::function<void(Enc &)> & f, int reps = 5) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        Enc E(&g);
        f(E);
        t.push_back(E.finish());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void kbench(Engine & eng, int m) {
    Decoder & d = eng.dec;
    Gpu & g = eng.gpu;
    float * A = (float *) d.arena.contents;
    for (size_t i = 0; i < (size_t) d.o_end; ++i) A[i] = 0.01f * (float) ((i * 2654435761u) % 200) - 1.f;
    auto report = [&](const char * name, double ms, int n, double bytes) {
        printf("%-34s %8.1f us/dispatch %8.1f GB/s\n", name, ms * 1e3 / n, bytes / (ms * 1e-3) / 1e9 / 1);
    };
    const uint32_t y = d.o_y;
    // qkv projection segments (local layer shapes), rows 8576 x K 2304
    {
        double bytes = 0;
        const double ms = time_cb(g, [&](Enc & E) {
            d.bind(E);
            bytes = 0;
            for (int v = 0; v < NVISIT; ++v) {
                const LayerW & l = d.L[d.visits[v].layer];
                std::vector<Seg> segs;
                const QW * qs[5] = { &l.wq, &l.wr, &l.wg, &l.wk, &l.wv };
                const uint32_t yo[5] = { Decoder::YQ, Decoder::YR, Decoder::YG, Decoder::YK, Decoder::YV };
                for (int j = 0; j < 5; ++j) {
                    Seg s = {};
                    s.w = qs[j]->w; s.s = qs[j]->s; s.b = qs[j]->b; s.type = SEG_Q4; s.rows = (u32) qs[j]->rows; s.K = (u32) qs[j]->K;
                    s.round = 1; s.x_off = d.o_src; s.x_stride = W; s.y_off = y + yo[j]; s.y_stride = Decoder::YS;
                    segs.push_back(s);
                    bytes += (double) qs[j]->rows * qs[j]->K * 0.5625;
                }
                d.lin_pub(E, segs, m);
            }
        });
        report("lin q|r|g|k|v (8576x2304)", ms, NVISIT, bytes);
    }
    {  // unembed
        double bytes = (double) VOCAB * W * 0.5625;
        const double ms = time_cb(g, [&](Enc & E) {
            d.bind(E);
            Seg s = {};
            s.w = d.unembed.w; s.s = d.unembed.s; s.b = d.unembed.b; s.type = SEG_Q4; s.rows = VOCAB; s.K = W; s.round = 1;
            s.x_off = d.o_h; s.x_stride = W; s.y_off = d.o_logits; s.y_stride = Decoder::LOGIT_STRIDE;
            d.lin_pub(E, { s }, m);
        });
        report("lin unembed (200058x2304)", ms, 1, bytes);
    }
    {  // MoE: m tokens, 4 experts each (distinct experts per token where possible)
        int32_t * I = d.I;
        double bytes13 = 0, bytes2 = 0;
        const double ms = time_cb(g, [&](Enc & E) {
            d.bind(E);
            bytes13 = bytes2 = 0;
            for (int v = 0; v < NVISIT; ++v) {
                const LayerW & l = d.L[d.visits[v].layer];
                // routing: token t uses experts (7t + 13j) % 80
                std::vector<int> cnt(NEXP, 0);
                for (int t = 0; t < m; ++t) for (int j = 0; j < 4; ++j) I[I_IDS + t * 4 + j] = (7 * t + 13 * j + v) % NEXP;
                RouteP rp = {};
                (void) rp;
                for (int i = 0; i < m * 4; ++i) cnt[I[I_IDS + i]]++;
                int off = 0, nw = 0;
                for (int e = 0; e < NEXP; ++e) {
                    I[I_CNT + e] = cnt[e]; I[I_OFF + e] = off;
                    if (cnt[e]) { I[I_WORK13 + nw] = e << 16; I[I_WORK2 + nw] = e << 16; ++nw; }
                    off += cnt[e];
                    cnt[e] = 0;
                }
                for (int i = 0; i < m * 4; ++i) { const int e = I[I_IDS + i]; I[I_LIST + I[I_OFF + e] + cnt[e]++] = i; }
                I[I_IND] = W / QMM_ROWS; I[I_IND + 1] = nw; I[I_IND + 2] = 1; I[I_IND + 3] = W / QMM_ROWS; I[I_IND + 4] = nw; I[I_IND + 5] = 1;
                bytes13 += nw * (double) l.w13_es * 1.125;
                bytes2 += nw * (double) l.w2_es * 1.125;
                d.moe_pub(E, l, m);
            }
        });
        report("moe w13+w2 (4 experts/token)", ms, NVISIT, bytes13 + bytes2);
    }
}

}  // namespace pm
