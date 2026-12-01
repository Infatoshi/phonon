// phonon_android decoder (mirrors ml/phonon_q4_mlx.py Inkling2Loop.forward / visit / _pre / _qkv / _attend / _post /
// moe, and engine/v6/metal/decoder.mm). Router top-k and gates run on the CPU (big core) between the two GPU
// segments of each visit, because the chosen experts decide which UFS blocks must be paged in.
#include "decoder.hpp"

#include <algorithm>
#include <cmath>

#include "json.hpp"

namespace pa {

static QW qw(const Resident & r, const STFile & st, const std::string & n) {
    QW q;
    const STensor & t = st.get(n);
    q.w = r.at(n);
    q.s = r.at(n + ".scales");
    q.b = r.at(n + ".biases");
    q.rows = (int) t.shape[t.shape.size() - 2];
    q.K = (int) t.shape.back() * 8;
    return q;
}

uint32_t Decoder::ring_off(int v, int j) const {
    static const uint32_t pre[4] = { 0, 1024, 2048, 4352 };
    return (uint32_t) v * RING * 6656 + RING * pre[j];
}

static std::string read_text(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) die("cannot read %s", p.c_str());
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}

void Decoder::load(Gpu * gpu, const std::string & dir, int k, size_t expert_budget, int io_threads) {
    g = gpu;
    topk = k;
    const std::string cfgs = read_text(dir + "/config.json");
    ph::Json cfg = ph::json_parse(cfgs.data(), cfgs.size());
    const ph::Json & c = cfg["text_config"];
    auto I = [&](const char * n) { return (int) c[n].as_int(); };
    if (I("hidden_size") != W || I("num_hidden_layers") != NLAYER || I("num_attention_heads") != NHEAD ||
        I("num_key_value_heads") != NKVH || I("head_dim") != HDIM || I("d_rel") != DREL || I("rel_extent") != EXTENT ||
        I("n_routed_experts") != NEXP || I("intermediate_size") != INTER || I("unpadded_vocab_size") != VOCAB ||
        I("n_layers_per_attn_res_block") != BLOCK || (int) c["loop_config"]["core_start"].as_int() != CORE0 ||
        (int) c["loop_config"]["core_end"].as_int() != CORE1 || (int) c["loop_config"]["num_passes"].as_int() != NPASS)
        die("config.json does not match the compiled Phonon v6 shapes");
    route_scale = (float) c["route_scale"].as_double();
    gate_cap = (float) c["mlp_gate_softcap"].as_double();
    up_cap = (float) c["mlp_up_softcap"].as_double();
    softcap = (float) c["final_logit_softcapping"].as_double();
    qk_thr = (float) c["qk_l2_clip_threshold"].as_double();
    rel_thr = (float) c["rel_l2_clip_threshold"].as_double();
    alpha = (float) c["log_scaling_alpha"].as_double();
    n_floor = (float) c["log_scaling_n_floor"].as_double();
    std::vector<bool> local(NLAYER, false);
    for (auto & n : c["local_layer_ids"].arr) local[(size_t) n.as_int()] = true;

    st.open(dir + "/dense_q4_g64.safetensors");
    const std::string P = "model.llm.";
    // embed stays on flash (rows are pread on demand); the queries are folded into consts
    dense.load(*g, st, { P + "embed.weight", P + "attn_res.", P + "middle_cycle_cross_pass" });
    emb_w = st.get(P + "embed.weight");
    emb_s = st.get(P + "embed.weight.scales");
    emb_b = st.get(P + "embed.weight.biases");
    {
        const auto v = st.load(P + "embed_norm.weight");
        embed_norm.resize(W);
        for (int i = 0; i < W; ++i) embed_norm[i] = bf16_to_f(((const uint16_t *) v.data())[i]);
    }
    unembed = qw(dense, st, P + "unembed.weight");
    L.resize(NLAYER);
    static const char * mods[4] = { "attn", "k", "v", "mlp" };
    for (int i = 0; i < NLAYER; ++i) {
        LayerW & l = L[i];
        const std::string p = P + "layers." + std::to_string(i) + ".", a = p + "attn.";
        l.local = local[i];
        l.wq = qw(dense, st, a + "wq_du.weight");
        l.wr = qw(dense, st, a + "wr_du.weight");
        l.wg = qw(dense, st, a + "gate_attn.weight");
        l.wk = qw(dense, st, a + "wk_dv.weight");
        l.wv = qw(dense, st, a + "wv_dv.weight");
        l.wo = qw(dense, st, a + "wo_ud.weight");
        l.ws = dense.at(a + "attn_sink_proj.weight");
        if (l.local) {
            l.attn_norm = dense.at(p + "attn_norm.weight");
            l.k_conv = dense.at(a + "k_sconv.weight");
            l.v_conv = dense.at(a + "v_sconv.weight");
        } else {
            l.k_conv = dense.at(a + "k_sconv.static_w");
            l.v_conv = dense.at(a + "v_sconv.static_w");
            l.wk_dyn = dense.at(a + "k_sconv.weight_proj");
            l.wv_dyn = dense.at(a + "v_sconv.weight_proj");
            for (int j = 0; j < 3; ++j) l.qkv_norm[j] = dense.at(p + std::string(1, "qkv"[j]) + "_input_norm.weight");
        }
        l.q_scale = dense.at(a + "q_l2_clip.scale");
        l.rel_scale = dense.at(a + "rel_l2_clip.scale");
        l.rel_proj = dense.at(a + "rel_logits_proj.proj");
        l.mlp_norm = dense.at(p + "mlp_norm.weight");
        l.attn_sconv = dense.at(p + "attn_sconv.weight");
        l.mlp_sconv = dense.at(p + "mlp_sconv.weight");
        l.router_w = dense.at(p + "mlp.gate.weight");
        if (st.get(p + "mlp.gate.bias").dtype != "F32" || st.get(p + "mlp.gate.weight").dtype != "BF16")
            die("unexpected router dtypes in layer %d", i);
        {
            const auto v = st.load(p + "mlp.gate.bias");
            l.router_b.assign((const float *) v.data(), (const float *) v.data() + NEXP);
        }
        if (i >= CORE0 && i < CORE1)
            for (int j = 0; j < 4; ++j) {
                const std::string cp = p + "controllers." + mods[j] + ".";
                l.down[j] = dense.at(cp + "down_weight");
                l.gain[j] = dense.at(cp + "gain_weight");
                l.forget[j] = dense.at(cp + "forget_weight");
            }
    }
    for (int i = 0; i < CORE0; ++i) visits.push_back({ i, -1 });
    for (int p = 0; p < NPASS; ++p)
        for (int i = CORE0; i < CORE1; ++i) visits.push_back({ i, p });
    for (int i = CORE1; i < NLAYER; ++i) visits.push_back({ i, -1 });

    // consts: depth-attention queries pre-scaled by W^-0.5 in f32, exactly as the reference
    std::vector<float> cv;
    const float sc = (float) (1.0 / std::sqrt((double) W));
    auto add = [&](const std::string & name, int row0, int nrows) {
        const uint32_t o = (uint32_t) cv.size();
        const auto v = st.load(name);
        const float * p = (const float *) v.data();
        for (int i = row0 * W; i < (row0 + nrows) * W; ++i) cv.push_back(p[i] * sc);
        return o;
    };
    for (int li = 1; li < NLAYER; ++li) {
        const STensor & t = st.get(P + "attn_res.attn_queries." + std::to_string(li - 1));
        c_attn_q[li] = add(P + "attn_res.attn_queries." + std::to_string(li - 1), 0, (int) (t.bytes / 4 / W));
    }
    for (int li = 0; li < NLAYER; ++li) c_mlp_q[li] = add(P + "attn_res.mlp_queries." + std::to_string(li), 0, 1);
    c_out_q = add(P + "attn_res.output_query", 0, 1);
    c_loop_q = (uint32_t) cv.size();
    for (int ci = 0; ci < CORE1 - CORE0; ++ci) {
        add(P + "middle_cycle_cross_pass_queries", 2 * ci, 1);
        add(P + "middle_cycle_cross_pass_kv_queries", 2 * ci, 1);
        add(P + "middle_cycle_cross_pass_kv_queries", 2 * ci + 1, 1);
        add(P + "middle_cycle_cross_pass_queries", 2 * ci + 1, 1);
    }
    cbuf = g->alloc(cv.size() * 4 + (1 << 20));  // + room for the audio consts (positional table)
    memcpy(cbuf.p, cv.data(), cv.size() * 4);

    uint32_t off = 0;
    auto take = [&](size_t n) { const uint32_t o = off; off += (uint32_t) ((n + 63) / 64 * 64); return o; };
    o_slot0 = take((size_t) (NVISIT + 1) * TM * W);
    o_st = take(3 * TM * W);
    o_ms = take(3 * TM * W);
    o_src = take(3 * TM * W);
    o_co = take(3 * TM * W);
    o_hid = take(TM * W);
    o_y = take((size_t) TM * YS);
    o_kc = take(TM * 2048);
    o_q = take(TM * 3072);
    o_r = take(TM * 384);
    o_o = take(TM * 3072);
    o_araw = take(TM * W);
    o_att = take(TM * W);
    o_min = take(TM * W);
    o_mlpin = take(TM * W);
    o_rl = take(TM * NEXP);
    o_gam = take(TM * 8);
    o_a13 = take((size_t) TM * MAXK * INTER);
    o_d = take((size_t) TM * MAXK * W);
    o_h = take(TM * W);
    o_logits = take((size_t) SMALL_T * LOGIT_STRIDE);
    o_aud = take((size_t) CTX * W);
    o_end = off;
    arena_floats = o_end;
    arena = g->alloc((size_t) arena_floats * 4);
    kv = g->alloc((size_t) NVISIT * 2 * CTX * NKVH * HDIM * 2);
    ring = g->alloc((size_t) NVISIT * RING * 6656 * 4);
    reset_ring();
    ints = g->alloc(I_SIZE * 4);
    memset(ints.p, 0, ints.size);
    set_base();
    ex.open(*g, dir + "/experts_q4_g64.bin", expert_budget, io_threads);
}

void Decoder::set_base() {
    g->base.arena = arena.addr;
    g->base.ints = ints.addr;
    g->base.kv = kv.addr;
    g->base.ring = ring.addr;
    g->base.cn = cbuf.addr;
}

// ---------------------------------------------------------------------------------------------------- pieces
void Decoder::lin(const std::vector<Seg> & segs, int m) {
    if (prefill_gemm && m > SMALL_T) {
        for (const Seg & s : segs) {
            GemmP q = {};
            q.M = (u32) m; q.N = s.rows; q.K = s.K; q.amode = AM_DENSE; q.a_off = s.x_off; q.a_stride = s.x_stride;
            q.c_off = s.y_off; q.c_stride = s.y_stride; q.rnd = s.rnd;
            q.bmode = s.type == SEG_Q4 ? BM_Q4 : BM_BF16;
            q.b_off[0] = s.w; q.s_off[0] = s.s; q.z_off[0] = s.b;
            g->dispatch("gemm", g->param(q), (s.rows + 63) / 64, (u32) (m + 31) / 32);
        }
        return;
    }
    // matvec family for every M: weights stream once per token tile, the per-token arithmetic is identical for
    // decode (M=1), speculative verify (2..18 rows, tiles of 8) and prefill (DQ numerics, tiles of 8)
    const char * k = m == 1 ? "lin_4_1" : m <= SMALL_T ? "lin_4_8" : "lin_dq";
    const int nr = m == 1 ? 4 : 4, mt = m == 1 ? 1 : 8;
    LinP p = {};
    p.nseg = (u32) segs.size(); p.m = (u32) m; p.tg_rows = 4 * nr;
    for (size_t i = 0; i < segs.size(); ++i) {
        p.seg[i] = segs[i];
        p.tg_start[i + 1] = p.tg_start[i] + (segs[i].rows + p.tg_rows - 1) / p.tg_rows;
    }
    g->dispatch(k, g->param(p), p.tg_start[segs.size()], (m + mt - 1) / mt);
}

void Decoder::res(int T, const std::vector<uint32_t> & srcs, int add, uint32_t q_off, int nq, const uint32_t * out,
                  const uint32_t * norm_out, const uint64_t * norm_w, int row0) {
    ResP p = {};
    p.n = (u32) srcs.size(); p.nq = (u32) nq;
    p.has_add = add >= 0; p.add = add >= 0 ? (u32) add : 0;
    for (size_t i = 0; i < srcs.size(); ++i) p.src[i] = srcs[i];
    p.q_off = q_off;
    for (int q = 0; q < 3; ++q) {
        p.sout[q] = out && q < nq ? out[q] : ~0u;
        p.norm_out[q] = norm_out && q < nq ? norm_out[q] : ~0u;
        p.norm_w[q] = norm_w && q < nq ? norm_w[q] : 0;
    }
    p.row0 = (u32) row0; p.stride = W; p.eps = 1e-6f;
    g->dispatch("attn_res", g->param(p), T - row0);
}

void Decoder::norm(int T, int nj, const uint32_t * in, const uint32_t * out, const uint64_t * w) {
    NormP p = {};
    p.njob = (u32) nj; p.dim = W; p.row0 = 0; p.stride = W; p.eps = 1e-6f; p.wmode = 0; p.rnd = 1;
    for (int j = 0; j < nj; ++j) { p.job[j].w = w ? w[j] : 0; p.job[j].src = in[j]; p.job[j].dst = out[j]; }
    g->dispatch("rmsnorm", g->param(p), T);
}

void Decoder::ctrl(int T, const LayerW & l, int row, uint32_t dest, uint32_t msg, uint32_t out) {
    CtrlP p = {};
    p.dest = dest; p.msg = msg; p.hid = o_hid; p.dst = out;
    p.down = l.down[row]; p.gain = l.gain[row]; p.forget = l.forget[row];
    p.stride = W; p.W = W;
    const uint64_t a = g->param(p);
    g->dispatch("ctrl_down", a, 64 / 16, T);
    g->dispatch("ctrl_out", a, (W + 255) / 256, T);
}

void Decoder::conv(int T, int pos0, const std::vector<ConvJob> & jobs) {
    ConvP p = {};
    p.njob = (u32) jobs.size(); p.T = (u32) T; p.pos0 = (u32) pos0; p.R = RING;
    p.stride = W;
    u32 cmax = 0;
    for (size_t i = 0; i < jobs.size(); ++i) { p.job[i] = jobs[i]; cmax = std::max(cmax, jobs[i].C); }
    const bool split = T > RING - 3;
    p.wmin = split ? (u32) T : 0;
    g->dispatch("sconv", g->param(p), (cmax + 255) / 256, T, (u32) jobs.size());
    if (split) {
        p.store_only = 1;
        p.wmin = (u32) (T - (RING - 4));
        g->dispatch("sconv", g->param(p), (cmax + 255) / 256, T, (u32) jobs.size());
    }
}

static Seg qseg(const QW & q, uint32_t x_off, uint32_t x_stride, uint32_t y_off, uint32_t y_stride) {
    Seg s = {};
    s.w = q.w; s.s = q.s; s.b = q.b; s.type = SEG_Q4; s.rows = (u32) q.rows; s.K = (u32) q.K; s.rnd = 1;
    s.x_off = x_off; s.x_stride = x_stride; s.y_off = y_off; s.y_stride = y_stride;
    return s;
}
static Seg bseg(uint64_t w, int rows, uint32_t x_off, uint32_t y_off, uint32_t y_stride, int rnd = 1) {
    Seg s = {};
    s.w = w; s.type = SEG_BF16; s.rows = (u32) rows; s.K = W; s.rnd = (u32) rnd;
    s.x_off = x_off; s.x_stride = W; s.y_off = y_off; s.y_stride = y_stride;
    return s;
}

// first GPU segment of a visit: depth mixing (+ loop controllers) -> projections -> convs -> attention -> wo ->
// attn conv -> depth mixing -> mlp norm -> router logits
void Decoder::visit_a(int v, VisitCtx & c, int T, int pos0) {
    const int li = visits[v].layer;
    const LayerW & l = L[li];
    const bool has_bank = !c.bank.empty();
    const int nq = l.local ? 1 : 3;
    const uint32_t SRC[3] = { o_src, o_src + TM * W, o_src + 2 * TM * W };
    const uint32_t ST[3] = { o_st, o_st + TM * W, o_st + 2 * TM * W };
    const uint32_t MS[3] = { o_ms, o_ms + TM * W, o_ms + 2 * TM * W };
    const uint32_t CO[3] = { o_co, o_co + TM * W, o_co + 2 * TM * W };
    const uint64_t norms[3] = { l.local ? l.attn_norm : l.qkv_norm[0], l.local ? l.attn_norm : l.qkv_norm[1],
                                l.local ? l.attn_norm : l.qkv_norm[2] };
    std::vector<uint32_t> srcs;
    for (int b : c.blocks) srcs.push_back(slot(b));
    srcs.push_back(slot(c.partial));
    std::vector<uint32_t> bsrc;
    for (int b : c.bank) bsrc.push_back(slot(b));
    const int ci = li - CORE0;

    if (has_bank) {
        res(T, srcs, -1, c_attn_q[li], nq, ST, nullptr, nullptr);
        res(T, bsrc, -1, c_loop_q + (uint32_t) ci * 4 * W, nq, MS, nullptr, nullptr);
        for (int j = 0; j < nq; ++j) ctrl(T, l, j, ST[j], MS[j], CO[j]);
        norm(T, nq, CO, SRC, norms);
    } else if (c.blocks.empty()) {
        const uint32_t in[3] = { slot(c.partial), slot(c.partial), slot(c.partial) };
        norm(T, nq, in, SRC, norms);
    } else {
        res(T, srcs, -1, c_attn_q[li], nq, nullptr, SRC, norms);
    }

    const uint32_t y = o_y;
    std::vector<Seg> segs = {
        qseg(l.wq, SRC[0], W, y + YQ, YS), qseg(l.wr, SRC[0], W, y + YR, YS), qseg(l.wg, SRC[0], W, y + YG, YS),
        qseg(l.wk, SRC[l.local ? 0 : 1], W, y + YK, YS), qseg(l.wv, SRC[l.local ? 0 : 2], W, y + YV, YS),
        bseg(l.ws, NHEAD, SRC[0], y + YSINK, YS),
    };
    if (!l.local) {
        segs.push_back(bseg(l.wk_dyn, NKVH * 4, SRC[1], y + YDK, YS));
        segs.push_back(bseg(l.wv_dyn, NKVH * 4, SRC[2], y + YDV, YS));
    }
    lin(segs, T);
    {
        ConvJob k = {}, vv = {};
        k.x_off = y + YK; k.x_stride = YS; k.y_off = o_kc; k.y_stride = 2048; k.C = 1024; k.ring_off = ring_off(v, 0);
        k.w = l.k_conv; k.dynamic_ = !l.local; k.dyn_off = y + YDK; k.dyn_stride = YS; k.heads = NKVH;
        k.scale = l.local ? (float) std::pow(5.0, -0.5) : (float) std::pow(9.0, -0.5);
        vv = k;
        vv.x_off = y + YV; vv.y_off = o_kc + 1024; vv.ring_off = ring_off(v, 1); vv.w = l.v_conv; vv.dyn_off = y + YDV;
        conv(T, pos0, { k, vv });
    }
    {
        QkP p = {};
        p.T = (u32) T; p.pos0 = (u32) pos0; p.global_ = !l.local;
        p.q_in = y + YQ; p.r_in = y + YR; p.stride_in = YS; p.k_in = o_kc; p.v_in = o_kc + 1024; p.kv_stride_in = 2048;
        p.q_out = o_q; p.r_out = o_r; p.kc_off = kc_off(v); p.vc_off = vc_off(v);
        p.q_scale = l.q_scale; p.rel_scale = l.rel_scale;
        p.qk_thr = qk_thr; p.rel_thr = rel_thr; p.alpha = alpha; p.n_floor = n_floor;
        g->dispatch("qk_post", g->param(p), T);
    }
    {
        AttnP p = {};
        p.T = (u32) T; p.pos0 = (u32) pos0; p.local_ = l.local; p.window = 1023;
        p.q_off = o_q; p.r_off = o_r; p.sink_off = y + YSINK; p.sink_stride = YS; p.gate_off = y + YG; p.gate_stride = YS;
        p.o_off = o_o; p.kc_off = kc_off(v); p.vc_off = vc_off(v); p.extent = EXTENT; p.rel_proj = l.rel_proj;
        g->dispatch("attn", g->param(p), NHEAD, T);
    }
    lin({ qseg(l.wo, o_o, NHEAD * HDIM, o_araw, W) }, T);
    {
        ConvJob a = {};
        a.x_off = o_araw; a.x_stride = W; a.y_off = o_att; a.y_stride = W; a.C = W; a.ring_off = ring_off(v, 2);
        a.w = l.attn_sconv; a.scale = (float) std::pow(5.0, -0.5);
        conv(T, pos0, { a });
    }
    const bool boundary = li % BLOCK == 0;
    std::vector<uint32_t> msrc = srcs;
    if (boundary) msrc.push_back(o_att);
    const uint32_t mlpin[1] = { o_mlpin };
    const uint64_t mnorm[1] = { l.mlp_norm };
    if (has_bank) {
        const uint32_t mo[1] = { o_min };
        res(T, msrc, boundary ? -1 : (int) o_att, c_mlp_q[li], 1, mo, nullptr, nullptr);
        res(T, bsrc, -1, c_loop_q + (uint32_t) ci * 4 * W + 3 * W, 1, MS, nullptr, nullptr);
        ctrl(T, l, 3, o_min, MS[0], CO[0]);
        norm(T, 1, CO, mlpin, mnorm);
    } else {
        res(T, msrc, boundary ? -1 : (int) o_att, c_mlp_q[li], 1, nullptr, mlpin, mnorm);
    }
    // router logits (f32)
    lin({ bseg(l.router_w, NEXP, o_mlpin, o_rl, NEXP, 0) }, T);
}

static inline float sigmf(float x) { return 1.f / (1.f + std::exp(-x)); }

// CPU top-k routing + expert paging, then the second GPU segment: MoE, mlp conv + residual
void Decoder::visit_b(int v, VisitCtx & c, int T, int pos0, FwdStats * fs) {
    const int li = visits[v].layer;
    const LayerW & l = L[li];
    const double t0 = now_ms();
    const float * lg = (const float *) arena.p + o_rl;
    float * gam = (float *) arena.p + o_gam;
    std::vector<int> ids((size_t) T * topk);
    std::vector<float> lgc((size_t) T * NEXP);
    memcpy(lgc.data(), lg, lgc.size() * 4);  // one bulk read of the uncached UMA rows
    for (int t = 0; t < T; ++t) {
        const float * x = &lgc[(size_t) t * NEXP];
        float sel[NEXP];
        for (int e = 0; e < NEXP; ++e) sel[e] = sigmf(x[e]) + l.router_b[e];
        uint64_t used0 = 0, used1 = 0;
        float ch[MAXK];
        for (int j = 0; j < topk; ++j) {
            float best = -INFINITY;
            int bi = 0;
            for (int e = 0; e < NEXP; ++e) {
                const bool u = e < 64 ? (used0 >> e) & 1 : (used1 >> (e - 64)) & 1;
                if (u) continue;
                if (sel[e] > best) { best = sel[e]; bi = e; }
            }
            if (bi < 64) used0 |= 1ull << bi; else used1 |= 1ull << (bi - 64);
            ids[(size_t) t * topk + j] = bi;
            ch[j] = std::log(sigmf(x[bi]));
        }
        float mx = -INFINITY;
        for (int j = 0; j < topk; ++j) mx = std::max(mx, ch[j]);
        float s = 0.f;
        for (int j = 0; j < topk; ++j) { ch[j] = std::exp(ch[j] - mx); s += ch[j]; }
        for (int j = 0; j < topk; ++j) gam[t * topk + j] = ch[j] / s * route_scale;
    }
    // group pairs by expert
    std::vector<std::vector<int>> by(NEXP);
    for (int p = 0; p < T * topk; ++p) by[ids[p]].push_back(p);
    std::vector<int> keys, es;
    for (int e = 0; e < NEXP; ++e) if (!by[e].empty()) { keys.push_back(li * NEXP + e); es.push_back(e); }
    const double t1 = now_ms();
    std::vector<int> slots;
    ex.ensure(keys, slots);
    const double t2 = now_ms();
    if (fs) { fs->route_ms += t1 - t0; fs->page_ms += t2 - t1; }

    // work lists: pairs of each expert contiguous in ints[I_LIST..]; items of <= tile pairs
    int32_t * I = (int32_t *) ints.p;
    const bool small = !(prefill_gemm && T > SMALL_T);  // matvec MoE (tiles of 18 pairs per expert) unless gemm prefill
    const int tile = small ? 18 : 32;
    std::vector<MoeWork> w13, w2;
    int lo = I_LIST, maxcnt = 0;
    for (size_t i = 0; i < es.size(); ++i) {
        const auto & pl = by[es[i]];
        for (size_t j = 0; j < pl.size(); ++j) I[lo + j] = pl[j];
        for (size_t t0i = 0; t0i < pl.size(); t0i += tile) {
            const int cnt = (int) std::min<size_t>(tile, pl.size() - t0i);
            maxcnt = std::max(maxcnt, cnt);
            MoeWork a = {}, b = {};
            a.w = ex.addr(slots[i], 0); a.s = ex.addr(slots[i], 1); a.b = ex.addr(slots[i], 2);
            b.w = ex.addr(slots[i], 3); b.s = ex.addr(slots[i], 4); b.b = ex.addr(slots[i], 5);
            a.cnt = b.cnt = (u32) cnt;
            a.list_off = b.list_off = (u32) (lo + t0i);
            w13.push_back(a);
            w2.push_back(b);
        }
        lo += (int) pl.size();
    }

    g->begin();
    if (small) {
        std::vector<uint8_t> buf(sizeof(MoeP) - sizeof(MoeWork) + w13.size() * sizeof(MoeWork));
        MoeP * p = (MoeP *) buf.data();
        p->K = W; p->N = W; p->I = INTER; p->k = (u32) topk;
        p->x_off = o_mlpin; p->x_stride = W; p->y_off = o_a13; p->y_stride = INTER;
        p->gam_off = o_gam; p->w13 = 1; p->nwork = (u32) w13.size(); p->gate_cap = gate_cap; p->up_cap = up_cap;
        memcpy(p->work, w13.data(), w13.size() * sizeof(MoeWork));
        const char * kn = T > SMALL_T ? "moe_dq" : maxcnt <= 1 ? "moe_1" : maxcnt <= 4 ? "moe_4" : "moe_18";
        g->dispatch(kn, g->param_bytes(buf.data(), buf.size()), W / 8, (u32) w13.size());
        p->K = INTER; p->x_off = o_a13; p->x_stride = INTER; p->y_off = o_d; p->y_stride = W; p->w13 = 0;
        memcpy(p->work, w2.data(), w2.size() * sizeof(MoeWork));
        g->dispatch(kn, g->param_bytes(buf.data(), buf.size()), W / 8, (u32) w2.size());
    } else {
        std::vector<uint8_t> buf(sizeof(GemmP) - sizeof(MoeWork) + w13.size() * sizeof(MoeWork));
        GemmP * p = (GemmP *) buf.data();
        p->N = W; p->K = W; p->amode = AM_GATHER; p->a_off = o_mlpin; p->a_stride = W; p->div = (u32) topk;
        p->bmode = BM_Q4; p->c_off = o_a13; p->c_stride = INTER; p->swiglu = 1; p->gam_off = o_gam;
        p->rnd = 1; p->gate_cap = gate_cap; p->up_cap = up_cap; p->nwork = (u32) w13.size();
        memcpy(p->work, w13.data(), w13.size() * sizeof(MoeWork));
        g->dispatch("gemm", g->param_bytes(buf.data(), buf.size()), W / 64, (u32) w13.size());
        p->K = INTER; p->a_off = o_a13; p->a_stride = INTER; p->div = 1; p->c_off = o_d; p->c_stride = W; p->swiglu = 0;
        memcpy(p->work, w2.data(), w2.size() * sizeof(MoeWork));
        g->dispatch("gemm", g->param_bytes(buf.data(), buf.size()), W / 64, (u32) w2.size());
    }
    const bool boundary = li % BLOCK == 0;
    {
        ConvJob m = {};
        m.x_off = o_d; m.x_stride = W; m.C = W; m.ring_off = ring_off(v, 3); m.w = l.mlp_sconv;
        m.scale = (float) std::pow(5.0, -0.5); m.in_mode = CONV_IN_MOESUM; m.k = (u32) topk;
        m.res_mode = boundary ? 1 : 2; m.res_a = o_att; m.res_p = slot(c.partial); m.res_out = slot(v + 1);
        conv(T, pos0, { m });
    }
    if (boundary) c.blocks.push_back(c.partial);
    c.partial = v + 1;
}

void Decoder::embed_rows(const std::vector<int> & ids, int aud_start, int n_aud) {
    float * A = (float *) arena.p;
    const int K8 = W / 8, K64 = W / 64;
    std::vector<uint32_t> wq(K8);
    std::vector<uint16_t> s(K64), b(K64);
    std::vector<float> e(W);
    for (int t = 0; t < (int) ids.size(); ++t) {
        if (t >= aud_start && t < aud_start + n_aud) continue;
        const uint64_t id = (uint64_t) ids[t];
        pread_all(st.fd, wq.data(), K8 * 4, emb_w.off + id * K8 * 4);
        pread_all(st.fd, s.data(), K64 * 2, emb_s.off + id * K64 * 2);
        pread_all(st.fd, b.data(), K64 * 2, emb_b.off + id * K64 * 2);
        float ss = 0.f;
        for (int i = 0; i < W; ++i) {
            const float q = (float) ((wq[i / 8] >> (4 * (i % 8))) & 15u);
            const float sc = bf16_round(f16_to_f(s[i / 64])), bi = bf16_round(f16_to_f(b[i / 64]));
            e[i] = bf16_round(q * sc + bi);
            ss += e[i] * e[i];
        }
        const float r = 1.f / std::sqrt(ss / (float) W + 1e-6f);
        float * out = A + slot(0) + (size_t) t * W;
        for (int i = 0; i < W; ++i) out[i] = bf16_round(e[i] * r * embed_norm[i]);
    }
}

std::vector<int> Decoder::forward(const std::vector<int> & ids, int pos0, int aud_start, int n_aud, int aud_row0,
                                  int logit_row0, const std::vector<std::vector<int>> & bans, FwdStats * fs,
                                  bool write_capped) {
    const int T = (int) ids.size();
    if (T > TM || pos0 + T > CTX) die("forward of %d rows at %d exceeds the engine caps (%d rows, %d positions)", T, pos0, TM, CTX);
    const double tw0 = now_ms();
    FwdStats local;
    if (!fs) fs = &local;
    embed_rows(ids, aud_start, n_aud);
    fs->embed_ms += now_ms() - tw0;
    const int rows = logit_row0 >= 0 ? T - logit_row0 : 0;
    int32_t * I = (int32_t *) ints.p;
    for (int r = 0; r < rows; ++r) {
        int32_t * b = I + I_BAN + r * BAN_STRIDE;
        const std::vector<int> & bl = r < (int) bans.size() ? bans[r] : std::vector<int>();
        b[0] = (int32_t) std::min<size_t>(bl.size(), MAX_BAN);
        for (int i = 0; i < b[0]; ++i) b[1 + i] = bl[i];
    }
    const int nd0 = g->n_dispatch;
    g->begin();
    if (n_aud > 0) {
        CopyP p = {};
        p.src = o_aud + (u32) aud_row0 * W; p.dst = slot(0) + (u32) aud_start * W; p.n = (u32) n_aud * W;
        g->dispatch("copy", g->param(p), (p.n + 255) / 256);
    }
    VisitCtx c;
    int v = 0;
    auto run = [&](int vi) {
        visit_a(vi, c, T, pos0);
        const double ts = now_ms();
        fs->gpu_ms += g->submit();
        fs->submit_wall_ms += now_ms() - ts;
        ++fs->submits;
        visit_b(vi, c, T, pos0, fs);
    };
    for (int i = 0; i < CORE0; ++i, ++v) run(v);
    const std::vector<int> pre_blocks = c.blocks;
    const int pre_partial = c.partial;
    for (int p = 0; p < NPASS; ++p) {
        if (p) {
            c.bank.assign(c.blocks.begin() + pre_blocks.size() + 1, c.blocks.end());
            c.bank.push_back(c.partial);
            c.partial = pre_partial;
            c.blocks = pre_blocks;
        }
        for (int i = CORE0; i < CORE1; ++i, ++v) run(v);
    }
    c.bank.clear();
    for (int i = CORE1; i < NLAYER; ++i, ++v) run(v);
    std::vector<int> out;
    if (logit_row0 >= 0) {
        std::vector<uint32_t> srcs;
        for (int b : c.blocks) srcs.push_back(slot(b));
        srcs.push_back(slot(c.partial));
        const uint32_t h[1] = { o_h };
        const uint64_t fn[1] = { dense.at("model.llm.norm.weight") };
        res(T, srcs, -1, c_out_q, 1, nullptr, h, fn, logit_row0);
        Seg u = qseg(unembed, o_h + (uint32_t) logit_row0 * W, W, o_logits, LOGIT_STRIDE);
        u.rows = VOCAB;
        u.rnd = 1;
        lin({ u }, rows);
        ArgP ap = {};
        ap.rows = (u32) rows; ap.V = VOCAB; ap.logit_off = o_logits; ap.logit_stride = LOGIT_STRIDE;
        ap.chunk = 4096; ap.nchunk = (VOCAB + ap.chunk - 1) / ap.chunk; ap.softcap = softcap;
        ap.write_capped = write_capped;
        const uint64_t a = g->param(ap);
        g->dispatch("argmax1", a, ap.nchunk, rows);
        g->dispatch("argmax2", a, (rows + 31) / 32);
    }
    const double ts = now_ms();
    fs->gpu_ms += g->submit();
    fs->submit_wall_ms += now_ms() - ts;
    ++fs->submits;
    out.assign(I + I_ARGMAX, I + I_ARGMAX + rows);
    fs->dispatches += g->n_dispatch - nd0;
    fs->wall_ms += now_ms() - tw0;
    return out;
}

}  // namespace pa
