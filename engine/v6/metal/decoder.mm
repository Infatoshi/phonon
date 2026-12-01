// phonon_metal decoder: weights table, arena layout and the per-forward kernel sequence (mirrors
// ml/phonon_q4_mlx.py Inkling2Loop.forward / visit / _pre / _qkv / _attend / _post / moe).
#include "decoder.hpp"

#include <cmath>
#include <dirent.h>

namespace pm {

static QW qw(const SafeTensors & st, const std::string & n) {
    QW q;
    const Tensor & t = st.get(n);
    q.w = t.off;
    q.s = st.off(n + ".scales");
    q.b = st.off(n + ".biases");
    q.rows = (int) t.shape[t.shape.size() - 2];
    q.K = (int) t.shape.back() * 8;
    return q;
}

static std::string find_decoder(const std::string & dir) {
    DIR * d = opendir(dir.c_str());
    std::string best;
    if (!d) return best;
    while (dirent * e = readdir(d)) {
        std::string n = e->d_name;
        const std::string suf = "_q4_g64.safetensors";
        if (n.rfind("decoder_e", 0) == 0 && n.size() > suf.size() && n.substr(n.size() - suf.size()) == suf) best = n;
    }
    closedir(d);
    return best.empty() ? best : dir + "/" + best;
}

uint32_t Decoder::ring_off(int v, int j) const {
    static const uint32_t pre[4] = { 0, 1024, 2048, 4352 };
    return (uint32_t) v * RING * 6656 + RING * pre[j];
}

bool Decoder::load(Gpu * gpu, const std::string & dir, int k, std::string * err) {
    g = gpu;
    topk = k;
    const std::string path = paged() ? dir + "/dense_e80_q4_g64.safetensors" : find_decoder(dir);
    if (path.empty()) { *err = "no decoder_e*_q4_g64.safetensors in " + dir; return false; }
    if (!st.open(path, g->dev, err)) return false;
    if (paged()) {
        if (!pager.open(dir + "/experts_e80_q4_g64.bin", g, pager_slots, err)) return false;
        if (pager.nlayer != NLAYER || pager.nexp != NEXP) { *err = "expert pack shape mismatch"; return false; }
    }
    // config sanity: this engine's shapes are compiled in
    NSData * cd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(dir + "/config.json").c_str()]];
    NSDictionary * cfg = cd ? [NSJSONSerialization JSONObjectWithData:cd options:0 error:nil] : nil;
    NSDictionary * c = cfg[@"text_config"];
    if (!c || [c[@"hidden_size"] intValue] != W || [c[@"num_hidden_layers"] intValue] != NLAYER ||
        [c[@"num_attention_heads"] intValue] != NHEAD || [c[@"num_key_value_heads"] intValue] != NKVH ||
        [c[@"head_dim"] intValue] != HDIM || [c[@"d_rel"] intValue] != DREL || [c[@"rel_extent"] intValue] != EXTENT ||
        [c[@"n_routed_experts"] intValue] != NEXP || [c[@"intermediate_size"] intValue] != INTER ||
        [c[@"unpadded_vocab_size"] intValue] != VOCAB || [c[@"sliding_window_size"] intValue] != 1024 ||
        [c[@"n_layers_per_attn_res_block"] intValue] != BLOCK || [c[@"loop_config"][@"core_start"] intValue] != CORE0 ||
        [c[@"loop_config"][@"core_end"] intValue] != CORE1 || [c[@"loop_config"][@"num_passes"] intValue] != NPASS) {
        *err = "config.json does not match the compiled Phonon v6 shapes";
        return false;
    }
    route_scale = [c[@"route_scale"] floatValue];
    gate_cap = [c[@"mlp_gate_softcap"] floatValue];
    up_cap = [c[@"mlp_up_softcap"] floatValue];
    softcap = [c[@"final_logit_softcapping"] floatValue];
    qk_thr = [c[@"qk_l2_clip_threshold"] floatValue];
    rel_thr = [c[@"rel_l2_clip_threshold"] floatValue];
    alpha = [c[@"log_scaling_alpha"] floatValue];
    n_floor = [c[@"log_scaling_n_floor"] floatValue];
    std::vector<bool> local(NLAYER, false);
    for (NSNumber * n in c[@"local_layer_ids"]) local[n.intValue] = true;

    const std::string P = "model.llm.";
    embed = qw(st, P + "embed.weight");
    unembed = qw(st, P + "unembed.weight");
    embed_norm = st.off(P + "embed_norm.weight");
    final_norm = st.off(P + "norm.weight");
    L.resize(NLAYER);
    static const char * mods[4] = { "attn", "k", "v", "mlp" };
    for (int i = 0; i < NLAYER; ++i) {
        LayerW & l = L[i];
        const std::string p = P + "layers." + std::to_string(i) + ".", a = p + "attn.";
        l.local = local[i];
        l.wq = qw(st, a + "wq_du.weight");
        l.wr = qw(st, a + "wr_du.weight");
        l.wg = qw(st, a + "gate_attn.weight");
        l.wk = qw(st, a + "wk_dv.weight");
        l.wv = qw(st, a + "wv_dv.weight");
        l.wo = qw(st, a + "wo_ud.weight");
        l.ws = st.off(a + "attn_sink_proj.weight");
        if (l.local) {
            l.attn_norm = st.off(p + "attn_norm.weight");
            l.k_conv = st.off(a + "k_sconv.weight");
            l.v_conv = st.off(a + "v_sconv.weight");
        } else {
            l.k_conv = st.off(a + "k_sconv.static_w");
            l.v_conv = st.off(a + "v_sconv.static_w");
            l.wk_dyn = st.off(a + "k_sconv.weight_proj");
            l.wv_dyn = st.off(a + "v_sconv.weight_proj");
            for (int j = 0; j < 3; ++j) l.qkv_norm[j] = st.off(p + std::string(1, "qkv"[j]) + "_input_norm.weight");
        }
        l.q_scale = st.off(a + "q_l2_clip.scale");
        l.rel_scale = st.off(a + "rel_l2_clip.scale");
        l.rel_proj = st.off(a + "rel_logits_proj.proj");
        l.mlp_norm = st.off(p + "mlp_norm.weight");
        l.attn_sconv = st.off(p + "attn_sconv.weight");
        l.mlp_sconv = st.off(p + "mlp_sconv.weight");
        l.router_w = st.off(p + "mlp.gate.weight");
        l.router_b = st.off(p + "mlp.gate.bias");
        if (st.get(p + "mlp.gate.bias").dtype != "F32" || st.get(p + "mlp.gate.weight").dtype != "BF16")
            die("unexpected router dtypes in layer %d", i);
        if (paged()) {  // offsets within a cache slot; strides unused
            l.w13.w = pager.o_w13; l.w13.s = pager.o_s13; l.w13.b = pager.o_b13;
            l.w2.w = pager.o_w2; l.w2.s = pager.o_s2; l.w2.b = pager.o_b2;
        } else {
            l.w13 = qw(st, p + "mlp.experts.w13_weight");
            l.w2 = qw(st, p + "mlp.experts.w2_weight");
            l.w13_es = st.get(p + "mlp.experts.w13_weight").bytes / NEXP;
            l.s13_es = st.get(p + "mlp.experts.w13_weight.scales").bytes / NEXP;
            l.w2_es = st.get(p + "mlp.experts.w2_weight").bytes / NEXP;
            l.s2_es = st.get(p + "mlp.experts.w2_weight.scales").bytes / NEXP;
        }
        if (i >= CORE0 && i < CORE1)
            for (int j = 0; j < 4; ++j) {
                const std::string cp = p + "controllers." + mods[j] + ".";
                l.down[j] = st.off(cp + "down_weight");
                l.gain[j] = st.off(cp + "gain_weight");
                l.forget[j] = st.off(cp + "forget_weight");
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
        const float * p = (const float *) st.ptr(name);
        for (int i = row0 * W; i < (row0 + nrows) * W; ++i) cv.push_back(p[i] * sc);
        return o;
    };
    for (int li = 1; li < NLAYER; ++li) {
        const Tensor & t = st.get(P + "attn_res.attn_queries." + std::to_string(li - 1));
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
    cbuf = g->buffer(cv.size() * 4);
    memcpy(cbuf.contents, cv.data(), cv.size() * 4);

    // arena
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
    o_a13 = take((size_t) TM * 6 * INTER);
    o_d = take((size_t) TM * 6 * W);
    o_h = take(TM * W);
    o_logits = take((size_t) SMALL_T * LOGIT_STRIDE);
    o_aud = take((size_t) CTX * W);
    o_end = off;
    arena_floats = o_end;
    arena = g->buffer((size_t) arena_floats * 4);
    kv = g->buffer((size_t) NVISIT * 2 * CTX * NKVH * HDIM * 2);
    ring = g->buffer((size_t) NVISIT * RING * 6656 * 4);
    ring_snap = g->buffer((size_t) NVISIT * RING * 6656 * 4);
    memset(ring.contents, 0, ring.length);
    ints = g->buffer(I_SIZE * 4);
    I = (int32_t *) ints.contents;
    memset(I, 0, I_SIZE * 4);
    return true;
}

void Decoder::bind(Enc & E) {
    E.buf(1, st.buf);
    E.buf(2, arena);
    E.buf(3, cbuf);
    E.buf(4, kv);
    E.buf(5, ring);
    E.buf(6, ints);
    E.buf(7, paged() ? pager.tab : st.buf);  // paged: expert slot table; else gemm's split weight slot (unused)
}

void Decoder::snapshot_ring(Enc * E) {
    if (E) { E->blit(ring, 0, ring_snap, 0, ring.length); return; }
    Enc e(g);
    e.blit(ring, 0, ring_snap, 0, ring.length);
    e.finish();
}

// ---------------------------------------------------------------------------------------------------- pieces
void Decoder::lin(Enc & E, const std::vector<Seg> & segs, int m) {
    if (m > SMALL_T) {  // prefill: Q4 segments on the tiled GEMM, small bf16 projections on the matvec
        std::vector<Seg> rest;
        for (const Seg & s : segs) {
            if (s.type != SEG_Q4) { rest.push_back(s); continue; }
            GemmP p = {};
            p.M = (u32) m; p.N = s.rows; p.K = s.K; p.amode = AM_DENSE;
            p.a_off = s.x_off; p.a_stride = s.x_stride; p.c_off = s.y_off; p.c_stride = s.y_stride;
            p.bmode = BM_Q4; p.b_off[0] = s.w; p.s_off[0] = s.s; p.z_off[0] = s.b; p.round = s.round;
            E.run("gemm", p, gemm_grid(p.N, p.M), sz(128));
        }
        if (rest.empty()) return;
        LinP p = {};
        p.nseg = (u32) rest.size(); p.m = (u32) m; p.tg_rows = 16;
        for (size_t i = 0; i < rest.size(); ++i) {
            p.seg[i] = rest[i];
            p.tg_start[i + 1] = p.tg_start[i] + (rest[i].rows + QMM_ROWS - 1) / QMM_ROWS;
        }
        E.run("qmm_4", p, sz(p.tg_start[rest.size()], (m + 31) / 32), sz(128));
        return;
    }
    // decode and verify: one MMA kernel with 8-token column blocks (grid.y), so a token's result never depends on
    // how many rows share the pass (AR == verify bit for bit)
    LinP p = {};
    p.nseg = (u32) segs.size(); p.m = (u32) m; p.tg_rows = 16;
    for (size_t i = 0; i < segs.size(); ++i) {
        p.seg[i] = segs[i];
        p.tg_start[i + 1] = p.tg_start[i] + (segs[i].rows + QMM_ROWS - 1) / QMM_ROWS;
    }
    E.run("qmm_1", p, sz(p.tg_start[segs.size()], (m + 7) / 8), sz(128));
}

void Decoder::res(Enc & E, int T, const std::vector<uint32_t> & srcs, int add, uint32_t q_off, int nq,
                  const uint32_t * out, const uint32_t * norm_out, const uint64_t * norm_w, int row0) {
    ResP p = {};
    p.n = (u32) srcs.size(); p.nq = (u32) nq;
    p.has_add = add >= 0; p.add = add >= 0 ? (u32) add : 0;
    for (size_t i = 0; i < srcs.size(); ++i) p.src[i] = srcs[i];
    p.q_off = q_off;
    for (int q = 0; q < 3; ++q) {
        p.out[q] = out && q < nq ? out[q] : ~0u;
        p.norm_out[q] = norm_out && q < nq ? norm_out[q] : ~0u;
        p.norm_w[q] = norm_w && q < nq ? norm_w[q] : 0;
    }
    p.row0 = (u32) row0; p.stride = W; p.eps = 1e-6f;
    E.run("attn_res", p, sz(T - row0), sz(256));
}

void Decoder::norm(Enc & E, int T, int nj, const uint32_t * in, const uint32_t * out, const uint64_t * w) {
    NormP p = {};
    p.njob = (u32) nj; p.dim = W; p.row0 = 0; p.stride = W; p.eps = 1e-6f; p.wmode = 0; p.round = 1;
    for (int j = 0; j < nj; ++j) p.job[j] = { in[j], out[j], w ? w[j] : 0 };
    E.run("rmsnorm", p, sz(T), sz(256));
}

void Decoder::ctrl(Enc & E, int T, const LayerW & l, int row, uint32_t dest, uint32_t msg, uint32_t out) {
    CtrlP p = {};
    p.dest = dest; p.msg = msg; p.hid = o_hid; p.out = out;
    p.down = l.down[row]; p.gain = l.gain[row]; p.forget = l.forget[row];
    p.stride = W; p.W = W;
    E.run(T <= SMALL_T ? "ctrl_down" : "ctrl_down_big", p, sz(8, T), sz(256));
    E.run_threads("ctrl_out", p, sz(W, T), sz(256));
}

void Decoder::conv(Enc & E, int T, int pos0, const std::vector<ConvJob> & jobs) {
    ConvP p = {};
    p.njob = (u32) jobs.size(); p.T = (u32) T; p.pos0 = (u32) pos0; p.R = RING;
    p.stride = W;
    u32 cmax = 0;
    for (size_t i = 0; i < jobs.size(); ++i) { p.job[i] = jobs[i]; cmax = std::max(cmax, jobs[i].C); }
    // rows t write slot (pos0 + t) % R while rows 0..2 read the slots of pos0-3..pos0-1: fused only when no slot
    // can alias (T <= R - 3); otherwise store the last R - 4 rows in a second dispatch
    const bool split = T > RING - 3;
    p.wmin = split ? (u32) T : 0;
    E.run_threads("sconv", p, sz(cmax, T, jobs.size()), sz(256));
    if (split) {
        p.store_only = 1;
        p.wmin = (u32) (T - (RING - 4));
        E.run_threads("sconv", p, sz(cmax, T, jobs.size()), sz(256));
    }
}

void Decoder::moe(Enc & E, const LayerW & l, int T) {
    Seg r = {};
    r.w = l.router_w; r.type = SEG_BF16; r.rows = NEXP; r.K = W; r.round = 0;
    r.x_off = o_mlpin; r.x_stride = W; r.y_off = o_rl; r.y_stride = NEXP;
    lin(E, { r }, T);
    RouteP rp = {};
    rp.T = (u32) T; rp.E = NEXP; rp.k = (u32) topk; rp.logit_off = o_rl; rp.gam_out = o_gam;
    rp.tile13 = rp.tile2 = 8 * moe_nt(T);
    rp.rb13 = rp.rb2 = W / QMM_ROWS;
    rp.bias = l.router_b; rp.route_scale = route_scale;
    E.run("route", rp, sz(1), sz(256));
    if (paged()) {  // wait for the routing, page in this visit's experts, continue in a new command buffer
        E.sync();
        pager.ensure((int) (&l - L.data()), I + I_CNT, I + I_SLOT);
    }
    moe_experts(E, l, T);
}

void Decoder::moe_experts(Enc & E, const LayerW & l, int T) {
    // expert work items: (expert, tile of 8 * moe_nt(T) rows); W / QMM_ROWS row blocks each
    const int nt = moe_nt(T);
    MoeP p = {};
    p.K = W; p.N = W; p.I = INTER; p.k = (u32) topk;
    p.w = l.w13.w; p.s = l.w13.s; p.b = l.w13.b; p.w_es = l.w13_es; p.s_es = l.s13_es;
    p.x_off = o_mlpin; p.x_stride = W; p.y_off = o_a13; p.y_stride = INTER;
    p.gam_off = o_gam; p.w13 = 1; p.tile = 8 * nt; p.work_off = I_WORK13; p.gate_cap = gate_cap; p.up_cap = up_cap;
    p.paged = paged() ? 1 : 0;
    const char * k = nt == 1 ? "moe_qmm_1" : "moe_qmm_2";
    g_prof.label = ":w13";
    E.run_indirect(k, p, ints, I_IND * 4, sz(128));
    p.K = INTER; p.w = l.w2.w; p.s = l.w2.s; p.b = l.w2.b; p.w_es = l.w2_es; p.s_es = l.s2_es;
    p.x_off = o_a13; p.x_stride = INTER; p.y_off = o_d; p.y_stride = W; p.w13 = 0; p.work_off = I_WORK2;
    g_prof.label = ":w2";
    E.run_indirect(k, p, ints, (I_IND + 3) * 4, sz(128));
    g_prof.label.clear();
}

static Seg qseg(const QW & q, uint32_t x_off, uint32_t x_stride, uint32_t y_off, uint32_t y_stride) {
    Seg s = {};
    s.w = q.w; s.s = q.s; s.b = q.b; s.type = SEG_Q4; s.rows = (u32) q.rows; s.K = (u32) q.K; s.round = 1;
    s.x_off = x_off; s.x_stride = x_stride; s.y_off = y_off; s.y_stride = y_stride;
    return s;
}
static Seg bseg(uint64_t w, int rows, uint32_t x_off, uint32_t y_off, uint32_t y_stride) {
    Seg s = {};
    s.w = w; s.type = SEG_BF16; s.rows = (u32) rows; s.K = W; s.round = 1;
    s.x_off = x_off; s.x_stride = W; s.y_off = y_off; s.y_stride = y_stride;
    return s;
}

// one visit of layer li; returns the new partial slot (v + 1)
int Decoder::visit(Enc & E, int v, const Visit & vi, std::vector<int> & blocks, int partial,
                   const std::vector<int> & bank, int T, int pos0) {
    const int li = vi.layer;
    const LayerW & l = L[li];
    const bool has_bank = !bank.empty();
    const int nq = l.local ? 1 : 3;
    const uint32_t SRC[3] = { o_src, o_src + TM * W, o_src + 2 * TM * W };
    const uint32_t ST[3] = { o_st, o_st + TM * W, o_st + 2 * TM * W };
    const uint32_t MS[3] = { o_ms, o_ms + TM * W, o_ms + 2 * TM * W };
    const uint32_t CO[3] = { o_co, o_co + TM * W, o_co + 2 * TM * W };
    const uint64_t norms[3] = { l.local ? l.attn_norm : l.qkv_norm[0], l.local ? l.attn_norm : l.qkv_norm[1],
                                l.local ? l.attn_norm : l.qkv_norm[2] };
    std::vector<uint32_t> srcs;
    for (int b : blocks) srcs.push_back(slot(b));
    srcs.push_back(slot(partial));
    std::vector<uint32_t> bsrc;
    for (int b : bank) bsrc.push_back(slot(b));
    const int ci = li - CORE0;

    // ---- depth mixing (+ loop controllers) -> attention inputs
    if (has_bank) {
        res(E, T, srcs, -1, c_attn_q[li], nq, ST, nullptr, nullptr);
        res(E, T, bsrc, -1, c_loop_q + (uint32_t) ci * 4 * W, nq, MS, nullptr, nullptr);
        for (int j = 0; j < nq; ++j) ctrl(E, T, l, j, ST[j], MS[j], CO[j]);
        norm(E, T, nq, CO, SRC, norms);
    } else if (blocks.empty()) {
        const uint32_t in[3] = { slot(partial), slot(partial), slot(partial) };
        norm(E, T, nq, in, SRC, norms);
    } else {
        res(E, T, srcs, -1, c_attn_q[li], nq, nullptr, SRC, norms);
    }

    // ---- projections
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
    lin(E, segs, T);

    // ---- k / v short convs, clips, KV write, attention
    {
        ConvJob k = {}, vv = {};
        k.x_off = y + YK; k.x_stride = YS; k.y_off = o_kc; k.y_stride = 2048; k.C = 1024; k.ring_off = ring_off(v, 0);
        k.w = l.k_conv; k.dynamic = !l.local; k.dyn_off = y + YDK; k.dyn_stride = YS; k.heads = NKVH;
        k.scale = l.local ? (float) std::pow(5.0, -0.5) : (float) std::pow(9.0, -0.5);
        vv = k;
        vv.x_off = y + YV; vv.y_off = o_kc + 1024; vv.ring_off = ring_off(v, 1); vv.w = l.v_conv; vv.dyn_off = y + YDV;
        conv(E, T, pos0, { k, vv });
    }
    {
        QkP p = {};
        p.T = (u32) T; p.pos0 = (u32) pos0; p.global_ = !l.local;
        p.q_in = y + YQ; p.r_in = y + YR; p.stride_in = YS; p.k_in = o_kc; p.v_in = o_kc + 1024; p.kv_stride_in = 2048;
        p.q_out = o_q; p.r_out = o_r; p.kc_off = kc_off(v); p.vc_off = vc_off(v);
        p.q_scale = l.q_scale; p.rel_scale = l.rel_scale;
        p.qk_thr = qk_thr; p.rel_thr = rel_thr; p.alpha = alpha; p.n_floor = n_floor;
        E.run("qk_post", p, sz(T), sz(256));
    }
    {
        AttnP p = {};
        p.T = (u32) T; p.pos0 = (u32) pos0; p.local = l.local; p.window = 1023;
        p.q_off = o_q; p.r_off = o_r; p.sink_off = y + YSINK; p.sink_stride = YS; p.gate_off = y + YG; p.gate_stride = YS;
        p.o_off = o_o; p.kc_off = kc_off(v); p.vc_off = vc_off(v); p.extent = EXTENT; p.rel_proj = l.rel_proj;
        E.run("attn", p, sz(NHEAD, T), sz(256));
    }
    lin(E, { qseg(l.wo, o_o, NHEAD * HDIM, o_araw, W) }, T);
    {
        ConvJob a = {};
        a.x_off = o_araw; a.x_stride = W; a.y_off = o_att; a.y_stride = W; a.C = W; a.ring_off = ring_off(v, 2);
        a.w = l.attn_sconv; a.scale = (float) std::pow(5.0, -0.5);
        conv(E, T, pos0, { a });
    }

    // ---- depth mixing -> MoE input
    const bool boundary = li % BLOCK == 0;
    std::vector<uint32_t> msrc = srcs;
    if (boundary) msrc.push_back(o_att);
    const uint32_t mlpin[1] = { o_mlpin };
    const uint64_t mnorm[1] = { l.mlp_norm };
    if (has_bank) {
        const uint32_t mo[1] = { o_min };
        res(E, T, msrc, boundary ? -1 : (int) o_att, c_mlp_q[li], 1, mo, nullptr, nullptr);
        res(E, T, bsrc, -1, c_loop_q + (uint32_t) ci * 4 * W + 3 * W, 1, MS, nullptr, nullptr);
        ctrl(E, T, l, 3, o_min, MS[0], CO[0]);
        norm(E, T, 1, CO, mlpin, mnorm);
    } else {
        res(E, T, msrc, boundary ? -1 : (int) o_att, c_mlp_q[li], 1, nullptr, mlpin, mnorm);
    }

    // ---- MoE, mlp short conv, residual
    moe(E, l, T);
    {
        ConvJob m = {};
        m.x_off = o_d; m.x_stride = W; m.C = W; m.ring_off = ring_off(v, 3); m.w = l.mlp_sconv;
        m.scale = (float) std::pow(5.0, -0.5); m.in_mode = CONV_IN_MOESUM; m.k = (u32) topk;
        m.res_mode = boundary ? 1 : 2; m.res_a = o_att; m.res_p = slot(partial); m.res_out = slot(v + 1);
        conv(E, T, pos0, { m });
    }
    if (boundary) blocks.push_back(partial);
    return v + 1;
}

void Decoder::encode_forward(Enc & E, int T, int pos0, int aud_start, int n_aud, int aud_row0, int logit_row0,
                             bool write_capped) {
    if (T > TM || pos0 + T > CTX) die("forward of %d rows at %d exceeds the engine caps (%d rows, %d positions)", T, pos0, TM, CTX);
    bind(E);
    EmbP ep = {};
    ep.T = (u32) T; ep.tok_off = I_TOK; ep.out = slot(0); ep.stride = W;
    ep.aud_off = o_aud + (u32) aud_row0 * W; ep.aud_start = (u32) aud_start; ep.n_aud = (u32) n_aud; ep.W = W;
    ep.w = embed.w; ep.s = embed.s; ep.b = embed.b; ep.norm_w = embed_norm; ep.eps = 1e-6f;
    E.run("embed", ep, sz(T), sz(256));

    std::vector<int> blocks;
    int partial = 0, v = 0;
    for (int i = 0; i < CORE0; ++i, ++v) partial = visit(E, v, visits[v], blocks, partial, {}, T, pos0);
    const std::vector<int> pre_blocks = blocks;
    const int pre_partial = partial;
    std::vector<int> bank;
    for (int p = 0; p < NPASS; ++p) {
        if (p) {
            bank.assign(blocks.begin() + pre_blocks.size() + 1, blocks.end());
            bank.push_back(partial);
            partial = pre_partial;
            blocks = pre_blocks;
        }
        for (int i = CORE0; i < CORE1; ++i, ++v) partial = visit(E, v, visits[v], blocks, partial, bank, T, pos0);
    }
    for (int i = CORE1; i < NLAYER; ++i, ++v) partial = visit(E, v, visits[v], blocks, partial, {}, T, pos0);
    if (logit_row0 < 0) return;

    std::vector<uint32_t> srcs;
    for (int b : blocks) srcs.push_back(slot(b));
    srcs.push_back(slot(partial));
    const uint32_t h[1] = { o_h };
    const uint64_t fn[1] = { final_norm };
    res(E, T, srcs, -1, c_out_q, 1, nullptr, h, fn, logit_row0);
    const int rows = T - logit_row0;
    Seg u = qseg(unembed, o_h + (uint32_t) logit_row0 * W, W, o_logits, LOGIT_STRIDE);
    u.rows = VOCAB;
    lin(E, { u }, rows);
    ArgP ap = {};
    ap.rows = (u32) rows; ap.V = VOCAB; ap.logit_off = o_logits; ap.logit_stride = LOGIT_STRIDE;
    ap.chunk = 4096; ap.nchunk = (VOCAB + ap.chunk - 1) / ap.chunk; ap.softcap = softcap; ap.write_capped = write_capped;
    E.run("argmax1", ap, sz(ap.nchunk, rows), sz(256));
    E.run_threads("argmax2", ap, sz(rows), sz(32));
}

}  // namespace pm
