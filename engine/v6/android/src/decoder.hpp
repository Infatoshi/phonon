// phonon_android decoder: Inkling-2-Mini looped MoE (24 layers, core 6..17 run 3 passes -> 48 visits), Q4_g64.
// Dense weights resident in one UMA buffer; experts paged from UFS through the LRU ExpertCache. Each visit is two
// GPU segments: [depth mixing .. attention .. router logits] -> CPU top-k + expert paging -> [MoE + mlp conv +
// residual, then the next visit's first segment], so a forward is NVISIT + 1 submits with no per-op fences.
#pragma once
#include "model.hpp"

namespace pa {

constexpr int W = 2304, NHEAD = 24, NKVH = 8, HDIM = 128, DREL = 16, EXTENT = 1024, NEXP = 80, INTER = 1152;
constexpr int NLAYER = 24, CORE0 = 6, CORE1 = 18, NPASS = 3, NVISIT = 48, BLOCK = 6;
constexpr int VOCAB = 200058;
constexpr int CTX = 640;           // KV positions per visit
constexpr int TM = 160;            // rows per forward (longer prompts prefill in chunks)
constexpr int SMALL_T = 18;        // forwards of <= SMALL_T rows use the matvec kernels (bit-identical decode/verify)
constexpr int RING = 32;
constexpr int MAX_BAN = 32;
constexpr int MAXK = 6;

struct QW { uint64_t w = 0, s = 0, b = 0; int rows = 0, K = 0; };

struct LayerW {
    bool local = true;
    QW wq, wr, wg, wk, wv, wo;
    uint64_t ws = 0, k_conv = 0, v_conv = 0, wk_dyn = 0, wv_dyn = 0;
    uint64_t attn_norm = 0, qkv_norm[3] = { 0, 0, 0 };
    uint64_t q_scale = 0, rel_scale = 0, rel_proj = 0, mlp_norm = 0, attn_sconv = 0, mlp_sconv = 0;
    uint64_t router_w = 0;
    std::vector<float> router_b;
    uint64_t down[4] = {}, gain[4] = {}, forget[4] = {};
};

struct Visit { int layer, pass; };

struct FwdStats {
    double gpu_ms = 0, wall_ms = 0, route_ms = 0, page_ms = 0, embed_ms = 0;
    double submit_wall_ms = 0;  // wall time inside submit() (GPU time + queue/fence latency)
    int submits = 0, dispatches = 0;
};

struct Decoder {
    Gpu * g = nullptr;
    STFile st;
    Resident dense;
    ExpertCache ex;
    std::vector<LayerW> L;
    std::vector<Visit> visits;
    QW unembed;
    int topk = 4;
    bool prefill_gemm = false;  // M > SMALL_T (prefill) through the tiled gemm (fp32 dequant-then-fma numerics)
    float route_scale = 8.f, gate_cap = 4.f, up_cap = 25.f, softcap = 30.f;
    float qk_thr = 22.627416997969522f, rel_thr = 8.f, alpha = 0.1f, n_floor = 8192.f;
    std::vector<float> embed_norm;  // f32 copy of the bf16 weights
    STensor emb_w, emb_s, emb_b;

    Buf cbuf, arena, kv, ring, ints;
    uint32_t c_attn_q[NLAYER] = {}, c_mlp_q[NLAYER] = {}, c_out_q = 0, c_loop_q = 0;
    size_t arena_floats = 0;
    uint32_t o_slot0 = 0, o_st = 0, o_ms = 0, o_src = 0, o_co = 0, o_hid = 0, o_y = 0, o_kc = 0, o_q = 0, o_r = 0,
             o_o = 0, o_araw = 0, o_att = 0, o_min = 0, o_mlpin = 0, o_rl = 0, o_gam = 0, o_a13 = 0, o_d = 0, o_h = 0,
             o_logits = 0, o_aud = 0, o_end = 0;
    static constexpr uint32_t YS = 8704, YQ = 0, YR = 3072, YG = 3456, YK = 6528, YV = 7552, YSINK = 8576, YDK = 8608,
                              YDV = 8640;
    static constexpr uint32_t LOGIT_STRIDE = 200064;

    void load(Gpu * gpu, const std::string & dir, int topk, size_t expert_budget, int io_threads);
    void set_base();
    uint32_t slot(int i) const { return o_slot0 + (uint32_t) i * TM * W; }
    uint32_t kc_off(int v) const { return (uint32_t) v * 2 * CTX * NKVH * HDIM; }
    uint32_t vc_off(int v) const { return kc_off(v) + CTX * NKVH * HDIM; }
    uint32_t ring_off(int v, int j) const;
    void reset_ring() { memset(ring.p, 0, ring.size); }

    // one forward of T = ids.size() rows at positions pos0..; rows [aud_start, aud_start + n_aud) take audio rows
    // from o_aud + aud_row0; argmax for rows >= logit_row0 (-1: none) with per-row ban lists. Returns argmax ids.
    std::vector<int> forward(const std::vector<int> & ids, int pos0, int aud_start, int n_aud, int aud_row0,
                             int logit_row0, const std::vector<std::vector<int>> & bans, FwdStats * fs,
                             bool write_capped = false);

  private:
    struct VisitCtx {
        std::vector<int> blocks, bank;
        int partial = 0;
    };
    void embed_rows(const std::vector<int> & ids, int aud_start, int n_aud);
    void lin(const std::vector<Seg> & segs, int m);
    void res(int T, const std::vector<uint32_t> & srcs, int add, uint32_t q_off, int nq, const uint32_t * out,
             const uint32_t * norm_out, const uint64_t * norm_w, int row0 = 0);
    void norm(int T, int nj, const uint32_t * in, const uint32_t * out, const uint64_t * w);
    void ctrl(int T, const LayerW & l, int row, uint32_t dest, uint32_t msg, uint32_t out);
    void conv(int T, int pos0, const std::vector<ConvJob> & jobs);
    void visit_a(int v, VisitCtx & c, int T, int pos0);
    void visit_b(int v, VisitCtx & c, int T, int pos0, FwdStats * fs);
};

}  // namespace pa
