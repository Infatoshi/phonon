// phonon_metal decoder: Inkling-2-Mini looped MoE (24 layers, core 6..17 run 3 passes -> 48 visits), Q4_g64
// weights read in place from the mmapped safetensors. One Metal command buffer per forward (prefill chunk, decode
// step, or speculative verify pass); greedy argmax (with the repeat ban) runs on the GPU.
#pragma once
#include "pager.hpp"

#include <array>

namespace pm {

constexpr int W = 2304, NHEAD = 24, NKVH = 8, HDIM = 128, DREL = 16, EXTENT = 1024, NEXP = 80, INTER = 1152;
constexpr int NLAYER = 24, CORE0 = 6, CORE1 = 18, NPASS = 3, NVISIT = 48, BLOCK = 6;
constexpr int VOCAB = 200058;      // unpadded vocab (argmax range)
constexpr int CTX = 1024;          // KV positions per visit
constexpr int TM = 256;            // rows per forward (longer prompts prefill in chunks)
constexpr int SMALL_T = 18;        // forwards of <= SMALL_T rows use the qmm kernels (bit-identical decode/verify)
// MoE token tile (in 8-token MMA columns) per expert work item; any choice gives the same per-token result
// (an expert hit by more rows gets several work items). Each tile costs about one pass over the expert's weights in
// ALU time, so the tile tracks the mean rows per expert (4T / 80): 8 up to T = 160, 16 above (measured on 4 clips).
inline int moe_nt(int T) { return T <= 160 ? 1 : 2; }
constexpr int RING = 32;           // conv history slots per conv (position % RING)
constexpr int MAX_BAN = 32;

struct QW { uint64_t w = 0, s = 0, b = 0; int rows = 0, K = 0; };  // one Q4_g64 matrix

struct LayerW {
    bool local = true;
    QW wq, wr, wg, wk, wv, wo;
    uint64_t ws = 0;                       // attn_sink_proj bf16 [24][W]
    uint64_t k_conv = 0, v_conv = 0;       // local: bf16 [1024][1][4]; global: static_w [4][1024]
    uint64_t wk_dyn = 0, wv_dyn = 0;       // global: bf16 [32][W]
    uint64_t attn_norm = 0, qkv_norm[3] = { 0, 0, 0 };
    uint64_t q_scale = 0, rel_scale = 0, rel_proj = 0, mlp_norm = 0, attn_sconv = 0, mlp_sconv = 0;
    uint64_t router_w = 0, router_b = 0;
    QW w13, w2;                            // expert 0; per-expert strides below
    uint64_t w13_es = 0, s13_es = 0, w2_es = 0, s2_es = 0;
    uint64_t down[4] = {}, gain[4] = {}, forget[4] = {};
};

struct Visit { int layer, pass; };  // pass -1 outside the loop

struct ForwardOut {
    double gpu_ms = 0, cpu_ms = 0;
    int dispatches = 0;
};

struct Decoder {
    Gpu * g = nullptr;
    SafeTensors st;
    std::vector<LayerW> L;
    std::vector<Visit> visits;
    QW embed, unembed;
    uint64_t embed_norm = 0, final_norm = 0;
    int topk = 4;
    // expert pager (pager_slots > 0 before load): weights from dense_e80_q4_g64.safetensors (everything but the
    // routed experts) and experts paged from experts_e80_q4_g64.bin into pager_slots cache slots
    int pager_slots = 0;
    ExpertPager pager;
    bool paged() const { return pager_slots > 0; }
    float route_scale = 8.f, gate_cap = 4.f, up_cap = 25.f, softcap = 30.f;
    float qk_thr = 22.627416997969522f, rel_thr = 8.f, alpha = 0.1f, n_floor = 8192.f;

    // consts (float): pre-scaled depth-attention queries
    id<MTLBuffer> cbuf = nil;
    uint32_t c_attn_q[NLAYER] = {}, c_mlp_q[NLAYER] = {}, c_out_q = 0, c_loop_q = 0;

    // state
    id<MTLBuffer> arena = nil, kv = nil, ring = nil, ring_snap = nil, ints = nil;
    size_t arena_floats = 0;
    int32_t * I = nullptr;   // ints (shared memory)

    // arena layout (float offsets)
    uint32_t o_slot0 = 0, o_st = 0, o_ms = 0, o_src = 0, o_co = 0, o_hid = 0, o_y = 0, o_kc = 0, o_q = 0, o_r = 0,
             o_o = 0, o_araw = 0, o_att = 0, o_min = 0, o_mlpin = 0, o_rl = 0, o_gam = 0, o_a13 = 0, o_d = 0, o_h = 0,
             o_logits = 0, o_aud = 0, o_end = 0;
    static constexpr uint32_t YS = 8704, YQ = 0, YR = 3072, YG = 3456, YK = 6528, YV = 7552, YSINK = 8576, YDK = 8608,
                              YDV = 8640;
    static constexpr uint32_t LOGIT_STRIDE = 200064;

    bool load(Gpu * gpu, const std::string & dir, int topk, std::string * err);
    uint32_t slot(int i) const { return o_slot0 + (uint32_t) i * TM * W; }
    uint32_t kc_off(int v) const { return (uint32_t) v * 2 * CTX * NKVH * HDIM; }
    uint32_t vc_off(int v) const { return kc_off(v) + CTX * NKVH * HDIM; }
    uint32_t ring_off(int v, int j) const;  // j: 0 k, 1 v, 2 attn, 3 mlp

    // Encode one forward of T rows (token ids already in I[I_TOK..]) at positions pos0.. into E.
    // Rows [aud_start, aud_start + n_aud) take their embedding from the arena's audio rows starting at aud_row0.
    // logit_row0: first row whose logits / argmax are computed (T - 1 for prefill, 0 for verify); -1: none.
    void encode_forward(Enc & E, int T, int pos0, int aud_start, int n_aud, int aud_row0, int logit_row0,
                        bool write_capped = false);
    void bind(Enc & E);
    void snapshot_ring(Enc * E = nullptr);   // blit ring -> ring_snap (prefix cache)
    void restore_ring(Enc & E) { E.blit(ring_snap, 0, ring, 0, ring.length); }

    void lin(Enc & E, const std::vector<Seg> & segs, int m);
    void moe_experts(Enc & E, const LayerW & l, int T);  // expert matmuls over the routed lists in ints
    void lin_pub(Enc & E, const std::vector<Seg> & segs, int m) { lin(E, segs, m); }
    void moe_pub(Enc & E, const LayerW & l, int T) { moe_experts(E, l, T); }

  private:
    void res(Enc & E, int T, const std::vector<uint32_t> & srcs, int add, uint32_t q_off, int nq, const uint32_t * out,
             const uint32_t * norm_out, const uint64_t * norm_w, int row0 = 0);
    void norm(Enc & E, int T, int nj, const uint32_t * in, const uint32_t * out, const uint64_t * w);
    void ctrl(Enc & E, int T, const LayerW & l, int row, uint32_t dest, uint32_t msg, uint32_t out);
    void conv(Enc & E, int T, int pos0, const std::vector<ConvJob> & jobs);
    void moe(Enc & E, const LayerW & l, int T);
    int visit(Enc & E, int v, const Visit & vi, std::vector<int> & blocks, int partial, const std::vector<int> & bank,
              int T, int pos0);
};

}  // namespace pm
