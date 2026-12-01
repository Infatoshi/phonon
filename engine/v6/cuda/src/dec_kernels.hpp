// phonon_cuda decoder kernels: host launch API.
#pragma once
#include "common.hpp"
#include "decoder.hpp"

namespace ph {

// ---------------------------------------------------------------- linear layers
// One GEMV segment: out[m, 0:N] = x[m] @ W.T for m < M (step mode, row-invariant).
struct GemvSeg {
  const void* w = nullptr;  // Q4: u32 words; bf16: bf16 (N, K)
  const __half* s = nullptr;
  const __half* b = nullptr;
  int N = 0, K = 0, q4 = 1;
  const bf16* x = nullptr;
  int x_stride = 0;
  void* out = nullptr;
  int out_stride = 0;
  int out_f32 = 0;
  int softcap = 0;  // unembed epilogue: softcap * tanh(v / softcap), n >= vocab -> -inf
  int lpr = 4;      // lanes per weight row (4 or 32), chosen from the weight shape only
  int tile0 = 0;
};
constexpr int MAX_SEGS = 8;
struct GemvBatch {
  GemvSeg seg[MAX_SEGS];
  int nseg = 0;
  int ntiles = 0;
};
void gemv_add(GemvBatch& b, const Q4Mat& w, const bf16* x, int x_stride, void* out, int out_stride, int out_f32 = 0);
void gemv_add_bf16(GemvBatch& b, const bf16* w, int N, int K, const bf16* x, int x_stride, void* out, int out_stride,
                   int out_f32 = 0);
void gemv_launch(const GemvBatch& b, int M, float softcap, int vocab, cudaStream_t st);
// M <= 16: gemv_launch; more rows: Q4 segments as one batched tensor-core GEMM, bf16 segments as row-chunked GEMVs.
void linear_launch(const GemvBatch& b, int M, cudaStream_t st);
// prefill expert plan in the step layout: slots of <= 16 rows (returns false at plan time if A could overflow)
void plan_prefill_slots(const int* ids, int A, int* plan, cudaStream_t st);
constexpr int PLAN_SLOTS = 256;  // expert slots of <= PLAN_ROWS rows (step and prefill-slot plans)
constexpr int PLAN_ROWS = 16;
constexpr int PREFILL_SLOT_MAX_A = (PLAN_SLOTS - NE) * PLAN_ROWS;  // A / 16 + 80 experts <= PLAN_SLOTS

// Expert GEMV (step): plan from route_plan_step; x row = assignment / x_div.
void expert_gemv(const Q4Mat& w, const bf16* x, int x_stride, int x_div, const int* plan, int max_slots, int maxm,
                 bf16* out, int out_stride, cudaStream_t st);

// Prefill tensor-core GEMM: out[m] = x[m] @ W.T, M rows.
void gemm_q4(const Q4Mat& w, const bf16* x, int x_stride, int M, void* out, int out_stride, int out_f32,
             cudaStream_t st);
void gemm_bf16(const bf16* w, int N, int K, const bf16* x, int x_stride, int M, void* out, int out_stride,
               int out_f32, cudaStream_t st);
// Prefill grouped expert GEMM from the prefill plan.
void expert_gemm(const Q4Mat& w, const bf16* x, int x_stride, int x_div, const int* plan, int max_tiles, bf16* out,
                 int out_stride, cudaStream_t st);

// ---------------------------------------------------------------- row kernels
struct ArnArgs {
  const bf16* src[6] = {};
  int nsrc = 0;
  int plain = 0;  // 1: out_q = rms_norm(src[0], norm_q) (no attention residual)
  // conv of attention output (mlp-side arn): conv_mode 1 = add as addend to last source, 2 = append as new source
  int conv_mode = 0;
  const bf16* conv_raw = nullptr;  // (rows, W) raw wo output
  const bf16* conv_tail = nullptr; // (3, W)
  const float* conv_w4 = nullptr;  // (W, 4)
  bf16* conv_out = nullptr;        // (rows, W)
  bf16* conv_win = nullptr;        // step: window buffer (3 + T, W) or null
  const float* q = nullptr;        // (nq, W)
  int nq = 0;
  bf16* out[4] = {};
  const bf16* norm[4] = {};
  int quant = -1;  // >=0: quantize output 0 (0 nvfp4, 1 mxfp8, 2 none) into xq / xo
  bf16* xq = nullptr;
  float* xo = nullptr;
  float eps = 1e-6f;
};
void arn_launch(const ArnArgs& a, int rows, cudaStream_t st);

struct CtrlArgs {
  const bf16* dest[3] = {};
  const bf16* msg[3] = {};
  bf16* normed[3] = {};  // (rows, 4608)
  const bf16* g[3] = {};  // (rows, 4608)
  const bf16* nw[3] = {};
  bf16* out[3] = {};
  int n = 0;
  int quant = -1;
  bf16* xq = nullptr;
  float* xo = nullptr;
};
void ctrl_pre_launch(const CtrlArgs& a, int rows, cudaStream_t st);
void ctrl_post_launch(const CtrlArgs& a, int rows, cudaStream_t st);

struct PrepArgs {
  const bf16* qkv = nullptr;  // (rows, QKVN): q | r | gate | k | v
  int qkv_stride = 0;
  const bf16* dyn = nullptr;  // global: (rows, 64) dk | dv
  int local = 1;
  const float* k_w4 = nullptr;
  const float* v_w4 = nullptr;
  const bf16* k_static = nullptr;
  const bf16* v_static = nullptr;
  const bf16* k_tail = nullptr;  // (3, 1024)
  const bf16* v_tail = nullptr;
  bf16* k_win = nullptr;  // step: (3+T, 1024) window out, else null
  bf16* v_win = nullptr;
  const bf16* q_scale = nullptr;
  const bf16* rel_scale = nullptr;
  const bf16* rel_proj = nullptr;
  bf16* kc = nullptr;  // cache for this visit (max_ctx, 8, 128)
  bf16* vc = nullptr;
  bf16* qp = nullptr;    // (rows, 3072)
  bf16* relb = nullptr;  // (rows, 24, 1024)
  const int* d_pos = nullptr;  // position of row 0
  float qk_thr = 0, rel_thr = 0, n_floor = 8192, alpha = 0.1f;
};
void prep_launch(const PrepArgs& a, int rows, cudaStream_t st);

struct AttnArgs {
  const bf16* qp = nullptr;
  const bf16* relb = nullptr;
  const bf16* sink = nullptr;  // (rows, 24)
  const bf16* gate = nullptr;  // (rows, gate_stride) starting at gate
  int gate_stride = 0;
  const bf16* kc = nullptr;
  const bf16* vc = nullptr;
  const int* d_pos = nullptr;
  int local = 1;
  int window = 1023;
  float* part = nullptr;
  bf16* out = nullptr;  // (rows, 3072)
};
void attn_step_launch(const AttnArgs& a, int T, int nchunks, cudaStream_t st);
void attn_prefill_launch(const AttnArgs& a, int rows, int q_off, cudaStream_t st);

void route_plan_step(const float* logits, const float* bias, int T, int k, float scale, float* w, int* ids, int* plan,
                     cudaStream_t st);
void route_rows(const float* logits, const float* bias, int R, int k, float scale, float* w, int* ids, cudaStream_t st);
void plan_prefill(const int* ids, int A, int* plan, int max_tiles, cudaStream_t st);
int plan_prefill_max_tiles(int A);

struct MidArgs {
  const bf16* h = nullptr;  // (A, 2304)
  const float* xo = nullptr;  // per token (nvfp4) or null
  const float* gam = nullptr;  // (A)
  int k = 4;
  int act = 0;
  float gate_cap = 4.f, up_cap = 25.f;
  bf16* aq = nullptr;
  float* ao = nullptr;
};
void moe_mid_launch(const MidArgs& a, int A, cudaStream_t st);

struct PostArgs {
  const bf16* d = nullptr;  // (A, 2304)
  const float* ao = nullptr;  // (A) or null
  int k = 4;
  const bf16* tail = nullptr;  // m_tail (3, W)
  const float* w4 = nullptr;
  bf16* win = nullptr;      // step window (3+T, W) or null
  bf16* raw_out = nullptr;  // prefill: (rows, W) mlp raw
  const bf16* partial = nullptr;
  const bf16* attn_c = nullptr;
  bf16* out = nullptr;
  int boundary = 0;
};
void moe_post_launch(const PostArgs& a, int rows, cudaStream_t st);

// prefill tail update: tail := last 3 rows of (tail ++ raw rows)
void tail_update(bf16* tail, const bf16* raw, int raw_stride, int rows, int C, cudaStream_t st);
// step commit: for every (kind, visit) tail := win[n .. n+3)
struct CommitArgs {
  bf16* tail[4];
  const bf16* win[4];
  int C[4];
  int visits;
  int winrows;  // 3 + max T
};
void commit_launch(const CommitArgs& a, int n_keep, cudaStream_t st);
void commit_launch_dev(const CommitArgs& a, const int* d_n, cudaStream_t st);

// Pull byte ranges into L2 (evict_last) on a side stream while latency-bound kernels run; no numeric effect.
struct L2Ranges {
  const void* p[8] = {};
  size_t n[8] = {};
  int count = 0;
};
void l2_prefetch(const L2Ranges& r, unsigned* sink, cudaStream_t st);

void embed_launch(const Q4Mat& E, const bf16* norm_w, float eps, const int* ids, int rows, int a0, int a1,
                  const bf16* audio, bf16* out, cudaStream_t st);
void argmax_launch(const float* logits, int rows, int n, int* out, cudaStream_t st);
void argmax_masked_launch(const float* logits, int n, const int* banned, int nb, int* out, cudaStream_t st);

}  // namespace ph
