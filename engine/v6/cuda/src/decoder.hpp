// phonon_cuda: Inkling-2-Mini looped MoE decoder (E=80, Q4_g64) on sm_86.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common.hpp"
#include "safetensors.hpp"

namespace ph {

constexpr int W_ = 2304;       // hidden
constexpr int NH = 24;         // q heads
constexpr int NKV = 8;         // kv heads
constexpr int HD = 128;        // head dim
constexpr int DREL = 16;       // rel dim
constexpr int EXT = 1024;      // rel extent
constexpr int NE = 80;         // routed experts
constexpr int INTER = 1152;    // expert intermediate
constexpr int VOCAB_PAD = 201024;
constexpr int CONVW = 4;
constexpr int MAX_STEP_ROWS = 16;
constexpr int MAX_TOPK = 16;  // routed experts per token accepted by the API (graphs: 4, 6)

struct Q4Mat {  // MLX affine Q4_g64: w (N, K/8) u32, s/b (N, K/64) fp16; experts: E stacked
  const uint32_t* w = nullptr;
  const __half* s = nullptr;
  const __half* b = nullptr;
  int N = 0, K = 0;
  size_t w_estride = 0, s_estride = 0;  // per-expert strides (words / halves)
};

struct LayerW {
  bool local = true;
  int act = 0;  // 0 nvfp4, 1 mxfp8, 2 none
  Q4Mat wq, wr, wg, wk, wv, wo;
  const bf16* sink = nullptr;       // (24, 2304)
  const bf16* q_scale = nullptr;    // (24, 128)
  const bf16* rel_scale = nullptr;  // (24, 16)
  const bf16* rel_proj = nullptr;   // (16, 1024)
  const float* k_w4 = nullptr;      // local: (1024, 4) fp32
  const float* v_w4 = nullptr;
  const bf16* k_static = nullptr;   // global: (4, 1024)
  const bf16* v_static = nullptr;
  const bf16* k_proj = nullptr;     // global: (32, 2304)
  const bf16* v_proj = nullptr;
  const bf16* attn_norm = nullptr;  // local
  const bf16* qkv_norm[3] = {nullptr, nullptr, nullptr};  // global
  const bf16* mlp_norm = nullptr;
  const float* attn_sconv = nullptr;  // (2304, 4) fp32
  const float* mlp_sconv = nullptr;
  const bf16* router_w = nullptr;     // (80, 2304)
  const float* router_b = nullptr;    // (80)
  Q4Mat w13, w2;                      // experts
  bool core = false;
  const bf16* c_down[4] = {};  // (64, 4608)
  const bf16* c_gain[4] = {};  // (2304, 64)
  const bf16* c_forget[4] = {};
};

struct DecoderW {
  Q4Mat embed, unembed;
  const bf16* embed_norm = nullptr;
  const bf16* final_norm = nullptr;
  std::vector<const float*> attn_q;  // [23] (nq, W) fp32 scaled
  std::vector<int> attn_q_n;
  std::vector<const float*> mlp_q;   // [24] (1, W)
  const float* out_q = nullptr;      // (1, W)
  const float* loop_q = nullptr;     // (48, W)
  std::vector<LayerW> layers;
};

// One visit of the looped stack: layer index + pass bookkeeping (host-side static schedule).
struct VisitPlan {
  int layer;
  int visit;
  bool boundary;
  int bm_layer;  // core index (0..11) for bank messages, -1 when none
};

enum class Mode { Prefill, Step };

struct PrefixEntry {
  int P = 0;
  bf16* k = nullptr;  // (visits, P, 8, 128)
  bf16* v = nullptr;
  bf16* tails = nullptr;  // all 4 tail tensors concatenated
  size_t bytes = 0;
};

struct StepResult {
  int T = 0;
  std::vector<int> argmax;  // per row
};

class Decoder {
 public:
  void load(const std::string& model_dir, int max_ctx, cudaStream_t stream);
  ~Decoder();

  int n_visits() const { return int(plan_.size()); }
  int vocab() const { return vocab_; }
  size_t weight_bytes() const { return blob_bytes_; }

  // Prefill rows ids[0..n) at absolute positions q_off..; audio rows [a0, a1) come from audio_emb (device bf16).
  // q_off == 0 resets conv tails. Leaves last-row logits (fp32 softcapped) in logits(0) and its argmax.
  void prefill(const int* ids_host, int n, int q_off, int a0, int a1, const bf16* audio_emb);
  // Step mode: T rows (1 decode, >1 verify) of tokens at positions pos..pos+T-1. Writes logits rows + argmax.
  // Uses CUDA graphs when enabled. T==1 commits conv tails; T>1 needs commit(n) afterwards.
  void step(const int* toks_host, int T, int pos);
  void commit(int n_keep);  // after a verify pass: conv tails := window rows [n_keep, n_keep+3)
  // Device logits row pointer (fp32, VOCAB_PAD) for step row t / prefill last row (t=0).
  const float* logits_row(int t) const { return logits_ + size_t(t) * VOCAB_PAD; }
  const int* argmax_host() const { return argmax_h_; }
  int argmax_masked(int row, const std::vector<int>& banned);  // argmax excluding banned ids (sync)

  void set_topk(int k) { topk_ = k; }
  int topk() const { return topk_; }
  void set_use_graphs(bool g) { use_graphs_ = g; }
  void capture_graphs(const std::vector<int>& topks, const std::vector<int>& Ts, const std::vector<int>& buckets);
  int graph_count() const { return int(graphs_.size()); }

  // prefix cache
  PrefixEntry* snapshot_prefix(int P);
  void restore_prefix(const PrefixEntry* e);
  void free_prefix(PrefixEntry* e);

  // debug taps (test harness): copy visit outputs etc.
  std::map<std::string, std::vector<float>> taps;
  bool tap_enabled = false;
  cudaStream_t stream() const { return stream_; }
  int max_ctx() const { return max_ctx_; }
  int kv_bucket(int need) const;

 private:
  void build_plan();
  void upload_blob(const SafeTensors& st);
  void derive_weights(const SafeTensors& st, const std::string& model_dir);
  void alloc_buffers();
  void run_hidden(Mode mode, int R, int pos_or_qoff, int kv_bucket);  // embeddings already in x
  void tap(const std::string& name, const bf16* p, int rows, int cols);
  void tap_f32(const std::string& name, const float* p, int rows, int cols);
  void step_body(int T, int kv_bucket);  // device work of one step (graph-capturable)

  cudaStream_t stream_ = nullptr;
  cudaStream_t pf_st_ = nullptr;  // L2 prefetch side stream (step mode)
  cudaEvent_t pf_ev_[2] = {};     // fork / join
  unsigned* pf_sink_ = nullptr;
  size_t pf_bytes_ = 2000000;
  int max_ctx_ = 2048;
  int max_rows_ = 2048;
  int topk_ = 4;
  int vocab_ = 200058;
  float route_scale_ = 8.f, gate_cap_ = 4.f, up_cap_ = 25.f, softcap_ = 30.f;
  float qk_thr_ = 22.627417f, rel_thr_ = 8.f, eps_ = 1e-6f;
  float n_floor_ = 8192.f, alpha_ = 0.1f;
  int window_ = 1023;
  bool use_graphs_ = true;

  uint8_t* blob_ = nullptr;
  size_t blob_bytes_ = 0;
  std::vector<void*> small_allocs_;
  DecoderW w_;
  std::vector<VisitPlan> plan_;

 public:
  // ---- device buffers (public for kernels wiring in decoder.cu)
  int* d_ids = nullptr;        // (max_rows)
  int* d_pos = nullptr;        // [0] = pos / q_off of row 0
  int* d_toks = nullptr;       // step tokens (16)
  bf16* kc = nullptr;          // (visits, max_ctx, 8, 128)
  bf16* vc = nullptr;
  bf16* tails = nullptr;       // (4 kinds) see tail_ptr
  bf16* wbuf = nullptr;        // step windows (4 kinds, visits, 3+16, C)
  bf16* stream_pool = nullptr; // NSTREAM x (max_rows, W)
  bf16* bm_buf = nullptr;      // 4 x (max_rows, W)
  bf16* src_buf = nullptr;     // 3 x (max_rows, W)
  bf16* ctrl_norm = nullptr;   // 3 x (rows, 4608)
  bf16* ctrl_hid = nullptr;    // 3 x (rows, 64)
  bf16* ctrl_g = nullptr;      // 3 x (rows, 4608)
  bf16* qkv = nullptr;         // (rows, QKVN)
  bf16* dyn = nullptr;         // (rows, 64): dk | dv
  bf16* sinkv = nullptr;       // (rows, 24)
  bf16* qp = nullptr;          // (rows, 24, 128) prepped q
  bf16* relb = nullptr;        // (rows, 24, 1024)
  float* attn_part = nullptr;  // step partials
  bf16* attn_o = nullptr;      // (rows, 3072) gated attention output
  bf16* attn_raw = nullptr;    // (rows, W) wo output
  bf16* attn_c = nullptr;      // (rows, W) conv'd
  bf16* mix = nullptr;         // (rows, W)
  bf16* mlp_in = nullptr;      // (rows, W)
  bf16* xq = nullptr;          // (rows, W)
  float* xo = nullptr;         // (rows)
  float* rlogits = nullptr;    // (rows, 80)
  float* rw = nullptr;         // (rows, 8)
  int* rid = nullptr;          // (rows, 8)
  int* plan_buf = nullptr;     // expert plan
  bf16* hbuf = nullptr;        // (rows*k, 2304)
  bf16* aq = nullptr;          // (rows*k, 1152)
  float* ao = nullptr;         // (rows*k)
  bf16* dbuf = nullptr;        // (rows*k, 2304)
  bf16* mlp_raw = nullptr;     // (rows, W)
  float* logits_ = nullptr;    // (16, VOCAB_PAD)
  int* d_argmax = nullptr;     // (16)
  int* argmax_h_ = nullptr;    // pinned (16)
  int* toks_h_ = nullptr;      // pinned (16 + 1)

 private:
  struct GraphRec { cudaGraphExec_t exec; };
  std::map<std::tuple<int, int, int>, GraphRec> graphs_;  // (T, topk, bucket)
  int step_T_ = 1;
};

}  // namespace ph
