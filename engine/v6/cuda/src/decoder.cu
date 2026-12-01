// phonon_cuda: decoder load + looped-stack orchestration + CUDA graphs + prefix snapshots.
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <thread>

#include "dec_kernels.hpp"
#include "decoder.hpp"

namespace ph {

constexpr int QKVN = 3072 + 384 + 3072 + 1024 + 1024;
constexpr int OFF_R = 3072, OFF_G = 3456, OFF_K = 6528, OFF_V = 7552;
constexpr int NSTREAM = 8;
constexpr int WINROWS = 3 + MAX_STEP_ROWS;
static const int TAIL_C[4] = {1024, 1024, W_, W_};  // k, v, attn, mlp

Decoder::~Decoder() {
  for (auto& g : graphs_) cudaGraphExecDestroy(g.second.exec);
  for (auto& e : pf_ev_)
    if (e) cudaEventDestroy(e);
  if (pf_st_) cudaStreamDestroy(pf_st_);
}

template <typename T>
static T* dalloc(std::vector<void*>& list, size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T) + 256));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T) + 256));
  list.push_back(p);
  return static_cast<T*>(p);
}

void Decoder::upload_blob(const SafeTensors& st) {
  blob_bytes_ = st.size();
  CUDA_CHECK(cudaMalloc(&blob_, blob_bytes_));
  const uint8_t* src = st.base();
  // Pinned staging, several reader threads filling double buffers; DMA overlaps the page-cache reads.
  const size_t CH = 64ull << 20;
  const int NB = 4;
  uint8_t* stage[NB];
  cudaEvent_t ev[NB];
  for (int i = 0; i < NB; i++) {
    CUDA_CHECK(cudaHostAlloc((void**)&stage[i], CH, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
  }
  size_t nchunks = (blob_bytes_ + CH - 1) / CH;
  for (size_t c = 0; c < nchunks; c++) {
    int b = int(c % NB);
    CUDA_CHECK(cudaEventSynchronize(ev[b]));
    size_t off = c * CH, len = std::min(CH, blob_bytes_ - off);
    // parallel memcpy into the pinned buffer
    const int NT = 8;
    std::vector<std::thread> th;
    size_t per = (len + NT - 1) / NT;
    for (int t = 0; t < NT; t++) {
      size_t o = t * per;
      if (o >= len) break;
      size_t l = std::min(per, len - o);
      th.emplace_back([=]() { memcpy(stage[b] + o, src + off + o, l); });
    }
    for (auto& x : th) x.join();
    CUDA_CHECK(cudaMemcpyAsync(blob_ + off, stage[b], len, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(ev[b], stream_));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  for (int i = 0; i < NB; i++) {
    cudaFreeHost(stage[i]);
    cudaEventDestroy(ev[i]);
  }
}

void Decoder::load(const std::string& model_dir, int max_ctx, cudaStream_t stream) {
  stream_ = stream;
  max_ctx_ = max_ctx;
  max_rows_ = max_ctx;
  // step-mode L2 prefetch side stream (PH_PF_MB=0 disables; default 2 MB, best of 0/2/4/6 on the 7.9 s clip)
  if (const char* e = getenv("PH_PF_MB")) pf_bytes_ = size_t(atof(e) * 1e6);
  if (pf_bytes_ && !pf_st_) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&pf_st_, cudaStreamNonBlocking));
    for (auto& e : pf_ev_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaMalloc(&pf_sink_, 16));
  }
  double t0 = now_ms();
  Json cfg = json_parse(read_file(model_dir + "/config.json"));
  const Json& tc = cfg["text_config"];
  vocab_ = int(tc["unpadded_vocab_size"].as_int());
  softcap_ = float(tc["final_logit_softcapping"].as_double());
  route_scale_ = float(tc["route_scale"].as_double());
  gate_cap_ = float(tc["mlp_gate_softcap"].as_double());
  up_cap_ = float(tc["mlp_up_softcap"].as_double());
  qk_thr_ = float(tc["qk_l2_clip_threshold"].as_double());
  rel_thr_ = float(tc["rel_l2_clip_threshold"].as_double());
  eps_ = float(tc["rms_norm_eps"].as_double());
  n_floor_ = float(tc["log_scaling_n_floor"].as_double());
  alpha_ = float(tc["log_scaling_alpha"].as_double());
  window_ = int(tc["sliding_window_size"].as_int()) - 1;
  std::vector<int> local_ids;
  for (auto& v : tc["local_layer_ids"].arr) local_ids.push_back(int(v.as_int()));
  std::string dec_file = cfg["phonon_config"]["decoder_file"].as_str("decoder_e80_q4_g64.safetensors");

  SafeTensors st;
  st.open(model_dir + "/" + dec_file);
  upload_blob(st);
  double t1 = now_ms();
  auto dptr = [&](const std::string& n) -> const void* {
    const TensorInfo& t = st.get(n);
    return blob_ + (t.data - st.base());
  };
  auto q4 = [&](const std::string& n) {
    Q4Mat m;
    const TensorInfo& t = st.get(n);
    PH_CHECK(t.dtype == "U32", "%s dtype %s", n.c_str(), t.dtype.c_str());
    m.w = static_cast<const uint32_t*>(dptr(n));
    m.s = static_cast<const __half*>(dptr(n + ".scales"));
    m.b = static_cast<const __half*>(dptr(n + ".biases"));
    int nd = int(t.shape.size());
    m.N = int(t.shape[nd - 2]);
    m.K = int(t.shape[nd - 1]) * 8;
    m.w_estride = size_t(m.N) * (m.K / 8);
    m.s_estride = size_t(m.N) * (m.K / 64);
    return m;
  };
  auto bfp = [&](const std::string& n) {
    PH_CHECK(st.get(n).dtype == "BF16", "%s not bf16", n.c_str());
    return static_cast<const bf16*>(dptr(n));
  };
  auto host_f32 = [&](const std::string& n) {  // F32 or BF16 -> host fp32 vector
    const TensorInfo& t = st.get(n);
    std::vector<float> v(size_t(t.numel()));
    if (t.dtype == "F32") memcpy(v.data(), t.data, v.size() * 4);
    else {
      PH_CHECK(t.dtype == "BF16", "%s dtype", n.c_str());
      const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
      for (size_t i = 0; i < v.size(); i++) v[i] = bf16_to_f32_host(p[i]);
    }
    return v;
  };
  auto up_f32 = [&](const std::vector<float>& v) {
    float* d = dalloc<float>(small_allocs_, v.size());
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return (const float*)d;
  };
  const float scale = float(1.0 / std::sqrt(double(W_)));
  w_.embed = q4("model.llm.embed.weight");
  w_.unembed = q4("model.llm.unembed.weight");
  w_.embed_norm = bfp("model.llm.embed_norm.weight");
  w_.final_norm = bfp("model.llm.norm.weight");
  const int NL = 24;
  for (int i = 0; i < NL - 1; i++) {
    auto v = host_f32("model.llm.attn_res.attn_queries." + std::to_string(i));
    for (auto& x : v) x = x * scale;
    w_.attn_q.push_back(up_f32(v));
    w_.attn_q_n.push_back(int(v.size() / W_));
  }
  for (int i = 0; i < NL; i++) {
    auto v = host_f32("model.llm.attn_res.mlp_queries." + std::to_string(i));
    for (auto& x : v) x = x * scale;
    w_.mlp_q.push_back(up_f32(v));
  }
  {
    auto v = host_f32("model.llm.attn_res.output_query");
    for (auto& x : v) x = x * scale;
    w_.out_q = up_f32(v);
  }
  {
    auto qs = host_f32("model.llm.middle_cycle_cross_pass_queries");      // (24, W)
    auto kvq = host_f32("model.llm.middle_cycle_cross_pass_kv_queries");  // (24, W)
    std::vector<float> lq(48 * size_t(W_));
    for (int c = 0; c < 12; c++) {
      const float* rows[4] = {&qs[size_t(2 * c) * W_], &kvq[size_t(2 * c) * W_], &kvq[size_t(2 * c + 1) * W_],
                              &qs[size_t(2 * c + 1) * W_]};
      for (int j = 0; j < 4; j++)
        for (int x = 0; x < W_; x++)
          lq[size_t(c * 4 + j) * W_ + x] = bf16_to_f32_host(f32_to_bf16_host(rows[j][x])) * scale;
    }
    w_.loop_q = up_f32(lq);
  }
  auto conv4 = [&](const std::string& n) {  // (C, 1, 4) bf16 -> (C, 4) fp32
    return up_f32(host_f32(n));
  };
  w_.layers.resize(NL);
  for (int i = 0; i < NL; i++) {
    LayerW& L = w_.layers[i];
    std::string p = "model.llm.layers." + std::to_string(i) + ".";
    std::string a = p + "attn.";
    L.local = std::find(local_ids.begin(), local_ids.end(), i) != local_ids.end();
    L.act = i < 20 ? 0 : 1;
    L.wq = q4(a + "wq_du.weight");
    L.wr = q4(a + "wr_du.weight");
    L.wg = q4(a + "gate_attn.weight");
    L.wk = q4(a + "wk_dv.weight");
    L.wv = q4(a + "wv_dv.weight");
    L.wo = q4(a + "wo_ud.weight");
    L.sink = bfp(a + "attn_sink_proj.weight");
    L.q_scale = bfp(a + "q_l2_clip.scale");
    L.rel_scale = bfp(a + "rel_l2_clip.scale");
    L.rel_proj = bfp(a + "rel_logits_proj.proj");
    if (L.local) {
      L.k_w4 = conv4(a + "k_sconv.weight");
      L.v_w4 = conv4(a + "v_sconv.weight");
      L.attn_norm = bfp(p + "attn_norm.weight");
    } else {
      L.k_static = bfp(a + "k_sconv.static_w");
      L.v_static = bfp(a + "v_sconv.static_w");
      L.k_proj = bfp(a + "k_sconv.weight_proj");
      L.v_proj = bfp(a + "v_sconv.weight_proj");
      L.qkv_norm[0] = bfp(p + "q_input_norm.weight");
      L.qkv_norm[1] = bfp(p + "k_input_norm.weight");
      L.qkv_norm[2] = bfp(p + "v_input_norm.weight");
    }
    L.mlp_norm = bfp(p + "mlp_norm.weight");
    L.attn_sconv = conv4(p + "attn_sconv.weight");
    L.mlp_sconv = conv4(p + "mlp_sconv.weight");
    L.router_w = bfp(p + "mlp.gate.weight");
    PH_CHECK(st.get(p + "mlp.gate.bias").dtype == "F32", "router bias dtype");
    L.router_b = static_cast<const float*>(dptr(p + "mlp.gate.bias"));
    L.w13 = q4(p + "mlp.experts.w13_weight");
    L.w2 = q4(p + "mlp.experts.w2_weight");
    L.core = i >= 6 && i < 18;
    if (L.core) {
      const char* mods[4] = {"attn", "k", "v", "mlp"};
      for (int j = 0; j < 4; j++) {
        std::string cp = p + "controllers." + mods[j] + ".";
        L.c_down[j] = bfp(cp + "down_weight");
        L.c_gain[j] = bfp(cp + "gain_weight");
        L.c_forget[j] = bfp(cp + "forget_weight");
      }
    }
  }
  build_plan();
  alloc_buffers();
  fprintf(stderr, "[decoder] uploaded %.2f GB in %.0f ms, total load %.0f ms, visits=%d\n", blob_bytes_ / 1e9,
          t1 - t0, now_ms() - t0, n_visits());
}

void Decoder::build_plan() {
  plan_.clear();
  int v = 0;
  for (int i = 0; i < 6; i++) plan_.push_back({i, v++, i % 6 == 0, -1});
  for (int pass = 0; pass < 3; pass++)
    for (int i = 6; i < 18; i++) plan_.push_back({i, v++, i % 6 == 0, pass ? i - 6 : -1});
  for (int i = 18; i < 24; i++) plan_.push_back({i, v++, i % 6 == 0, -1});
}

void Decoder::alloc_buffers() {
  auto& A = small_allocs_;
  const size_t R = size_t(max_rows_);
  const int V = n_visits();
  d_ids = dalloc<int>(A, R);
  d_pos = dalloc<int>(A, 4);
  d_toks = dalloc<int>(A, MAX_STEP_ROWS);
  kc = dalloc<bf16>(A, size_t(V) * max_ctx_ * NKV * HD);
  vc = dalloc<bf16>(A, size_t(V) * max_ctx_ * NKV * HD);
  size_t tail_n = 0;
  for (int k = 0; k < 4; k++) tail_n += size_t(V) * 3 * TAIL_C[k];
  tails = dalloc<bf16>(A, tail_n);
  size_t win_n = 0;
  for (int k = 0; k < 4; k++) win_n += size_t(V) * WINROWS * TAIL_C[k];
  wbuf = dalloc<bf16>(A, win_n);
  stream_pool = dalloc<bf16>(A, NSTREAM * R * W_);
  bm_buf = dalloc<bf16>(A, 4 * R * W_);
  src_buf = dalloc<bf16>(A, 6 * R * W_);  // 3 arn outputs + 3 controller outputs
  ctrl_norm = dalloc<bf16>(A, 3 * R * 2 * W_);
  ctrl_hid = dalloc<bf16>(A, 3 * R * 64);
  ctrl_g = dalloc<bf16>(A, 3 * R * 2 * W_);
  qkv = dalloc<bf16>(A, R * QKVN);
  dyn = dalloc<bf16>(A, R * 64);
  sinkv = dalloc<bf16>(A, R * NH);
  qp = dalloc<bf16>(A, R * 3072);
  relb = dalloc<bf16>(A, R * NH * EXT);
  attn_part = dalloc<float>(A, size_t(MAX_STEP_ROWS) * NH * (max_ctx_ / 64) * (HD + 4));
  attn_o = dalloc<bf16>(A, R * 3072);
  attn_raw = dalloc<bf16>(A, R * W_);
  attn_c = dalloc<bf16>(A, R * W_);
  mix = dalloc<bf16>(A, R * W_);
  mlp_in = dalloc<bf16>(A, R * W_);
  xq = dalloc<bf16>(A, R * W_);
  xo = dalloc<float>(A, R);
  rlogits = dalloc<float>(A, R * NE);
  rw = dalloc<float>(A, R * MAX_TOPK);
  rid = dalloc<int>(A, R * MAX_TOPK);
  int max_tiles = plan_prefill_max_tiles(int(R) * MAX_TOPK);
  plan_buf = dalloc<int>(A, std::max<size_t>(1 + 3 * max_tiles + R * MAX_TOPK, 1 + 2 * PLAN_SLOTS + PLAN_SLOTS * PLAN_ROWS));
  hbuf = dalloc<bf16>(A, R * MAX_TOPK * W_);
  aq = dalloc<bf16>(A, R * MAX_TOPK * INTER);
  ao = dalloc<float>(A, R * MAX_TOPK);
  dbuf = dalloc<bf16>(A, R * MAX_TOPK * W_);
  mlp_raw = dalloc<bf16>(A, R * W_);
  logits_ = dalloc<float>(A, size_t(MAX_STEP_ROWS) * VOCAB_PAD);
  d_argmax = dalloc<int>(A, MAX_STEP_ROWS + 8);
  CUDA_CHECK(cudaHostAlloc((void**)&argmax_h_, 64 * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc((void**)&toks_h_, 64 * sizeof(int), cudaHostAllocDefault));
}

static inline bf16* tail_ptr(bf16* tails, int kind, int visits, int v) {
  size_t off = 0;
  for (int k = 0; k < kind; k++) off += size_t(visits) * 3 * TAIL_C[k];
  return tails + off + size_t(v) * 3 * TAIL_C[kind];
}
static inline bf16* win_ptr(bf16* wbuf, int kind, int visits, int v) {
  size_t off = 0;
  for (int k = 0; k < kind; k++) off += size_t(visits) * WINROWS * TAIL_C[k];
  return wbuf + off + size_t(v) * WINROWS * TAIL_C[kind];
}

void Decoder::tap(const std::string& name, const bf16* p, int rows, int cols) {
  if (!tap_enabled) return;
  std::vector<uint16_t> h(size_t(rows) * cols);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p, h.size() * 2, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  std::vector<float> f(h.size());
  size_t bad = 0;
  for (size_t i = 0; i < h.size(); i++) {
    f[i] = bf16_to_f32_host(h[i]);
    if (!std::isfinite(f[i])) bad++;
  }
  if (bad) fprintf(stderr, "[tap] %s has %zu non-finite values\n", name.c_str(), bad);
  taps[name] = std::move(f);
}
void Decoder::tap_f32(const std::string& name, const float* p, int rows, int cols) {
  if (!tap_enabled) return;
  std::vector<float> f(size_t(rows) * cols);
  CUDA_CHECK(cudaMemcpyAsync(f.data(), p, f.size() * 4, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  size_t bad = 0;
  for (float x : f) bad += !std::isfinite(x);
  if (bad) fprintf(stderr, "[tap] %s has %zu non-finite values\n", name.c_str(), bad);
  taps[name] = std::move(f);
}

// ---------------------------------------------------------------------------- one visit
struct HiddenState {
  std::vector<int> blocks;  // stream slots
  int partial = 0;
  int bank[2] = {-1, -1};
};

int Decoder::kv_bucket(int need) const {
  for (int b : {256, 512, 1024, 2048, 4096})
    if (b >= need && b <= max_ctx_) return b;
  return max_ctx_;
}

void Decoder::run_hidden(Mode mode, int R, int q_off, int bucket) {
  const bool step = mode == Mode::Step;
  const int V = n_visits();
  const size_t SW = size_t(max_rows_) * W_;
  auto slot = [&](int s) { return stream_pool + size_t(s) * SW; };
  cudaStream_t st = stream_;
  const int k = topk_;
  HiddenState hs;
  hs.partial = 0;  // slot 0 holds the embeddings
  std::vector<bool> used(NSTREAM, false);
  auto alloc_slot = [&](const HiddenState& h, int prelude_partial) {
    std::vector<bool> busy(NSTREAM, false);
    for (int b : h.blocks) busy[b] = true;
    busy[h.partial] = true;
    if (h.bank[0] >= 0) busy[h.bank[0]] = true;
    if (h.bank[1] >= 0) busy[h.bank[1]] = true;
    if (prelude_partial >= 0) busy[prelude_partial] = true;
    busy[0] = true;
    for (int s = 1; s < NSTREAM; s++)
      if (!busy[s]) return s;
    PH_CHECK(false, "out of stream slots");
    return -1;
  };
  int prelude_partial = -1;
  std::vector<int> prelude_blocks;
  bf16* src_arn[3] = {src_buf, src_buf + SW, src_buf + 2 * SW};
  bf16* src_ctl[3] = {src_buf + 3 * SW, src_buf + 4 * SW, src_buf + 5 * SW};
  bf16* bms[4] = {bm_buf, bm_buf + SW, bm_buf + 2 * SW, bm_buf + 3 * SW};

  // Step mode: stream the next GEMV's weights into L2 on a side stream while the latency-bound row kernels run.
  // T == 1 only: a T=9 verify pass already saturates DRAM with expert streaming (measured +2 ms per clip with it on).
  const bool pf = step && R == 1 && pf_st_ && pf_bytes_;
  auto pf_fork = [&](std::initializer_list<const Q4Mat*> mats) {
    if (!pf) return;
    L2Ranges r;
    size_t left = pf_bytes_;
    auto add = [&](const void* p, size_t n) {
      n = std::min(n, left) & ~size_t(15);
      if (!n || r.count == 8) return;
      r.p[r.count] = p;
      r.n[r.count++] = n;
      left -= n;
    };
    for (const Q4Mat* m : mats) {
      const size_t sb = size_t(m->N) * (m->K / 64) * 2;
      add(m->s, sb);
      add(m->b, sb);
      add(m->w, size_t(m->N) * m->K / 2);
    }
    CUDA_CHECK(cudaEventRecord(pf_ev_[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(pf_st_, pf_ev_[0], 0));
    l2_prefetch(r, pf_sink_, pf_st_);
    CUDA_CHECK(cudaEventRecord(pf_ev_[1], pf_st_));
  };
  auto pf_join = [&]() {
    if (pf) CUDA_CHECK(cudaStreamWaitEvent(st, pf_ev_[1], 0));
  };

  auto visit = [&](int li, int vid, int bm_core) {
    const LayerW& L = w_.layers[li];
    const bool boundary = li % 6 == 0;
    pf_fork({&L.wq, &L.wg, &L.wk, &L.wv, &L.wr});
    const bf16* sq;
    const bf16* sk;
    const bf16* sv;
    // ---------------- attention sources
    std::vector<const bf16*> srcs;
    for (int b : hs.blocks) srcs.push_back(slot(b));
    srcs.push_back(slot(hs.partial));
    const int nq = L.local ? 1 : 3;
    if (bm_core >= 0) {
      ArnArgs bk;
      bk.src[0] = slot(hs.bank[0]);
      bk.src[1] = slot(hs.bank[1]);
      bk.nsrc = 2;
      bk.q = w_.loop_q + size_t(bm_core) * 4 * W_;
      bk.nq = 4;
      for (int j = 0; j < 4; j++) bk.out[j] = bms[j];
      arn_launch(bk, R, st);
      ArnArgs sa;
      for (size_t i = 0; i < srcs.size(); i++) sa.src[i] = srcs[i];
      sa.nsrc = int(srcs.size());
      sa.q = w_.attn_q[li - 1];
      sa.nq = nq;
      for (int j = 0; j < nq; j++) sa.out[j] = src_arn[j];
      arn_launch(sa, R, st);
      CtrlArgs ca;
      ca.n = 3;
      for (int j = 0; j < 3; j++) {
        ca.dest[j] = L.local ? src_arn[0] : src_arn[j];
        ca.msg[j] = bms[j];
        ca.normed[j] = ctrl_norm + size_t(j) * max_rows_ * 2 * W_;
        ca.g[j] = ctrl_g + size_t(j) * max_rows_ * 2 * W_;
        ca.nw[j] = L.local ? L.attn_norm : L.qkv_norm[j];
        ca.out[j] = src_ctl[j];
      }
      ctrl_pre_launch(ca, R, st);
      {
        GemvBatch gd, gu;  // the three controllers' down / up projections, one launch each
        for (int j = 0; j < 3; j++) {
          bf16* hid = ctrl_hid + size_t(j) * max_rows_ * 64;
          gemv_add_bf16(gd, L.c_down[j], 64, 2 * W_, ca.normed[j], 2 * W_, hid, 64);
          gemv_add_bf16(gu, L.c_gain[j], W_, 64, hid, 64, (void*)ca.g[j], 2 * W_);
          gemv_add_bf16(gu, L.c_forget[j], W_, 64, hid, 64, (void*)(ca.g[j] + W_), 2 * W_);
        }
        linear_launch(gd, R, st);
        linear_launch(gu, R, st);
      }
      ctrl_post_launch(ca, R, st);
      sq = src_ctl[0];
      sk = src_ctl[1];
      sv = src_ctl[2];
    } else {
      ArnArgs sa;
      if (hs.blocks.empty()) {
        sa.src[0] = slot(hs.partial);
        sa.nsrc = 1;
        sa.plain = 1;
      } else {
        for (size_t i = 0; i < srcs.size(); i++) sa.src[i] = srcs[i];
        sa.nsrc = int(srcs.size());
        sa.q = w_.attn_q[li - 1];
      }
      sa.nq = nq;
      for (int j = 0; j < nq; j++) {
        sa.out[j] = src_arn[j];
        sa.norm[j] = L.local ? L.attn_norm : L.qkv_norm[j];
      }
      if (sa.plain) {
        // plain rms_norm for each norm weight: run once per output
        for (int j = 0; j < nq; j++) {
          ArnArgs pa = sa;
          pa.nq = 1;
          pa.out[0] = src_arn[j];
          pa.norm[0] = sa.norm[j];
          arn_launch(pa, R, st);
        }
      } else {
        arn_launch(sa, R, st);
      }
      sq = src_arn[0];
      sk = L.local ? src_arn[0] : src_arn[1];
      sv = L.local ? src_arn[0] : src_arn[2];
    }
    if (vid == 0) tap("v0_src_q", sq, R, W_);
    // ---------------- q / r / gate / k / v (+ sink, dynamic conv taps)
    {
      GemvBatch gb;
      gemv_add(gb, L.wq, sq, W_, qkv, QKVN);
      gemv_add(gb, L.wr, sq, W_, qkv + OFF_R, QKVN);
      gemv_add(gb, L.wg, sq, W_, qkv + OFF_G, QKVN);
      gemv_add(gb, L.wk, sk, W_, qkv + OFF_K, QKVN);
      gemv_add(gb, L.wv, sv, W_, qkv + OFF_V, QKVN);
      gemv_add_bf16(gb, L.sink, NH, W_, sq, W_, sinkv, NH);
      if (!L.local) {
        gemv_add_bf16(gb, L.k_proj, 32, W_, sk, W_, dyn, 64);
        gemv_add_bf16(gb, L.v_proj, 32, W_, sv, W_, dyn + 32, 64);
      }
      pf_join();
      linear_launch(gb, R, st);
    }
    pf_fork({&L.wo});
    // ---------------- conv + clip + cache write + rel
    bf16* kcv = kc + size_t(vid) * max_ctx_ * NKV * HD;
    bf16* vcv = vc + size_t(vid) * max_ctx_ * NKV * HD;
    PrepArgs pa;
    pa.qkv = qkv;
    pa.qkv_stride = QKVN;
    pa.dyn = dyn;
    pa.local = L.local;
    pa.k_w4 = L.k_w4;
    pa.v_w4 = L.v_w4;
    pa.k_static = L.k_static;
    pa.v_static = L.v_static;
    pa.k_tail = tail_ptr(tails, 0, V, vid);
    pa.v_tail = tail_ptr(tails, 1, V, vid);
    pa.k_win = step ? win_ptr(wbuf, 0, V, vid) : nullptr;
    pa.v_win = step ? win_ptr(wbuf, 1, V, vid) : nullptr;
    pa.q_scale = L.q_scale;
    pa.rel_scale = L.rel_scale;
    pa.rel_proj = L.rel_proj;
    pa.kc = kcv;
    pa.vc = vcv;
    pa.qp = qp;
    pa.relb = relb;
    pa.d_pos = d_pos;
    pa.qk_thr = qk_thr_;
    pa.rel_thr = rel_thr_;
    pa.n_floor = n_floor_;
    pa.alpha = alpha_;
    prep_launch(pa, R, st);
    // ---------------- attention
    AttnArgs aa;
    aa.qp = qp;
    aa.relb = relb;
    aa.sink = sinkv;
    aa.gate = qkv + OFF_G;
    aa.gate_stride = QKVN;
    aa.kc = kcv;
    aa.vc = vcv;
    aa.d_pos = d_pos;
    aa.local = L.local;
    aa.window = window_;
    aa.part = attn_part;
    aa.out = attn_o;
    if (step) attn_step_launch(aa, R, bucket / 64, st);
    else attn_prefill_launch(aa, R, q_off, st);
    {
      GemvBatch gb;
      gemv_add(gb, L.wo, attn_o, 3072, attn_raw, W_);
      pf_join();
      linear_launch(gb, R, st);
    }
    if (vid == 0 || vid == 5) tap("v" + std::to_string(vid) + "_attn_wo", attn_raw, R, W_);
    // ---------------- mlp input: conv(attn) + attention residual (+ controller) + act quant
    ArnArgs ma;
    for (size_t i = 0; i < srcs.size(); i++) ma.src[i] = srcs[i];
    ma.nsrc = int(srcs.size());
    ma.conv_mode = boundary ? 2 : 1;
    ma.conv_raw = attn_raw;
    ma.conv_tail = tail_ptr(tails, 2, V, vid);
    ma.conv_w4 = L.attn_sconv;
    ma.conv_out = attn_c;
    ma.conv_win = step ? win_ptr(wbuf, 2, V, vid) : nullptr;
    ma.q = w_.mlp_q[li];
    ma.nq = 1;
    if (bm_core >= 0) {
      ma.out[0] = mix;
      arn_launch(ma, R, st);
      CtrlArgs ca;
      ca.n = 1;
      ca.dest[0] = mix;
      ca.msg[0] = bms[3];
      ca.normed[0] = ctrl_norm;
      ca.g[0] = ctrl_g;
      ca.nw[0] = L.mlp_norm;
      ca.out[0] = mlp_in;
      ca.quant = L.act;
      ca.xq = xq;
      ca.xo = xo;
      ctrl_pre_launch(ca, R, st);
      {
        GemvBatch gb, gb2;
        gemv_add_bf16(gb, L.c_down[3], 64, 2 * W_, ctrl_norm, 2 * W_, ctrl_hid, 64);
        linear_launch(gb, R, st);
        gemv_add_bf16(gb2, L.c_gain[3], W_, 64, ctrl_hid, 64, ctrl_g, 2 * W_);
        gemv_add_bf16(gb2, L.c_forget[3], W_, 64, ctrl_hid, 64, ctrl_g + W_, 2 * W_);
        linear_launch(gb2, R, st);
      }
      ctrl_post_launch(ca, R, st);
    } else {
      ma.out[0] = mlp_in;
      ma.norm[0] = L.mlp_norm;
      ma.quant = L.act;
      ma.xq = xq;
      ma.xo = xo;
      arn_launch(ma, R, st);
    }
    if (vid == 0) tap("v0_mlp_in", mlp_in, R, W_);
    // ---------------- router + experts
    const float* xo_p = L.act == 0 ? xo : nullptr;
    MidArgs md;
    md.h = hbuf;
    md.xo = xo_p;
    md.gam = rw;
    md.k = k;
    md.act = L.act;
    md.gate_cap = gate_cap_;
    md.up_cap = up_cap_;
    md.aq = aq;
    md.ao = L.act == 0 ? ao : nullptr;
    {
      GemvBatch gb;
      gemv_add_bf16(gb, L.router_w, NE, W_, mlp_in, W_, rlogits, NE, 1);
      linear_launch(gb, R, st);
    }
    if (step) {
      route_plan_step(rlogits, L.router_b, R, k, route_scale_, rw, rid, plan_buf, st);
      const int maxm = R == 1 ? 1 : 16;
      expert_gemv(L.w13, xq, W_, k, plan_buf, R * k, maxm, hbuf, 2 * INTER, st);
      moe_mid_launch(md, R * k, st);
      expert_gemv(L.w2, aq, INTER, 1, plan_buf, R * k, maxm, dbuf, W_, st);
    } else if (R * k <= PREFILL_SLOT_MAX_A) {
      // prefill with few rows per expert: stream each expert's weights once through the tensor-core GEMV
      route_rows(rlogits, L.router_b, R, k, route_scale_, rw, rid, st);
      const int A = R * k;
      plan_prefill_slots(rid, A, plan_buf, st);
      const int ms = std::min(PLAN_SLOTS, (A + PLAN_ROWS - 1) / PLAN_ROWS + NE);  // slot-count bound
      expert_gemv(L.w13, xq, W_, k, plan_buf, ms, 16, hbuf, 2 * INTER, st);
      moe_mid_launch(md, A, st);
      expert_gemv(L.w2, aq, INTER, 1, plan_buf, ms, 16, dbuf, W_, st);
    } else {
      route_rows(rlogits, L.router_b, R, k, route_scale_, rw, rid, st);
      const int A = R * k;
      const int mt = plan_prefill_max_tiles(A);
      plan_prefill(rid, A, plan_buf, mt, st);
      expert_gemm(L.w13, xq, W_, k, plan_buf, mt, hbuf, 2 * INTER, st);
      moe_mid_launch(md, A, st);
      expert_gemm(L.w2, aq, INTER, 1, plan_buf, mt, dbuf, W_, st);
    }
    if (vid == 0) {
      tap_f32("v0_route_w", rw, R, k);
      if (tap_enabled) {
        std::vector<int> ih(size_t(R) * k);
        CUDA_CHECK(cudaMemcpyAsync(ih.data(), rid, ih.size() * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> f(ih.begin(), ih.end());
        taps["v0_route_ids"] = f;
      }
    }
    if (tap_enabled && getenv("PH_TAPALL")) {
      std::string pfx = "dbg" + std::to_string(vid) + "_";
      tap(pfx + "sq", sq, R, W_);
      tap(pfx + "qkv", qkv, R, QKVN);
      tap(pfx + "qp", qp, R, 3072);
      tap(pfx + "attn_o", attn_o, R, 3072);
      tap(pfx + "mlp_in", mlp_in, R, W_);
      tap(pfx + "xq", xq, R, W_);
      tap_f32(pfx + "rlogits", rlogits, R, NE);
      tap(pfx + "h", hbuf, R * k, 2 * INTER);
      tap(pfx + "aq", aq, R * k, INTER);
      tap(pfx + "d", dbuf, R * k, W_);
    }
    // ---------------- mlp conv + residual
    int out_slot = boundary ? alloc_slot(hs, prelude_partial) : hs.partial;
    PostArgs po;
    po.d = dbuf;
    po.ao = L.act == 0 ? ao : nullptr;
    po.k = k;
    po.tail = tail_ptr(tails, 3, V, vid);
    po.w4 = L.mlp_sconv;
    po.win = step ? win_ptr(wbuf, 3, V, vid) : nullptr;
    po.raw_out = step ? nullptr : mlp_raw;
    po.partial = slot(hs.partial);
    po.attn_c = attn_c;
    po.out = slot(out_slot);
    po.boundary = boundary;
    moe_post_launch(po, R, st);
    if (vid == 0 && !step) tap("v0_moe_out", mlp_raw, R, W_);
    if (!step) {
      tail_update(tail_ptr(tails, 0, V, vid), qkv + OFF_K, QKVN, R, 1024, st);
      tail_update(tail_ptr(tails, 1, V, vid), qkv + OFF_V, QKVN, R, 1024, st);
      tail_update(tail_ptr(tails, 2, V, vid), attn_raw, W_, R, W_, st);
      tail_update(tail_ptr(tails, 3, V, vid), mlp_raw, W_, R, W_, st);
    }
    if (boundary) {
      hs.blocks.push_back(hs.partial);
      if (vid == 0 || tap_enabled) tap("visit" + std::string(vid < 10 ? "0" : "") + std::to_string(vid) + "_newblock", slot(hs.partial), R, W_);
      hs.partial = out_slot;
    }
    if (tap_enabled)
      tap("visit" + std::string(vid < 10 ? "0" : "") + std::to_string(vid) + "_partial", slot(hs.partial), R, W_);
  };

  int vid = 0;
  for (int i = 0; i < 6; i++) visit(i, vid++, -1);
  prelude_partial = hs.partial;
  prelude_blocks = hs.blocks;
  for (int pass = 0; pass < 3; pass++) {
    if (pass) {
      // bank = blocks[len(prelude_blocks) + 1:] + [partial]
      PH_CHECK(hs.blocks.size() == prelude_blocks.size() + 2, "bank shape");
      hs.bank[0] = hs.blocks[prelude_blocks.size() + 1];
      hs.bank[1] = hs.partial;
      hs.partial = prelude_partial;
      hs.blocks = prelude_blocks;
    }
    for (int i = 6; i < 18; i++) visit(i, vid++, pass ? i - 6 : -1);
  }
  hs.bank[0] = hs.bank[1] = -1;
  for (int i = 18; i < 24; i++) visit(i, vid++, -1);
  // final attention residual -> h (last row only for prefill)
  ArnArgs fa;
  const int r0 = step ? 0 : R - 1;
  int ns = 0;
  for (int b : hs.blocks) fa.src[ns++] = slot(b) + size_t(r0) * W_;
  fa.src[ns++] = slot(hs.partial) + size_t(r0) * W_;
  fa.nsrc = ns;
  fa.q = w_.out_q;
  fa.nq = 1;
  fa.out[0] = mix;
  fa.norm[0] = w_.final_norm;
  const int fr = step ? R : 1;
  arn_launch(fa, fr, st);
  tap("h_final", mix, fr, W_);
  GemvBatch gb;
  gemv_add(gb, w_.unembed, mix, W_, logits_, VOCAB_PAD, 1);
  gb.seg[0].softcap = 1;
  gemv_launch(gb, fr, softcap_, vocab_, st);
  argmax_launch(logits_, fr, VOCAB_PAD, d_argmax, st);
}

// ---------------------------------------------------------------------------- public passes
void Decoder::prefill(const int* ids_host, int n, int q_off, int a0, int a1, const bf16* audio_emb) {
  PH_CHECK(n >= 1 && n <= max_rows_ && q_off + n <= max_ctx_, "prefill size n=%d q_off=%d", n, q_off);
  CUDA_CHECK(cudaMemcpyAsync(d_ids, ids_host, n * sizeof(int), cudaMemcpyHostToDevice, stream_));
  toks_h_[32] = q_off;
  CUDA_CHECK(cudaMemcpyAsync(d_pos, &toks_h_[32], sizeof(int), cudaMemcpyHostToDevice, stream_));
  if (q_off == 0) {
    size_t tail_n = 0;
    for (int k = 0; k < 4; k++) tail_n += size_t(n_visits()) * 3 * TAIL_C[k];
    CUDA_CHECK(cudaMemsetAsync(tails, 0, tail_n * sizeof(bf16), stream_));
  }
  embed_launch(w_.embed, w_.embed_norm, eps_, d_ids, n, a0, a1, audio_emb, stream_pool, stream_);
  tap("x_embed", stream_pool, n, W_);
  run_hidden(Mode::Prefill, n, q_off, 0);
  CUDA_CHECK(cudaMemcpyAsync(argmax_h_, d_argmax, sizeof(int), cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Decoder::step_body(int T, int bucket) {
  embed_launch(w_.embed, w_.embed_norm, eps_, d_toks, T, 0, 0, nullptr, stream_pool, stream_);
  run_hidden(Mode::Step, T, 0, bucket);
  if (T == 1) {
    CommitArgs ca;
    for (int kd = 0; kd < 4; kd++) {
      ca.tail[kd] = tail_ptr(tails, kd, n_visits(), 0);
      ca.win[kd] = win_ptr(wbuf, kd, n_visits(), 0);
      ca.C[kd] = TAIL_C[kd];
    }
    ca.visits = n_visits();
    ca.winrows = WINROWS;
    commit_launch(ca, 1, stream_);
  }
}

void Decoder::step(const int* toks_host, int T, int pos) {
  PH_CHECK(T >= 1 && T <= MAX_STEP_ROWS && pos + T <= max_ctx_, "step T=%d pos=%d", T, pos);
  for (int i = 0; i < T; i++) toks_h_[i] = toks_host[i];
  toks_h_[32] = pos;
  CUDA_CHECK(cudaMemcpyAsync(d_toks, toks_h_, T * sizeof(int), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(d_pos, &toks_h_[32], sizeof(int), cudaMemcpyHostToDevice, stream_));
  int bucket = kv_bucket(pos + T);
  auto key = std::make_tuple(T, topk_, bucket);
  auto it = graphs_.find(key);
  if (use_graphs_ && it != graphs_.end()) {
    CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream_));
  } else {
    step_body(T, bucket);
  }
  CUDA_CHECK(cudaMemcpyAsync(argmax_h_, d_argmax, T * sizeof(int), cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Decoder::commit(int n_keep) {
  CommitArgs ca;
  for (int kd = 0; kd < 4; kd++) {
    ca.tail[kd] = tail_ptr(tails, kd, n_visits(), 0);
    ca.win[kd] = win_ptr(wbuf, kd, n_visits(), 0);
    ca.C[kd] = TAIL_C[kd];
  }
  ca.visits = n_visits();
  ca.winrows = WINROWS;
  commit_launch(ca, n_keep, stream_);
}

int Decoder::argmax_masked(int row, const std::vector<int>& banned) {
  static int* d_ban = nullptr;
  static int cap = 0;
  if (int(banned.size()) > cap) {
    if (d_ban) cudaFree(d_ban);
    cap = std::max<int>(64, int(banned.size()));
    CUDA_CHECK(cudaMalloc(&d_ban, cap * sizeof(int)));
  }
  CUDA_CHECK(cudaMemcpyAsync(d_ban, banned.data(), banned.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
  argmax_masked_launch(logits_row(row), VOCAB_PAD, d_ban, int(banned.size()), d_argmax + MAX_STEP_ROWS, stream_);
  int r = 0;
  CUDA_CHECK(cudaMemcpyAsync(&toks_h_[40], d_argmax + MAX_STEP_ROWS, sizeof(int), cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  r = toks_h_[40];
  return r;
}

void Decoder::capture_graphs(const std::vector<int>& topks, const std::vector<int>& Ts,
                             const std::vector<int>& buckets) {
  int saved = topk_;
  for (int k : topks)
    for (int T : Ts)
      for (int b : buckets) {
        if (b > max_ctx_) continue;
        auto key = std::make_tuple(T, k, b);
        if (graphs_.count(key)) continue;
        topk_ = k;
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        step_body(T, b);
        CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        cudaGraphExec_t ex;
        CUDA_CHECK(cudaGraphInstantiate(&ex, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        graphs_[key] = {ex};
      }
  topk_ = saved;
}

// ---------------------------------------------------------------------------- prefix snapshots
PrefixEntry* Decoder::snapshot_prefix(int P) {
  auto* e = new PrefixEntry();
  e->P = P;
  const int V = n_visits();
  size_t kv_n = size_t(V) * P * NKV * HD;
  size_t tail_n = 0;
  for (int k = 0; k < 4; k++) tail_n += size_t(V) * 3 * TAIL_C[k];
  CUDA_CHECK(cudaMalloc(&e->k, kv_n * 2));
  CUDA_CHECK(cudaMalloc(&e->v, kv_n * 2));
  CUDA_CHECK(cudaMalloc(&e->tails, tail_n * 2));
  e->bytes = (2 * kv_n + tail_n) * 2;
  size_t row = size_t(P) * NKV * HD * 2;
  size_t pitch = size_t(max_ctx_) * NKV * HD * 2;
  CUDA_CHECK(cudaMemcpy2DAsync(e->k, row, kc, pitch, row, V, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemcpy2DAsync(e->v, row, vc, pitch, row, V, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(e->tails, tails, tail_n * 2, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  return e;
}

void Decoder::restore_prefix(const PrefixEntry* e) {
  const int V = n_visits();
  size_t tail_n = 0;
  for (int k = 0; k < 4; k++) tail_n += size_t(V) * 3 * TAIL_C[k];
  size_t row = size_t(e->P) * NKV * HD * 2;
  size_t pitch = size_t(max_ctx_) * NKV * HD * 2;
  CUDA_CHECK(cudaMemcpy2DAsync(kc, pitch, e->k, row, row, V, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemcpy2DAsync(vc, pitch, e->v, row, row, V, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(tails, e->tails, tail_n * 2, cudaMemcpyDeviceToDevice, stream_));
}

void Decoder::free_prefix(PrefixEntry* e) {
  if (!e) return;
  cudaFree(e->k);
  cudaFree(e->v);
  cudaFree(e->tails);
  delete e;
}

}  // namespace ph
