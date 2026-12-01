// phonon_cuda audio front-end: log-mel + Qwen3-ASR audio tower (conv stack, 24 encoder layers, ln_post,
// multi_modal_projector) + AudioProjector -> (n_tokens, 2304) bf16 decoder embeddings.
// Mirrors anvil_server.AudioEncoder.encode (torch bf16, SDPA flash, autocast projector) rounding point by
// rounding point. GEMMs use cuBLASLt (bf16 in/out, fp32 accumulate); everything else is hand-written CUDA.
#pragma once
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "common.hpp"

namespace ph {

// Optional device-side snapshots of intermediate stages (tests only). Any null pointer is skipped.
struct AudioTaps {
  bf16* logmel = nullptr;  // (128, L) normalized log-mel, bf16 (L = padded_samples / 160)
  bf16* conv1 = nullptr;   // first conv group only: (chunks, 64, 50, 480) channel-last, post gelu
  bf16* conv3 = nullptr;   // first conv group only: (chunks, 13, 16, 480) channel-last, post gelu
  bf16* conv = nullptr;    // (N, 1024) conv stack + positional embedding, kept rows
  bf16* layer0 = nullptr;  // (N, 1024) hidden after encoder layer 0
  bf16* layer23 = nullptr; // (N, 1024) hidden after encoder layer 23
  bf16* lnpost = nullptr;  // (N, 1024) after ln_post
  bf16* mm = nullptr;      // (N, 2048) after multi_modal_projector
};

class AudioEncoder {
 public:
  static constexpr int kSR = 16000, kNFFT = 400, kHop = 160, kNMel = 128, kNFreq = 201;
  static constexpr int kMinLen = 8000, kChunk = 100, kTokPerChunk = 13;
  static constexpr int kD = 1024, kHeads = 16, kHeadDim = 64, kFFN = 4096, kLayers = 24, kConvC = 480;
  static constexpr int kMMOut = 2048, kOut = 2304;
  static constexpr int kMaxFrames = 18000;  // 180 s of audio
  static constexpr int kConvGroup = 32;    // chunks per conv im2col group (bounds workspace)

  AudioEncoder() = default;
  ~AudioEncoder();
  AudioEncoder(const AudioEncoder&) = delete;
  AudioEncoder& operator=(const AudioEncoder&) = delete;

  // upload weights (mmap -> VRAM), build mel filters / positional table, cuBLASLt handle, workspaces
  void load(const std::string& model_dir, cudaStream_t stream);
  // output rows for a wav of n samples (after min_length padding)
  static int n_tokens(int n_samples);
  static int n_frames(int n_samples) { return (n_samples < kMinLen ? kMinLen : n_samples) / kHop; }
  // wav16k: host float32 mono 16 kHz. out: device bf16 with room for n_tokens*2304. Returns n_tokens.
  // One H2D copy (via a pinned staging buffer) then only async GPU work on `stream`.
  int encode(const float* wav16k, int n_samples, __nv_bfloat16* out, cudaStream_t stream,
             const AudioTaps* taps = nullptr);
  size_t vram_bytes() const { return vram_bytes_; }

  // host tables (exposed for tests): Slaney mel filterbank (201 x 128, float64 -> fp32) and the
  // sinusoid positional table (13 x 1024, fp32) exactly as built at load.
  static std::vector<float> mel_filters();
  static std::vector<float> pos_table();

  // ---- test hooks (teacher forcing): run encoder layers [l0, l1) in place on h (N x 1024 bf16),
  // and the head (ln_post + mm projector + AudioProjector) from layer-23 output to final embeddings.
  void run_layers(bf16* h, int N, int l0, int l1, cudaStream_t stream);
  void run_head(const bf16* h, int N, bf16* out, cudaStream_t stream, const AudioTaps* taps = nullptr);
  // per-stage CUDA-event timing of the last encode (ms): mel, conv, layers, head. Only when profiling on.
  void set_profile(bool on) { profile_ = on; }
  // GEMM autotuning inside load(): for every reachable (M bucket, N, K) time up to 16 cuBLASLt heuristic
  // candidates and keep the fastest (~1-2 s of load time). Off = heuristic #1. Call before load().
  void set_autotune(bool on) { autotune_ = on; }
  std::vector<std::pair<std::string, float>> last_profile() const;

 private:
  struct Layer {
    bf16 *ln1_w, *ln1_b, *qkv_w, *qkv_b, *o_w, *o_b, *ln2_w, *ln2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
  };
  struct GemmPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo;
    bool has_bias = false;
  };

  void* upload(const void* host, size_t bytes);
  bf16* upload_bf16(const std::string& file_key, const void* src, const std::string& dtype, size_t n);
  void* dalloc(size_t bytes);
  // Y[M x N] = X[M x K] . W[N x K]^T (+ bias[N]), bf16 out, fp32 accumulate, single rounding.
  static int gemm_bucket(int M);
  GemmPlan& make_plan(int M, int N, int K, const bf16* bias, const bf16* W, const bf16* X, bf16* Y, cudaStream_t s);
  void prepare_gemms(cudaStream_t s);
  void gemm(bf16* Y, const bf16* X, const bf16* W, const bf16* bias, int M, int N, int K, cudaStream_t s);
  void layer_tail(bf16* h, int N, const Layer& L, cudaStream_t s);  // from LN1 output in x_ to fc2 in tmp_

  cublasLtHandle_t lt_ = nullptr;
  void* lt_ws_ = nullptr;
  size_t lt_ws_bytes_ = 32u << 20;
  std::map<std::tuple<int, int, int, bool>, GemmPlan> plans_;
  std::vector<void*> allocs_;
  size_t vram_bytes_ = 0;

  // weights
  float* melT_ = nullptr;   // (201, 128) fp32
  int* krange_ = nullptr;   // (128, 2) first/last nonzero bin per mel filter
  float* twid_ = nullptr;   // (400) cos then (400) sin, fp32 (from float64)
  float* hann_ = nullptr;   // (400) fp32
  bf16* posemb_ = nullptr;  // (13, 1024) bf16 (fp32 table cast like .to(c.dtype))
  bf16 *c1_w_ = nullptr, *c1_b_ = nullptr, *c2_w_ = nullptr, *c2_b_ = nullptr, *c3_w_ = nullptr, *c3_b_ = nullptr;
  bf16* cout_w_ = nullptr;  // (1024, 16*480) permuted to [o][f][c]
  std::vector<Layer> layers_;
  bf16 *lnp_w_ = nullptr, *lnp_b_ = nullptr, *mm1_w_ = nullptr, *mm1_b_ = nullptr, *mm2_w_ = nullptr, *mm2_b_ = nullptr;
  float *pin_w_ = nullptr, *pout_w_ = nullptr;  // RMSNorm weights fp32
  bf16 *pfc1_w_ = nullptr, *pfc1_b_ = nullptr, *pfc2_w_ = nullptr, *pfc2_b_ = nullptr;  // autocast bf16 casts

  // workspaces
  float* h_wav_pinned_ = nullptr;
  cudaEvent_t h2d_done_ = nullptr;
  float* d_wav_ = nullptr;
  float* logmel_ = nullptr;  // (L, 128) fp32 log10 (pre-normalization)
  unsigned* gmax_ = nullptr; // ordered-int max of log10 mel
  bf16 *a1_ = nullptr, *col_ = nullptr, *y2_ = nullptr, *y3_ = nullptr, *co_ = nullptr;
  bf16 *h_ = nullptr, *x_ = nullptr, *qkv_ = nullptr, *ao_ = nullptr, *tmp_ = nullptr, *ff_ = nullptr;
  bf16 *mmo_ = nullptr, *pa_ = nullptr, *pb_ = nullptr;

  bool profile_ = false;
  // Off: timing-based algo choice differs run to run, which changed bf16 outputs on 32/240 stress clips across
  // restarts. The top heuristic algo is deterministic for a given GPU + cuBLAS build.
  bool autotune_ = false;
  cudaEvent_t ev_[6] = {};
};

}  // namespace ph
