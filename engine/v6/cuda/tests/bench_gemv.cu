// Step-GEMV microbenchmark on the decoder's real shapes (random weights): us per call and effective GB/s.
// Usage: bench_gemv [iters]
#include <vector>

#include "dec_kernels.hpp"
#include "decoder.hpp"

using namespace ph;

static uint32_t rng = 12345;
static uint32_t rnd() { return rng = rng * 1664525u + 1013904223u; }

struct Mat {
  Q4Mat q;
  size_t bytes;
};
static Mat make_q4(int N, int K, int E = 1) {
  Mat m;
  size_t nw = size_t(E) * N * K / 8, ns = size_t(E) * N * K / 64;
  std::vector<uint32_t> w(nw);
  std::vector<uint16_t> s(ns), b(ns);
  for (auto& v : w) v = rnd();
  for (auto& v : s) v = 0x2000 + (rnd() & 0x3ff);  // small positive fp16
  for (auto& v : b) v = 0xa000 + (rnd() & 0x3ff);
  uint32_t* dw;
  __half *ds, *db;
  CUDA_CHECK(cudaMalloc(&dw, nw * 4));
  CUDA_CHECK(cudaMalloc(&ds, ns * 2));
  CUDA_CHECK(cudaMalloc(&db, ns * 2));
  CUDA_CHECK(cudaMemcpy(dw, w.data(), nw * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds, s.data(), ns * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), ns * 2, cudaMemcpyHostToDevice));
  m.q.w = dw; m.q.s = ds; m.q.b = db; m.q.N = N; m.q.K = K;
  m.q.w_estride = size_t(N) * K / 8;
  m.q.s_estride = size_t(N) * K / 64;
  m.bytes = size_t(N) * K / 2 + size_t(N) * K / 64 * 4;
  return m;
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 200;
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  bf16* x;
  void* out;
  CUDA_CHECK(cudaMalloc(&x, 16 * 8192 * 2));
  CUDA_CHECK(cudaMalloc(&out, size_t(16) * 201024 * 4));
  {
    std::vector<uint16_t> xh(16 * 8192);
    for (auto& v : xh) v = 0x3c00 + (rnd() & 0xff);
    CUDA_CHECK(cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
  }
  // flush buffer so each call reads weights from DRAM (L2 is 6 MB)
  void* flush;
  CUDA_CHECK(cudaMalloc(&flush, 64 << 20));
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  auto timeit = [&](const char* name, size_t bytes, auto&& fn) {
    for (int i = 0; i < 5; i++) fn();
    // graph of iters calls interleaved with an L2 flush; time the flush alone and subtract
    cudaGraph_t g, gf;
    cudaGraphExec_t ge, gfe;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < iters; i++) {
      CUDA_CHECK(cudaMemsetAsync(flush, i & 0xff, 64 << 20, st));
      fn();
    }
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < iters; i++) CUDA_CHECK(cudaMemsetAsync(flush, i & 0xff, 64 << 20, st));
    CUDA_CHECK(cudaStreamEndCapture(st, &gf));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
    CUDA_CHECK(cudaGraphInstantiate(&gfe, gf, 0));
    float best = 1e30f, bestf = 1e30f;
    for (int rep = 0; rep < 3; rep++) {
      float ms;
      cudaEventRecord(a, st);
      cudaGraphLaunch(ge, st);
      cudaEventRecord(b, st);
      CUDA_CHECK(cudaEventSynchronize(b));
      cudaEventElapsedTime(&ms, a, b);
      best = std::min(best, ms);
      cudaEventRecord(a, st);
      cudaGraphLaunch(gfe, st);
      cudaEventRecord(b, st);
      CUDA_CHECK(cudaEventSynchronize(b));
      cudaEventElapsedTime(&ms, a, b);
      bestf = std::min(bestf, ms);
    }
    double us = (best - bestf) * 1e3 / iters;
    printf("%-28s %8.2f us  %7.1f GB/s  (%.2f MB)\n", name, us, bytes / us / 1e3, bytes / 1e6);
    cudaGraphExecDestroy(ge);
    cudaGraphExecDestroy(gfe);
    cudaGraphDestroy(g);
    cudaGraphDestroy(gf);
  };
  Mat qkv[5] = {make_q4(3072, 2304), make_q4(384, 2304), make_q4(3072, 2304), make_q4(1024, 2304), make_q4(1024, 2304)};
  Mat wo = make_q4(2304, 3072), un = make_q4(201024, 2304);
  Mat w13 = make_q4(2304, 2304, 80), w2 = make_q4(2304, 1152, 80);
  size_t qb = 0;
  for (auto& m : qkv) qb += m.bytes;
  for (int M : {1, 9}) {
    printf("-- M=%d\n", M);
    timeit("qkv 8576x2304", qb, [&] {
      GemvBatch gb;
      int off = 0;
      for (auto& m : qkv) {
        gemv_add(gb, m.q, x, 2304, (bf16*)out + off, 8576);
        off += m.q.N;
      }
      gemv_launch(gb, M, 0.f, 0, st);
    });
    timeit("wo 2304x3072", wo.bytes, [&] {
      GemvBatch gb;
      gemv_add(gb, wo.q, x, 3072, out, 2304);
      gemv_launch(gb, M, 0.f, 0, st);
    });
    timeit("unembed 201024x2304", un.bytes, [&] {
      GemvBatch gb;
      gemv_add(gb, un.q, x, 2304, out, 201024, 1);
      gb.seg[0].softcap = 1;
      gemv_launch(gb, M, 30.f, 200058, st);
    });
  }
  // experts: plan with k distinct experts, one row each (decode) or 9 rows spread (verify)
  int* plan;
  CUDA_CHECK(cudaMalloc(&plan, (1 + 128 * 2 + 128 * 16) * 4));
  for (int k : {4, 6}) {
    std::vector<int> h(1 + 128 * 2 + 128 * 16, 0);
    h[0] = k;
    for (int u = 0; u < k; u++) {
      h[1 + u] = (u * 13 + 5) % 80;
      h[1 + 128 + u] = 1;
      h[1 + 256 + u * 16] = u;
    }
    CUDA_CHECK(cudaMemcpy(plan, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    char nm[64];
    snprintf(nm, sizeof nm, "w13 x%d 2304x2304", k);
    timeit(nm, w13.bytes * k, [&] { expert_gemv(w13.q, x, 2304, k, plan, k, 1, (bf16*)out, 2304, st); });
    snprintf(nm, sizeof nm, "w2 x%d 2304x1152", k);
    timeit(nm, w2.bytes * k, [&] { expert_gemv(w2.q, x, 1152, 1, plan, k, 1, (bf16*)out, 2304, st); });
  }
  return 0;
}
