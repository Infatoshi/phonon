// phonon_android: parameter structs shared verbatim by the C++ host and the GLSL compute shaders
// (shaders include this file; GLSL reads it through a scalar-layout buffer reference).
// Layout rule: u64 members sit at 8-byte offsets and every struct size is a multiple of 8, so C and GLSL
// scalar layout agree byte for byte. Weight pointers are Vulkan buffer device addresses; activation offsets are
// float indices into the arena.
#ifndef PHONON_SHARED_H
#define PHONON_SHARED_H
#ifdef VULKAN
#define u32 uint
#define u64 uint64_t
#else
#include <cstdint>
typedef uint32_t u32;
typedef uint64_t u64;
#endif

// ---------------------------------------------------------------- linear (matvec family, M <= 18 rows)
#define SEG_Q4 0u
#define SEG_BF16 1u
#define MAX_SEG 8
struct Seg {
    u64 w, s, b;           // Q4: packed u32 weights, f16 scales, f16 biases; BF16: w only
    u32 type, rows, K, rnd;
    u32 x_off, x_stride, y_off, y_stride;
};  // 56
struct LinP {
    u32 nseg, m, tg_rows, pad;
    u32 tg_start[10];      // cumulative workgroup counts per segment (MAX_SEG + 1, padded)
    Seg seg[MAX_SEG];
};  // 56 + 448

// depth attention over residual sources (+ optional fused RMSNorm of each output)
struct ResP {
    u64 norm_w[3];         // bf16 weights (0: none)
    u32 n, nq, has_add, add;
    u32 src[6];
    u32 q_off;             // consts offset of nq pre-scaled query rows
    u32 sout[3];           // f32 stream outputs (~0u: skip)
    u32 norm_out[3];       // bf16-rounded RMSNorm outputs (~0u: skip)
    u32 row0, stride;
    float eps;
    u32 pad, pad2;
};  // 24 + 4*22 = 112

struct NormJob { u64 w; u32 src, dst; };  // 16
struct NormP { u32 njob, dim, row0, stride; float eps; u32 wmode, rnd, pad; NormJob job[3]; };  // 32 + 48

struct CtrlP {
    u64 down, gain, forget;  // bf16: down (64, 2W), gain / forget (W, 64)
    u32 dest, msg, hid, dst;
    u32 stride, W;
};  // 24 + 24 = 48

#define CONV_IN_ROW 0u
#define CONV_IN_MOESUM 1u
struct ConvJob {
    u64 w;
    u32 x_off, x_stride, y_off, y_stride;
    u32 C, ring_off, dynamic_, dyn_off, dyn_stride, heads;
    float scale;
    u32 in_mode, res_mode, res_a, res_p, res_out, k, pad;
};  // 8 + 72 = 80
struct ConvP { u32 njob, T, pos0, R, wmin, stride, store_only, pad; ConvJob job[2]; };  // 32 + 160

struct QkP {
    u64 q_scale, rel_scale;
    u32 T, pos0, global_, pad0;
    u32 q_in, r_in, k_in, v_in, stride_in, kv_stride_in;
    u32 q_out, r_out, kc_off, vc_off;
    float qk_thr, rel_thr, alpha, n_floor;
};  // 16 + 72 = 88

struct AttnP {
    u64 rel_proj;
    u32 T, pos0, local_, window;
    u32 q_off, r_off, sink_off, sink_stride, gate_off, gate_stride, o_off;
    u32 kc_off, vc_off, extent;
};  // 8 + 56 = 64

// MoE work item: one expert (resident LRU slot) and up to `tile` of its (token, k) pairs
struct MoeWork { u64 w, s, b; u32 cnt, list_off; };  // 32
struct MoeP {
    u32 K, N, I, k;
    u32 x_off, x_stride, y_off, y_stride;
    u32 gam_off, w13, nwork, pad;
    float gate_cap, up_cap;
    u32 pad2[2];
    MoeWork work[1];       // nwork entries follow (variable length)
};  // 64 + 32 * nwork

struct ArgP { u32 rows, V, logit_off, logit_stride, nchunk, chunk; float softcap; u32 write_capped; };
struct CopyP { u32 src, dst, n, pad; };

// generic tiled GEMM: C[M][N] = A[M][K] . B[N][K]^T (+ epilogue)
#define AM_DENSE 0u
#define AM_CONV 1u
#define AM_MEL 2u
#define AM_CONVOUT 3u
#define AM_GATHER 4u
#define BM_Q4 0u
#define BM_BF16 1u
#define BM_F32 2u
struct GemmP {
    u64 b_off[3], s_off[3], z_off[3], bias_off[3];
    u32 M, N, K, amode;
    u32 a_off, a_stride, c_off, c_stride;
    u32 nc, Hin, Win, Cin, Hout, Wout, Tm, chunk;
    u32 bmode, seg_rows, bias_mode, gelu, rnd, res_mode, res_off, res_stride;
    u32 out_mode, n_valid_last, div, swiglu, gam_off, nwork;
    float gate_cap, up_cap;
    MoeWork work[1];       // AM_GATHER: nwork items (expert slot, cnt <= 32 rows, list offset)
};  // 96 + 32*4 + 32 = 256 + 32 * nwork

// audio
struct LnP { u64 w, b; u32 rows, dim, in_off, out_off, stride; float eps; };  // 16 + 24 = 40
struct TAttP { u32 N, win, heads, hd, qkv_off, o_off; float scale; u32 pad; };

// kernel micro-benchmarks
struct BenchP { u64 w, s, b; u32 rows, K, m, x_off, y_off, pad; };  // 24 + 24 = 48

// int buffer layout
#define I_LIST 0          // MoE pair lists (per work item contiguous)
#define I_TOK 8192
#define I_ARGMAX 9000
#define I_BAN 9100        // per row [count, ids...]
#define BAN_STRIDE 33
#define I_PART 10000      // argmax partials (float bits, idx)
#define I_SIZE 16384

#endif
