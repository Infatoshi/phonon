// phonon_metal: parameter structs shared by the host (.mm) and the Metal kernels (.metal).
// The host prepends this file to the shader source before runtime compilation, so both sides see one layout.
#pragma once
#ifdef __METAL_VERSION__
typedef uint u32;
typedef int i32;
typedef ulong u64;
#else
#include <cstdint>
typedef uint32_t u32;
typedef int32_t i32;
typedef uint64_t u64;
#endif

// ---------------------------------------------------------------- decoder
// Linear segment: y[t][yoff + r] = x[t] . W[r] for r < rows (Q4_g64 affine or BF16 weights).
#define SEG_Q4 0u
#define SEG_BF16 1u
#define MAX_SEG 8
#define QMM_ROWS 16   // weight rows per qmm threadgroup (4 split-K simdgroups x QMM_ROWS/8 row tiles)
struct Seg {
    u64 w, s, b;           // byte offsets into the weight buffer (s, b: Q4 scales / biases, half)
    u32 type, rows, K, round;
    u32 x_off, x_stride, y_off, y_stride;  // float offsets into the arena, per-token strides
};
struct LinP {
    u32 nseg, m, tg_rows;    // tg_rows: rows per threadgroup
    u32 pad;
    u32 tg_start[MAX_SEG + 1];  // cumulative threadgroup counts per segment
    Seg seg[MAX_SEG];
};

// depth attention over residual sources (+ optional fused RMSNorm of each output)
struct ResP {
    u32 n, nq, has_add, add;   // sources, queries, addend flag, addend offset
    u32 src[6];
    u32 q_off;                 // consts offset of nq pre-scaled query rows
    u32 out[3];                // f32 stream outputs (~0u: skip)
    u32 norm_out[3];           // bf16-rounded RMSNorm outputs (~0u: skip)
    u64 norm_w[3];             // bf16 weight byte offsets (0: no weight)
    u32 row0, stride;          // first row, per-row stride (floats) of every buffer
    float eps;
    u32 pad;
};

// RMSNorm jobs over rows
struct NormJob { u32 in, out; u64 w; };   // w: weight byte offset (0: none)
struct NormP { u32 njob, dim, row0, stride; float eps; u32 wmode, round, pad; NormJob job[3]; };  // wmode 0 bf16, 1 f32

// loop controllers
struct CtrlP {
    u32 dest, msg, hid, out;   // arena offsets (row stride = stride)
    u64 down, gain, forget;    // bf16 weights: down (64, 2W), gain / forget (W, 64)
    u32 stride, W;
};

// short convolution (static: w [C][4]; dynamic: static_w [4][C] + per-token dyn [T][heads][4])
#define CONV_IN_ROW 0u
#define CONV_IN_MOESUM 1u
struct ConvJob {
    u32 x_off, x_stride, y_off, y_stride;
    u32 C, ring_off, dynamic, dyn_off, dyn_stride, heads;
    u64 w;
    float scale;
    u32 in_mode;               // CONV_IN_MOESUM: x[t] = bf16(sum_j d[t*k + j]), x_off = d offset, x_stride = per-pair stride
    u32 res_mode;              // 0 none, 1 out = bf16(a + y), 2 out = bf16(p + a + y)
    u32 res_a, res_p, res_out;
    u32 k;                     // experts per token (moe sum)
    u32 pad;
};
// store_only: just write rows t >= wmin into the ring (no output); used after the conv when a pass has more rows
// than R - 4, where a fused store would overwrite slots that earlier rows still read
struct ConvP { u32 njob, T, pos0, R, wmin, stride, store_only, pad; ConvJob job[2]; };

// q/k/v/rel post-processing and KV write
struct QkP {
    u32 T, pos0, global_, pad0;
    u32 q_in, r_in, k_in, v_in, stride_in, kv_stride_in;   // q_in/r_in rows: stride_in; k_in/v_in rows: kv_stride_in
    u32 q_out, r_out;           // (T, H*D), (T, H*DR)
    u32 kc_off, vc_off;         // KV cache (ushort) element offsets for this visit; layout [pos][KVH][D]
    u64 q_scale, rel_scale;     // bf16 [H][D], [H][DR]
    float qk_thr, rel_thr, alpha, n_floor;
};

struct AttnP {
    u32 T, pos0, local, window;
    u32 q_off, r_off, sink_off, sink_stride, gate_off, gate_stride, o_off;
    u32 kc_off, vc_off, extent;
    u64 rel_proj;               // bf16 [DR][extent]
};

// router + top-k + expert lists
struct RouteP {
    u32 T, E, k, logit_off, gam_out;   // gam_out: arena offset of (T, k) gates
    u32 tile13, tile2;                 // tokens per work item (gemm: 32, qmv: 18)
    u32 rb13, rb2;                     // threadgroups along rows per work item (indirect x)
    u32 pad;
    u64 bias;                          // f32 router bias
    float route_scale;
};
// int buffer layout for MoE: ids [T*k] at I_IDS, counts/offsets/lists, work lists, indirect args
#define I_IDS 0
#define I_CNT 4096
#define I_OFF 4224
#define I_LIST 4352
#define I_WORK13 8448
#define I_WORK2 12544
#define I_IND 16640           // two MTLDispatchThreadgroupsIndirectArguments (3 u32 each)
#define I_TOK 16656           // token ids for the embedding kernel
#define I_ARGMAX 18000        // argmax results per row
#define I_BAN 18100           // ban lists: per row [count, ids...] (BAN_STRIDE)
#define BAN_STRIDE 33
#define I_PART 20000          // argmax partials (pairs float bits, idx)
#define I_SLOT 39000          // expert pager: cache slot of each routed expert of the current visit (NEXP ints)
#define I_SIZE 40000

struct MoeP {
    u32 K, N, I, k;            // input dim, weight rows, intermediate (w13: N = 2I), experts per token
    u64 w, s, b;               // expert 0 offsets; expert e adds e * (per-expert strides)
    u64 w_es, s_es;            // per-expert byte strides of w and of s/b
    u32 x_off, x_stride;       // w13: mlp_in rows (token = pair / k); w2: a rows (pair)
    u32 y_off, y_stride;
    u32 gam_off, w13;          // w13: fused SwiGLU, writes a[pair][i]
    u32 tile, work_off;        // tokens per work item, int offset of the work list
    float gate_cap, up_cap;
    u32 paged, pad;            // paged: expert e lives in cache slot I[I_SLOT + e] (slot base address table at
                               // buffer 7); w, s, b are then offsets within the slot and the strides are unused
};
#ifdef __METAL_VERSION__
struct SlotPtr { device const uchar * p; };   // GPU address of one expert-cache slot
#endif

struct EmbP { u32 T, tok_off, out, stride, aud_off, aud_start, n_aud, W; u64 w, s, b, norm_w; float eps; u32 pad; };

struct ArgP { u32 rows, V, logit_off, logit_stride, nchunk, chunk; float softcap; u32 write_capped; };

// generic tiled GEMM: C[M][N] = A[M][K] . B[N][K]^T (+ epilogue). A from the arena (several gather modes).
#define AM_DENSE 0u
#define AM_MEL 2u      // conv1: input = mel [128][Tm] chunked into (nc, 128, chunk) with zero pad
#define AM_CONVOUT 3u  // conv_out gather: row (c, ts), k = ch*F + f from NHWC (nc, F, Ts, C)
#define AM_CONVT 5u    // 3x3 stride-2 pad-1 conv im2col over NHWC input, tap-major k = (kh*3 + kw)*Cin + c (Cin % 16 == 0;
                       // the weights are permuted from torch order at load to match)
#define GEMM_BM 64u    // gemm output tile: GEMM_BM rows x GEMM_BN columns, 4 simdgroups of 32 x 32
#define GEMM_BN 64u
#define BM_Q4 0u
#define BM_BF16 1u
#define BM_F32 2u
struct GemmP {
    u32 M, N, K, amode;
    u32 a_off, a_stride, c_off, c_stride;
    // conv geometry (AM_CONVT / AM_MEL / AM_CONVOUT)
    u32 nc, Hin, Win, Cin, Hout, Wout, Tm, chunk;
    // B (weights)
    u32 bmode, seg_rows;       // rows per B segment (q/k/v concatenation); 0 = one segment
    u64 b_off[3], s_off[3], z_off[3];  // Q4: s = scales, z = biases
    u32 bias_mode, gelu, round, res_mode;  // bias 0 none / 1 bf16 / 2 f32; res 1: + A[res_off + row*res_stride];
                                           // 2: + consts[res_off + (row % Win)*N] (positional table)
    u64 bias_off[3];
    u32 res_off, res_stride;
    u32 out_mode, n_valid_last;  // out_mode 1: conv_out rows (c, ts) with c == nc-1 and ts >= n_valid_last are dropped
    u32 wsplit;                // B weights from buffer 7 (biases still from buffer 1)
    u32 ksplit, kchunk, part_off;  // ksplit > 1: grid.z slices of kchunk K each write raw partial tiles at
                                   // part_off + z*M*N (row-major M x N); gemm_reduce sums them in z order + epilogue
};

// ---------------------------------------------------------------- audio front end
struct MelP { u32 n_samples, n_frames, pow_off, lm_off, mel_off, smp_off, pad[2]; };
struct LnP { u32 rows, dim, in_off, out_off, stride; float eps; u64 w, b; u32 wmode, pad; };  // wmode 0 bf16, 1 f32
#define TOWER_QB 4     // tower_attn query blocks per window (grid.x)
struct TAttP { u32 N, win, heads, hd, qkv_off, o_off; float scale; u32 pad; };
