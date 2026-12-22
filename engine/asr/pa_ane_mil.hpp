// Pure C++17 Core ML MLProgram (.mlpackage) emitter and CPU log-mel for Parakeet TDT 0.6B v2.
// Emits ANE-native 4D channels-first [1, C, 1, Tb] FastConformer + joint.enc graphs targeting
// macOS 14+ (CoreML7) and macOS 15+ (CoreML8 grouped LUT palettization).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <sys/stat.h>
#include <vector>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#endif

namespace pa_ane {

struct EncoderConfig {
    uint32_t F0 = 128;
    uint32_t C = 256;
    uint32_t D = 1024;
    uint32_t H = 8;
    uint32_t FF = 4096;
    uint32_t K = 9;
    uint32_t n_layers = 24;
    uint32_t HDd = 640;
};

enum class WeightMode {
    Fp16,
    Int8,
    Lut8,
    Lut6,
    Lut4,
    A8W8,
};

inline bool is_lut_mode(WeightMode m) {
    return m == WeightMode::Lut8 || m == WeightMode::Lut6 || m == WeightMode::Lut4;
}

// Bump whenever the emitted graph or weight encoding changes so stale compiled models are never reused.
constexpr const char * kAneCacheVersion = "v3";

// Static activation scales per encoder layer for WeightMode::A8W8, in graph emission order.
enum A8Slot : uint32_t {
    kA8Ff1In, kA8Ff1Mid, kA8Ff1Out,
    kA8AttIn, kA8Q, kA8K, kA8V, kA8AttOutIn, kA8AttOut,
    kA8ConvIn, kA8Glu, kA8ConvMid, kA8ConvOut,
    kA8Ff2In, kA8Ff2Mid, kA8Ff2Out,
    kA8Slots,
};

inline const char * weight_mode_name(WeightMode m) {
    switch (m) {
        case WeightMode::Fp16: return "fp16";
        case WeightMode::Int8: return "int8";
        case WeightMode::Lut8: return "lut8";
        case WeightMode::Lut6: return "lut6";
        case WeightMode::Lut4: return "lut4";
        case WeightMode::A8W8: return "a8w8";
    }
    return "fp16";
}

inline uint32_t sub_len(uint32_t t) { return (t + 2 - 3) / 2 + 1; }

// IEEE-754 float32 <-> float16 bit conversion (portable across x86_64 and arm64).
inline uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t shift = (uint32_t) (1 - exp);
        const uint32_t full = mant | 0x800000u;
        const uint32_t sticky = (full & ((1u << shift) - 1u)) != 0 ? 1u : 0u;
        mant = (full >> shift) | sticky;
        if ((mant & 0x1000u) && ((mant & 0x2FFFu) != 0)) mant += 0x2000u;
        return (uint16_t) (sign | (mant >> 13));
    }
    if (exp >= 31) {
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) (sign | 0x7E00u);
        return (uint16_t) (sign | 0x7C00u);
    }
    if ((mant & 0x1000u) && ((mant & 0x2FFFu) != 0)) {
        mant += 0x2000u;
        if (mant & 0x800000u) {
            mant = 0;
            ++exp;
            if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
        }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            u = sign | ((uint32_t) (e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.f;
    memcpy(&f, &u, 4);
    return f;
}

// Minimal proto3 wire writer matching CoreML.Specification.{Model, MILSpec}.
struct PbBuf {
    std::vector<uint8_t> b;
    void varint(uint64_t v) {
        while (v >= 0x80u) { b.push_back((uint8_t) ((v & 0x7Fu) | 0x80u)); v >>= 7; }
        b.push_back((uint8_t) v);
    }
    void tag(uint32_t field, uint32_t wire) { varint(((uint64_t) field << 3) | wire); }
    void f_u64(uint32_t field, uint64_t v) { if (v) { tag(field, 0); varint(v); } }
    void f_i32(uint32_t field, int32_t v) { if (v) { tag(field, 0); varint((uint64_t) (int64_t) v); } }
    void f_i64(uint32_t field, int64_t v) { if (v) { tag(field, 0); varint((uint64_t) v); } }
    void f_str(uint32_t field, const std::string & s) {
        if (s.empty()) return;
        tag(field, 2);
        varint(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void f_bytes(uint32_t field, const void * p, size_t n) {
        if (!n) return;
        tag(field, 2);
        varint(n);
        const uint8_t * u = (const uint8_t *) p;
        b.insert(b.end(), u, u + n);
    }
    void f_msg(uint32_t field, const PbBuf & m) {
        tag(field, 2);
        varint(m.b.size());
        b.insert(b.end(), m.b.begin(), m.b.end());
    }
    void f_packed_i32(uint32_t field, const std::vector<int32_t> & vs) {
        if (vs.empty()) return;
        PbBuf p;
        for (int32_t v : vs) p.varint((uint64_t) (int64_t) v);
        f_msg(field, p);
    }
    void f_packed_i64(uint32_t field, const std::vector<int64_t> & vs) {
        if (vs.empty()) return;
        PbBuf p;
        for (int64_t v : vs) p.varint((uint64_t) v);
        f_msg(field, p);
    }
    void f_packed_bool(uint32_t field, const std::vector<bool> & vs) {
        if (vs.empty()) return;
        PbBuf p;
        for (bool v : vs) p.b.push_back(v ? 1u : 0u);
        f_msg(field, p);
    }
};

// MILBlob v2 weight storage writer (64-byte header + 64-byte aligned metadata/data pairs).
class MilBlobWriter {
public:
    static constexpr uint32_t kBlobFloat16 = 1;
    static constexpr uint32_t kBlobUInt8 = 3;
    static constexpr uint32_t kBlobInt8 = 4;
    static constexpr uint32_t kBlobUInt4 = 11;
    static constexpr uint32_t kBlobUInt6 = 13;

    bool open(const std::string & path) {
        fp_ = fopen(path.c_str(), "wb");
        if (!fp_) return false;
        count_ = 0;
        pos_ = 64;
        uint8_t hdr[64] = {};
        const uint32_t ver = 2;
        memcpy(hdr + 4, &ver, 4);
        return fwrite(hdr, 1, 64, fp_) == 64;
    }

    uint64_t write_blob(uint32_t blob_dtype, const void * data, size_t nbytes, uint64_t padding_bits = 0) {
        if (!fp_) return 0;
        const size_t pad_before = (64 - (pos_ % 64)) % 64;
        if (pad_before) {
            uint8_t z[64] = {};
            if (fwrite(z, 1, pad_before, fp_) != pad_before) return 0;
            pos_ += pad_before;
        }
        const uint64_t meta_off = pos_;
        const uint64_t data_off = meta_off + 64;
        uint8_t meta[64] = {};
        const uint32_t sentinel = 0xDEADBEEFu;
        const uint64_t sz = (uint64_t) nbytes;
        memcpy(meta + 0, &sentinel, 4);
        memcpy(meta + 4, &blob_dtype, 4);
        memcpy(meta + 8, &sz, 8);
        memcpy(meta + 16, &data_off, 8);
        if (padding_bits) memcpy(meta + 24, &padding_bits, 8);
        if (fwrite(meta, 1, 64, fp_) != 64) return 0;
        if (nbytes && fwrite(data, 1, nbytes, fp_) != nbytes) return 0;
        pos_ += 64 + nbytes;
        ++count_;
        return meta_off;
    }

    bool close() {
        if (!fp_) return true;
        bool ok = fseek(fp_, 0, SEEK_SET) == 0;
        if (ok) {
            uint32_t hdr[2] = { count_, 2u };
            ok = fwrite(hdr, 4, 2, fp_) == 2;
        }
        ok = (fflush(fp_) == 0) && ok;
        if (fclose(fp_) != 0) ok = false;
        fp_ = nullptr;
        return ok;
    }

    ~MilBlobWriter() { if (fp_) fclose(fp_); }

private:
    FILE * fp_ = nullptr;
    uint32_t count_ = 0;
    uint64_t pos_ = 0;
};

// Symmetric per-row int8 quantization (zero_point = 0) for CoreML constexpr_affine_dequantize.
inline void quantize_rows_int8(const uint16_t * src_f16, size_t rows, size_t cols,
                               std::vector<int8_t> & out_q, std::vector<uint16_t> & out_scale) {
    out_q.resize(rows * cols);
    out_scale.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t * row = src_f16 + r * cols;
        float mx = 0.f;
        for (size_t c = 0; c < cols; ++c) mx = std::max(mx, fabsf(f16_to_f32(row[c])));
        const float sc_raw = mx > 0.f ? mx / 127.f : 1.f;
        const uint16_t sc_h = f32_to_f16(sc_raw);
        float sc_f = f16_to_f32(sc_h);
        if (sc_f <= 0.f) {
            out_scale[r] = f32_to_f16(1.f);
            memset(out_q.data() + r * cols, 0, cols);
            continue;
        }
        out_scale[r] = sc_h;
        const float inv = 1.f / sc_f;
        int8_t * dst = out_q.data() + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            const int q = (int) lrintf(f16_to_f32(row[c]) * inv);
            dst[c] = (int8_t) std::max(-127, std::min(127, q));
        }
    }
}

// Pack unsigned nbits (4 or 6) indices LSB-first into bytes matching MILBlob PackSubByteVec.
inline void pack_subbyte_indices(const uint8_t * idx, size_t n, uint32_t nbits, std::vector<uint8_t> & out) {
    const size_t nbytes = (n * nbits + 7) / 8;
    out.assign(nbytes, 0u);
    if (nbits == 4u) {
        const size_t pairs = n / 2;
        for (size_t i = 0; i < pairs; ++i) {
            out[i] = (uint8_t) ((idx[2 * i] & 0x0Fu) | ((idx[2 * i + 1] & 0x0Fu) << 4));
        }
        if (n & 1u) out[pairs] = (uint8_t) (idx[n - 1] & 0x0Fu);
        return;
    }
    if (nbits == 6u) {
        const size_t quads = n / 4;
        for (size_t i = 0; i < quads; ++i) {
            const uint32_t a = idx[4 * i] & 0x3Fu;
            const uint32_t b = idx[4 * i + 1] & 0x3Fu;
            const uint32_t c = idx[4 * i + 2] & 0x3Fu;
            const uint32_t d = idx[4 * i + 3] & 0x3Fu;
            out[3 * i + 0] = (uint8_t) (a | ((b & 0x03u) << 6));
            out[3 * i + 1] = (uint8_t) ((b >> 2) | ((c & 0x0Fu) << 4));
            out[3 * i + 2] = (uint8_t) ((c >> 4) | (d << 2));
        }
        for (size_t i = quads * 4; i < n; ++i) {
            const size_t bit = i * 6;
            const size_t bi = bit / 8, bo = bit % 8;
            const uint8_t v = (uint8_t) (idx[i] & 0x3Fu);
            out[bi] |= (uint8_t) (v << bo);
            if (bo > 2) out[bi + 1] |= (uint8_t) (v >> (8 - bo));
        }
        return;
    }
    if (nbits == 8u) {
        out.assign(idx, idx + n);
        return;
    }
    const uint8_t mask = (uint8_t) ((1u << nbits) - 1u);
    for (size_t i = 0; i < n; ++i) {
        const size_t bit = i * nbits;
        const size_t bi = bit / 8, bo = bit % 8;
        const uint8_t v = (uint8_t) (idx[i] & mask);
        out[bi] |= (uint8_t) (v << bo);
        if (bo + nbits > 8) out[bi + 1] |= (uint8_t) (v >> (8 - bo));
    }
}

// Optimal 1-D k-means: partitions M sorted weighted cells into K contiguous clusters by divide-and-conquer DP.
struct Kmeans1D {
    std::vector<double> C, S, Q, prev, cur;  // prefix count / sum / sum of squares, DP rows
    std::vector<uint16_t> cut;               // cut[k * (M + 1) + j]: start cell of cluster k ending at j
    size_t M = 0;

    double cost(size_t i, size_t j) const {
        const double c = C[j] - C[i], s = S[j] - S[i];
        return std::max(0.0, (Q[j] - Q[i]) - s * s / c);
    }
    void solve(size_t k, size_t lo, size_t hi, size_t opt_lo, size_t opt_hi) {
        if (lo > hi) return;
        const size_t mid = lo + (hi - lo) / 2;
        double best = INFINITY;
        size_t arg = opt_lo;
        for (size_t i = opt_lo; i <= std::min(opt_hi, mid - 1); ++i) {
            const double v = prev[i] + cost(i, mid);
            if (v < best) { best = v; arg = i; }
        }
        cur[mid] = best;
        cut[k * (M + 1) + mid] = (uint16_t) arg;
        if (mid > lo) solve(k, lo, mid - 1, opt_lo, arg);
        solve(k, mid + 1, hi, arg, opt_hi);
    }
    // Returns K + 1 ascending cell boundaries; requires M > K >= 1 and M <= 65535.
    std::vector<size_t> run(size_t K) {
        prev.assign(M + 1, INFINITY);
        cur.assign(M + 1, INFINITY);
        cut.assign(K * (M + 1), 0u);
        for (size_t j = 1; j <= M; ++j) prev[j] = cost(0, j);
        for (size_t k = 1; k < K; ++k) {
            std::fill(cur.begin(), cur.end(), INFINITY);
            solve(k, k + 1, M, k, M - 1);
            std::swap(prev, cur);
        }
        std::vector<size_t> b(K + 1, 0);
        b[K] = M;
        for (size_t k = K; k-- > 1;) b[k] = cut[k * (M + 1) + b[k + 1]];
        return b;
    }
};

// Palettize FP16 weights to 2^nbits centroids per group of `group_rows` output rows (>= rows => per tensor).
// Groups with at most 2^nbits distinct values are lossless; the rest get the minimum-MSE palette.
inline void palettize_lut_f16(const uint16_t * src_f16, size_t rows, size_t cols, uint32_t nbits,
                              size_t group_rows, std::vector<uint8_t> & out_packed,
                              std::vector<uint16_t> & out_lut, size_t & out_ngroups) {
    const size_t K = (size_t) 1 << nbits;
    constexpr size_t kMaxCells = 1024;
    size_t gr = (group_rows == 0 || group_rows >= rows) ? rows : group_rows;
    while (gr > 1 && (rows % gr) != 0) --gr;
    const size_t ngroups = rows / gr;
    out_ngroups = ngroups;
    out_lut.assign(ngroups * K, 0u);
    std::vector<uint8_t> raw_idx(rows * cols);

    auto run_groups = [&](size_t g0, size_t g1) {
        struct Bin { float val; uint32_t cnt; uint16_t bits; uint16_t cell; };
        std::vector<uint32_t> hist(65536, 0u);  // cleared sparsely through `bins`
        std::vector<uint8_t> lut_map(65536, 0u);
        std::vector<uint16_t> touched;
        std::vector<Bin> bins;
        Kmeans1D km;
        for (size_t g = g0; g < g1; ++g) {
            const uint16_t * gsrc = src_f16 + g * gr * cols;
            const size_t n = gr * cols;
            touched.clear();
            for (size_t i = 0; i < n; ++i)
                if (hist[gsrc[i]]++ == 0) touched.push_back(gsrc[i]);
            bins.clear();
            for (uint16_t h : touched) {
                bins.push_back({ f16_to_f32(h), hist[h], h, 0u });
                hist[h] = 0;
            }
            std::sort(bins.begin(), bins.end(), [](const Bin & a, const Bin & b) { return a.val < b.val; });
            const size_t U = bins.size();
            uint16_t * glut = out_lut.data() + g * K;
            if (U <= K) {
                for (size_t k = 0; k < K; ++k) glut[k] = bins[std::min(k, U - 1)].bits;
                for (size_t k = 0; k < U; ++k) lut_map[bins[k].bits] = (uint8_t) k;
            } else {
                // One cell per distinct value, or equal-width cells when a float source has more than kMaxCells.
                const double lo = bins.front().val, width = ((double) bins.back().val - lo) / (double) kMaxCells;
                km.C.assign(1, 0.0);
                km.S.assign(1, 0.0);
                km.Q.assign(1, 0.0);
                size_t last_key = SIZE_MAX;
                for (size_t i = 0; i < U; ++i) {
                    const double v = bins[i].val, c = bins[i].cnt;
                    const size_t key = U <= kMaxCells ? i : std::min(kMaxCells - 1, (size_t) ((v - lo) / width));
                    if (key != last_key) {
                        km.C.push_back(km.C.back());
                        km.S.push_back(km.S.back());
                        km.Q.push_back(km.Q.back());
                        last_key = key;
                    }
                    km.C.back() += c;
                    km.S.back() += c * v;
                    km.Q.back() += c * v * v;
                    bins[i].cell = (uint16_t) (km.C.size() - 2);
                }
                km.M = km.C.size() - 1;
                std::vector<size_t> bounds;
                if (km.M > K) {
                    bounds = km.run(K);
                } else {
                    for (size_t k = 0; k <= km.M; ++k) bounds.push_back(k);
                }
                const size_t used = bounds.size() - 1;
                for (size_t k = 0; k < K; ++k) {
                    const size_t c = std::min(k, used - 1);
                    glut[k] = f32_to_f16((float) ((km.S[bounds[c + 1]] - km.S[bounds[c]]) /
                                                  (km.C[bounds[c + 1]] - km.C[bounds[c]])));
                }
                // Index by cluster membership, never by distance scan: equal centroids stay harmless.
                size_t k = 0;
                for (const Bin & b : bins) {
                    while (b.cell >= bounds[k + 1]) ++k;
                    lut_map[b.bits] = (uint8_t) k;
                }
            }
            uint8_t * gdst = raw_idx.data() + g * gr * cols;
            for (size_t i = 0; i < n; ++i) gdst[i] = lut_map[gsrc[i]];
        }
    };
#ifdef __APPLE__
    if (ngroups >= 4 && rows * cols >= 65536) {
        const size_t nworkers = std::min<size_t>(8, ngroups);
        const size_t gchunk = (ngroups + nworkers - 1) / nworkers;
        struct GroupCtx { decltype(run_groups) * fn; size_t gchunk; size_t ngroups; };
        GroupCtx ctx{ &run_groups, gchunk, ngroups };
        dispatch_apply_f(nworkers, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), &ctx, [](void * p, size_t wi) {
            const auto * c = (const GroupCtx *) p;
            const size_t g0 = wi * c->gchunk;
            const size_t g1 = std::min(c->ngroups, g0 + c->gchunk);
            if (g0 < g1) (*c->fn)(g0, g1);
        });
    } else {
        run_groups(0, ngroups);
    }
#else
    run_groups(0, ngroups);
#endif
    pack_subbyte_indices(raw_idx.data(), raw_idx.size(), nbits, out_packed);
}

namespace mil_dt {
constexpr int32_t BOOL = 1;
constexpr int32_t STRING = 2;
constexpr int32_t FLOAT16 = 10;
constexpr int32_t INT8 = 21;
constexpr int32_t INT32 = 23;
constexpr int32_t UINT8 = 31;
constexpr int32_t UINT32 = 33;
constexpr int32_t UINT4 = 35;
constexpr int32_t UINT6 = 38;
constexpr int32_t ARRAY_FLOAT16 = 65552;
}

class MilBuilder {
public:
    explicit MilBuilder(MilBlobWriter & blobs) : blobs_(blobs) {}

    std::string next_name(const char * pfx) { return std::string(pfx) + "_" + std::to_string(id_++); }

    static PbBuf value_type(int32_t dt, const std::vector<int64_t> & dims) {
        PbBuf tt;
        tt.f_i32(1, dt);
        tt.f_i64(2, (int64_t) dims.size());
        for (int64_t d : dims) {
            PbBuf cd, dim;
            cd.f_u64(1, (uint64_t) d);
            dim.f_msg(1, cd);
            tt.f_msg(3, dim);
        }
        PbBuf vt;
        vt.f_msg(1, tt);
        return vt;
    }

    static PbBuf named_type(const std::string & name, int32_t dt, const std::vector<int64_t> & dims) {
        PbBuf nv;
        nv.f_str(1, name);
        nv.f_msg(2, value_type(dt, dims));
        return nv;
    }

    static PbBuf val_str(const std::string & s) {
        PbBuf rs, tv, iv, v;
        rs.f_str(1, s);
        tv.f_msg(4, rs);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::STRING, {}));
        v.f_msg(3, iv);
        return v;
    }

    static PbBuf val_i32_scalar(int32_t x) {
        PbBuf ri, tv, iv, v;
        ri.f_packed_i32(1, { x });
        tv.f_msg(2, ri);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::INT32, {}));
        v.f_msg(3, iv);
        return v;
    }

    static PbBuf val_i32_vec(const std::vector<int32_t> & xs) {
        PbBuf ri, tv, iv, v;
        ri.f_packed_i32(1, xs);
        tv.f_msg(2, ri);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::INT32, { (int64_t) xs.size() }));
        v.f_msg(3, iv);
        return v;
    }

    // MILProto stores UINT32 immediate tensors in TensorValue.bytes (little-endian raw bytes).
    static PbBuf val_u32_vec(const std::vector<uint32_t> & xs) {
        PbBuf rb, tv, iv, v;
        rb.f_bytes(1, xs.data(), xs.size() * sizeof(uint32_t));
        tv.f_msg(7, rb);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::UINT32, { (int64_t) xs.size() }));
        v.f_msg(3, iv);
        return v;
    }

    static PbBuf val_bool_scalar(bool x) {
        PbBuf rb, tv, iv, v;
        rb.f_packed_bool(1, { x });
        tv.f_msg(3, rb);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::BOOL, {}));
        v.f_msg(3, iv);
        return v;
    }

    static PbBuf val_bool_vec(const std::vector<bool> & xs) {
        PbBuf rb, tv, iv, v;
        rb.f_packed_bool(1, xs);
        tv.f_msg(3, rb);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::BOOL, { (int64_t) xs.size() }));
        v.f_msg(3, iv);
        return v;
    }

    static PbBuf val_f16_scalar(float f) {
        const uint16_t h = f32_to_f16(f);
        PbBuf rb, tv, iv, v;
        rb.f_bytes(1, &h, 2);
        tv.f_msg(7, rb);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::FLOAT16, {}));
        v.f_msg(3, iv);
        return v;
    }

    static PbBuf val_i8_scalar(int8_t x) {
        PbBuf rb, tv, iv, v;
        rb.f_bytes(1, &x, 1);
        tv.f_msg(7, rb);
        iv.f_msg(1, tv);
        v.f_msg(2, value_type(mil_dt::INT8, {}));
        v.f_msg(3, iv);
        return v;
    }

    static PbBuf val_blob(int32_t dt, const std::vector<int64_t> & dims, uint64_t offset) {
        PbBuf bf, v;
        bf.f_str(1, "@model_path/weights/weight.bin");
        bf.f_u64(2, offset);
        v.f_msg(2, value_type(dt, dims));
        v.f_msg(5, bf);
        return v;
    }

    static void add_attr(PbBuf & op, const std::string & k, const PbBuf & val) {
        PbBuf e;
        e.f_str(1, k);
        e.f_msg(2, val);
        op.f_msg(5, e);
    }

    static void add_in(PbBuf & op, const std::string & k, const std::string & var_name) {
        PbBuf bind, arg, e;
        bind.f_str(1, var_name);
        arg.f_msg(1, bind);
        e.f_str(1, k);
        e.f_msg(2, arg);
        op.f_msg(2, e);
    }

    // CoreML8 constexpr ops bind constant Value parameters via Argument.Binding.value (field 2).
    static void add_in_val(PbBuf & op, const std::string & k, const PbBuf & val) {
        PbBuf bind, arg, e;
        bind.f_msg(2, val);
        arg.f_msg(1, bind);
        e.f_str(1, k);
        e.f_msg(2, arg);
        op.f_msg(2, e);
    }

    void emit_op(const std::string & type, const std::vector<std::pair<std::string, std::string>> & ins,
                 const std::vector<std::tuple<std::string, int32_t, std::vector<int64_t>>> & outs,
                 const std::string & op_name,
                 const std::vector<std::pair<std::string, PbBuf>> & extra_attrs = {},
                 const std::vector<std::pair<std::string, PbBuf>> & val_ins = {}) {
        PbBuf op;
        op.f_str(1, type);
        for (const auto & kv : ins) add_in(op, kv.first, kv.second);
        for (const auto & kv : val_ins) add_in_val(op, kv.first, kv.second);
        for (const auto & o : outs) op.f_msg(3, named_type(std::get<0>(o), std::get<1>(o), std::get<2>(o)));
        add_attr(op, "name", val_str(op_name));
        for (const auto & kv : extra_attrs) add_attr(op, kv.first, kv.second);
        ops_.push_back(std::move(op));
    }

    std::string c_str(const std::string & s) {
        auto it = str_cache_.find(s);
        if (it != str_cache_.end()) return it->second;
        const std::string nm = next_name("cs");
        emit_op("const", {}, { { nm, mil_dt::STRING, {} } }, nm, { { "val", val_str(s) } });
        return str_cache_[s] = nm;
    }

    std::string c_i32(int32_t x) {
        auto it = i32_cache_.find(x);
        if (it != i32_cache_.end()) return it->second;
        const std::string nm = next_name("ci");
        emit_op("const", {}, { { nm, mil_dt::INT32, {} } }, nm, { { "val", val_i32_scalar(x) } });
        return i32_cache_[x] = nm;
    }

    std::string c_i32v(const std::vector<int32_t> & xs) {
        auto it = i32v_cache_.find(xs);
        if (it != i32v_cache_.end()) return it->second;
        const std::string nm = next_name("civ");
        emit_op("const", {}, { { nm, mil_dt::INT32, { (int64_t) xs.size() } } }, nm, { { "val", val_i32_vec(xs) } });
        return i32v_cache_[xs] = nm;
    }

    std::string c_bool(bool x) {
        const int k = x ? 1 : 0;
        if (!bool_cache_[k].empty()) return bool_cache_[k];
        const std::string nm = next_name("cb");
        emit_op("const", {}, { { nm, mil_dt::BOOL, {} } }, nm, { { "val", val_bool_scalar(x) } });
        return bool_cache_[k] = nm;
    }

    std::string c_boolv(const std::vector<bool> & xs) {
        const std::string nm = next_name("cbv");
        emit_op("const", {}, { { nm, mil_dt::BOOL, { (int64_t) xs.size() } } }, nm, { { "val", val_bool_vec(xs) } });
        return nm;
    }

    std::string c_f16(float f) {
        const uint16_t h = f32_to_f16(f);
        auto it = f16_cache_.find(h);
        if (it != f16_cache_.end()) return it->second;
        const std::string nm = next_name("cf");
        emit_op("const", {}, { { nm, mil_dt::FLOAT16, {} } }, nm, { { "val", val_f16_scalar(f) } });
        return f16_cache_[h] = nm;
    }

    std::string c_i8(int8_t x) {
        auto it = i8_cache_.find(x);
        if (it != i8_cache_.end()) return it->second;
        const std::string nm = next_name("cz");
        emit_op("const", {}, { { nm, mil_dt::INT8, {} } }, nm, { { "val", val_i8_scalar(x) } });
        return i8_cache_[x] = nm;
    }

    std::string c_blob_f16(const uint16_t * data, const std::vector<int64_t> & dims) {
        size_t n = 1;
        for (int64_t d : dims) n *= (size_t) d;
        const uint64_t off = blobs_.write_blob(MilBlobWriter::kBlobFloat16, data, n * 2);
        if (!off) ok_ = false;
        const std::string nm = next_name("w");
        emit_op("const", {}, { { nm, mil_dt::FLOAT16, dims } }, nm, { { "val", val_blob(mil_dt::FLOAT16, dims, off) } });
        return nm;
    }

    // Emit a 4D [rows, cols, 1, 1] 1x1 conv weight in FP16, INT8 affine, or 4/6/8-bit LUT palettized form.
    std::string c_weight_1x1(const uint16_t * data, int64_t rows, int64_t cols, WeightMode mode,
                             uint32_t lut_group, bool use_ios18) {
        const std::vector<int64_t> wshape = { rows, cols, 1, 1 };
        if (mode == WeightMode::Fp16) return c_blob_f16(data, wshape);
        if (mode == WeightMode::Int8 || mode == WeightMode::A8W8) {
            std::vector<int8_t> q;
            std::vector<uint16_t> sc;
            quantize_rows_int8(data, (size_t) rows, (size_t) cols, q, sc);
            const uint64_t qoff = blobs_.write_blob(MilBlobWriter::kBlobInt8, q.data(), q.size());
            const uint64_t soff = blobs_.write_blob(MilBlobWriter::kBlobFloat16, sc.data(), sc.size() * 2);
            if (!qoff || !soff) ok_ = false;
            const std::string nm = next_name("wq");
            emit_op("constexpr_affine_dequantize", {}, { { nm, mil_dt::FLOAT16, wshape } }, nm,
                    { { "axis", val_i32_scalar(0) },
                      { "quantized_data", val_blob(mil_dt::INT8, wshape, qoff) },
                      { "scale", val_blob(mil_dt::FLOAT16, { rows }, soff) },
                      { "zero_point", val_i8_scalar(0) } });
            return nm;
        }
        const uint32_t nbits = (mode == WeightMode::Lut4) ? 4u : (mode == WeightMode::Lut6) ? 6u : 8u;
        const uint32_t K = 1u << nbits;
        const size_t group_rows = (use_ios18 && lut_group > 0) ? (size_t) lut_group : (size_t) rows;
        std::vector<uint8_t> packed;
        std::vector<uint16_t> lut;
        size_t ngroups = 1;
        palettize_lut_f16(data, (size_t) rows, (size_t) cols, nbits, group_rows, packed, lut, ngroups);
        const std::string nm = next_name("wl");
        if (use_ios18) {
            const uint32_t bdt = (nbits == 4u) ? MilBlobWriter::kBlobUInt4
                               : (nbits == 6u) ? MilBlobWriter::kBlobUInt6 : MilBlobWriter::kBlobUInt8;
            const int32_t mdt = (nbits == 4u) ? mil_dt::UINT4 : (nbits == 6u) ? mil_dt::UINT6 : mil_dt::UINT8;
            const uint64_t rem = ((uint64_t) rows * (uint64_t) cols * nbits) % 8u;
            const uint64_t pad_bits = rem ? (8u - rem) : 0u;
            const uint64_t ioff = blobs_.write_blob(bdt, packed.data(), packed.size(), pad_bits);
            const uint64_t loff = blobs_.write_blob(MilBlobWriter::kBlobFloat16, lut.data(), lut.size() * 2);
            if (!ioff || !loff) ok_ = false;
            emit_op("constexpr_lut_to_dense", {}, { { nm, mil_dt::FLOAT16, wshape } }, nm, {},
                    { { "indices", val_blob(mdt, wshape, ioff) },
                      { "lut", val_blob(mil_dt::FLOAT16, { (int64_t) ngroups, 1, 1, 1, (int64_t) K, 1 }, loff) } });
        } else {
            const uint64_t ioff = blobs_.write_blob(MilBlobWriter::kBlobUInt8, packed.data(), packed.size());
            const uint64_t loff = blobs_.write_blob(MilBlobWriter::kBlobFloat16, lut.data(), lut.size() * 2);
            if (!ioff || !loff) ok_ = false;
            emit_op("constexpr_lut_to_dense", {}, { { nm, mil_dt::FLOAT16, wshape } }, nm,
                    { { "indices", val_blob(mil_dt::UINT8, { (int64_t) packed.size() }, ioff) },
                      { "lut", val_blob(mil_dt::FLOAT16, { (int64_t) K }, loff) },
                      { "shape", val_u32_vec({ (uint32_t) rows, (uint32_t) cols, 1u, 1u }) } });
        }
        return nm;
    }

    std::string op_conv2d(const std::string & x, const std::string & w, const std::string & b,
                          int32_t sh, int32_t sw, int32_t pt, int32_t pb, int32_t pl, int32_t pr,
                          int32_t groups, const std::vector<int64_t> & out_shape,
                          const char * out_name = nullptr) {
        const std::string nm = out_name ? std::string(out_name) : next_name("conv");
        const bool has_pad = (pt | pb | pl | pr) != 0;
        const std::string ptype = has_pad ? c_str("custom") : c_str("valid");
        std::vector<std::pair<std::string, std::string>> ins = { { "x", x }, { "weight", w } };
        if (!b.empty()) ins.push_back({ "bias", b });
        ins.push_back({ "strides", c_i32v({ sh, sw }) });
        ins.push_back({ "pad_type", ptype });
        ins.push_back({ "pad", c_i32v({ pt, pb, pl, pr }) });
        ins.push_back({ "dilations", c_i32v({ 1, 1 }) });
        ins.push_back({ "groups", c_i32(groups) });
        emit_op("conv", ins, { { nm, mil_dt::FLOAT16, out_shape } }, nm);
        return nm;
    }

    std::string op_conv1x1(const std::string & x, const std::string & w, const std::string & b,
                           const std::vector<int64_t> & out_shape, const char * out_name = nullptr) {
        return op_conv2d(x, w, b, 1, 1, 0, 0, 0, 0, 1, out_shape, out_name);
    }

    std::string op_unary(const char * type, const std::string & x, const std::vector<int64_t> & shape) {
        const std::string nm = next_name(type);
        emit_op(type, { { "x", x } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_binary(const char * type, const std::string & x, const std::string & y,
                          const std::vector<int64_t> & shape, const char * out_name = nullptr) {
        const std::string nm = out_name ? std::string(out_name) : next_name(type);
        emit_op(type, { { "x", x }, { "y", y } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    // int8 quantize -> dequantize pair with one scalar scale. The ANE compiler fuses dequantize -> conv ->
    // (activation) -> quantize into its int8 x int8 datapath (M4 / A17 Pro and newer).
    std::string op_qdq(const std::string & x, float scale, const std::vector<int64_t> & shape) {
        const std::string sc = c_f16(scale), zp = c_i8(0), q = next_name("q"), dq = next_name("dq");
        emit_op("quantize", { { "input", x }, { "scale", sc }, { "zero_point", zp }, { "output_dtype", c_str("int8") } },
                { { q, mil_dt::INT8, shape } }, q);
        emit_op("dequantize", { { "input", q }, { "scale", sc }, { "zero_point", zp } },
                { { dq, mil_dt::FLOAT16, shape } }, dq);
        return dq;
    }

    std::string op_reshape(const std::string & x, const std::vector<int64_t> & shape) {
        std::vector<int32_t> s32;
        s32.reserve(shape.size());
        for (int64_t d : shape) s32.push_back((int32_t) d);
        const std::string nm = next_name("rs");
        emit_op("reshape", { { "x", x }, { "shape", c_i32v(s32) } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_layer_norm(const std::string & x, int32_t axis, const std::string & g, const std::string & b,
                              const std::vector<int64_t> & shape) {
        const std::string nm = next_name("ln");
        emit_op("layer_norm",
                { { "x", x }, { "axes", c_i32v({ axis }) }, { "gamma", g }, { "beta", b }, { "epsilon", c_f16(1e-5f) } },
                { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_matmul(const std::string & x, const std::string & y, bool tx, bool ty,
                          const std::vector<int64_t> & shape) {
        const std::string nm = next_name("mm");
        emit_op("matmul",
                { { "x", x }, { "y", y }, { "transpose_x", c_bool(tx) }, { "transpose_y", c_bool(ty) } },
                { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_softmax(const std::string & x, const std::vector<int64_t> & shape) {
        const std::string nm = next_name("sm");
        emit_op("softmax", { { "x", x }, { "axis", c_i32(-1) } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_slice(const std::string & x, const std::vector<int32_t> & begin, const std::vector<int32_t> & end,
                         const std::vector<int64_t> & shape) {
        const std::string nm = next_name("sl");
        const size_t r = begin.size();
        const std::vector<int32_t> ones(r, 1);
        const std::vector<bool> falses(r, false);
        emit_op("slice_by_index",
                { { "x", x }, { "begin", c_i32v(begin) }, { "end", c_i32v(end) }, { "stride", c_i32v(ones) },
                  { "begin_mask", c_boolv(falses) }, { "end_mask", c_boolv(falses) }, { "squeeze_mask", c_boolv(falses) } },
                { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::vector<std::string> op_split(const std::string & x, int32_t num_splits, int32_t axis,
                                      const std::vector<int64_t> & part_shape) {
        const std::string nm = next_name("sp");
        std::vector<std::tuple<std::string, int32_t, std::vector<int64_t>>> outs;
        std::vector<std::string> names;
        outs.reserve((size_t) num_splits);
        names.reserve((size_t) num_splits);
        for (int32_t i = 0; i < num_splits; ++i) {
            std::string oi = nm + "_" + std::to_string(i);
            names.push_back(oi);
            outs.emplace_back(std::move(oi), mil_dt::FLOAT16, part_shape);
        }
        emit_op("split", { { "x", x }, { "num_splits", c_i32(num_splits) }, { "axis", c_i32(axis) } }, outs, nm);
        return names;
    }

    PbBuf finish(const std::vector<std::pair<std::string, std::vector<int64_t>>> & inputs,
                 const std::vector<std::pair<std::string, std::vector<int64_t>>> & outputs,
                 bool use_ios18) const {
        const std::string opset = use_ios18 ? "CoreML8" : "CoreML7";
        const int32_t spec_ver = use_ios18 ? 9 : 8;
        PbBuf desc;
        auto add_feat = [&](uint32_t field, const std::string & name, const std::vector<int64_t> & shape) {
            PbBuf aft, ft, fd;
            aft.f_packed_i64(1, shape);
            aft.f_i32(2, mil_dt::ARRAY_FLOAT16);
            ft.f_msg(5, aft);
            fd.f_str(1, name);
            fd.f_msg(3, ft);
            desc.f_msg(field, fd);
        };
        for (const auto & in : inputs) add_feat(1, in.first, in.second);
        for (const auto & out : outputs) add_feat(10, out.first, out.second);

        PbBuf blk;
        for (const auto & out : outputs) blk.f_str(2, out.first);
        for (const auto & op : ops_) blk.f_msg(3, op);

        PbBuf bse;
        bse.f_str(1, opset);
        bse.f_msg(2, blk);

        PbBuf fn;
        for (const auto & in : inputs) fn.f_msg(1, named_type(in.first, mil_dt::FLOAT16, in.second));
        fn.f_str(2, opset);
        fn.f_msg(3, bse);

        PbBuf fe;
        fe.f_str(1, "main");
        fe.f_msg(2, fn);

        PbBuf prog;
        prog.f_i64(1, 1);
        prog.f_msg(2, fe);

        PbBuf model;
        model.f_i32(1, spec_ver);
        model.f_msg(2, desc);
        model.f_msg(502, prog);
        return model;
    }

    bool ok() const { return ok_; }

private:
    MilBlobWriter & blobs_;
    uint32_t id_ = 0;
    bool ok_ = true;
    std::vector<PbBuf> ops_;
    std::map<std::string, std::string> str_cache_;
    std::map<int32_t, std::string> i32_cache_;
    std::map<std::vector<int32_t>, std::string> i32v_cache_;
    std::string bool_cache_[2];
    std::map<uint16_t, std::string> f16_cache_;
    std::map<int8_t, std::string> i8_cache_;
};

inline bool mkdir_p(const std::string & dir) {
    if (dir.empty()) return false;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) mkdir(cur.c_str(), 0755);
    }
    struct stat st;
    if (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    return mkdir(dir.c_str(), 0755) == 0;
}

// Transpose [C, 3_t, 3_f] subsampling kernels to [C, 3_f, 3_t] so time stays on the W axis.
inline void transpose_3x3_hw(const uint16_t * src, uint32_t count, std::vector<uint16_t> & dst) {
    dst.resize((size_t) count * 9);
    for (uint32_t c = 0; c < count; ++c) {
        const uint16_t * s = src + (size_t) c * 9;
        uint16_t * d = dst.data() + (size_t) c * 9;
        for (int dt = 0; dt < 3; ++dt)
            for (int df = 0; df < 3; ++df)
                d[df * 3 + dt] = s[dt * 3 + df];
    }
}

// Build an ANE-native 4D channels-first Core ML .mlpackage for one static encoder bucket Tb (Tmb = 8 * Tb).
// Inputs: mel [1,1,F0,Tmb], mask1 [1,1,1,T1], mask2 [1,1,1,T2], mask_enc [1,1,1,Tb], att_bias [1,1,1,Tb].
// Outputs: joint_enc [1,HDd,1,Tb] (and optional encoder_out [1,D,1,Tb] for CLI dumps).
inline bool build_parakeet_mlpackage(const std::string & pkg_dir, const uint16_t * wptr,
                                     const std::map<std::string, uint32_t> & woff,
                                     uint32_t Tb, WeightMode mode,
                                     bool include_encoder_out = true,
                                     uint32_t lut_group = 64,
                                     bool allow_ios18 = false,
                                     const EncoderConfig & cfg = EncoderConfig(),
                                     const std::atomic<bool> * cancel = nullptr,
                                     const float * a8_scales = nullptr) {
    auto cancelled = [&]() { return cancel && cancel->load(std::memory_order_relaxed); };
    if (cancelled()) return false;
    auto W = [&](const std::string & name) -> const uint16_t * {
        auto it = woff.find(name);
        return it == woff.end() ? nullptr : (wptr + it->second);
    };

    const uint32_t F0 = cfg.F0, F1 = F0 / 2, F2 = F1 / 2, F3 = F2 / 2;
    const uint32_t C = cfg.C, D = cfg.D, H = cfg.H, hd = D / H, FF = cfg.FF, K = cfg.K, HDd = cfg.HDd;
    const uint32_t Tmb = 8 * Tb, T1 = sub_len(Tmb), T2 = sub_len(T1), T3 = sub_len(T2);
    if (T3 != Tb || D % H != 0 || K % 2 != 1) return false;
    const uint32_t PT = 2 * Tb - 1;
    const bool a8 = mode == WeightMode::A8W8;
    if (a8 && !a8_scales) return false;
    const bool use_ios18 = is_lut_mode(mode) && allow_ios18 && lut_group > 0;
    // Separate Q / K / V convs when each needs its own palette or activation scale; otherwise one fused conv.
    const bool split_qkv = a8 || (is_lut_mode(mode) && !use_ios18);

    const std::string data_dir = pkg_dir + "/Data/com.apple.CoreML";
    const std::string wt_dir = data_dir + "/weights";
    if (!mkdir_p(wt_dir)) return false;

    MilBlobWriter blobs;
    if (!blobs.open(wt_dir + "/weight.bin")) return false;
    MilBuilder mb(blobs);

    // Precompute relative positional sinusoidal table [PT, D] matching pa.mm:1032-1040.
    std::vector<float> pos_emb((size_t) PT * D);
    for (uint32_t r = 0; r < PT; ++r) {
        const float pos = (float) ((int) Tb - 1 - (int) r);
        for (uint32_t i = 0; i < D / 2; ++i) {
            const float div = expf((float) (2 * i) * -(logf(10000.f) / (float) D));
            pos_emb[(size_t) r * D + 2 * i] = sinf(pos * div);
            pos_emb[(size_t) r * D + 2 * i + 1] = cosf(pos * div);
        }
    }
    // Split 1/sqrt(hd) symmetrically across Q and K/P (hd^(-1/4)) so both stay well-scaled in FP16.
    const float s_half = powf((float) hd, -0.25f);

    // Subsampling (encoder.pre_encode) with time on W so s3 [1,C,F3,Tb] flattens with zero transposes.
    const std::string pe = "encoder.pre_encode.";
    const uint16_t *w_c0 = W(pe + "conv.0.weight"), *b_c0 = W(pe + "conv.0.bias");
    const uint16_t *w_c2 = W(pe + "conv.2.weight"), *b_c2 = W(pe + "conv.2.bias");
    const uint16_t *w_c3 = W(pe + "conv.3.weight"), *b_c3 = W(pe + "conv.3.bias");
    const uint16_t *w_c5 = W(pe + "conv.5.weight"), *b_c5 = W(pe + "conv.5.bias");
    const uint16_t *w_c6 = W(pe + "conv.6.weight"), *b_c6 = W(pe + "conv.6.bias");
    const uint16_t *w_po = W(pe + "out.weight"), *b_po = W(pe + "out.bias");
    if (!w_c0 || !b_c0 || !w_c2 || !b_c2 || !w_c3 || !b_c3 || !w_c5 || !b_c5 || !w_c6 || !b_c6 || !w_po || !b_po)
        return false;

    std::vector<uint16_t> w3t;
    transpose_3x3_hw(w_c0, C, w3t);
    std::string s1 = mb.op_conv2d("mel", mb.c_blob_f16(w3t.data(), { C, 1, 3, 3 }), mb.c_blob_f16(b_c0, { C }),
                                  2, 2, 1, 1, 1, 1, 1, { 1, C, F1, T1 });
    s1 = mb.op_unary("relu", s1, { 1, C, F1, T1 });
    s1 = mb.op_binary("mul", s1, "mask1", { 1, C, F1, T1 });

    transpose_3x3_hw(w_c2, C, w3t);
    std::string s2 = mb.op_conv2d(s1, mb.c_blob_f16(w3t.data(), { C, 1, 3, 3 }), mb.c_blob_f16(b_c2, { C }),
                                  2, 2, 1, 1, 1, 1, (int32_t) C, { 1, C, F2, T2 });
    s2 = mb.op_conv1x1(s2, mb.c_blob_f16(w_c3, { C, C, 1, 1 }), mb.c_blob_f16(b_c3, { C }), { 1, C, F2, T2 });
    s2 = mb.op_unary("relu", s2, { 1, C, F2, T2 });
    s2 = mb.op_binary("mul", s2, "mask2", { 1, C, F2, T2 });

    transpose_3x3_hw(w_c5, C, w3t);
    std::string s3 = mb.op_conv2d(s2, mb.c_blob_f16(w3t.data(), { C, 1, 3, 3 }), mb.c_blob_f16(b_c5, { C }),
                                  2, 2, 1, 1, 1, 1, (int32_t) C, { 1, C, F3, Tb });
    s3 = mb.op_conv1x1(s3, mb.c_blob_f16(w_c6, { C, C, 1, 1 }), mb.c_blob_f16(b_c6, { C }), { 1, C, F3, Tb });
    s3 = mb.op_unary("relu", s3, { 1, C, F3, Tb });
    // [1, C, F3, Tb] -> [1, C*F3, 1, Tb] preserves c * F3 + f order matching pa.metal subflat.
    std::string flat = mb.op_reshape(s3, { 1, (int64_t) C * F3, 1, Tb });
    std::string x = mb.op_conv1x1(flat, mb.c_weight_1x1(w_po, D, (int64_t) C * F3, mode, lut_group, use_ios18),
                                  mb.c_blob_f16(b_po, { D }), { 1, D, 1, Tb });
    x = mb.op_binary("mul", x, "mask_enc", { 1, D, 1, Tb });

    std::vector<float> lp_f32((size_t) D * D);
    std::vector<float> p_raw((size_t) PT * D);
    std::vector<uint16_t> p_mat((size_t) H * hd * 2 * Tb, 0u);
    std::vector<uint16_t> w_half((size_t) D * FF);
    std::vector<uint16_t> w_qkv((size_t) 3 * D * D);
    std::vector<uint16_t> b_qkv((size_t) 3 * D, 0u);
    std::vector<uint16_t> pb_diff(D);
    std::vector<uint16_t> dw_folded((size_t) D * K);
    std::vector<uint16_t> dw_bias(D);
    const int32_t kpad = (int32_t) (K / 2);

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        if (cancelled()) return false;
        const std::string L = "encoder.layers." + std::to_string(l) + ".";
        auto req = [&](const std::string & suffix) { return W(L + suffix); };
        const uint16_t *nff1_w = req("norm_feed_forward1.weight"), *nff1_b = req("norm_feed_forward1.bias");
        const uint16_t *ff1_1 = req("feed_forward1.linear1.weight"), *ff1_2 = req("feed_forward1.linear2.weight");
        const uint16_t *nsa_w = req("norm_self_att.weight"), *nsa_b = req("norm_self_att.bias");
        const uint16_t *lq = req("self_attn.linear_q.weight"), *lk = req("self_attn.linear_k.weight");
        const uint16_t *lv = req("self_attn.linear_v.weight"), *lp = req("self_attn.linear_pos.weight");
        const uint16_t *lo = req("self_attn.linear_out.weight");
        const uint16_t *pbu = req("self_attn.pos_bias_u"), *pbv = req("self_attn.pos_bias_v");
        const uint16_t *nc_w = req("norm_conv.weight"), *nc_b = req("norm_conv.bias");
        const uint16_t *pw1 = req("conv.pointwise_conv1.weight"), *pw2 = req("conv.pointwise_conv2.weight");
        const uint16_t *dw = req("conv.depthwise_conv.weight");
        const uint16_t *bnw = req("conv.batch_norm.weight"), *bnb = req("conv.batch_norm.bias");
        const uint16_t *bnm = req("conv.batch_norm.running_mean"), *bnv = req("conv.batch_norm.running_var");
        const uint16_t *nff2_w = req("norm_feed_forward2.weight"), *nff2_b = req("norm_feed_forward2.bias");
        const uint16_t *ff2_1 = req("feed_forward2.linear1.weight"), *ff2_2 = req("feed_forward2.linear2.weight");
        const uint16_t *no_w = req("norm_out.weight"), *no_b = req("norm_out.bias");
        if (!nff1_w || !nff1_b || !ff1_1 || !ff1_2 || !nsa_w || !nsa_b || !lq || !lk || !lv || !lp || !lo ||
            !pbu || !pbv || !nc_w || !nc_b || !pw1 || !pw2 || !dw || !bnw || !bnb || !bnm || !bnv ||
            !nff2_w || !nff2_b || !ff2_1 || !ff2_2 || !no_w || !no_b)
            return false;

        // In A8W8 mode every large conv reads and writes int8 activations; other modes pass through unchanged.
        auto qd = [&](const std::string & t, A8Slot slot, int64_t ch) {
            return a8 ? mb.op_qdq(t, a8_scales[l * kA8Slots + slot], { 1, ch, 1, Tb }) : t;
        };

        // 1. Feed-forward 1 (0.5x residual folded into linear2 weights)
        std::string xn = mb.op_layer_norm(x, 1, mb.c_blob_f16(nff1_w, { D }), mb.c_blob_f16(nff1_b, { D }),
                                          { 1, D, 1, Tb });
        xn = qd(xn, kA8Ff1In, D);
        std::string h = mb.op_conv1x1(xn, mb.c_weight_1x1(ff1_1, FF, D, mode, lut_group, use_ios18), "",
                                      { 1, FF, 1, Tb });
        h = qd(mb.op_unary("silu", h, { 1, FF, 1, Tb }), kA8Ff1Mid, FF);
        for (size_t i = 0; i < (size_t) D * FF; ++i) w_half[i] = f32_to_f16(0.5f * f16_to_f32(ff1_2[i]));
        h = mb.op_conv1x1(h, mb.c_weight_1x1(w_half.data(), D, FF, mode, lut_group, use_ios18), "", { 1, D, 1, Tb });
        h = qd(h, kA8Ff1Out, D);
        x = mb.op_binary("add", x, h, { 1, D, 1, Tb });

        // 2. RelPos Multi-Head Self-Attention (fused QKV, folded s_half and pos_bias_u, zero transposes)
        xn = mb.op_layer_norm(x, 1, mb.c_blob_f16(nsa_w, { D }), mb.c_blob_f16(nsa_b, { D }), { 1, D, 1, Tb });
        xn = qd(xn, kA8AttIn, D);
        const size_t dd = (size_t) D * D;
        for (size_t i = 0; i < dd; ++i) w_qkv[i] = f32_to_f16(s_half * f16_to_f32(lq[i]));
        for (size_t i = 0; i < dd; ++i) w_qkv[dd + i] = f32_to_f16(s_half * f16_to_f32(lk[i]));
        for (uint32_t i = 0; i < D; ++i) {
            const float u = f16_to_f32(pbu[i]), v = f16_to_f32(pbv[i]);
            b_qkv[i] = f32_to_f16(s_half * u);
            pb_diff[i] = f32_to_f16(s_half * (v - u));
        }
        std::string qu, k, v;
        if (split_qkv) {
            qu = mb.op_conv1x1(xn, mb.c_weight_1x1(w_qkv.data(), D, D, mode, lut_group, use_ios18),
                               mb.c_blob_f16(b_qkv.data(), { D }), { 1, D, 1, Tb });
            k = mb.op_conv1x1(xn, mb.c_weight_1x1(w_qkv.data() + dd, D, D, mode, lut_group, use_ios18), "",
                              { 1, D, 1, Tb });
            v = mb.op_conv1x1(xn, mb.c_weight_1x1(lv, D, D, mode, lut_group, use_ios18), "", { 1, D, 1, Tb });
            qu = qd(qu, kA8Q, D);
            k = qd(k, kA8K, D);
            v = qd(v, kA8V, D);
        } else {
            memcpy(w_qkv.data() + 2 * dd, lv, dd * sizeof(uint16_t));
            std::string qkv = mb.op_conv1x1(xn, mb.c_weight_1x1(w_qkv.data(), 3 * D, D, mode, lut_group, use_ios18),
                                            mb.c_blob_f16(b_qkv.data(), { 3 * D }), { 1, 3 * D, 1, Tb });
            auto sp = mb.op_split(qkv, 3, 1, { 1, D, 1, Tb });
            qu = sp[0];
            k = sp[1];
            v = sp[2];
        }
        std::string qv = mb.op_binary("add", qu, mb.c_blob_f16(pb_diff.data(), { 1, D, 1, 1 }), { 1, D, 1, Tb });

        std::string qu_h = mb.op_reshape(qu, { 1, H, hd, Tb });
        std::string qv_h = mb.op_reshape(qv, { 1, H, hd, Tb });
        std::string k_h = mb.op_reshape(k, { 1, H, hd, Tb });
        std::string v_h = mb.op_reshape(v, { 1, H, hd, Tb });
        std::string ac = mb.op_matmul(qu_h, k_h, true, false, { 1, H, Tb, Tb });

        // Pre-project P_l = pos_emb @ linear_pos^T * s_half -> [1, H, hd, 2 * Tb] (total scale 1/sqrt(hd)).
        // Column 0 stays zero: it is the relative shift's left padding, so no pad op is needed at runtime.
        for (size_t i = 0; i < dd; ++i) lp_f32[i] = f16_to_f32(lp[i]);
#ifdef __APPLE__
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) PT, (int) D, (int) D,
                    s_half, pos_emb.data(), (int) D, lp_f32.data(), (int) D, 0.f, p_raw.data(), (int) D);
#else
        for (uint32_t r = 0; r < PT; ++r) {
            const float * pr = pos_emb.data() + (size_t) r * D;
            for (uint32_t d = 0; d < D; ++d) {
                const float * wr = lp_f32.data() + (size_t) d * D;
                float acc = 0.f;
                for (uint32_t j = 0; j < D; ++j) acc += pr[j] * wr[j];
                p_raw[(size_t) r * D + d] = acc * s_half;
            }
        }
#endif
        for (uint32_t hi = 0; hi < H; ++hi)
            for (uint32_t di = 0; di < hd; ++di)
                for (uint32_t r = 0; r < PT; ++r)
                    p_mat[((size_t) hi * hd + di) * 2 * Tb + r + 1] = f32_to_f16(p_raw[(size_t) r * D + hi * hd + di]);

        std::string bd = mb.op_matmul(qv_h, mb.c_blob_f16(p_mat.data(), { 1, H, hd, 2 * Tb }), true, false,
                                      { 1, H, Tb, 2 * Tb });
        // Transformer-XL relative shift: bd[i, j] = bd_raw[i, Tb - 1 - i + j], matching pa.metal:354.
        bd = mb.op_reshape(bd, { 1, H, 2 * Tb, Tb });
        bd = mb.op_slice(bd, { 0, 0, 1, 0 }, { 1, (int32_t) H, (int32_t) (2 * Tb), (int32_t) Tb }, { 1, H, PT, Tb });
        bd = mb.op_reshape(bd, { 1, H, Tb, PT });
        bd = mb.op_slice(bd, { 0, 0, 0, 0 }, { 1, (int32_t) H, (int32_t) Tb, (int32_t) Tb }, { 1, H, Tb, Tb });

        std::string sc = mb.op_binary("add", ac, bd, { 1, H, Tb, Tb });
        sc = mb.op_binary("add", sc, "att_bias", { 1, H, Tb, Tb });
        std::string probs = mb.op_softmax(sc, { 1, H, Tb, Tb });
        std::string ao = mb.op_matmul(v_h, probs, false, true, { 1, H, hd, Tb });
        ao = qd(mb.op_reshape(ao, { 1, D, 1, Tb }), kA8AttOutIn, D);
        ao = mb.op_conv1x1(ao, mb.c_weight_1x1(lo, D, D, mode, lut_group, use_ios18), "", { 1, D, 1, Tb });
        ao = qd(ao, kA8AttOut, D);
        x = mb.op_binary("add", x, ao, { 1, D, 1, Tb });

        // 3. Convolution module (stays natively in [1, D, 1, Tb]: zero transposes, zero separate pad op)
        xn = mb.op_layer_norm(x, 1, mb.c_blob_f16(nc_w, { D }), mb.c_blob_f16(nc_b, { D }), { 1, D, 1, Tb });
        xn = qd(xn, kA8ConvIn, D);
        std::string ga, gb;
        if (a8) {
            // Separate GLU halves: sigmoid output is always in [0, 1], so it takes a fixed 1/127 scale.
            ga = mb.op_conv1x1(xn, mb.c_weight_1x1(pw1, D, D, mode, lut_group, use_ios18), "", { 1, D, 1, Tb });
            ga = qd(ga, kA8Glu, D);
            gb = mb.op_conv1x1(xn, mb.c_weight_1x1(pw1 + dd, D, D, mode, lut_group, use_ios18), "", { 1, D, 1, Tb });
            gb = mb.op_qdq(mb.op_unary("sigmoid", gb, { 1, D, 1, Tb }), 1.f / 127.f, { 1, D, 1, Tb });
        } else {
            std::string g = mb.op_conv1x1(xn, mb.c_weight_1x1(pw1, 2 * D, D, mode, lut_group, use_ios18), "",
                                          { 1, 2 * D, 1, Tb });
            auto gsp = mb.op_split(g, 2, 1, { 1, D, 1, Tb });
            ga = gsp[0];
            gb = mb.op_unary("sigmoid", gsp[1], { 1, D, 1, Tb });
        }
        std::string glu = mb.op_binary("mul", ga, gb, { 1, D, 1, Tb });
        glu = mb.op_binary("mul", glu, "mask_enc", { 1, D, 1, Tb });

        for (uint32_t c = 0; c < D; ++c) {
            const float scale = f16_to_f32(bnw[c]) / sqrtf(f16_to_f32(bnv[c]) + 1e-5f);
            dw_bias[c] = f32_to_f16(f16_to_f32(bnb[c]) - f16_to_f32(bnm[c]) * scale);
            for (uint32_t k_i = 0; k_i < K; ++k_i)
                dw_folded[(size_t) c * K + k_i] = f32_to_f16(f16_to_f32(dw[(size_t) c * K + k_i]) * scale);
        }
        std::string cm = mb.op_conv2d(glu, mb.c_blob_f16(dw_folded.data(), { D, 1, 1, K }),
                                      mb.c_blob_f16(dw_bias.data(), { D }), 1, 1, 0, 0, kpad, kpad, (int32_t) D,
                                      { 1, D, 1, Tb });
        cm = qd(mb.op_unary("silu", cm, { 1, D, 1, Tb }), kA8ConvMid, D);
        cm = mb.op_conv1x1(cm, mb.c_weight_1x1(pw2, D, D, mode, lut_group, use_ios18), "", { 1, D, 1, Tb });
        cm = qd(cm, kA8ConvOut, D);
        x = mb.op_binary("add", x, cm, { 1, D, 1, Tb });

        // 4. Feed-forward 2 (0.5x residual folded into linear2 weights) + final layer_norm
        xn = mb.op_layer_norm(x, 1, mb.c_blob_f16(nff2_w, { D }), mb.c_blob_f16(nff2_b, { D }), { 1, D, 1, Tb });
        xn = qd(xn, kA8Ff2In, D);
        h = mb.op_conv1x1(xn, mb.c_weight_1x1(ff2_1, FF, D, mode, lut_group, use_ios18), "", { 1, FF, 1, Tb });
        h = qd(mb.op_unary("silu", h, { 1, FF, 1, Tb }), kA8Ff2Mid, FF);
        for (size_t i = 0; i < (size_t) D * FF; ++i) w_half[i] = f32_to_f16(0.5f * f16_to_f32(ff2_2[i]));
        h = mb.op_conv1x1(h, mb.c_weight_1x1(w_half.data(), D, FF, mode, lut_group, use_ios18), "", { 1, D, 1, Tb });
        h = qd(h, kA8Ff2Out, D);
        x = mb.op_binary("add", x, h, { 1, D, 1, Tb });
        x = mb.op_layer_norm(x, 1, mb.c_blob_f16(no_w, { D }), mb.c_blob_f16(no_b, { D }), { 1, D, 1, Tb });
        // Zero padded frames each layer so k/v stay finite and never produce 0*inf NaNs in attention.
        const char * enc_name = (include_encoder_out && l + 1 == cfg.n_layers) ? "encoder_out" : nullptr;
        x = mb.op_binary("mul", x, "mask_enc", { 1, D, 1, Tb }, enc_name);
    }

    // Fused joint.enc projection (D -> HDd, FP16) so pa.mm reads A + aE directly.
    const uint16_t *je_w = W("joint.enc.weight"), *je_b = W("joint.enc.bias");
    if (!je_w || !je_b) return false;
    std::string E = mb.op_conv1x1(x, mb.c_blob_f16(je_w, { HDd, D, 1, 1 }), mb.c_blob_f16(je_b, { HDd }),
                                  { 1, HDd, 1, Tb }, "joint_enc");

    if (!blobs.close() || !mb.ok() || cancelled()) return false;

    const std::vector<std::pair<std::string, std::vector<int64_t>>> inputs = {
        { "mel", { 1, 1, F0, Tmb } },
        { "mask1", { 1, 1, 1, T1 } },
        { "mask2", { 1, 1, 1, T2 } },
        { "mask_enc", { 1, 1, 1, Tb } },
        { "att_bias", { 1, 1, 1, Tb } },
    };
    std::vector<std::pair<std::string, std::vector<int64_t>>> outputs = {
        { E, { 1, HDd, 1, Tb } },
    };
    if (include_encoder_out) outputs.push_back({ x, { 1, D, 1, Tb } });
    PbBuf model = mb.finish(inputs, outputs, use_ios18);

    {   // Write Data/com.apple.CoreML/model.mlmodel
        std::ofstream mf(data_dir + "/model.mlmodel", std::ios::binary);
        if (!mf.good()) return false;
        mf.write((const char *) model.b.data(), (std::streamsize) model.b.size());
        if (!mf.good()) return false;
    }
    {   // Write Manifest.json matching Apple ModelPackage v1.0.0.
        static const char * kManifest =
            "{\n"
            "    \"fileFormatVersion\": \"1.0.0\",\n"
            "    \"itemInfoEntries\": {\n"
            "        \"A0000000-0000-4000-8000-000000000001\": {\n"
            "            \"author\": \"com.apple.CoreML\",\n"
            "            \"description\": \"CoreML Model Specification\",\n"
            "            \"name\": \"model.mlmodel\",\n"
            "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
            "        },\n"
            "        \"A0000000-0000-4000-8000-000000000002\": {\n"
            "            \"author\": \"com.apple.CoreML\",\n"
            "            \"description\": \"CoreML Model Weights\",\n"
            "            \"name\": \"weights\",\n"
            "            \"path\": \"com.apple.CoreML/weights\"\n"
            "        }\n"
            "    },\n"
            "    \"rootModelIdentifier\": \"A0000000-0000-4000-8000-000000000001\"\n"
            "}\n";
        std::ofstream jf(pkg_dir + "/Manifest.json", std::ios::binary);
        if (!jf.good()) return false;
        jf.write(kManifest, (std::streamsize) strlen(kManifest));
        if (!jf.good()) return false;
    }
    return true;
}

struct LogMelScratch {
    std::vector<float> pre_buf;
    std::vector<float> pow_spec;
    std::vector<float> lmel;
    void release() {
        std::vector<float>().swap(pre_buf);
        std::vector<float>().swap(pow_spec);
        std::vector<float>().swap(lmel);
    }
};

inline LogMelScratch & logmel_scratch() {
    thread_local LogMelScratch s;
    return s;
}

inline void release_logmel_scratch() { logmel_scratch().release(); }

// Fast exact CPU log-mel matching kernels/metal/asr/pa.metal (melpow/melfb/melnorm), avoiding GPU contention.
inline void compute_logmel_cpu(const float * wav, uint32_t nwav, const float * fb_128x257,
                               uint32_t frames, float * mel_out) {
    if (frames == 0 || nwav == 0) return;
    static const auto & win = *[]() {
        static float w[400];
        for (int i = 0; i < 400; ++i) w[i] = (float) (0.5 - 0.5 * cos(2.0 * M_PI * i / 400.0));
        return &w;
    }();

    // Reuse scratch buffers across calls to avoid per-chunk heap churn; freed on idle trim.
    auto & scratch = logmel_scratch();
    auto & pre_buf = scratch.pre_buf;
    auto & pow_spec = scratch.pow_spec;
    auto & lmel = scratch.lmel;
    const size_t need_pre = std::max<size_t>((size_t) nwav + 512, (size_t) (frames - 1) * 160 + 400);
    if (pre_buf.size() < need_pre) pre_buf.resize(need_pre);
    if (pow_spec.size() < (size_t) frames * 257) pow_spec.resize((size_t) frames * 257);
    if (lmel.size() < (size_t) frames * 128) lmel.resize((size_t) frames * 128);

    // Precompute pre-emphasized signal linearly with 256-sample reflect margins on both ends.
    auto reflect_idx = [&](int j) -> uint32_t {
        if (j < 0) j = -j;
        else if (j >= (int) nwav) j = 2 * ((int) nwav - 1) - j;
        if (j < 0) j = 0;
        else if (j >= (int) nwav) j = (int) nwav - 1;
        return (uint32_t) j;
    };
    float * pre = pre_buf.data();
    pre[256] = wav[0];
#ifdef __APPLE__
    if (nwav > 1) {
        const float neg_pre = -0.97f;
        vDSP_vsma(wav, 1, &neg_pre, wav + 1, 1, pre + 257, 1, (vDSP_Length) (nwav - 1));
    }
#else
    for (uint32_t j = 1; j < nwav; ++j) pre[256 + j] = wav[j] - 0.97f * wav[j - 1];
#endif
    for (int i = 0; i < 256; ++i) pre[i] = pre[256 + reflect_idx(i - 256)];
    for (size_t i = (size_t) 256 + nwav; i < need_pre; ++i) pre[i] = pre[256 + reflect_idx((int) i - 256)];

#ifdef __APPLE__
    static FFTSetup fft_setup = vDSP_create_fftsetup(9, kFFTRadix2);
    float * pow_ptr = pow_spec.data();
    const float * win_ptr = win;
    auto run_range = [&](uint32_t t0, uint32_t t1) {
        float frame[512], re[256], im[256], mag[256];
        DSPSplitComplex sc = { re, im };
        memset(frame + 400, 0, 112 * sizeof(float));
        for (uint32_t t = t0; t < t1; ++t) {
            vDSP_vmul(pre + (size_t) 160 * t, 1, win_ptr, 1, frame, 1, 400);
            vDSP_ctoz((const DSPComplex *) frame, 2, &sc, 1, 256);
            vDSP_fft_zrip(fft_setup, &sc, 1, 9, kFFTDirection_Forward);
            float * p = pow_ptr + (size_t) t * 257;
            // vDSP_fft_zrip scales by 2; the 0.25 power factor is folded into cblas_sgemm alpha.
            const float dc = re[0], nyq = im[0];
            p[0] = dc * dc;
            vDSP_vabs(re + 1, 1, re + 1, 1, 255);
            vDSP_vabs(im + 1, 1, im + 1, 1, 255);
            vDSP_vadd(re + 1, 1, im + 1, 1, mag + 1, 1, 255);
            vDSP_vsq(mag + 1, 1, p + 1, 1, 255);
            p[256] = nyq * nyq;
        }
    };
    if (frames >= 256) {
        const size_t nchunks = std::min<size_t>(8, (frames + 127) / 128);
        const uint32_t chunk = (frames + (uint32_t) nchunks - 1) / (uint32_t) nchunks;
        struct MelCtx { decltype(run_range) * fn; uint32_t chunk; uint32_t frames; };
        MelCtx ctx{ &run_range, chunk, frames };
        dispatch_apply_f(nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, [](void * p, size_t ci) {
            const auto * c = (const MelCtx *) p;
            const uint32_t t0 = (uint32_t) ci * c->chunk;
            const uint32_t t1 = std::min(c->frames, t0 + c->chunk);
            if (t0 < t1) (*c->fn)(t0, t1);
        });
    } else {
        run_range(0, frames);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) frames, 128, 257,
                0.25f, pow_ptr, 257, fb_128x257, 257, 0.f, lmel.data(), 128);
    const int n_lmel = (int) ((size_t) frames * 128);
    const float eps = 1e-5f;
    vDSP_vsadd(lmel.data(), 1, &eps, lmel.data(), 1, (vDSP_Length) n_lmel);
    vvlogf(lmel.data(), lmel.data(), &n_lmel);
#else
    // Portable 512-point radix-2 FFT fallback for non-Apple unit tests.
    float re[512], im[512];
    for (uint32_t t = 0; t < frames; ++t) {
        const float * seg = pre + (size_t) 160 * t;
        for (int j = 0; j < 400; ++j) { re[j] = seg[j] * win[j]; im[j] = 0.f; }
        for (int j = 400; j < 512; ++j) { re[j] = 0.f; im[j] = 0.f; }
        for (int i = 1, j = 0; i < 512; ++i) {
            int bit = 256;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
        }
        for (int len = 2; len <= 512; len <<= 1) {
            const double ang = -2.0 * M_PI / len;
            const float wlr = (float) cos(ang), wli = (float) sin(ang);
            for (int i = 0; i < 512; i += len) {
                float wr = 1.f, wi = 0.f;
                for (int j = 0; j < len / 2; ++j) {
                    const int u = i + j, v = u + len / 2;
                    const float tr = re[v] * wr - im[v] * wi, ti = re[v] * wi + im[v] * wr;
                    re[v] = re[u] - tr; im[v] = im[u] - ti;
                    re[u] += tr; im[u] += ti;
                    const float nwr = wr * wlr - wi * wli;
                    wi = wr * wli + wi * wlr;
                    wr = nwr;
                }
            }
        }
        float * p = pow_spec.data() + (size_t) t * 257;
        for (int f = 0; f < 257; ++f) {
            const float mag = fabsf(re[f]) + fabsf(im[f]);
            p[f] = mag * mag;
        }
    }
    for (uint32_t t = 0; t < frames; ++t) {
        const float * p = pow_spec.data() + (size_t) t * 257;
        for (uint32_t m = 0; m < 128; ++m) {
            const float * fb = fb_128x257 + (size_t) m * 257;
            float s = 0.f;
            for (uint32_t f = 0; f < 257; ++f) s += fb[f] * p[f];
            lmel[(size_t) t * 128 + m] = logf(s + 1e-5f);
        }
    }
#endif
    // Row-major cache-friendly per-feature normalization (exact double accumulation).
    double sum[128] = {};
    double var[128] = {};
    const float * lm = lmel.data();
    for (uint32_t t = 0; t < frames; ++t) {
        const float * row = lm + (size_t) t * 128;
        for (uint32_t m = 0; m < 128; ++m) sum[m] += (double) row[m];
    }
    float mean[128], inv[128];
    const double inv_f = 1.0 / (double) frames;
    for (uint32_t m = 0; m < 128; ++m) mean[m] = (float) (sum[m] * inv_f);
    for (uint32_t t = 0; t < frames; ++t) {
        const float * row = lm + (size_t) t * 128;
        for (uint32_t m = 0; m < 128; ++m) {
            const double d = (double) row[m] - (double) mean[m];
            var[m] += d * d;
        }
    }
    for (uint32_t m = 0; m < 128; ++m) inv[m] = 1.f / (sqrtf((float) (var[m] * inv_f)) + 1e-5f);
    for (uint32_t t = 0; t < frames; ++t) {
        const float * row = lm + (size_t) t * 128;
        float * out = mel_out + (size_t) t * 128;
        for (uint32_t m = 0; m < 128; ++m) out[m] = (row[m] - mean[m]) * inv[m];
    }
}

// Runtime helpers shared by pa_ane.hpp (macOS) and portable unit tests.
inline bool parse_bool_env(const char * val, bool default_val) {
    if (!val || !*val) return default_val;
    std::string s;
    for (const char * p = val; *p; ++p) {
        const char c = *p;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        s.push_back((c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c);
    }
    if (s.empty()) return default_val;
    if (s == "0" || s == "off" || s == "false" || s == "no") return false;
    if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
    return default_val;
}

// Auto runs only the windows where the ANE beats Metal; PA_ANE=1 forces it for every window, PA_ANE=0 disables it.
enum class AneMode { Off, Auto, Force };

// Auto range: a8w8 in a 192-frame bucket breaks even with Metal FP16 near 136 frames (interpolated from 15 and 188).
constexpr uint32_t kAutoBucket = 192u;
constexpr uint32_t kAutoMinFrames = 144u;

inline AneMode parse_ane_mode(const char * env_ane, bool has_metal_only_flags) {
    if (has_metal_only_flags || !parse_bool_env(env_ane, true)) return AneMode::Off;
    return parse_bool_env(env_ane, false) ? AneMode::Force : AneMode::Auto;
}

// The int8 x int8 convolution path exists from M4 and A17 Pro on. `brand` is sysctl machdep.cpu.brand_string.
inline bool has_fast_int8_ane(const char * brand) {
    const char * p = brand ? strstr(brand, "Apple ") : nullptr;
    if (!p) return false;
    p += 6;
    if ((*p != 'M' && *p != 'A') || p[1] < '1' || p[1] > '9') return false;
    return strtoul(p + 1, nullptr, 10) >= (*p == 'M' ? 4ul : 17ul);
}

inline WeightMode parse_weight_mode(const char * env_weights, const char * env_fp16, WeightMode default_mode) {
    if (env_weights && *env_weights) {
        std::string s;
        for (const char * p = env_weights; *p; ++p) {
            const char c = *p;
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            s.push_back((c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c);
        }
        if (s == "fp16" || s == "f16") return WeightMode::Fp16;
        if (s == "int8" || s == "i8") return WeightMode::Int8;
        if (s == "a8w8" || s == "w8a8") return WeightMode::A8W8;
        if (s == "lut8" || s == "8bit" || s == "pal8") return WeightMode::Lut8;
        if (s == "lut6" || s == "6bit" || s == "pal6") return WeightMode::Lut6;
        if (s == "lut4" || s == "4bit" || s == "pal4") return WeightMode::Lut4;
    }
    if (env_fp16 && *env_fp16) {
        return parse_bool_env(env_fp16, false) ? WeightMode::Fp16 : WeightMode::Int8;
    }
    return default_mode;
}

inline uint32_t parse_lut_group(const char * env_group) {
    if (!env_group || !*env_group) return 64u;
    char * end = nullptr;
    const unsigned long v = strtoul(env_group, &end, 10);
    if (end == env_group) return 64u;
    if (v == 0ul) return 0u;  // 0 forces per-tensor CoreML7 LUT
    return (uint32_t) std::min<unsigned long>(v, 4096ul);
}

// Enforce >= 32 encoder frames (64 bytes in FP16 = ANE DMA row alignment) to avoid sub-64B quirks.
inline std::vector<uint32_t> parse_ane_buckets(const char * env_buckets, uint32_t max_frames, AneMode mode) {
    const uint32_t cap = std::min<uint32_t>(max_frames, 1024u);
    std::vector<uint32_t> out;
    if (cap < 32u) return out;
    if (env_buckets && *env_buckets) {
        const char * p = env_buckets;
        while (*p) {
            while (*p == ' ' || *p == ',' || *p == '\t') ++p;
            if (!*p) break;
            char * end = nullptr;
            const unsigned long v = strtoul(p, &end, 10);
            if (end == p) break;
            p = end;
            if (v >= 32ul && v <= cap) out.push_back((uint32_t) v);
        }
    } else if (mode == AneMode::Auto) {
        if (kAutoBucket <= cap) out.push_back(kAutoBucket);
    } else {
        for (uint32_t b : { 32u, 64u, 192u })
            if (b <= cap) out.push_back(b);
        if (out.empty()) out.push_back(cap);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

inline int select_bucket(const std::vector<uint32_t> & buckets, uint32_t Tv) {
    if (Tv == 0) return -1;
    for (size_t i = 0; i < buckets.size(); ++i)
        if (buckets[i] >= Tv) return (int) i;
    return -1;
}

inline void fill_bucket_masks(uint32_t Tm, uint32_t Tb,
                              uint16_t * mask1, size_t s1,
                              uint16_t * mask2, size_t s2,
                              uint16_t * mask_enc, size_t se,
                              uint16_t * att_bias, size_t sa) {
    const uint32_t V1 = sub_len(Tm), V2 = sub_len(V1), Tv = sub_len(V2);
    const uint32_t T1 = 4 * Tb, T2 = 2 * Tb;
    const uint16_t one = f32_to_f16(1.f), zero = 0u, neg_inf = f32_to_f16(-1e4f);
    for (uint32_t t = 0; t < T1; ++t) mask1[(size_t) t * s1] = t < V1 ? one : zero;
    for (uint32_t t = 0; t < T2; ++t) mask2[(size_t) t * s2] = t < V2 ? one : zero;
    for (uint32_t t = 0; t < Tb; ++t) {
        mask_enc[(size_t) t * se] = t < Tv ? one : zero;
        att_bias[(size_t) t * sa] = t < Tv ? zero : neg_inf;
    }
}

// Pack row-major float32 mel [Tm, F0] -> channels-first FP16 [F0, Tmb] (zero-padded past Tm).
inline void pack_mel_f16_cf(const float * mel_f32, uint32_t Tm, uint32_t Tmb, uint32_t F0,
                            uint16_t * dst_f16, size_t freq_stride, size_t time_stride) {
    const uint32_t nvalid = std::min(Tm, Tmb);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (time_stride == 1) {
        uint32_t t = 0;
        for (; t + 4 <= nvalid; t += 4) {
            const float * r0 = mel_f32 + (size_t) (t + 0) * F0;
            const float * r1 = mel_f32 + (size_t) (t + 1) * F0;
            const float * r2 = mel_f32 + (size_t) (t + 2) * F0;
            const float * r3 = mel_f32 + (size_t) (t + 3) * F0;
            uint32_t f = 0;
            for (; f + 4 <= F0; f += 4) {
                const float32x4_t a0 = vld1q_f32(r0 + f);
                const float32x4_t a1 = vld1q_f32(r1 + f);
                const float32x4_t a2 = vld1q_f32(r2 + f);
                const float32x4_t a3 = vld1q_f32(r3 + f);
                const float32x4_t t0 = vtrn1q_f32(a0, a1);
                const float32x4_t t1 = vtrn2q_f32(a0, a1);
                const float32x4_t t2 = vtrn1q_f32(a2, a3);
                const float32x4_t t3 = vtrn2q_f32(a2, a3);
                const float32x4_t c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
                const float32x4_t c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
                const float32x4_t c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
                const float32x4_t c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
                vst1_u16(dst_f16 + (size_t) (f + 0) * freq_stride + t, vreinterpret_u16_f16(vcvt_f16_f32(c0)));
                vst1_u16(dst_f16 + (size_t) (f + 1) * freq_stride + t, vreinterpret_u16_f16(vcvt_f16_f32(c1)));
                vst1_u16(dst_f16 + (size_t) (f + 2) * freq_stride + t, vreinterpret_u16_f16(vcvt_f16_f32(c2)));
                vst1_u16(dst_f16 + (size_t) (f + 3) * freq_stride + t, vreinterpret_u16_f16(vcvt_f16_f32(c3)));
            }
            for (; f < F0; ++f) {
                uint16_t * d = dst_f16 + (size_t) f * freq_stride + t;
                d[0] = f32_to_f16(r0[f]); d[1] = f32_to_f16(r1[f]);
                d[2] = f32_to_f16(r2[f]); d[3] = f32_to_f16(r3[f]);
            }
        }
        for (; t < nvalid; ++t) {
            const float * row = mel_f32 + (size_t) t * F0;
            for (uint32_t f = 0; f < F0; ++f) dst_f16[(size_t) f * freq_stride + t] = f32_to_f16(row[f]);
        }
        if (nvalid < Tmb) {
            const size_t zbytes = (size_t) (Tmb - nvalid) * sizeof(uint16_t);
            for (uint32_t f = 0; f < F0; ++f) memset(dst_f16 + (size_t) f * freq_stride + nvalid, 0, zbytes);
        }
        return;
    }
#endif
    for (uint32_t t = 0; t < nvalid; ++t) {
        const float * row = mel_f32 + (size_t) t * F0;
        for (uint32_t f = 0; f < F0; ++f) {
            dst_f16[(size_t) f * freq_stride + (size_t) t * time_stride] = f32_to_f16(row[f]);
        }
    }
    if (nvalid < Tmb) {
        if (time_stride == 1) {
            const size_t zbytes = (size_t) (Tmb - nvalid) * sizeof(uint16_t);
            for (uint32_t f = 0; f < F0; ++f) memset(dst_f16 + (size_t) f * freq_stride + nvalid, 0, zbytes);
        } else {
            for (uint32_t f = 0; f < F0; ++f) {
                uint16_t * d = dst_f16 + (size_t) f * freq_stride;
                for (uint32_t t = nvalid; t < Tmb; ++t) d[(size_t) t * time_stride] = 0u;
            }
        }
    }
}

// Unpack channels-first FP16 [cols, Tb] -> row-major float32 [Tv, cols], rejecting any NaN/Inf.
inline bool unpack_cf_f16_to_f32_checked(const uint16_t * src_f16, uint32_t Tv, uint32_t cols,
                                         size_t chan_stride, size_t time_stride, float * dst_f32) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (time_stride == 1) {
        const uint16x4_t exp_mask = vdup_n_u16(0x7C00u);
        uint16x4_t bad_any = vdup_n_u16(0u);
        uint32_t t = 0;
        for (; t + 4 <= Tv; t += 4) {
            float * d0 = dst_f32 + (size_t) (t + 0) * cols;
            float * d1 = dst_f32 + (size_t) (t + 1) * cols;
            float * d2 = dst_f32 + (size_t) (t + 2) * cols;
            float * d3 = dst_f32 + (size_t) (t + 3) * cols;
            uint32_t c = 0;
            for (; c + 4 <= cols; c += 4) {
                const uint16x4_t h0 = vld1_u16(src_f16 + (size_t) (c + 0) * chan_stride + t);
                const uint16x4_t h1 = vld1_u16(src_f16 + (size_t) (c + 1) * chan_stride + t);
                const uint16x4_t h2 = vld1_u16(src_f16 + (size_t) (c + 2) * chan_stride + t);
                const uint16x4_t h3 = vld1_u16(src_f16 + (size_t) (c + 3) * chan_stride + t);
                bad_any = vorr_u16(bad_any, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
                bad_any = vorr_u16(bad_any, vceq_u16(vand_u16(h1, exp_mask), exp_mask));
                bad_any = vorr_u16(bad_any, vceq_u16(vand_u16(h2, exp_mask), exp_mask));
                bad_any = vorr_u16(bad_any, vceq_u16(vand_u16(h3, exp_mask), exp_mask));
                const float32x4_t a0 = vcvt_f32_f16(vreinterpret_f16_u16(h0));
                const float32x4_t a1 = vcvt_f32_f16(vreinterpret_f16_u16(h1));
                const float32x4_t a2 = vcvt_f32_f16(vreinterpret_f16_u16(h2));
                const float32x4_t a3 = vcvt_f32_f16(vreinterpret_f16_u16(h3));
                const float32x4_t u0 = vtrn1q_f32(a0, a1);
                const float32x4_t u1 = vtrn2q_f32(a0, a1);
                const float32x4_t u2 = vtrn1q_f32(a2, a3);
                const float32x4_t u3 = vtrn2q_f32(a2, a3);
                vst1q_f32(d0 + c, vcombine_f32(vget_low_f32(u0), vget_low_f32(u2)));
                vst1q_f32(d1 + c, vcombine_f32(vget_low_f32(u1), vget_low_f32(u3)));
                vst1q_f32(d2 + c, vcombine_f32(vget_high_f32(u0), vget_high_f32(u2)));
                vst1q_f32(d3 + c, vcombine_f32(vget_high_f32(u1), vget_high_f32(u3)));
            }
            for (; c < cols; ++c) {
                const uint16_t * s = src_f16 + (size_t) c * chan_stride + t;
                for (uint32_t dt = 0; dt < 4; ++dt) {
                    if ((s[dt] & 0x7C00u) == 0x7C00u) return false;
                    dst_f32[(size_t) (t + dt) * cols + c] = f16_to_f32(s[dt]);
                }
            }
        }
        if (vmaxv_u16(bad_any) != 0) return false;
        for (; t < Tv; ++t) {
            float * dst = dst_f32 + (size_t) t * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                const uint16_t h = src_f16[(size_t) c * chan_stride + t];
                if ((h & 0x7C00u) == 0x7C00u) return false;
                dst[c] = f16_to_f32(h);
            }
        }
        return true;
    }
#endif
    for (uint32_t c = 0; c < cols; ++c) {
        const uint16_t * src = src_f16 + (size_t) c * chan_stride;
        for (uint32_t t = 0; t < Tv; ++t) {
            const uint16_t h = src[(size_t) t * time_stride];
            if ((h & 0x7C00u) == 0x7C00u) return false;
            dst_f32[(size_t) t * cols + c] = f16_to_f32(h);
        }
    }
    return true;
}

inline bool unpack_cf_f32_checked(const float * src_f32, uint32_t Tv, uint32_t cols,
                                  size_t chan_stride, size_t time_stride, float * dst_f32) {
    for (uint32_t c = 0; c < cols; ++c) {
        const float * src = src_f32 + (size_t) c * chan_stride;
        for (uint32_t t = 0; t < Tv; ++t) {
            const float v = src[(size_t) t * time_stride];
            if (!std::isfinite(v)) return false;
            dst_f32[(size_t) t * cols + c] = v;
        }
    }
    return true;
}

inline std::string cache_model_name(const std::string & base_path, WeightMode mode, uint32_t lut_group,
                                    bool use_ios18, bool include_encoder_out, uint32_t Tb,
                                    uint64_t weight_fp, const std::string & os_ver) {
    char fpbuf[24];
    snprintf(fpbuf, sizeof(fpbuf), "%016llx", (unsigned long long) weight_fp);
    std::string mtag = weight_mode_name(mode);
    if (is_lut_mode(mode) && use_ios18 && lut_group > 0) {
        mtag += "g" + std::to_string(lut_group);
    }
    return base_path + ".ane." + mtag + ".b" + std::to_string(Tb) +
           "." + kAneCacheVersion + (include_encoder_out ? "x." : ".") + fpbuf + "." + os_ver + ".mlmodelc";
}

}  // namespace pa_ane
