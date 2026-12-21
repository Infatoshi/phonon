// Pure C++17 Core ML MLProgram (.mlpackage) emitter and CPU log-mel for Parakeet TDT 0.6B v2.
// Emits static-bucket FastConformer + joint.enc graphs targeting macOS 14+ (CoreML7 / ANE).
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
    static constexpr uint32_t kBlobInt8 = 4;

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

    uint64_t write_blob(uint32_t blob_dtype, const void * data, size_t nbytes) {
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

namespace mil_dt {
constexpr int32_t BOOL = 1;
constexpr int32_t STRING = 2;
constexpr int32_t FLOAT16 = 10;
constexpr int32_t INT8 = 21;
constexpr int32_t INT32 = 23;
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

    void emit_op(const std::string & type, const std::vector<std::pair<std::string, std::string>> & ins,
                 const std::vector<std::tuple<std::string, int32_t, std::vector<int64_t>>> & outs,
                 const std::string & op_name,
                 const std::vector<std::pair<std::string, PbBuf>> & extra_attrs = {}) {
        PbBuf op;
        op.f_str(1, type);
        for (const auto & kv : ins) add_in(op, kv.first, kv.second);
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

    std::string c_blob_f16(const uint16_t * data, const std::vector<int64_t> & dims) {
        size_t n = 1;
        for (int64_t d : dims) n *= (size_t) d;
        const uint64_t off = blobs_.write_blob(MilBlobWriter::kBlobFloat16, data, n * 2);
        if (!off) ok_ = false;
        const std::string nm = next_name("w");
        emit_op("const", {}, { { nm, mil_dt::FLOAT16, dims } }, nm, { { "val", val_blob(mil_dt::FLOAT16, dims, off) } });
        return nm;
    }

    std::string c_zero_f16(int64_t len) {
        auto it = zero_bias_cache_.find(len);
        if (it != zero_bias_cache_.end()) return it->second;
        std::vector<uint16_t> z((size_t) len, 0u);
        return zero_bias_cache_[len] = c_blob_f16(z.data(), { len });
    }

    std::string c_weight_2d(const uint16_t * data, int64_t rows, int64_t cols, bool use_int8) {
        if (!use_int8) return c_blob_f16(data, { rows, cols });
        std::vector<int8_t> q;
        std::vector<uint16_t> sc;
        quantize_rows_int8(data, (size_t) rows, (size_t) cols, q, sc);
        const uint64_t qoff = blobs_.write_blob(MilBlobWriter::kBlobInt8, q.data(), q.size());
        const uint64_t soff = blobs_.write_blob(MilBlobWriter::kBlobFloat16, sc.data(), sc.size() * 2);
        if (!qoff || !soff) ok_ = false;
        const std::string nm = next_name("wq");
        emit_op("constexpr_affine_dequantize", {}, { { nm, mil_dt::FLOAT16, { rows, cols } } }, nm,
                { { "axis", val_i32_scalar(0) },
                  { "quantized_data", val_blob(mil_dt::INT8, { rows, cols }, qoff) },
                  { "scale", val_blob(mil_dt::FLOAT16, { rows }, soff) },
                  { "zero_point", val_i8_scalar(0) } });
        return nm;
    }

    std::string op_conv2d(const std::string & x, const std::string & w, const std::string & b,
                          int32_t stride, int32_t pad, int32_t groups, const std::vector<int64_t> & out_shape) {
        const std::string nm = next_name("conv");
        const std::string pt = pad ? c_str("custom") : c_str("valid");
        emit_op("conv",
                { { "x", x }, { "weight", w }, { "bias", b }, { "strides", c_i32v({ stride, stride }) },
                  { "pad_type", pt }, { "pad", c_i32v({ pad, pad, pad, pad }) },
                  { "dilations", c_i32v({ 1, 1 }) }, { "groups", c_i32(groups) } },
                { { nm, mil_dt::FLOAT16, out_shape } }, nm);
        return nm;
    }

    std::string op_conv1d(const std::string & x, const std::string & w, const std::string & b,
                          int32_t groups, const std::vector<int64_t> & out_shape) {
        const std::string nm = next_name("conv1");
        emit_op("conv",
                { { "x", x }, { "weight", w }, { "bias", b }, { "strides", c_i32v({ 1 }) },
                  { "pad_type", c_str("valid") }, { "pad", c_i32v({ 0, 0 }) },
                  { "dilations", c_i32v({ 1 }) }, { "groups", c_i32(groups) } },
                { { nm, mil_dt::FLOAT16, out_shape } }, nm);
        return nm;
    }

    std::string op_unary(const char * type, const std::string & x, const std::vector<int64_t> & shape) {
        const std::string nm = next_name(type);
        emit_op(type, { { "x", x } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_binary(const char * type, const std::string & x, const std::string & y, const std::vector<int64_t> & shape,
                          const char * out_name = nullptr) {
        const std::string nm = out_name ? std::string(out_name) : next_name(type);
        emit_op(type, { { "x", x }, { "y", y } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_transpose(const std::string & x, const std::vector<int32_t> & perm, const std::vector<int64_t> & shape) {
        const std::string nm = next_name("tr");
        emit_op("transpose", { { "x", x }, { "perm", c_i32v(perm) } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_reshape(const std::string & x, const std::vector<int64_t> & shape) {
        std::vector<int32_t> s32;
        s32.reserve(shape.size());
        for (int64_t d : shape) s32.push_back((int32_t) d);
        const std::string nm = next_name("rs");
        emit_op("reshape", { { "x", x }, { "shape", c_i32v(s32) } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_linear(const std::string & x, const std::string & w, const std::string & b,
                          const std::vector<int64_t> & shape, const char * out_name = nullptr) {
        const std::string nm = out_name ? std::string(out_name) : next_name("lin");
        emit_op("linear", { { "x", x }, { "weight", w }, { "bias", b } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_layer_norm(const std::string & x, const std::string & g, const std::string & b,
                              const std::vector<int64_t> & shape) {
        const std::string nm = next_name("ln");
        emit_op("layer_norm",
                { { "x", x }, { "axes", c_i32v({ -1 }) }, { "gamma", g }, { "beta", b }, { "epsilon", c_f16(1e-5f) } },
                { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_matmul(const std::string & x, const std::string & y, const std::vector<int64_t> & shape) {
        const std::string nm = next_name("mm");
        emit_op("matmul",
                { { "x", x }, { "y", y }, { "transpose_x", c_bool(false) }, { "transpose_y", c_bool(false) } },
                { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_softmax(const std::string & x, const std::vector<int64_t> & shape) {
        const std::string nm = next_name("sm");
        emit_op("softmax", { { "x", x }, { "axis", c_i32(-1) } }, { { nm, mil_dt::FLOAT16, shape } }, nm);
        return nm;
    }

    std::string op_pad(const std::string & x, const std::vector<int32_t> & pad, const std::vector<int64_t> & shape) {
        const std::string nm = next_name("pad");
        emit_op("pad",
                { { "x", x }, { "pad", c_i32v(pad) }, { "mode", c_str("constant") }, { "constant_val", c_f16(0.f) } },
                { { nm, mil_dt::FLOAT16, shape } }, nm);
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

    std::pair<std::string, std::string> op_split2(const std::string & x, int32_t axis, const std::vector<int64_t> & half_shape) {
        const std::string nm = next_name("sp");
        const std::string o0 = nm + "_0", o1 = nm + "_1";
        emit_op("split", { { "x", x }, { "num_splits", c_i32(2) }, { "axis", c_i32(axis) } },
                { { o0, mil_dt::FLOAT16, half_shape }, { o1, mil_dt::FLOAT16, half_shape } }, nm);
        return { o0, o1 };
    }

    PbBuf finish(const std::vector<std::pair<std::string, std::vector<int64_t>>> & inputs,
                 const std::vector<std::pair<std::string, std::vector<int64_t>>> & outputs) const {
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
        bse.f_str(1, "CoreML7");
        bse.f_msg(2, blk);

        PbBuf fn;
        for (const auto & in : inputs) fn.f_msg(1, named_type(in.first, mil_dt::FLOAT16, in.second));
        fn.f_str(2, "CoreML7");
        fn.f_msg(3, bse);

        PbBuf fe;
        fe.f_str(1, "main");
        fe.f_msg(2, fn);

        PbBuf prog;
        prog.f_i64(1, 1);
        prog.f_msg(2, fe);

        PbBuf model;
        model.f_i32(1, 8);  // specificationVersion 8 (macOS 14 / iOS 17)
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
    std::map<int64_t, std::string> zero_bias_cache_;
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

// Build a complete Core ML .mlpackage for one static encoder bucket Tb (Tmb = 8 * Tb).
// Inputs: mel [1,1,Tmb,F0], mask1 [1,1,T1,1], mask2 [1,1,T2,1], mask_enc [1,Tb,1], att_bias [1,1,1,Tb].
// Outputs: E [1,Tb,HDd] (joint.enc output) and enc [1,Tb,D] (final Conformer output).
inline bool build_parakeet_mlpackage(const std::string & pkg_dir, const uint16_t * wptr,
                                     const std::map<std::string, uint32_t> & woff,
                                     uint32_t Tb, bool use_int8,
                                     const EncoderConfig & cfg = EncoderConfig(),
                                     const std::atomic<bool> * cancel = nullptr) {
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

    const std::string data_dir = pkg_dir + "/Data/com.apple.CoreML";
    const std::string wt_dir = data_dir + "/weights";
    if (!mkdir_p(wt_dir)) return false;

    MilBlobWriter blobs;
    if (!blobs.open(wt_dir + "/weight.bin")) return false;
    MilBuilder mb(blobs);

    // Precompute relative positional sinusoidal table [PT, D] matching pa.mm:1025-1032.
    std::vector<float> pos_emb((size_t) PT * D);
    for (uint32_t r = 0; r < PT; ++r) {
        const float pos = (float) ((int) Tb - 1 - (int) r);
        for (uint32_t i = 0; i < D / 2; ++i) {
            const float div = expf((float) (2 * i) * -(logf(10000.f) / (float) D));
            pos_emb[(size_t) r * D + 2 * i] = sinf(pos * div);
            pos_emb[(size_t) r * D + 2 * i + 1] = cosf(pos * div);
        }
    }
    const float att_scale = 1.f / sqrtf((float) hd);

    // Subsampling (encoder.pre_encode) with exact valid-length masks after conv.0 and conv.3.
    const std::string pe = "encoder.pre_encode.";
    const uint16_t *w_c0 = W(pe + "conv.0.weight"), *b_c0 = W(pe + "conv.0.bias");
    const uint16_t *w_c2 = W(pe + "conv.2.weight"), *b_c2 = W(pe + "conv.2.bias");
    const uint16_t *w_c3 = W(pe + "conv.3.weight"), *b_c3 = W(pe + "conv.3.bias");
    const uint16_t *w_c5 = W(pe + "conv.5.weight"), *b_c5 = W(pe + "conv.5.bias");
    const uint16_t *w_c6 = W(pe + "conv.6.weight"), *b_c6 = W(pe + "conv.6.bias");
    const uint16_t *w_po = W(pe + "out.weight"), *b_po = W(pe + "out.bias");
    if (!w_c0 || !b_c0 || !w_c2 || !b_c2 || !w_c3 || !b_c3 || !w_c5 || !b_c5 || !w_c6 || !b_c6 || !w_po || !b_po)
        return false;

    std::string s1 = mb.op_conv2d("mel", mb.c_blob_f16(w_c0, { C, 1, 3, 3 }), mb.c_blob_f16(b_c0, { C }),
                                  2, 1, 1, { 1, C, T1, F1 });
    s1 = mb.op_unary("relu", s1, { 1, C, T1, F1 });
    s1 = mb.op_binary("mul", s1, "mask1", { 1, C, T1, F1 });

    std::string s2 = mb.op_conv2d(s1, mb.c_blob_f16(w_c2, { C, 1, 3, 3 }), mb.c_blob_f16(b_c2, { C }),
                                  2, 1, (int32_t) C, { 1, C, T2, F2 });
    s2 = mb.op_conv2d(s2, mb.c_blob_f16(w_c3, { C, C, 1, 1 }), mb.c_blob_f16(b_c3, { C }),
                      1, 0, 1, { 1, C, T2, F2 });
    s2 = mb.op_unary("relu", s2, { 1, C, T2, F2 });
    s2 = mb.op_binary("mul", s2, "mask2", { 1, C, T2, F2 });

    std::string s3 = mb.op_conv2d(s2, mb.c_blob_f16(w_c5, { C, 1, 3, 3 }), mb.c_blob_f16(b_c5, { C }),
                                  2, 1, (int32_t) C, { 1, C, Tb, F3 });
    s3 = mb.op_conv2d(s3, mb.c_blob_f16(w_c6, { C, C, 1, 1 }), mb.c_blob_f16(b_c6, { C }),
                      1, 0, 1, { 1, C, Tb, F3 });
    s3 = mb.op_unary("relu", s3, { 1, C, Tb, F3 });
    // Match pa.metal subflat layout: [1, C, Tb, F3] -> [1, Tb, C, F3] -> [1, Tb, C * F3].
    std::string flat = mb.op_transpose(s3, { 0, 2, 1, 3 }, { 1, Tb, C, F3 });
    flat = mb.op_reshape(flat, { 1, Tb, (int64_t) C * F3 });
    std::string x = mb.op_linear(flat, mb.c_weight_2d(w_po, D, (int64_t) C * F3, use_int8),
                                 mb.c_blob_f16(b_po, { D }), { 1, Tb, D });
    x = mb.op_binary("mul", x, "mask_enc", { 1, Tb, D });

    const std::string half_const = mb.c_f16(0.5f);
    const std::string scale_const = mb.c_f16(att_scale);
    const std::string zb_d = mb.c_zero_f16(D);
    const std::string zb_2d = mb.c_zero_f16(2 * D);
    const std::string zb_ff = mb.c_zero_f16(FF);

    std::vector<float> lp_f32((size_t) D * D);
    std::vector<float> p_raw((size_t) PT * D);
    std::vector<uint16_t> p_mat((size_t) H * hd * PT);
    std::vector<uint16_t> dw_folded((size_t) D * K);
    std::vector<uint16_t> dw_bias(D);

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

        // 1. Feed-forward 1 (0.5x residual)
        std::string xn = mb.op_layer_norm(x, mb.c_blob_f16(nff1_w, { D }), mb.c_blob_f16(nff1_b, { D }), { 1, Tb, D });
        std::string h = mb.op_linear(xn, mb.c_weight_2d(ff1_1, FF, D, use_int8), zb_ff, { 1, Tb, FF });
        h = mb.op_unary("silu", h, { 1, Tb, FF });
        h = mb.op_linear(h, mb.c_weight_2d(ff1_2, D, FF, use_int8), zb_d, { 1, Tb, D });
        h = mb.op_binary("mul", h, half_const, { 1, Tb, D });
        x = mb.op_binary("add", x, h, { 1, Tb, D });

        // 2. RelPos Multi-Head Self-Attention (1/sqrt(hd) applied pre-matmul to prevent FP16 overflow)
        xn = mb.op_layer_norm(x, mb.c_blob_f16(nsa_w, { D }), mb.c_blob_f16(nsa_b, { D }), { 1, Tb, D });
        std::string q = mb.op_reshape(mb.op_linear(xn, mb.c_weight_2d(lq, D, D, use_int8), zb_d, { 1, Tb, D }), { 1, Tb, H, hd });
        std::string k = mb.op_reshape(mb.op_linear(xn, mb.c_weight_2d(lk, D, D, use_int8), zb_d, { 1, Tb, D }), { 1, Tb, H, hd });
        std::string v = mb.op_reshape(mb.op_linear(xn, mb.c_weight_2d(lv, D, D, use_int8), zb_d, { 1, Tb, D }), { 1, Tb, H, hd });

        std::string qu = mb.op_binary("add", q, mb.c_blob_f16(pbu, { H, hd }), { 1, Tb, H, hd });
        qu = mb.op_transpose(qu, { 0, 2, 1, 3 }, { 1, H, Tb, hd });
        qu = mb.op_binary("mul", qu, scale_const, { 1, H, Tb, hd });

        std::string qv = mb.op_binary("add", q, mb.c_blob_f16(pbv, { H, hd }), { 1, Tb, H, hd });
        qv = mb.op_transpose(qv, { 0, 2, 1, 3 }, { 1, H, Tb, hd });

        std::string kt = mb.op_transpose(k, { 0, 2, 3, 1 }, { 1, H, hd, Tb });
        std::string vh = mb.op_transpose(v, { 0, 2, 1, 3 }, { 1, H, Tb, hd });
        std::string ac = mb.op_matmul(qu, kt, { 1, H, Tb, Tb });

        // Pre-project P_l = pos_emb @ linear_pos^T * (1/sqrt(hd)) -> [1, H, hd, PT]
        for (size_t i = 0; i < (size_t) D * D; ++i) lp_f32[i] = f16_to_f32(lp[i]);
#ifdef __APPLE__
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) PT, (int) D, (int) D,
                    att_scale, pos_emb.data(), (int) D, lp_f32.data(), (int) D, 0.f, p_raw.data(), (int) D);
#else
        for (uint32_t r = 0; r < PT; ++r) {
            const float * pr = pos_emb.data() + (size_t) r * D;
            for (uint32_t d = 0; d < D; ++d) {
                const float * wr = lp_f32.data() + (size_t) d * D;
                float acc = 0.f;
                for (uint32_t j = 0; j < D; ++j) acc += pr[j] * wr[j];
                p_raw[(size_t) r * D + d] = acc * att_scale;
            }
        }
#endif
        for (uint32_t hi = 0; hi < H; ++hi)
            for (uint32_t di = 0; di < hd; ++di)
                for (uint32_t r = 0; r < PT; ++r)
                    p_mat[((size_t) hi * hd + di) * PT + r] = f32_to_f16(p_raw[(size_t) r * D + hi * hd + di]);

        std::string bd = mb.op_matmul(qv, mb.c_blob_f16(p_mat.data(), { 1, H, hd, PT }), { 1, H, Tb, PT });
        // Transformer-XL relative shift: bd[i, j] = bd_raw[i, Tb - 1 - i + j], matching pa.metal:354.
        bd = mb.op_pad(bd, { 0, 0, 0, 0, 0, 0, 1, 0 }, { 1, H, Tb, 2 * Tb });
        bd = mb.op_reshape(bd, { 1, H, 2 * Tb, Tb });
        bd = mb.op_slice(bd, { 0, 0, 1, 0 }, { 1, (int32_t) H, (int32_t) (2 * Tb), (int32_t) Tb }, { 1, H, PT, Tb });
        bd = mb.op_reshape(bd, { 1, H, Tb, PT });
        bd = mb.op_slice(bd, { 0, 0, 0, 0 }, { 1, (int32_t) H, (int32_t) Tb, (int32_t) Tb }, { 1, H, Tb, Tb });

        std::string sc = mb.op_binary("add", ac, bd, { 1, H, Tb, Tb });
        sc = mb.op_binary("add", sc, "att_bias", { 1, H, Tb, Tb });
        std::string probs = mb.op_softmax(sc, { 1, H, Tb, Tb });
        std::string ao = mb.op_matmul(probs, vh, { 1, H, Tb, hd });
        ao = mb.op_transpose(ao, { 0, 2, 1, 3 }, { 1, Tb, H, hd });
        ao = mb.op_reshape(ao, { 1, Tb, D });
        ao = mb.op_linear(ao, mb.c_weight_2d(lo, D, D, use_int8), zb_d, { 1, Tb, D });
        x = mb.op_binary("add", x, ao, { 1, Tb, D });

        // 3. Convolution module (GLU + mask_enc + depthwise conv with folded batch_norm + SiLU)
        xn = mb.op_layer_norm(x, mb.c_blob_f16(nc_w, { D }), mb.c_blob_f16(nc_b, { D }), { 1, Tb, D });
        std::string g = mb.op_linear(xn, mb.c_weight_2d(pw1, 2 * D, D, use_int8), zb_2d, { 1, Tb, 2 * D });
        auto [ga, gb] = mb.op_split2(g, -1, { 1, Tb, D });
        std::string glu = mb.op_binary("mul", ga, mb.op_unary("sigmoid", gb, { 1, Tb, D }), { 1, Tb, D });
        glu = mb.op_binary("mul", glu, "mask_enc", { 1, Tb, D });
        std::string ct = mb.op_transpose(glu, { 0, 2, 1 }, { 1, D, Tb });
        const int32_t kpad = (int32_t) (K / 2);
        ct = mb.op_pad(ct, { 0, 0, 0, 0, kpad, kpad }, { 1, D, Tb + K - 1 });

        for (uint32_t c = 0; c < D; ++c) {
            const float scale = f16_to_f32(bnw[c]) / sqrtf(f16_to_f32(bnv[c]) + 1e-5f);
            dw_bias[c] = f32_to_f16(f16_to_f32(bnb[c]) - f16_to_f32(bnm[c]) * scale);
            for (uint32_t k = 0; k < K; ++k)
                dw_folded[(size_t) c * K + k] = f32_to_f16(f16_to_f32(dw[(size_t) c * K + k]) * scale);
        }
        std::string cm = mb.op_conv1d(ct, mb.c_blob_f16(dw_folded.data(), { D, 1, K }),
                                      mb.c_blob_f16(dw_bias.data(), { D }), (int32_t) D, { 1, D, Tb });
        cm = mb.op_unary("silu", cm, { 1, D, Tb });
        cm = mb.op_transpose(cm, { 0, 2, 1 }, { 1, Tb, D });
        cm = mb.op_linear(cm, mb.c_weight_2d(pw2, D, D, use_int8), zb_d, { 1, Tb, D });
        x = mb.op_binary("add", x, cm, { 1, Tb, D });

        // 4. Feed-forward 2 (0.5x residual) + final layer_norm
        xn = mb.op_layer_norm(x, mb.c_blob_f16(nff2_w, { D }), mb.c_blob_f16(nff2_b, { D }), { 1, Tb, D });
        h = mb.op_linear(xn, mb.c_weight_2d(ff2_1, FF, D, use_int8), zb_ff, { 1, Tb, FF });
        h = mb.op_unary("silu", h, { 1, Tb, FF });
        h = mb.op_linear(h, mb.c_weight_2d(ff2_2, D, FF, use_int8), zb_d, { 1, Tb, D });
        h = mb.op_binary("mul", h, half_const, { 1, Tb, D });
        x = mb.op_binary("add", x, h, { 1, Tb, D });
        x = mb.op_layer_norm(x, mb.c_blob_f16(no_w, { D }), mb.c_blob_f16(no_b, { D }), { 1, Tb, D });
        // Zero padded frames each layer so k/v stay finite and never produce 0*inf NaNs in attention.
        x = mb.op_binary("mul", x, "mask_enc", { 1, Tb, D }, l + 1 == cfg.n_layers ? "encoder_out" : nullptr);
    }

    // Fused joint.enc projection (D -> HDd, FP16) so pa.mm reads A + aE directly.
    const uint16_t *je_w = W("joint.enc.weight"), *je_b = W("joint.enc.bias");
    if (!je_w || !je_b) return false;
    std::string E = mb.op_linear(x, mb.c_blob_f16(je_w, { HDd, D }), mb.c_blob_f16(je_b, { HDd }),
                                 { 1, Tb, HDd }, "joint_enc");

    if (!blobs.close() || !mb.ok() || cancelled()) return false;

    const std::vector<std::pair<std::string, std::vector<int64_t>>> inputs = {
        { "mel", { 1, 1, Tmb, F0 } },
        { "mask1", { 1, 1, T1, 1 } },
        { "mask2", { 1, 1, T2, 1 } },
        { "mask_enc", { 1, Tb, 1 } },
        { "att_bias", { 1, 1, 1, Tb } },
    };
    const std::vector<std::pair<std::string, std::vector<int64_t>>> outputs = {
        { E, { 1, Tb, HDd } },
        { x, { 1, Tb, D } },
    };
    PbBuf model = mb.finish(inputs, outputs);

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

// Exact CPU log-mel matching kernels/metal/asr/pa.metal (melpow/melfb/melnorm), avoiding GPU contention.
inline void compute_logmel_cpu(const float * wav, uint32_t nwav, const float * fb_128x257,
                               uint32_t frames, float * mel_out) {
    if (frames == 0 || nwav == 0) return;
    float win[400];
    for (int i = 0; i < 400; ++i) win[i] = (float) (0.5 - 0.5 * cos(2.0 * M_PI * i / 400.0));
    auto preemph_at = [&](int i) -> float {
        int j = i - 256;
        if (j < 0) j = -j;
        else if (j >= (int) nwav) j = 2 * ((int) nwav - 1) - j;
        if (j < 0) j = 0;
        else if (j >= (int) nwav) j = (int) nwav - 1;
        return j == 0 ? wav[0] : wav[j] - 0.97f * wav[j - 1];
    };

    std::vector<float> pow_spec((size_t) frames * 257);
#ifdef __APPLE__
    static FFTSetup fft_setup = vDSP_create_fftsetup(9, kFFTRadix2);
    float frame[512], re[256], im[256];
    DSPSplitComplex sc = { re, im };
    for (uint32_t t = 0; t < frames; ++t) {
        const int base = (int) (160 * t);
        for (int j = 0; j < 400; ++j) frame[j] = preemph_at(base + j) * win[j];
        memset(frame + 400, 0, 112 * sizeof(float));
        vDSP_ctoz((const DSPComplex *) frame, 2, &sc, 1, 256);
        vDSP_fft_zrip(fft_setup, &sc, 1, 9, kFFTDirection_Forward);
        float * p = pow_spec.data() + (size_t) t * 257;
        const float dc = fabsf(0.5f * re[0]);
        p[0] = dc * dc;
        for (int f = 1; f < 256; ++f) {
            const float mag = fabsf(0.5f * re[f]) + fabsf(0.5f * im[f]);
            p[f] = mag * mag;
        }
        const float nyq = fabsf(0.5f * im[0]);
        p[256] = nyq * nyq;
    }
    std::vector<float> lmel((size_t) frames * 128);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) frames, 128, 257,
                1.f, pow_spec.data(), 257, fb_128x257, 257, 0.f, lmel.data(), 128);
#else
    // Portable 512-point radix-2 FFT fallback for non-Apple unit tests.
    float re[512], im[512];
    for (uint32_t t = 0; t < frames; ++t) {
        const int base = (int) (160 * t);
        for (int j = 0; j < 400; ++j) { re[j] = preemph_at(base + j) * win[j]; im[j] = 0.f; }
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
    std::vector<float> lmel((size_t) frames * 128);
    for (uint32_t t = 0; t < frames; ++t) {
        const float * p = pow_spec.data() + (size_t) t * 257;
        for (uint32_t m = 0; m < 128; ++m) {
            const float * fb = fb_128x257 + (size_t) m * 257;
            float s = 0.f;
            for (uint32_t f = 0; f < 257; ++f) s += fb[f] * p[f];
            lmel[(size_t) t * 128 + m] = s;
        }
    }
#endif
    for (size_t i = 0; i < (size_t) frames * 128; ++i) lmel[i] = logf(lmel[i] + 1e-5f);
    for (uint32_t m = 0; m < 128; ++m) {
        double sum = 0.0;
        for (uint32_t t = 0; t < frames; ++t) sum += lmel[(size_t) t * 128 + m];
        const float mean = (float) (sum / (double) frames);
        double var = 0.0;
        for (uint32_t t = 0; t < frames; ++t) {
            const double d = (double) lmel[(size_t) t * 128 + m] - (double) mean;
            var += d * d;
        }
        const float inv = 1.f / (sqrtf((float) (var / (double) frames)) + 1e-5f);
        for (uint32_t t = 0; t < frames; ++t)
            mel_out[(size_t) t * 128 + m] = (lmel[(size_t) t * 128 + m] - mean) * inv;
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

inline bool parse_ane_enabled(const char * env_ane, bool has_metal_only_flags) {
    if (has_metal_only_flags) return false;
    return parse_bool_env(env_ane, true);
}

inline std::vector<uint32_t> parse_ane_buckets(const char * env_buckets, uint32_t max_frames) {
    const uint32_t cap = std::min<uint32_t>(max_frames, 1024u);
    std::vector<uint32_t> out;
    if (cap < 16u) return out;
    if (env_buckets && *env_buckets) {
        const char * p = env_buckets;
        while (*p) {
            while (*p == ' ' || *p == ',' || *p == '\t') ++p;
            if (!*p) break;
            char * end = nullptr;
            const unsigned long v = strtoul(p, &end, 10);
            if (end == p) break;
            p = end;
            if (v >= 16ul && v <= cap) out.push_back((uint32_t) v);
        }
    } else {
        for (uint32_t b : { 64u, 192u })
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

inline void pack_mel_f16(const float * mel_f32, uint32_t Tm, uint32_t Tmb, uint32_t F0,
                         uint16_t * dst_f16, size_t row_stride, size_t col_stride) {
    const uint32_t nvalid = std::min(Tm, Tmb);
    for (uint32_t t = 0; t < nvalid; ++t) {
        const float * src = mel_f32 + (size_t) t * F0;
        uint16_t * dst = dst_f16 + (size_t) t * row_stride;
        if (col_stride == 1) {
            for (uint32_t f = 0; f < F0; ++f) dst[f] = f32_to_f16(src[f]);
        } else {
            for (uint32_t f = 0; f < F0; ++f) dst[(size_t) f * col_stride] = f32_to_f16(src[f]);
        }
    }
    for (uint32_t t = nvalid; t < Tmb; ++t) {
        uint16_t * dst = dst_f16 + (size_t) t * row_stride;
        if (col_stride == 1) {
            memset(dst, 0, (size_t) F0 * sizeof(uint16_t));
        } else {
            for (uint32_t f = 0; f < F0; ++f) dst[(size_t) f * col_stride] = 0u;
        }
    }
}

inline bool unpack_f16_to_f32_checked(const uint16_t * src_f16, uint32_t Tv, uint32_t cols,
                                      size_t row_stride, size_t col_stride, float * dst_f32) {
    for (uint32_t t = 0; t < Tv; ++t) {
        const uint16_t * src = src_f16 + (size_t) t * row_stride;
        float * dst = dst_f32 + (size_t) t * cols;
        if (col_stride == 1) {
            for (uint32_t c = 0; c < cols; ++c) {
                const uint16_t h = src[c];
                if ((h & 0x7C00u) == 0x7C00u) return false;
                dst[c] = f16_to_f32(h);
            }
        } else {
            for (uint32_t c = 0; c < cols; ++c) {
                const uint16_t h = src[(size_t) c * col_stride];
                if ((h & 0x7C00u) == 0x7C00u) return false;
                dst[c] = f16_to_f32(h);
            }
        }
    }
    return true;
}

inline bool unpack_f32_checked(const float * src_f32, uint32_t Tv, uint32_t cols,
                               size_t row_stride, size_t col_stride, float * dst_f32) {
    for (uint32_t t = 0; t < Tv; ++t) {
        const float * src = src_f32 + (size_t) t * row_stride;
        float * dst = dst_f32 + (size_t) t * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            const float v = src[(size_t) c * col_stride];
            if (!std::isfinite(v)) return false;
            dst[c] = v;
        }
    }
    return true;
}

inline std::string cache_model_name(const std::string & base_path, bool use_int8, uint32_t Tb,
                                    uint64_t weight_fp, const std::string & os_ver) {
    char fpbuf[24];
    snprintf(fpbuf, sizeof(fpbuf), "%016llx", (unsigned long long) weight_fp);
    return base_path + ".ane." + (use_int8 ? "int8" : "fp16") + ".b" + std::to_string(Tb) +
           ".v1." + fpbuf + "." + os_ver + ".mlmodelc";
}

}  // namespace pa_ane
