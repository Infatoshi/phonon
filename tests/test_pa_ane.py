"""Tests for the Core ML Neural Engine Parakeet encoder emitter and runtime helpers."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "engine" / "asr" / "pa_ane_mil.hpp"

_DRIVER_SRC = r'''
#include "pa_ane_mil.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace pa_ane;

static void fill_weights(const EncoderConfig & cfg, std::vector<uint16_t> & buf,
                         std::map<std::string, uint32_t> & woff, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> pos_dist(0.5f, 1.5f);
    auto add = [&](const std::string & name, size_t n, bool positive = false) {
        while (buf.size() % 128) buf.push_back(0);
        woff[name] = (uint32_t) buf.size();
        for (size_t i = 0; i < n; ++i) buf.push_back(f32_to_f16(positive ? pos_dist(rng) : dist(rng)));
    };
    const uint32_t C = cfg.C, D = cfg.D, H = cfg.H, hd = D / H, FF = cfg.FF, K = cfg.K, HDd = cfg.HDd, F3 = cfg.F0 / 8;
    const std::string pe = "encoder.pre_encode.";
    add(pe + "conv.0.weight", C * 9); add(pe + "conv.0.bias", C);
    add(pe + "conv.2.weight", C * 9); add(pe + "conv.2.bias", C);
    add(pe + "conv.3.weight", C * C); add(pe + "conv.3.bias", C);
    add(pe + "conv.5.weight", C * 9); add(pe + "conv.5.bias", C);
    add(pe + "conv.6.weight", C * C); add(pe + "conv.6.bias", C);
    add(pe + "out.weight", D * C * F3); add(pe + "out.bias", D);
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const std::string L = "encoder.layers." + std::to_string(l) + ".";
        add(L + "norm_feed_forward1.weight", D, true); add(L + "norm_feed_forward1.bias", D);
        add(L + "feed_forward1.linear1.weight", FF * D); add(L + "feed_forward1.linear2.weight", D * FF);
        add(L + "norm_self_att.weight", D, true); add(L + "norm_self_att.bias", D);
        add(L + "self_attn.linear_q.weight", D * D);
        add(L + "self_attn.linear_k.weight", D * D);
        add(L + "self_attn.linear_v.weight", D * D);
        add(L + "self_attn.linear_pos.weight", D * D);
        add(L + "self_attn.linear_out.weight", D * D);
        add(L + "self_attn.pos_bias_u", H * hd); add(L + "self_attn.pos_bias_v", H * hd);
        add(L + "norm_conv.weight", D, true); add(L + "norm_conv.bias", D);
        add(L + "conv.pointwise_conv1.weight", 2 * D * D);
        add(L + "conv.depthwise_conv.weight", D * K);
        add(L + "conv.batch_norm.weight", D, true); add(L + "conv.batch_norm.bias", D);
        add(L + "conv.batch_norm.running_mean", D); add(L + "conv.batch_norm.running_var", D, true);
        add(L + "conv.pointwise_conv2.weight", D * D);
        add(L + "norm_feed_forward2.weight", D, true); add(L + "norm_feed_forward2.bias", D);
        add(L + "feed_forward2.linear1.weight", FF * D); add(L + "feed_forward2.linear2.weight", D * FF);
        add(L + "norm_out.weight", D, true); add(L + "norm_out.bias", D);
    }
    add("joint.enc.weight", HDd * D); add("joint.enc.bias", HDd);
}

int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    const std::string mode = argv[1];
    if (mode == "selftest") {
        // Env & bucket helpers
        assert(parse_ane_mode(nullptr, false) == AneMode::Auto);
        assert(parse_ane_mode("", false) == AneMode::Auto);
        assert(parse_ane_mode("1", false) == AneMode::Force);
        assert(parse_ane_mode("on", false) == AneMode::Force);
        assert(parse_ane_mode("0", false) == AneMode::Off);
        assert(parse_ane_mode("off", false) == AneMode::Off);
        assert(parse_ane_mode("FALSE", false) == AneMode::Off);
        assert(parse_ane_mode("no", false) == AneMode::Off);
        assert(parse_ane_mode("1", true) == AneMode::Off);
        assert(parse_ane_mode(nullptr, true) == AneMode::Off);

        for (const char * b : { "Apple M4", "Apple M4 Max", "Apple M5 Pro", "Apple M10", "Apple A17 Pro", "Apple A18 Pro" })
            assert(has_fast_int8_ane(b));
        for (const char * b : { "Apple M1", "Apple M3 Max", "Apple M1 (Virtual)", "Apple A16", "Apple processor",
                                "Intel(R) Core(TM) i7-8700B CPU @ 3.20GHz", "" })
            assert(!has_fast_int8_ane(b));
        assert(!has_fast_int8_ane(nullptr));

        assert(parse_weight_mode(nullptr, nullptr, WeightMode::A8W8) == WeightMode::A8W8);
        assert(parse_weight_mode("", "", WeightMode::Int8) == WeightMode::Int8);
        assert(parse_weight_mode(nullptr, "1", WeightMode::A8W8) == WeightMode::Fp16);
        assert(parse_weight_mode(nullptr, "0", WeightMode::A8W8) == WeightMode::Int8);
        assert(parse_weight_mode("lut6", "1", WeightMode::A8W8) == WeightMode::Lut6);
        assert(parse_weight_mode("LUT4", nullptr, WeightMode::A8W8) == WeightMode::Lut4);
        assert(parse_weight_mode("int8", nullptr, WeightMode::A8W8) == WeightMode::Int8);
        assert(parse_weight_mode("a8w8", nullptr, WeightMode::A8W8) == WeightMode::A8W8);
        assert(parse_weight_mode("lut8", nullptr, WeightMode::A8W8) == WeightMode::Lut8);
        assert(parse_weight_mode("fp16", nullptr, WeightMode::A8W8) == WeightMode::Fp16);
        assert(parse_lut_group(nullptr) == 64u);
        assert(parse_lut_group("0") == 0u);
        assert(parse_lut_group("16") == 16u);
        assert(parse_lut_group("99999") == 4096u);

        const auto def_b = parse_ane_buckets(nullptr, 1024, AneMode::Force);
        assert(def_b.size() == 3 && def_b[0] == 32 && def_b[1] == 64 && def_b[2] == 192);
        assert(select_bucket(def_b, 0) == -1);
        assert(select_bucket(def_b, 15) == 0);
        assert(select_bucket(def_b, 32) == 0);
        assert(select_bucket(def_b, 33) == 1);
        assert(select_bucket(def_b, 64) == 1);
        assert(select_bucket(def_b, 65) == 2);
        assert(select_bucket(def_b, 192) == 2);
        assert(select_bucket(def_b, 193) == -1);

        const auto custom_b = parse_ane_buckets("16, 192, 32, 64, 64, 384, 9999", 512, AneMode::Auto);
        assert(custom_b.size() == 4 && custom_b[0] == 32 && custom_b[1] == 64 && custom_b[2] == 192 && custom_b[3] == 384);
        const auto small_cap = parse_ane_buckets(nullptr, 32, AneMode::Force);
        assert(small_cap.size() == 1 && small_cap[0] == 32);
        assert(parse_ane_buckets(nullptr, 24, AneMode::Force).empty());
        const auto auto_b = parse_ane_buckets(nullptr, 1024, AneMode::Auto);
        assert(auto_b.size() == 1 && auto_b[0] == kAutoBucket && kAutoMinFrames <= kAutoBucket);
        assert(parse_ane_buckets(nullptr, 128, AneMode::Auto).empty());

        assert(cache_model_name("/m/model.safetensors", WeightMode::Fp16, 64, false, false, 64, 0x1234abcdULL, "15.6.0") ==
               "/m/model.safetensors.ane.fp16.b64.v3.000000001234abcd.15.6.0.mlmodelc");
        assert(cache_model_name("/m/model.safetensors", WeightMode::Int8, 64, false, true, 64, 0x1234abcdULL, "14.5.0") ==
               "/m/model.safetensors.ane.int8.b64.v3x.000000001234abcd.14.5.0.mlmodelc");
        assert(cache_model_name("/m/model.safetensors", WeightMode::Lut6, 64, true, false, 192, 0x1234abcdULL, "15.6.0") ==
               "/m/model.safetensors.ane.lut6g64.b192.v3.000000001234abcd.15.6.0.mlmodelc");
        assert(cache_model_name("/m/model.safetensors", WeightMode::Lut4, 64, false, true, 32, 0x1234abcdULL, "14.5.0") ==
               "/m/model.safetensors.ane.lut4.b32.v3x.000000001234abcd.14.5.0.mlmodelc");

        // Mask filling & channels-first strided IOSurface-like pack/unpack + NaN/Inf guard
        std::vector<uint16_t> m1(32 * 2, 0xFFFFu), m2(16 * 2, 0xFFFFu), me(8 * 2, 0xFFFFu), ab(8 * 2, 0xFFFFu);
        fill_bucket_masks(11, 8, m1.data(), 2, m2.data(), 2, me.data(), 2, ab.data(), 2);
        // Tm=11 -> V1=6, V2=3, Tv=2
        for (uint32_t t = 0; t < 32; ++t) assert(f16_to_f32(m1[t * 2]) == (t < 6 ? 1.f : 0.f));
        for (uint32_t t = 0; t < 16; ++t) assert(f16_to_f32(m2[t * 2]) == (t < 3 ? 1.f : 0.f));
        for (uint32_t t = 0; t < 8; ++t) {
            assert(f16_to_f32(me[t * 2]) == (t < 2 ? 1.f : 0.f));
            assert(f16_to_f32(ab[t * 2]) == (t < 2 ? 0.f : -1e4f));
        }

        const uint32_t F0 = 4, Tm = 2, Tmb = 6, fstride = 8;
        std::vector<float> mel = { 1.f, -2.f, 0.5f, 3.25f, -0.25f, 4.f, 0.f, 1.5f };
        std::vector<uint16_t> packed(F0 * fstride, 0xBEEFu);
        pack_mel_f16_cf(mel.data(), Tm, Tmb, F0, packed.data(), fstride, 1);
        for (uint32_t f = 0; f < F0; ++f) {
            for (uint32_t t = 0; t < Tmb; ++t) {
                const float exp = t < Tm ? mel[t * F0 + f] : 0.f;
                assert(fabsf(f16_to_f32(packed[f * fstride + t]) - exp) < 1e-3f);
            }
        }
        std::vector<float> unpacked(Tmb * F0, 99.f);
        assert(unpack_cf_f16_to_f32_checked(packed.data(), Tmb, F0, fstride, 1, unpacked.data()));
        for (size_t i = 0; i < mel.size(); ++i) assert(fabsf(unpacked[i] - mel[i]) < 1e-3f);
        for (size_t i = mel.size(); i < unpacked.size(); ++i) assert(unpacked[i] == 0.f);

        // NaN and Inf must be rejected by unpack_cf_f16_to_f32_checked
        packed[2 * fstride + 1] = 0x7E00u;  // quiet NaN at c=2, t=1
        assert(!unpack_cf_f16_to_f32_checked(packed.data(), Tm, F0, fstride, 1, unpacked.data()));
        packed[2 * fstride + 1] = 0x7C00u;  // +Inf
        assert(!unpack_cf_f16_to_f32_checked(packed.data(), Tm, F0, fstride, 1, unpacked.data()));
        packed[2 * fstride + 1] = 0xFC00u;  // -Inf
        assert(!unpack_cf_f16_to_f32_checked(packed.data(), Tm, F0, fstride, 1, unpacked.data()));
        release_logmel_scratch();
        return 0;
    }
    if (mode == "palettize") {  // in.f16 rows cols nbits group_rows out.f16 -> dequantized weights
        const size_t rows = strtoul(argv[3], nullptr, 10), cols = strtoul(argv[4], nullptr, 10);
        const uint32_t nbits = (uint32_t) atoi(argv[5]);
        std::vector<uint16_t> w(rows * cols), lut, out(rows * cols);
        std::ifstream inf(argv[2], std::ios::binary);
        inf.read((char *) w.data(), (std::streamsize) (w.size() * 2));
        std::vector<uint8_t> packed;
        size_t ng = 0;
        palettize_lut_f16(w.data(), rows, cols, nbits, strtoul(argv[6], nullptr, 10), packed, lut, ng);
        for (size_t i = 0; i < w.size(); ++i) {
            const size_t bit = i * nbits, bi = bit / 8, bo = bit % 8;
            uint32_t v = packed[bi] >> bo;
            if (bo + nbits > 8) v |= (uint32_t) packed[bi + 1] << (8 - bo);
            out[i] = lut[(i / cols / (rows / ng)) * ((size_t) 1 << nbits) + (v & ((1u << nbits) - 1u))];
        }
        std::ofstream of(argv[7], std::ios::binary);
        of.write((const char *) out.data(), (std::streamsize) (out.size() * 2));
        return 0;
    }
    if (mode == "f16") {
        std::ifstream inf(argv[2], std::ios::binary);
        inf.seekg(0, std::ios::end); size_t nb = (size_t) inf.tellg(); inf.seekg(0);
        std::vector<float> xs(nb / 4);
        inf.read((char *) xs.data(), (std::streamsize) nb);
        std::vector<uint16_t> hs(xs.size());
        std::vector<float> rt(xs.size());
        for (size_t i = 0; i < xs.size(); ++i) { hs[i] = f32_to_f16(xs[i]); rt[i] = f16_to_f32(hs[i]); }
        std::ofstream oh(argv[3], std::ios::binary);
        oh.write((const char *) hs.data(), (std::streamsize) (hs.size() * 2));
        std::ofstream orf(argv[4], std::ios::binary);
        orf.write((const char *) rt.data(), (std::streamsize) (rt.size() * 4));
        return 0;
    }
    if (mode == "mini") {
        const std::string out_dir = argv[2];
        EncoderConfig cfg{16, 16, 32, 4, 64, 9, 2, 24};
        std::vector<uint16_t> buf;
        std::map<std::string, uint32_t> woff;
        fill_weights(cfg, buf, woff, 12345);
        std::ofstream wf(out_dir + "/weights.bin", std::ios::binary);
        wf.write((const char *) buf.data(), (std::streamsize) (buf.size() * 2));
        std::ofstream mf(out_dir + "/weights.idx");
        for (const auto & kv : woff) mf << kv.first << " " << kv.second << "\n";
        bool ok = true;
        ok &= build_parakeet_mlpackage(out_dir + "/fp16.mlpackage", buf.data(), woff, 8, WeightMode::Fp16, true, 64, false, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/fp16_serve.mlpackage", buf.data(), woff, 8, WeightMode::Fp16, false, 64, false, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/int8.mlpackage", buf.data(), woff, 8, WeightMode::Int8, true, 64, false, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/lut6_c7.mlpackage", buf.data(), woff, 8, WeightMode::Lut6, true, 0, false, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/lut4_c7.mlpackage", buf.data(), woff, 8, WeightMode::Lut4, true, 0, false, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/lut6_c8.mlpackage", buf.data(), woff, 8, WeightMode::Lut6, true, 16, true, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/lut4_c8.mlpackage", buf.data(), woff, 8, WeightMode::Lut4, true, 16, true, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/lut8_c7.mlpackage", buf.data(), woff, 8, WeightMode::Lut8, true, 0, false, cfg);
        ok &= build_parakeet_mlpackage(out_dir + "/lut8_c8.mlpackage", buf.data(), woff, 8, WeightMode::Lut8, true, 16, true, cfg);
        std::vector<float> a8(cfg.n_layers * kA8Slots, 0.05f);
        std::ifstream sf(out_dir + "/a8.f32", std::ios::binary);
        if (sf.good()) sf.read((char *) a8.data(), (std::streamsize) (a8.size() * 4));
        ok &= build_parakeet_mlpackage(out_dir + "/a8w8.mlpackage", buf.data(), woff, 8, WeightMode::A8W8, true, 64, false, cfg, nullptr, a8.data());
        ok &= !build_parakeet_mlpackage(out_dir + "/noscale.mlpackage", buf.data(), woff, 8, WeightMode::A8W8, true, 64, false, cfg);
        return ok ? 0 : 1;
    }
    if (mode == "logmel") {
        std::ifstream wf(argv[2], std::ios::binary);
        wf.seekg(0, std::ios::end); size_t wbytes = (size_t) wf.tellg(); wf.seekg(0);
        std::vector<float> wav(wbytes / 4);
        wf.read((char *) wav.data(), (std::streamsize) wbytes);
        std::ifstream ff(argv[3], std::ios::binary);
        std::vector<float> fb(128 * 257);
        ff.read((char *) fb.data(), (std::streamsize) (fb.size() * 4));
        const uint32_t frames = ((uint32_t) wav.size() + 272) / 160;
        std::vector<float> mel((size_t) frames * 128);
        compute_logmel_cpu(wav.data(), (uint32_t) wav.size(), fb.data(), frames, mel.data());
        std::ofstream of(argv[4], std::ios::binary);
        of.write((const char *) mel.data(), (std::streamsize) (mel.size() * 4));
        return 0;
    }
    return 2;
}
'''


@pytest.fixture(scope="module")
def ane_driver(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cxx = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
    if not cxx:
        pytest.skip("no C++17 compiler available")
    work = tmp_path_factory.mktemp("pa_ane_driver")
    src = work / "driver.cpp"
    exe = work / "driver"
    src.write_text(_DRIVER_SRC, encoding="utf-8")
    cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{HEADER.parent}", str(src), "-o", str(exe)]
    if sys.platform == "darwin":
        cmd += ["-framework", "Accelerate"]
    subprocess.run(cmd, check=True)
    return exe


# Minimal pure-Python proto3 wire reader (zero external protobuf/coremltools dependency for CI).
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    pos = 0
    out: list[tuple[int, int, int | bytes]] = []
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            v, pos = _read_varint(buf, pos)
            out.append((field, wire, v))
        elif wire == 2:
            n, pos = _read_varint(buf, pos)
            out.append((field, wire, buf[pos : pos + n]))
            pos += n
        else:
            raise AssertionError(f"unexpected proto wire type {wire}")
    return out


def _packed_varints(buf: bytes, signed32: bool = False) -> list[int]:
    pos = 0
    vals = []
    while pos < len(buf):
        v, pos = _read_varint(buf, pos)
        if signed32:
            v &= 0xFFFFFFFF
            if v >= 0x80000000:
                v -= 0x100000000
        vals.append(v)
    return vals


def _read_milblob_v2(path: Path) -> dict[int, tuple[int, bytes, int]]:
    raw = path.read_bytes()
    count, ver = struct.unpack_from("<II", raw, 0)
    assert ver == 2 and count > 0
    blobs: dict[int, tuple[int, bytes, int]] = {}
    pos = 64
    for _ in range(count):
        assert pos % 64 == 0
        sentinel, dtype, sz, data_off, pad_bits = struct.unpack_from("<IIQQQ", raw, pos)
        assert sentinel == 0xDEADBEEF
        assert data_off == pos + 64
        assert data_off + sz <= len(raw)
        assert raw[pos + 32 : pos + 64] == b"\x00" * 32
        blobs[pos] = (dtype, raw[data_off : data_off + sz], pad_bits)
        pos = ((data_off + sz + 63) // 64) * 64
    assert len(blobs) == count
    return blobs


def _unpack_subbyte_lsb(data: bytes, count: int, nbits: int) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    if nbits == 8:
        return arr[:count]
    if nbits == 4:
        out = np.empty(len(arr) * 2, dtype=np.uint8)
        out[0::2] = arr & 0x0F
        out[1::2] = arr >> 4
        return out[:count]
    out = np.empty(count, dtype=np.uint8)
    mask = (1 << nbits) - 1
    for i in range(count):
        bit = i * nbits
        bi, bo = bit >> 3, bit & 7
        v = int(arr[bi]) >> bo
        if bo + nbits > 8:
            v |= int(arr[bi + 1]) << (8 - bo)
        out[i] = v & mask
    return out


def _parse_tensor_type(vt_bytes: bytes) -> tuple[int, tuple[int, ...]]:
    tt_bytes = next(v for f, w, v in _parse_fields(vt_bytes) if f == 1 and w == 2)
    dt = 0
    dims = []
    for f, w, v in _parse_fields(tt_bytes):
        if f == 1 and w == 0:
            dt = int(v)
        elif f == 3 and w == 2:
            cd_bytes = next(cv for cf, cw, cv in _parse_fields(v) if cf == 1 and cw == 2)
            sz = next((int(sv) for sf, sw, sv in _parse_fields(cd_bytes) if sf == 1 and sw == 0), 0)
            dims.append(sz)
    return dt, tuple(dims)


def _decode_mil_value(val_bytes: bytes, blobs: dict[int, tuple[int, bytes, int]]):
    fields = _parse_fields(val_bytes)
    vt_bytes = next(v for f, w, v in fields if f == 2 and w == 2)
    dt, shape = _parse_tensor_type(vt_bytes)
    bf = next((v for f, w, v in fields if f == 5 and w == 2), None)
    if bf is not None:
        fname = ""
        offset = 0
        for f, w, v in _parse_fields(bf):
            if f == 1 and w == 2:
                fname = v.decode("utf-8")
            elif f == 2 and w == 0:
                offset = int(v)
        assert fname == "@model_path/weights/weight.bin"
        bdtype, data, pad_bits = blobs[offset]
        if dt == 10:  # FLOAT16
            assert bdtype == 1 and pad_bits == 0
            return np.frombuffer(data, dtype=np.float16).reshape(shape)
        if dt == 21:  # INT8
            assert bdtype == 4 and pad_bits == 0
            return np.frombuffer(data, dtype=np.int8).reshape(shape)
        if dt == 31:  # UINT8
            assert bdtype == 3 and pad_bits == 0
            return np.frombuffer(data, dtype=np.uint8).reshape(shape)
        if dt in (35, 38):  # UINT4 / UINT6
            nbits = 4 if dt == 35 else 6
            assert bdtype == (11 if nbits == 4 else 13)
            count = int(np.prod(shape))
            rem = (count * nbits) % 8
            assert pad_bits == ((8 - rem) if rem else 0)
            return _unpack_subbyte_lsb(data, count, nbits).reshape(shape)
        raise AssertionError(f"unexpected blob dt {dt}")
    iv = next(v for f, w, v in fields if f == 3 and w == 2)
    tv = next(v for f, w, v in _parse_fields(iv) if f == 1 and w == 2)
    tv_fields = {f: v for f, w, v in _parse_fields(tv) if w == 2}
    if dt == 2:  # STRING
        ss = [v.decode("utf-8") for f, w, v in _parse_fields(tv_fields[4]) if f == 1 and w == 2]
        return ss[0] if not shape else ss
    if dt == 23:  # INT32
        raw_i = next(v for f, w, v in _parse_fields(tv_fields[2]) if f == 1 and w == 2)
        arr = np.array(_packed_varints(raw_i, signed32=True), dtype=np.int32)
        return int(arr[0]) if not shape else arr.reshape(shape)
    if dt == 33:  # UINT32
        raw_bytes = next(v for f, w, v in _parse_fields(tv_fields[7]) if f == 1 and w == 2)
        arr = np.frombuffer(raw_bytes, dtype=np.uint32)
        return int(arr[0]) if not shape else arr.reshape(shape)
    if dt == 1:  # BOOL
        raw_b = next(v for f, w, v in _parse_fields(tv_fields[3]) if f == 1 and w == 2)
        arr = np.array([bool(x) for x in raw_b], dtype=bool)
        return bool(arr[0]) if not shape else arr.reshape(shape)
    if dt == 10:  # FLOAT16
        raw_bytes = next(v for f, w, v in _parse_fields(tv_fields[7]) if f == 1 and w == 2)
        arr = np.frombuffer(raw_bytes, dtype=np.float16)
        return np.float16(arr[0]) if not shape else arr.reshape(shape)
    if dt == 21:  # INT8
        raw_bytes = next(v for f, w, v in _parse_fields(tv_fields[7]) if f == 1 and w == 2)
        arr = np.frombuffer(raw_bytes, dtype=np.int8)
        return np.int8(arr[0]) if not shape else arr.reshape(shape)
    raise AssertionError(f"unhandled MIL immediate dt {dt}")


def _eval_mlpackage(
    pkg_dir: Path,
    inputs_np: dict[str, np.ndarray],
    expected_spec: int = 8,
    expected_outputs: tuple[str, ...] = ("joint_enc", "encoder_out"),
    capture: list[float] | None = None,
):
    manifest = json.loads((pkg_dir / "Manifest.json").read_text(encoding="utf-8"))
    assert manifest["fileFormatVersion"] == "1.0.0"
    root_id = manifest["rootModelIdentifier"]
    assert root_id in manifest["itemInfoEntries"]
    for entry in manifest["itemInfoEntries"].values():
        assert (pkg_dir / "Data" / entry["path"]).exists()

    blobs = _read_milblob_v2(pkg_dir / "Data/com.apple.CoreML/weights/weight.bin")
    model_fields = _parse_fields((pkg_dir / "Data/com.apple.CoreML/model.mlmodel").read_bytes())
    spec_ver = next(int(v) for f, w, v in model_fields if f == 1 and w == 0)
    assert spec_ver == expected_spec
    prog_bytes = next(v for f, w, v in model_fields if f == 502 and w == 2)
    fn_entry = next(v for f, w, v in _parse_fields(prog_bytes) if f == 2 and w == 2)
    fn_name = next(v.decode("utf-8") for f, w, v in _parse_fields(fn_entry) if f == 1 and w == 2)
    assert fn_name == "main"
    fn_bytes = next(v for f, w, v in _parse_fields(fn_entry) if f == 2 and w == 2)
    bse_bytes = next(v for f, w, v in _parse_fields(fn_bytes) if f == 3 and w == 2)
    opset = next(v.decode("utf-8") for f, w, v in _parse_fields(bse_bytes) if f == 1 and w == 2)
    assert opset == ("CoreML8" if expected_spec == 9 else "CoreML7")
    blk_bytes = next(v for f, w, v in _parse_fields(bse_bytes) if f == 2 and w == 2)
    blk_fields = _parse_fields(blk_bytes)
    blk_outputs = [v.decode("utf-8") for f, w, v in blk_fields if f == 2 and w == 2]
    assert tuple(blk_outputs) == expected_outputs

    env = {k: v.astype(np.float16) for k, v in inputs_np.items()}
    op_counts: dict[str, int] = {}
    n_ops = 0
    for f, w, op_bytes in blk_fields:
        if f != 3 or w != 2:
            continue
        n_ops += 1
        op_fields = _parse_fields(op_bytes)
        op_type = next(v.decode("utf-8") for of, ow, v in op_fields if of == 1 and ow == 2)
        op_counts[op_type] = op_counts.get(op_type, 0) + 1
        ins: dict[str, str] = {}
        val_ins: dict[str, bytes] = {}
        outs: list[tuple[str, tuple[int, ...]]] = []
        attrs: dict[str, bytes] = {}
        for of, ow, ov in op_fields:
            if of == 2 and ow == 2:
                ef = _parse_fields(ov)
                k = next(v.decode("utf-8") for kf, kw, v in ef if kf == 1 and kw == 2)
                arg = next(v for kf, kw, v in ef if kf == 2 and kw == 2)
                bind = next(v for af, aw, v in _parse_fields(arg) if af == 1 and aw == 2)
                bfields = _parse_fields(bind)
                vname = next((v.decode("utf-8") for bf, bw, v in bfields if bf == 1 and bw == 2), None)
                if vname is not None:
                    ins[k] = vname
                else:
                    val_ins[k] = next(v for bf, bw, v in bfields if bf == 2 and bw == 2)
            elif of == 3 and ow == 2:
                nf = _parse_fields(ov)
                oname = next(v.decode("utf-8") for kf, kw, v in nf if kf == 1 and kw == 2)
                vt = next(v for kf, kw, v in nf if kf == 2 and kw == 2)
                _, oshape = _parse_tensor_type(vt)
                outs.append((oname, oshape))
            elif of == 5 and ow == 2:
                ef = _parse_fields(ov)
                k = next(v.decode("utf-8") for kf, kw, v in ef if kf == 1 and kw == 2)
                val = next(v for kf, kw, v in ef if kf == 2 and kw == 2)
                attrs[k] = val

        if op_type == "const":
            env[outs[0][0]] = _decode_mil_value(attrs["val"], blobs)
        elif op_type == "constexpr_affine_dequantize":
            q = _decode_mil_value(attrs["quantized_data"], blobs).astype(np.float32)
            sc = _decode_mil_value(attrs["scale"], blobs).astype(np.float32)
            zp = np.float32(_decode_mil_value(attrs["zero_point"], blobs))
            assert _decode_mil_value(attrs["axis"], blobs) == 0
            sc_view = sc.reshape((sc.shape[0],) + (1,) * (q.ndim - 1))
            env[outs[0][0]] = ((q - zp) * sc_view).astype(np.float16)
        elif op_type == "constexpr_lut_to_dense":
            if expected_spec == 9:
                idx = _decode_mil_value(val_ins["indices"], blobs)
                lut = _decode_mil_value(val_ins["lut"], blobs)
                ng = lut.shape[0]
                assert idx.ndim == 4 and lut.ndim == 6 and lut.shape[1:4] == (1, 1, 1) and lut.shape[5] == 1
                rows = idx.shape[0]
                assert rows % ng == 0
                gr = rows // ng
                out = np.empty(idx.shape, dtype=np.float16)
                for g in range(ng):
                    out[g * gr : (g + 1) * gr] = lut[g, 0, 0, 0, :, 0][idx[g * gr : (g + 1) * gr]]
                env[outs[0][0]] = out
            else:
                packed = _decode_mil_value(attrs["indices"], blobs)
                lut = _decode_mil_value(attrs["lut"], blobs)
                shape = tuple(int(d) for d in _decode_mil_value(attrs["shape"], blobs))
                nbits = len(lut).bit_length() - 1
                idx = _unpack_subbyte_lsb(packed.tobytes(), int(np.prod(shape)), nbits).reshape(shape)
                env[outs[0][0]] = lut[idx]
        elif op_type == "conv":
            x = env[ins["x"]].astype(np.float32)
            wt = env[ins["weight"]].astype(np.float32)
            co = wt.shape[0]
            b = env[ins["bias"]].astype(np.float32) if "bias" in ins else np.zeros(co, dtype=np.float32)
            strides = env[ins["strides"]]
            pad = env[ins["pad"]]
            groups = int(env[ins["groups"]])
            assert x.ndim == 4
            n_b, ci, hi, wi = x.shape
            _, _, kh, kw = wt.shape
            pt, pb, pl, pr = (int(z) for z in pad)
            sh, sw = (int(z) for z in strides)
            if kh == 1 and kw == 1 and sh == 1 and sw == 1 and (pt | pb | pl | pr) == 0 and groups == 1:
                y = np.einsum("nchw,oc->nohw", x, wt[:, :, 0, 0]) + b[None, :, None, None]
            else:
                xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
                ho = (hi + pt + pb - kh) // sh + 1
                wo = (wi + pl + pr - kw) // sw + 1
                y = np.zeros((n_b, co, ho, wo), dtype=np.float32)
                cg_in, cg_out = ci // groups, co // groups
                for g in range(groups):
                    for c_local in range(cg_out):
                        oc = g * cg_out + c_local
                        for oh in range(ho):
                            for ow in range(wo):
                                sl = xp[0, g * cg_in : (g + 1) * cg_in, oh * sh : oh * sh + kh, ow * sw : ow * sw + kw]
                                y[0, oc, oh, ow] = np.sum(sl * wt[oc]) + b[oc]
            env[outs[0][0]] = y.astype(np.float16)
        elif op_type == "relu":
            env[outs[0][0]] = np.maximum(env[ins["x"]], np.float16(0.0))
        elif op_type == "silu":
            x = env[ins["x"]].astype(np.float32)
            env[outs[0][0]] = (x / (1.0 + np.exp(-x))).astype(np.float16)
        elif op_type == "sigmoid":
            x = env[ins["x"]].astype(np.float32)
            env[outs[0][0]] = (1.0 / (1.0 + np.exp(-x))).astype(np.float16)
        elif op_type == "add":
            env[outs[0][0]] = (env[ins["x"]].astype(np.float32) + env[ins["y"]].astype(np.float32)).astype(np.float16)
        elif op_type == "mul":
            env[outs[0][0]] = (env[ins["x"]].astype(np.float32) * env[ins["y"]].astype(np.float32)).astype(np.float16)
        elif op_type == "reshape":
            env[outs[0][0]] = env[ins["x"]].reshape(tuple(int(d) for d in env[ins["shape"]]))
        elif op_type == "layer_norm":
            x = env[ins["x"]].astype(np.float32)
            axes = tuple(int(a) + x.ndim if int(a) < 0 else int(a) for a in env[ins["axes"]])
            bcast = tuple(x.shape[i] if i in axes else 1 for i in range(x.ndim))
            g = env[ins["gamma"]].astype(np.float32).reshape(bcast)
            b = env[ins["beta"]].astype(np.float32).reshape(bcast)
            eps = float(env[ins["epsilon"]])
            mean = x.mean(axis=axes, keepdims=True)
            var = np.maximum(((x - mean) ** 2).mean(axis=axes, keepdims=True), 0.0)
            env[outs[0][0]] = ((x - mean) / np.sqrt(var + eps) * g + b).astype(np.float16)
        elif op_type == "matmul":
            x = env[ins["x"]].astype(np.float32)
            y = env[ins["y"]].astype(np.float32)
            if bool(env[ins["transpose_x"]]):
                x = np.swapaxes(x, -1, -2)
            if bool(env[ins["transpose_y"]]):
                y = np.swapaxes(y, -1, -2)
            env[outs[0][0]] = np.matmul(x, y).astype(np.float16)
        elif op_type == "quantize":
            assert env[ins["output_dtype"]] == "int8" and int(env[ins["zero_point"]]) == 0
            x = env[ins["input"]].astype(np.float32)
            scaled = x / np.float32(env[ins["scale"]])
            if capture is not None:  # calibration: record the range, leave the value unrounded
                capture.append(float(np.abs(x).max()))
                env[outs[0][0]] = scaled
            else:
                env[outs[0][0]] = np.clip(np.rint(scaled), -128, 127).astype(np.int8)
        elif op_type == "dequantize":
            env[outs[0][0]] = (env[ins["input"]].astype(np.float32) * np.float32(env[ins["scale"]])).astype(np.float16)
        elif op_type == "softmax":
            x = env[ins["x"]].astype(np.float32)
            e = np.exp(x - x.max(axis=-1, keepdims=True))
            env[outs[0][0]] = (e / e.sum(axis=-1, keepdims=True)).astype(np.float16)
        elif op_type == "slice_by_index":
            beg = [int(z) for z in env[ins["begin"]]]
            end = [int(z) for z in env[ins["end"]]]
            env[outs[0][0]] = env[ins["x"]][tuple(slice(b, e) for b, e in zip(beg, end))]
        elif op_type == "split":
            parts = np.split(env[ins["x"]], int(env[ins["num_splits"]]), axis=int(env[ins["axis"]]))
            for (oname, _), part in zip(outs, parts):
                env[oname] = part
        else:
            raise AssertionError(f"unexpected MIL op {op_type}")

        for oname, oshape in outs:
            val = env[oname]
            if isinstance(val, np.ndarray):
                assert val.shape == oshape, f"{op_type} {oname}: {val.shape} != {oshape}"
    assert op_counts.get("transpose", 0) == 0
    assert op_counts.get("linear", 0) == 0
    assert n_ops > 150
    return {k: env[k].astype(np.float32) for k in expected_outputs}


def _ref_pa_metal_encoder(mel_valid: np.ndarray, wbuf: np.ndarray, woff: dict[str, int]):
    f0, ch, dim, heads, ff, ksz, nl, hdd = 16, 16, 32, 4, 64, 9, 2, 24
    hd = dim // heads

    def wt(name: str, shape: tuple[int, ...]) -> np.ndarray:
        off = woff[name]
        return wbuf[off : off + int(np.prod(shape))].astype(np.float32).reshape(shape)

    def sub_len(t: int) -> int:
        return (t - 1) // 2 + 1

    tm = mel_valid.shape[0]
    v1, v2, tv = sub_len(tm), sub_len(sub_len(tm)), sub_len(sub_len(sub_len(tm)))

    def subconv(x, w, b, to_len, fo_len, mode):
        ti, fi = x.shape[0], x.shape[1]
        y = np.zeros((to_len, fo_len, ch), dtype=np.float32)
        for t in range(to_len):
            for f in range(fo_len):
                for c in range(ch):
                    s = b[c]
                    for dt in range(3):
                        for df in range(3):
                            ti_i, fi_i = 2 * t + dt - 1, 2 * f + df - 1
                            if 0 <= ti_i < ti and 0 <= fi_i < fi:
                                s += w[c, dt, df] * (x[ti_i, fi_i] if mode == 0 else x[ti_i, fi_i, c])
                    y[t, f, c] = max(s, 0.0) if mode == 0 else s
        return y

    s1 = subconv(mel_valid, wt("encoder.pre_encode.conv.0.weight", (ch, 3, 3)), wt("encoder.pre_encode.conv.0.bias", (ch,)), v1, f0 // 2, 0)
    s2 = subconv(s1, wt("encoder.pre_encode.conv.2.weight", (ch, 3, 3)), wt("encoder.pre_encode.conv.2.bias", (ch,)), v2, f0 // 4, 1)
    s2 = np.maximum(s2 @ wt("encoder.pre_encode.conv.3.weight", (ch, ch)).T + wt("encoder.pre_encode.conv.3.bias", (ch,)), 0.0)
    s3 = subconv(s2, wt("encoder.pre_encode.conv.5.weight", (ch, 3, 3)), wt("encoder.pre_encode.conv.5.bias", (ch,)), tv, f0 // 8, 1)
    s3 = np.maximum(s3 @ wt("encoder.pre_encode.conv.6.weight", (ch, ch)).T + wt("encoder.pre_encode.conv.6.bias", (ch,)), 0.0)
    x = s3.transpose(0, 2, 1).reshape(tv, ch * (f0 // 8)) @ wt("encoder.pre_encode.out.weight", (dim, ch * (f0 // 8))).T + wt("encoder.pre_encode.out.bias", (dim,))

    def ln(a, pfx):
        m = a.mean(axis=-1, keepdims=True)
        v = np.maximum(((a - m) ** 2).mean(axis=-1, keepdims=True), 0.0)
        return (a - m) / np.sqrt(v + 1e-5) * wt(pfx + ".weight", (dim,)) + wt(pfx + ".bias", (dim,))

    def silu(a):
        return a / (1.0 + np.exp(-a))

    pt = 2 * tv - 1
    pos = np.zeros((pt, dim), dtype=np.float32)
    for r in range(pt):
        pv = tv - 1 - r
        for i in range(dim // 2):
            div = np.exp(2 * i * -(np.log(10000.0) / dim))
            pos[r, 2 * i] = np.sin(pv * div)
            pos[r, 2 * i + 1] = np.cos(pv * div)

    for l_idx in range(nl):
        lpfx = f"encoder.layers.{l_idx}."
        xn = ln(x, lpfx + "norm_feed_forward1")
        x = x + 0.5 * (silu(xn @ wt(lpfx + "feed_forward1.linear1.weight", (ff, dim)).T) @ wt(lpfx + "feed_forward1.linear2.weight", (dim, ff)).T)
        xn = ln(x, lpfx + "norm_self_att")
        q = (xn @ wt(lpfx + "self_attn.linear_q.weight", (dim, dim)).T).reshape(tv, heads, hd)
        k = (xn @ wt(lpfx + "self_attn.linear_k.weight", (dim, dim)).T).reshape(tv, heads, hd)
        v = (xn @ wt(lpfx + "self_attn.linear_v.weight", (dim, dim)).T).reshape(tv, heads, hd)
        p = (pos @ wt(lpfx + "self_attn.linear_pos.weight", (dim, dim)).T).reshape(pt, heads, hd)
        qu = q + wt(lpfx + "self_attn.pos_bias_u", (heads, hd))
        qv = q + wt(lpfx + "self_attn.pos_bias_v", (heads, hd))
        ao = np.zeros((tv, heads, hd), dtype=np.float32)
        for h in range(heads):
            sc = np.zeros((tv, tv), dtype=np.float32)
            for i in range(tv):
                for j in range(tv):
                    sc[i, j] = (np.dot(qu[i, h], k[j, h]) + np.dot(qv[i, h], p[tv - 1 - i + j, h])) / np.sqrt(hd)
            e = np.exp(sc - sc.max(axis=-1, keepdims=True))
            ao[:, h, :] = (e / e.sum(axis=-1, keepdims=True)) @ v[:, h, :]
        x = x + ao.reshape(tv, dim) @ wt(lpfx + "self_attn.linear_out.weight", (dim, dim)).T
        xn = ln(x, lpfx + "norm_conv")
        g = xn @ wt(lpfx + "conv.pointwise_conv1.weight", (2 * dim, dim)).T
        glu = g[:, :dim] * (1.0 / (1.0 + np.exp(-g[:, dim:])))
        dw = wt(lpfx + "conv.depthwise_conv.weight", (dim, ksz))
        cm = np.zeros((tv, dim), dtype=np.float32)
        for t in range(tv):
            for kk in range(ksz):
                tt = t + kk - ksz // 2
                if 0 <= tt < tv:
                    cm[t] += glu[tt] * dw[:, kk]
        cm = (cm - wt(lpfx + "conv.batch_norm.running_mean", (dim,))) / np.sqrt(wt(lpfx + "conv.batch_norm.running_var", (dim,)) + 1e-5) * wt(lpfx + "conv.batch_norm.weight", (dim,)) + wt(lpfx + "conv.batch_norm.bias", (dim,))
        x = x + silu(cm) @ wt(lpfx + "conv.pointwise_conv2.weight", (dim, dim)).T
        xn = ln(x, lpfx + "norm_feed_forward2")
        x = x + 0.5 * (silu(xn @ wt(lpfx + "feed_forward2.linear1.weight", (ff, dim)).T) @ wt(lpfx + "feed_forward2.linear2.weight", (dim, ff)).T)
        x = ln(x, lpfx + "norm_out")
    joint_e = x @ wt("joint.enc.weight", (hdd, dim)).T + wt("joint.enc.bias", (hdd,))
    return joint_e, x


def test_ane_helpers_masks_and_nan_guard(ane_driver: Path):
    subprocess.run([str(ane_driver), "selftest"], check=True)


def test_f16_conversion_matches_numpy_ieee754(ane_driver: Path, tmp_path: Path):
    vals = np.array(
        [
            0.0, -0.0, 1.0, -1.0, 0.5, 1e-5, 1e-7, 65504.0, -65504.0, 70000.0, -70000.0,
            np.float32(2**-24), np.float32(2**-14), np.float32(1.0 + 2**-11),
            np.float32(1.0 + 3 * 2**-11), np.inf, -np.inf, np.nan,
        ],
        dtype=np.float32,
    )
    rng = np.random.default_rng(1)
    vals = np.concatenate([vals, (rng.standard_normal(512) * 10.0).astype(np.float32)])
    in_p, h_p, rt_p = tmp_path / "in.f32", tmp_path / "h.u16", tmp_path / "rt.f32"
    vals.tofile(in_p)
    subprocess.run([str(ane_driver), "f16", str(in_p), str(h_p), str(rt_p)], check=True)
    got_h = np.fromfile(h_p, dtype=np.uint16)
    got_rt = np.fromfile(rt_p, dtype=np.float32)
    with np.errstate(over="ignore"):
        exp_h = vals.astype(np.float16).view(np.uint16)
        exp_rt = vals.astype(np.float16).astype(np.float32)
    non_nan = ~np.isnan(vals)
    assert np.array_equal(got_h[non_nan], exp_h[non_nan])
    assert np.array_equal(got_rt[non_nan], exp_rt[non_nan])
    assert np.all(np.isnan(got_rt[~non_nan]))


def _mini_feeds(mel_valid: np.ndarray, tb: int) -> tuple[dict[str, np.ndarray], int]:
    tm = mel_valid.shape[0]
    v1 = (tm - 1) // 2 + 1
    v2 = (v1 - 1) // 2 + 1
    tv = (v2 - 1) // 2 + 1
    mel_pad = np.zeros((1, 1, 16, 8 * tb), dtype=np.float16)
    mel_pad[0, 0, :, :tm] = mel_valid.T.astype(np.float16)

    def mask(n: int, valid: int) -> np.ndarray:
        m = np.zeros((1, 1, 1, n), dtype=np.float16)
        m[..., :valid] = 1.0
        return m

    ab = np.full((1, 1, 1, tb), -1e4, dtype=np.float16)
    ab[..., :tv] = 0.0
    return {"mel": mel_pad, "mask1": mask(4 * tb, v1), "mask2": mask(2 * tb, v2), "mask_enc": mask(tb, tv), "att_bias": ab}, tv


def _calibrate_mini_a8(driver: Path, work: Path) -> None:
    """Measure the mini model's activation ranges through its own quantize ops, then rebuild with real scales."""
    rng = np.random.default_rng(7)
    peak = None
    for tm in (11, 35, 64):
        feeds, _ = _mini_feeds(rng.standard_normal((tm, 16)).astype(np.float32), 8)
        cap: list[float] = []
        _eval_mlpackage(work / "a8w8.mlpackage", feeds, capture=cap)
        peak = np.array(cap) if peak is None else np.maximum(peak, cap)
    per_layer = peak.reshape(2, 17)
    assert np.all(per_layer[:, 11] <= 1.0)  # the fixed 1/127 sigmoid scale has no table slot
    np.delete(per_layer, 11, axis=1).astype(np.float32).__truediv__(127.0).tofile(work / "a8.f32")
    subprocess.run([str(driver), "mini", str(work)], check=True)


def _palettize(driver: Path, work: Path, w: np.ndarray, nbits: int, group: int) -> np.ndarray:
    w.astype(np.float16).tofile(work / "w.f16")
    cmd = [str(driver), "palettize", str(work / "w.f16"), *map(str, w.shape), str(nbits), str(group), str(work / "o.f16")]
    subprocess.run(cmd, check=True)
    return np.fromfile(work / "o.f16", dtype=np.float16).reshape(w.shape)


def test_palettizer_on_int8_derived_weights(ane_driver: Path, tmp_path: Path):
    # Phonon's weights come from a per-tensor int8 export: at most 256 levels, tightly peaked at zero, long tails.
    rng = np.random.default_rng(3)
    q = np.clip(np.rint(rng.standard_t(4, size=(128, 512)) * 6.0), -127, 127)
    w = (q * 0.0021).astype(np.float16)
    ref = w.astype(np.float64)
    for group in (0, 64):
        assert np.array_equal(_palettize(ane_driver, tmp_path, w, 8, group), w)
        for nbits, tol in ((6, 0.03), (4, 0.16)):
            got = _palettize(ane_driver, tmp_path, w, nbits, group).astype(np.float64)
            rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            assert rel < tol, f"lut{nbits} group={group}: {rel:.4f}"
            for r0 in range(0, 128, group or 128):  # within a palette, larger weights never map to smaller values
                g, r = got[r0 : r0 + (group or 128)].ravel(), ref[r0 : r0 + (group or 128)].ravel()
                assert np.all(np.diff(g[np.argsort(r, kind="stable")]) >= 0)


def test_palettizer_is_optimal_and_handles_float_sources(ane_driver: Path, tmp_path: Path):
    rng = np.random.default_rng(5)
    vals = np.sort(rng.normal(size=40)).astype(np.float16).astype(np.float64)
    w = rng.choice(vals, size=(8, 64)).astype(np.float16)
    u, cnt = np.unique(w.astype(np.float64), return_counts=True)
    m, k = len(u), 16
    c, s1, s2 = (np.concatenate([[0.0], np.cumsum(x)]) for x in (cnt, cnt * u, cnt * u * u))
    best = np.full((k + 1, m + 1), np.inf)
    best[0, 0] = 0.0
    for kk in range(1, k + 1):
        for j in range(kk, m + 1):
            best[kk, j] = min(
                best[kk - 1, i] + (s2[j] - s2[i]) - (s1[j] - s1[i]) ** 2 / (c[j] - c[i]) for i in range(kk - 1, j)
            )
    got = _palettize(ane_driver, tmp_path, w, 4, 0).astype(np.float64)
    assert float(((got - w) ** 2).sum()) <= best[k, m] * 1.001 + 1e-9

    dense = rng.normal(scale=0.05, size=(64, 256)).astype(np.float16)  # thousands of distinct values
    got = _palettize(ane_driver, tmp_path, dense, 6, 0).astype(np.float64)
    assert np.linalg.norm(got - dense) / np.linalg.norm(dense.astype(np.float64)) < 0.04


def test_mlpackage_proto_blobs_and_numerical_parity(ane_driver: Path, tmp_path: Path):
    subprocess.run([str(ane_driver), "mini", str(tmp_path)], check=True)
    _calibrate_mini_a8(ane_driver, tmp_path)
    wbuf = np.fromfile(tmp_path / "weights.bin", dtype=np.float16)
    woff = {ln.split()[0]: int(ln.split()[1]) for ln in (tmp_path / "weights.idx").read_text().splitlines()}
    rng = np.random.default_rng(7)
    tb = 8
    for tm in (11, 35, 64):
        mel_valid = rng.standard_normal((tm, 16)).astype(np.float32)
        feeds, tv = _mini_feeds(mel_valid, tb)
        ref_e, ref_x = _ref_pa_metal_encoder(mel_valid, wbuf, woff)
        fp16_e = None
        for kind, spec, tol_rel, tol_cos in (
            ("fp16", 8, 0.005, 0.9999),
            ("int8", 8, 0.03, 0.999),
            ("a8w8", 8, 0.06, 0.997),
            ("lut8_c7", 8, 0.02, 0.9995),
            ("lut8_c8", 9, 0.02, 0.9995),
            ("lut6_c7", 8, 0.08, 0.995),
            ("lut6_c8", 9, 0.06, 0.997),
            ("lut4_c7", 8, 0.25, 0.95),
            ("lut4_c8", 9, 0.20, 0.97),
        ):
            outs = _eval_mlpackage(tmp_path / f"{kind}.mlpackage", feeds, expected_spec=spec)
            out_e = outs["joint_enc"][0, :, 0, :].T
            out_x = outs["encoder_out"][0, :, 0, :].T
            assert np.all(np.isfinite(out_e)) and np.all(np.isfinite(out_x))
            if tv < tb:
                assert np.max(np.abs(out_x[tv:])) == 0.0
            rel_e = float(np.linalg.norm(out_e[:tv] - ref_e) / np.linalg.norm(ref_e))
            min_cos = min(
                float(np.dot(out_x[t], ref_x[t]) / (np.linalg.norm(out_x[t]) * np.linalg.norm(ref_x[t])))
                for t in range(tv)
            )
            assert rel_e < tol_rel, f"{kind} tm={tm}: rel_e={rel_e:.5f} >= {tol_rel}"
            assert min_cos > tol_cos, f"{kind} tm={tm}: min_cos={min_cos:.5f} <= {tol_cos}"
            if kind == "fp16":
                fp16_e = outs["joint_enc"]
        serve_outs = _eval_mlpackage(
            tmp_path / "fp16_serve.mlpackage",
            feeds,
            expected_spec=8,
            expected_outputs=("joint_enc",),
        )
        assert np.array_equal(serve_outs["joint_enc"], fp16_e)


def test_cpu_logmel_matches_pa_metal_on_startup_wav(ane_driver: Path, tmp_path: Path):
    with wave.open(str(ROOT / "assets" / "startup.wav")) as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    fb = np.load(ROOT / "kernels" / "metal" / "asr" / "melfb.npy").astype(np.float32)
    wav_p, fb_p, out_p = tmp_path / "wav.f32", tmp_path / "fb.f32", tmp_path / "mel.f32"
    pcm.tofile(wav_p)
    fb.tofile(fb_p)
    subprocess.run([str(ane_driver), "logmel", str(wav_p), str(fb_p), str(out_p)], check=True)
    frames = (len(pcm) + 272) // 160
    got = np.fromfile(out_p, dtype=np.float32).reshape(frames, 128)

    pre = np.empty_like(pcm)
    pre[0] = pcm[0]
    pre[1:] = pcm[1:] - 0.97 * pcm[:-1]
    pre_pad = np.pad(pre, (256, 256), mode="reflect")
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 400.0)).astype(np.float32)
    pow_spec = np.zeros((frames, 257), dtype=np.float32)
    for t in range(frames):
        seg = np.zeros(512, dtype=np.float32)
        seg[:400] = pre_pad[160 * t : 160 * t + 400] * win
        sp = np.fft.rfft(seg)
        mag = np.abs(sp.real) + np.abs(sp.imag)
        pow_spec[t] = (mag * mag).astype(np.float32)
    lm = np.log(pow_spec @ fb.T + 1e-5)
    mean = lm.mean(axis=0, keepdims=True)
    std = np.sqrt(((lm - mean) ** 2).mean(axis=0, keepdims=True))
    ref = (lm - mean) / (std + 1e-5)
    assert float(np.max(np.abs(got - ref))) < 1e-4
    assert float(np.linalg.norm(got - ref) / np.linalg.norm(ref)) < 1e-5


def test_build_engine_links_coreml_and_pa_hooks_lifecycle():
    build_sh = (ROOT / "scripts" / "build-engine.sh").read_text(encoding="utf-8")
    assert "-framework CoreML" in build_sh
    assert "-framework CoreVideo" in build_sh
    scales = (ROOT / "engine" / "asr" / "pa_ane_a8.hpp").read_text(encoding="utf-8")
    body = scales.split("kA8Scales[24 * 16] = {", 1)[1].split("};", 1)[0]
    vals = [float(v.strip().rstrip("f")) for v in body.split(",") if v.strip()]
    assert len(vals) == 24 * 16 and all(6e-5 < v < 6e4 for v in vals)  # positive and normal in FP16
    pa_mm = (ROOT / "engine" / "asr" / "pa.mm").read_text(encoding="utf-8")
    assert '#include "pa_ane.hpp"' in pa_mm
    assert "ane.trim()" in pa_mm
    assert "release_logmel_scratch()" in pa_mm
    assert "ane.prewarm_async()" in pa_mm
    assert "ane.shutdown()" in pa_mm
