"""Reference outputs for tests/test_wav.cpp (ref only).

usage: /data/phonon/serve/venv/bin/python ref/wav_ref.py [OUT_DIR]
Decodes every testdata wav plus synthetic WAV/PCM16 cases with the exact anvil_server.py functions and writes
OUT_DIR/manifest.json + OUT_DIR/<name>.f32 (expected float32 16 kHz mono) [+ synthetic inputs].
"""
import glob
import io
import json
import os
import sys

import numpy as np
import soundfile as sf

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/phonon/engine_cuda/ref/out/wav"
TD = "/data/phonon/serve/testdata"
SR = 16000


# ---- copied verbatim from anvil_server.py
def to_16k_mono(a: np.ndarray, sr: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        n_new = int(round(len(a) * float(SR) / sr))
        a = np.interp(np.linspace(0, len(a) - 1, n_new), np.arange(len(a)), a).astype(np.float32)
    return np.ascontiguousarray(a, dtype=np.float32)


def decode_audio_bytes(raw: bytes) -> np.ndarray:
    a, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    return to_16k_mono(a, sr)


def decode_pcm16(raw: bytes, sr: int) -> np.ndarray:
    a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return to_16k_mono(a, sr)


def main():
    os.makedirs(OUT, exist_ok=True)
    syn = os.path.join(OUT, "synth")
    os.makedirs(syn, exist_ok=True)
    man = []

    def emit(name, kind, path, sr=0, raw=None):
        raw = open(path, "rb").read() if raw is None else raw
        try:
            y = decode_audio_bytes(raw) if kind == "wav" else decode_pcm16(raw, sr)
        except Exception as e:  # expected-error cases
            man.append({"name": name, "kind": kind, "path": path, "sr": sr, "error": str(e)})
            return
        op = os.path.join(OUT, name + ".f32")
        y.astype("<f4").tofile(op)
        man.append({"name": name, "kind": kind, "path": path, "sr": sr, "n": int(len(y)), "out": op})

    for p in sorted(glob.glob(f"{TD}/elliot/*.wav")) + sorted(glob.glob(f"{TD}/stress/*.wav")):
        emit(os.path.basename(os.path.dirname(p)) + "__" + os.path.basename(p)[:-4], "wav", p)

    rng = np.random.default_rng(7)

    def sig(n, ch, amp=0.6):
        t = np.arange(n) / 1000.0
        base = amp * np.sin(2 * np.pi * 3.1 * t)[:, None] + 0.3 * rng.standard_normal((n, ch))
        return np.clip(base, -1, 1).astype(np.float64)

    def write(name, data, sr, subtype, fmt="WAV", endian="FILE"):
        p = os.path.join(syn, name + ".wav")
        sf.write(p, data, sr, subtype=subtype, format=fmt, endian=endian)
        emit("synth__" + name, "wav", p)

    write("s16_44k1_stereo", sig(44100 * 2 + 17, 2), 44100, "PCM_16")
    write("f32_48k_mono", sig(48000 + 5, 1)[:, 0], 48000, "FLOAT")
    write("f32_48k_stereo", sig(48000 * 2 + 3, 2), 48000, "FLOAT")
    write("u8_8k_mono", sig(8000 + 11, 1)[:, 0], 8000, "PCM_U8")
    write("s24_22k05_stereo", sig(22050 + 7, 2), 22050, "PCM_24")
    write("s24_16k_mono", sig(16000 + 1, 1)[:, 0], 16000, "PCM_24")
    write("s32_32k_3ch", sig(32000 + 9, 3), 32000, "PCM_32")
    write("f64_11k025_mono", sig(11025 + 4, 1)[:, 0], 11025, "DOUBLE")
    write("f64_24k_stereo", sig(24000 + 4, 2), 24000, "DOUBLE")
    write("s16_16k_mono", sig(16000 * 3, 1)[:, 0], 16000, "PCM_16")
    write("s16_16k_stereo", sig(16000 * 3, 2), 16000, "PCM_16")
    write("f32_16k_10ch", sig(16000, 10), 16000, "FLOAT")
    write("f32_44k1_10ch", sig(4410, 10), 44100, "FLOAT")
    write("f32_16k_17ch", sig(1600, 17), 16000, "FLOAT")
    write("wavex_s16_48k_6ch", sig(4800 + 1, 6), 48000, "PCM_16", fmt="WAVEX")
    write("wavex_f32_96k_stereo", sig(9600 + 1, 2), 96000, "FLOAT", fmt="WAVEX")
    write("rifx_s16_22k05_stereo", sig(22050, 2), 22050, "PCM_16", endian="BIG")
    write("rifx_f32_8k_mono", sig(8000, 1)[:, 0], 8000, "FLOAT", endian="BIG")
    write("s16_8k_1sample", np.array([0.25]), 8000, "PCM_16")
    write("s16_44k1_2samples", np.array([0.25, -0.5]), 44100, "PCM_16")
    write("s16_44k1_3samples_stereo", np.array([[0.25, -0.5], [1.0, -1.0], [0.0, 0.1]]), 44100, "PCM_16")
    write("s16_48k_empty", np.zeros((0,)), 48000, "PCM_16")
    write("s16_16k_empty", np.zeros((0,)), 16000, "PCM_16")
    extremes = np.array([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [0.0, -0.0]] * 1000)
    write("s16_44k1_extremes", extremes, 44100, "PCM_16")
    write("s32_44k1_extremes", extremes, 44100, "PCM_32")
    negz = np.array([[-0.0, -0.0], [0.0, -0.0], [-0.0, 0.0], [1e-40, -1e-40]] * 100, dtype=np.float32)
    write("f32_16k_negzero_stereo", negz, 16000, "FLOAT")
    write("f32_16k_negzero_3ch", np.concatenate([negz, negz[:, :1]], axis=1), 16000, "FLOAT")
    special = sig(4800, 1)[:, 0].astype(np.float32)
    special[[10, 11, 500, 501, 502, 1000]] = [np.inf, -np.inf, np.nan, 3.5, -7.0, np.nan]
    write("f32_48k_inf_nan", special, 48000, "FLOAT")
    write("f32_22k05_overrange_stereo", sig(2205, 2) * 4.0, 22050, "FLOAT")

    # PCM16 raw (decode_pcm16) cases
    for sr in (16000, 44100, 48000, 8000, 22050, 11025, 24000, 12345):
        raw = (rng.integers(-32768, 32768, size=sr // 2 + 3).astype("<i2")).tobytes()
        p = os.path.join(syn, f"pcm16_{sr}.raw")
        open(p, "wb").write(raw)
        emit(f"pcm16__{sr}", "pcm16", p, sr=sr)
    p = os.path.join(syn, "pcm16_odd.raw")
    open(p, "wb").write(b"\x01\x02\x03")
    emit("pcm16__odd", "pcm16", p, sr=16000)

    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(f"{len(man)} cases ({sum('error' in m for m in man)} expected errors) -> {OUT}")


if __name__ == "__main__":
    main()
