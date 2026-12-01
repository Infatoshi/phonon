# Reference dump for the CUDA audio front-end (tests/test_audio.cu). Not part of the engine build.
# Imports anvil_server read-only, builds only AudioEncoder (no decoder), and writes float32 .bin + meta.json
# per clip under ref/out/audio/<clip>/ for every stage of AudioEncoder.encode.
# Run: /data/phonon/serve/venv/bin/python ref/audio_ref.py
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/phonon/serve")
import anvil_server as S  # noqa: E402

MODEL = "/data/phonon/models/phonon_frontier_v6_e80_q4_g64"
WAVDIR = "/data/phonon/serve/testdata/elliot"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "audio")
BF16 = torch.bfloat16


def read_wav(path):
    a, sr = sf.read(path, dtype="float32", always_2d=False)
    return S.to_16k_mono(a, sr)


def dump(d, name, t, meta):
    a = t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32)
    a = np.ascontiguousarray(a, dtype=np.float32)
    a.tofile(os.path.join(d, name + ".bin"))
    meta[name] = list(a.shape)


@torch.no_grad()
def staged(enc, wav):
    """Replica of AudioEncoder.encode with every stage exposed (same ops, same order)."""
    st = {}
    mel = enc.logmel(wav)
    st["logmel"] = mel  # (128, L) bf16
    L = mel.shape[1]
    chunks, lens = [], []
    for s in range(0, L, enc.chunk_len):
        c = mel[:, s : s + enc.chunk_len]
        lens.append(c.shape[1])
        if c.shape[1] < enc.chunk_len:
            c = F.pad(c, (0, enc.chunk_len - c.shape[1]))
        chunks.append(c)
    x = torch.stack(chunks, 0).unsqueeze(1)
    tw = enc.tower
    c = F.gelu(tw.conv2d1(x))
    st["conv1"] = c  # (nch, 480, 64, 50)
    c = F.gelu(tw.conv2d2(c))
    c = F.gelu(tw.conv2d3(c))
    st["conv3"] = c  # (nch, 480, 16, 13)
    n, ch, fb, ts = c.shape
    c = tw.conv_out(c.permute(0, 3, 1, 2).contiguous().view(n, ts, ch * fb))
    c = c + tw.positional_embedding.positional_embedding[:ts].to(c.dtype)
    h = torch.cat([c[i, : enc._post_cnn(lens[i])] for i in range(n)], 0)
    st["conv"] = h
    cu = torch.tensor([0, h.shape[0]], dtype=torch.int32, device=h.device)
    for li, layer in enumerate(tw.layers):
        out = layer(h, cu)
        h = out[0] if isinstance(out, (tuple, list)) else out
        if li in (0, 22, 23):
            st[f"layer{li}"] = h
    h = tw.ln_post(h)
    st["lnpost"] = h
    feats = enc.mm(h).to(BF16)
    st["mm"] = feats
    st["final"] = enc.proj(feats)
    return st


@torch.no_grad()
def oracle_fp32(enc, t32, mm32, wav):
    """Same graph with bf16 weights upcast to fp32 and every activation kept in fp32 (accuracy oracle)."""
    if len(wav) < enc.min_len:
        wav = np.pad(wav, (0, enc.min_len - len(wav)))
    w = torch.from_numpy(np.ascontiguousarray(wav)).to(enc.device, dtype=torch.float32)
    stft = torch.stft(w, enc.n_fft, hop_length=enc.hop, window=enc.hann, return_complex=True)
    mag = stft[:, :-1].abs().pow(2)
    mel = torch.matmul(mag.transpose(0, 1), enc.mel_T).transpose(0, 1)
    lm = torch.clamp(mel, min=1e-10).log10()
    mel = (torch.maximum(lm, lm.max() - 8.0) + 4.0) / 4.0
    L = mel.shape[1]
    chunks, lens = [], []
    for s in range(0, L, enc.chunk_len):
        c = mel[:, s : s + enc.chunk_len]
        lens.append(c.shape[1])
        if c.shape[1] < enc.chunk_len:
            c = F.pad(c, (0, enc.chunk_len - c.shape[1]))
        chunks.append(c)
    x = torch.stack(chunks, 0).unsqueeze(1)
    c = F.gelu(t32.conv2d3(F.gelu(t32.conv2d2(F.gelu(t32.conv2d1(x))))))
    n, ch, fb, ts = c.shape
    c = t32.conv_out(c.permute(0, 3, 1, 2).contiguous().view(n, ts, ch * fb))
    c = c + t32.positional_embedding.positional_embedding[:ts]
    h = torch.cat([c[i, : enc._post_cnn(lens[i])] for i in range(n)], 0)
    cu = torch.tensor([0, h.shape[0]], dtype=torch.int32, device=h.device)
    for layer in t32.layers:
        out = layer(h, cu)
        h = out[0] if isinstance(out, (tuple, list)) else out
    h = mm32(t32.ln_post(h))
    p = enc.proj
    h = p.in_norm(h)
    h = p.fc2(F.gelu(p.fc1(h)))
    return p.out_norm(h)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enc = S.AudioEncoder(MODEL, "cuda")
    os.makedirs(OUT, exist_ok=True)

    w_17 = read_wav(f"{WAVDIR}/bar_1796049547055_9204.wav")
    w_79 = read_wav(f"{WAVDIR}/bar_1795984283463_11676.wav")
    w_81 = read_wav(f"{WAVDIR}/bar_1796049574775_9204.wav")
    w_151 = read_wav(f"{WAVDIR}/bar_1795984242415_11676.wav")
    cat = np.concatenate([w_17, w_79, w_81, w_151])[: 30 * 16000].copy()
    clips = {
        "c1p7": w_17,
        "c7p9": w_79,
        "c8p1": w_81,
        "c15p1": w_151,
        "c0p3": w_17[:4800].copy(),
        "zeros1s": np.zeros(16000, np.float32),
        "cat30": cat,
        "c90": np.concatenate([cat, cat, cat]),  # 90 s = kMaxFrames, several conv groups, N = 1170
    }
    # global tables (mel filterbank and positional embedding) for exact checks
    meta = {}
    dump(OUT, "mel_T", enc.mel_T, meta)  # (201, 128) fp32
    dump(OUT, "posemb", enc.tower.positional_embedding.positional_embedding, meta)  # (13, 1024) fp32
    json.dump(meta, open(os.path.join(OUT, "tables.json"), "w"))

    import copy

    from torch.nn.attention import SDPBackend, sdpa_kernel

    t32 = copy.deepcopy(enc.tower).float()
    mm32 = copy.deepcopy(enc.mm).float()
    for name, wav in clips.items():
        st = staged(enc, wav)
        ref = enc.encode(wav)
        assert torch.equal(ref, st["final"]), f"{name}: staged replica differs from AudioEncoder.encode"
        # noise envelope: (a) fp32 oracle, (b) the same bf16 torch graph with other legitimate kernels
        st["final_fp32"] = oracle_fp32(enc, t32, mm32, wav)
        torch.backends.cudnn.benchmark = True
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            st["final_alt"] = enc.encode(wav)
        torch.backends.cudnn.benchmark = False
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        meta = {"n_samples": int(len(wav))}
        dump(d, "wav", wav, meta)
        for k, v in st.items():
            if k in ("conv1", "conv3") and v.shape[0] > 32:
                continue  # only the first conv group is tapped by the test
            dump(d, k, v, meta)
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        print(f"{name}: samples={len(wav)} tokens={st['final'].shape[0]} logmel={tuple(st['logmel'].shape)}")

    # warm timing of the Python path on the 7.9 s clip
    for _ in range(5):
        enc.encode(w_79)
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        enc.encode(w_79)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    t0 = time.perf_counter()
    for _ in range(20):
        enc.encode(w_79)
    torch.cuda.synchronize()
    print(f"python encode 7.9s: cuda-event median {np.median(ts):.2f} ms, wall {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
