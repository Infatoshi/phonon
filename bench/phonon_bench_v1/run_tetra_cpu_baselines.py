#!/usr/bin/env python3
"""CPU-only baseline runner for PhononBench v1 on tetra (zero GPU usage).

Runs:
  1. Parakeet v2 N8avg (CPU, 32 threads) -> parakeet_n8avg.jsonl (with hypothesis scores)
  2. Light v2c Q4_K_S via llama-server (--n-gpu-layers 0, CPU-only) across:
     - C0_cold (minimal, blank context)
     - C1_routed (app-category routed, blank context)
     - C2_minimal (minimal + full Daytona session context)
     - C2_routed (routed + full Daytona session context)
  3. Deterministic scoring via bench.phonon_bench_v1.runner for all 5 runs.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/data/phonon/phonon_bench_v1")
CODE_DIR = ROOT / "code"
MANIFEST = ROOT / "manifest.jsonl"
RUN_DIR = ROOT / "runs" / "baseline"
ADAPTER = "/data/phonon/robust_asr_v0/runs/N8avg_r16/adapter.pt"
GGUF = "/data/phonon/light_v2c_clean/release/phonon-refiner-1.7b-Q4_K_S-e4.gguf"
LLAMA_SERVER = "/data/phonon/lfm3_v0/llama.cpp/build/bin/llama-server"
LLAMA_PORT = 19977

sys.path.insert(0, str(CODE_DIR))


def assert_zero_nvidia_fds(pid: int | None = None) -> None:
    p = pid or os.getpid()
    fd_dir = Path(f"/proc/{p}/fd")
    if not fd_dir.exists():
        return
    bad = []
    for entry in fd_dir.iterdir():
        try:
            target = os.readlink(entry)
            if "nvidia" in target.lower():
                bad.append(target)
        except OSError:
            continue
    assert not bad, f"PID {p} opened GPU device(s): {bad}"


def decode_parakeet_cpu(clips: list, out_path: Path) -> dict[str, str]:
    if out_path.exists():
        done = {}
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r["text"]
        if len(done) == len(clips):
            print(f"[parakeet] cache hit: {len(done)}/{len(clips)} in {out_path}", flush=True)
            return done

    import logging
    import numpy as np
    import soundfile as sf
    import torch

    logging.disable(logging.WARNING)
    torch.set_num_threads(min(32, os.cpu_count() or 16))

    sys.path.insert(0, "/data/phonon/multiling_asr_v0/code")
    from lora import LoRALinear, load_model  # noqa: E402

    def merge_lora(mod_root) -> int:
        cnt = 0
        for layer in mod_root.encoder.layers:
            for name, mod in list(layer.named_modules()):
                if isinstance(mod, LoRALinear):
                    with torch.no_grad():
                        delta = (mod.lora_B.float() @ mod.lora_A.float()) * mod.scale
                        mod.base.weight += delta.to(mod.base.weight.dtype)
                    parent_name, attr = name.rsplit(".", 1)
                    setattr(layer.get_submodule(parent_name), attr, mod.base)
                    cnt += 1
        return cnt

    t0 = time.monotonic()
    m = load_model(ADAPTER, "cpu")
    merged = merge_lora(m)
    m.eval()
    assert_zero_nvidia_fds()
    print(f"[parakeet] loaded CPU model (merged={merged}) in {time.monotonic() - t0:.1f}s", flush=True)

    # Sort shortest-first for faster progress logging while saving in manifest order at the end.
    results: dict[str, dict] = {}
    t_dec = time.monotonic()
    with torch.inference_mode():
        # Warmup 2s silence
        w0 = torch.zeros((1, 32000), dtype=torch.float32)
        wl = torch.tensor([32000], dtype=torch.long)
        f0, fl0 = m.preprocessor(input_signal=w0, length=wl)
        e0, el0 = m.encoder(audio_signal=f0, length=fl0)
        _ = m.decoding.rnnt_decoder_predictions_tensor(encoder_output=e0, encoded_lengths=el0)

        for idx, clip in enumerate(clips, 1):
            a, sr = sf.read(clip.wav_path, dtype="float32")
            assert sr == 16000, f"unexpected sr={sr} for {clip.id}"
            if a.ndim > 1:
                a = a[:, 0]
            if len(a) < 1600:
                a = np.pad(a, (0, 1600 - len(a)))
            x = torch.from_numpy(a)[None]
            lens = torch.tensor([len(a)], dtype=torch.long)
            feats, flen = m.preprocessor(input_signal=x, length=lens)
            enc, elen = m.encoder(audio_signal=feats, length=flen)
            hyps = m.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=enc,
                encoded_lengths=elen,
                return_hypotheses=True,
            )
            h = hyps[0] if isinstance(hyps, tuple) else hyps
            h = h[0]
            text = (h.text if hasattr(h, "text") else str(h)).strip()
            score = float(h.score) if hasattr(h, "score") and h.score is not None else None
            tok_conf = None
            if hasattr(h, "token_confidence") and h.token_confidence is not None:
                try:
                    tok_conf = [round(float(v), 4) for v in h.token_confidence]
                except Exception:
                    tok_conf = None
            results[clip.id] = {
                "id": clip.id,
                "text": text,
                "score": score,
                "token_confidence": tok_conf,
            }
            if idx % 25 == 0 or idx == len(clips):
                dt = time.monotonic() - t_dec
                rate = idx / max(dt, 0.1)
                eta = (len(clips) - idx) / max(rate, 0.01)
                print(
                    f"[parakeet] {idx}/{len(clips)} ({dt:.1f}s elapsed, {rate:.2f} clips/s, ETA {eta:.0f}s)",
                    flush=True,
                )

    assert_zero_nvidia_fds()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for clip in clips:
            f.write(json.dumps(results[clip.id], ensure_ascii=False) + "\n")
    print(f"[parakeet] DONE {len(clips)} clips in {time.monotonic() - t_dec:.1f}s -> {out_path}", flush=True)
    return {cid: r["text"] for cid, r in results.items()}


def wait_llama_ready(port: int, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"llama-server on :{port} did not become healthy within {timeout_s}s")


def llama_post(port: int, path: str, body: dict, timeout_s: float = 300.0) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_llama(port: int, system_prompt: str, user_text: str) -> tuple[str, str, bool]:
    if not user_text.strip():
        return "", "", False
    head = llama_post(
        port,
        "/tokenize",
        {
            "content": f"<|startoftext|><|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n",
            "add_special": False,
            "parse_special": True,
        },
    )["tokens"]
    tail = llama_post(
        port,
        "/tokenize",
        {
            "content": f"{user_text}<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "add_special": False,
            "parse_special": True,
        },
    )["tokens"]
    raw_toks = llama_post(
        port,
        "/tokenize",
        {"content": user_text, "add_special": False, "parse_special": True},
    )["tokens"]
    cap = max(int(1.5 * len(raw_toks)) + 32, 64)
    res = llama_post(
        port,
        "/completion",
        {
            "prompt": head + tail,
            "n_predict": cap,
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": True,
            "add_special": False,
        },
    )
    text = (res.get("content") or "").strip()
    raw_words = len(user_text.split())
    fired = (not text) or len(text.split()) > int(1.2 * raw_words + 20)
    final = user_text if fired else text
    return final, text, fired


def run_light_config(
    port: int,
    clips: list,
    parakeet_map: dict[str, str],
    config_name: str,
    c2_mode: str,
    out_path: Path,
) -> None:
    from bench.phonon_bench_v1.runner import build_light_request

    if out_path.exists():
        existing = sum(1 for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip())
        if existing == len(clips):
            print(f"[light:{config_name}:{c2_mode}] cache hit {existing}/{len(clips)}", flush=True)
            return

    reqs = [
        build_light_request(clip, config_name, c2_mode=c2_mode, raw_transcript=parakeet_map[clip.id])
        for clip in clips
    ]
    t0 = time.monotonic()
    outputs: dict[str, dict] = {}

    def _work(r: dict) -> tuple[str, dict]:
        t_req = time.monotonic()
        raw = r["user_turn"]
        final, model_out, guard = call_llama(port, r["system_prompt"], raw)
        return r["id"], {
            "id": r["id"],
            "text": final,
            "model_out": model_out,
            "guard": guard,
            "mode": r["writing_mode"],
            "latency_ms": round((time.monotonic() - t_req) * 1000.0, 1),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_work, r) for r in reqs]
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            cid, rec = fut.result()
            outputs[cid] = rec
            done_n += 1
            if done_n % 50 == 0 or done_n == len(reqs):
                dt = time.monotonic() - t0
                print(
                    f"[light:{config_name}:{c2_mode}] {done_n}/{len(reqs)} ({dt:.1f}s, {done_n / max(dt, 0.1):.2f}/s)",
                    flush=True,
                )

    with out_path.open("w", encoding="utf-8") as f:
        for clip in clips:
            f.write(json.dumps(outputs[clip.id], ensure_ascii=False) + "\n")
    print(f"[light:{config_name}:{c2_mode}] DONE in {time.monotonic() - t0:.1f}s -> {out_path}", flush=True)


def main() -> None:
    from bench.phonon_bench_v1.schema import load_manifest

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    clips = load_manifest(MANIFEST, verify_checksum=True, strict_provenance=True)
    print(f"[baseline] loaded frozen manifest n={len(clips)}", flush=True)

    # Stage 1: Parakeet v2 N8avg CPU decode
    pk_path = RUN_DIR / "parakeet_n8avg.jsonl"
    parakeet_map = decode_parakeet_cpu(clips, pk_path)

    # Stage 2: Light v2c Q4_K_S CPU decode across 4 config presets
    log_path = RUN_DIR / "llama_cpu_server.log"
    log_f = log_path.open("w", encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    srv = subprocess.Popen(
        [
            LLAMA_SERVER,
            "-m",
            GGUF,
            "--host",
            "127.0.0.1",
            "--port",
            str(LLAMA_PORT),
            "-ngl",
            "0",
            "-t",
            "16",
            "-tb",
            "16",
            "-np",
            "4",
            "-c",
            "16384",
            "--no-webui",
            "--repeat-penalty",
            "1.0",
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        wait_llama_ready(LLAMA_PORT, timeout_s=90.0)
        assert_zero_nvidia_fds(srv.pid)
        print(f"[llama] CPU server healthy on :{LLAMA_PORT} pid={srv.pid} (0 nvidia fds)", flush=True)

        presets = [
            ("C0_cold", "minimal", RUN_DIR / "light_v2c_C0_cold.jsonl"),
            ("C1_routed", "routed", RUN_DIR / "light_v2c_C1_routed.jsonl"),
            ("C2_context", "minimal", RUN_DIR / "light_v2c_C2_minimal.jsonl"),
            ("C2_context", "routed", RUN_DIR / "light_v2c_C2_routed.jsonl"),
        ]
        for cfg, c2m, outp in presets:
            run_light_config(LLAMA_PORT, clips, parakeet_map, cfg, c2m, outp)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        log_f.close()

    print("BASELINES_CPU_DECODE_DONE", flush=True)


if __name__ == "__main__":
    main()
