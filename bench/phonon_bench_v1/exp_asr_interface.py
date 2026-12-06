#!/usr/bin/env python3
"""CPU-only evaluation runner for Phonon's ASR-to-Refiner Uncertainty & Grounding interface on PhononBench v1.

Runs Light v2c Q4_K_S via llama-server on a dedicated local CPU port (default 19978,
CUDA_VISIBLE_DEVICES="", -ngl 0 -t 16 -tb 16 -np 4, verified 0 /dev/nvidia* FDs, stopped cleanly
in `finally`) across C0_cold and C2_context (minimal), applying `sidecar.asr_uncertainty`
pre-refiner grounding and post-refiner verification.

Scores all 380 clips with `bench.phonon_bench_v1.runner` deterministic metrics, paired bootstrap
deltas vs verified Light v2c baselines, and cached stratified_120 AMEND + ZER.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

# Hard CPU-only guard before any imports or subprocesses.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path("/data/phonon/phonon_bench_v1")
CODE_DIR = ROOT / "code"
MANIFEST = ROOT / "manifest.jsonl"
BASELINE_DIR = ROOT / "runs" / "baseline"
DEFAULT_OUT_ROOT = ROOT / "runs" / "exp_asr_interface"
AMEND_CACHE_DIR = ROOT / ".amend_cache"
GGUF = "/data/phonon/light_v2c_clean/release/phonon-refiner-1.7b-Q4_K_S-e4.gguf"
LLAMA_SERVER = "/data/phonon/lfm3_v0/llama.cpp/build/bin/llama-server"
DEFAULT_LLAMA_PORT = 19978

# Support running both locally (repo checkout) and on tetra (synced code dir).
_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2]
for _p in (str(_REPO_ROOT), str(CODE_DIR)):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)


def assert_zero_nvidia_fds(pid: int | None = None) -> None:
    """Verify from /proc/<pid>/fd that zero /dev/nvidia* file descriptors are open."""
    p = pid or os.getpid()
    fd_dir = Path(f"/proc/{p}/fd")
    if not fd_dir.exists():
        return
    bad: list[str] = []
    for entry in fd_dir.iterdir():
        try:
            target = os.readlink(entry)
            if "nvidia" in target.lower():
                bad.append(target)
        except OSError:
            continue
    assert not bad, f"PID {p} opened GPU device(s): {bad}"


def load_asr_uncertainty_module(module_path: Path | None = None):
    """Load sidecar/asr_uncertainty.py cleanly without modifying shared remote code directories."""
    if module_path is not None and module_path.is_file():
        spec = importlib.util.spec_from_file_location("sidecar_asr_uncertainty_exp", str(module_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["sidecar_asr_uncertainty_exp"] = mod
        spec.loader.exec_module(mod)
        return mod
    from sidecar import asr_uncertainty  # noqa: PLC0415

    return asr_uncertainty


def load_parakeet_records(path: Path) -> dict[str, dict[str, Any]]:
    """Load Parakeet JSONL retaining text, utterance score, and optional per-token scores."""
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        cid = str(obj["id"]).strip()
        out[cid] = obj
    return out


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


def llama_post(port: int, path: str, body: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_llama(port: int, system_prompt: str, user_text: str) -> tuple[str, str, bool]:
    """Exact greedy Light v2c decode matching run_tetra_cpu_baselines.py."""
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


def compute_zer_from_amend(amend_per_clip: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compute stratified-120 Zero-Edit Rate (ZER: % of speech clips requiring 0 AMEND edits)."""
    speech_rows = [
        r for r in amend_per_clip.values() if not r.get("is_nonspeech") and r.get("edits") is not None
    ]
    n_speech = len(speech_rows)
    n_zero = sum(1 for r in speech_rows if int(r["edits"]) == 0)
    by_tier: dict[str, dict[str, Any]] = {}
    for tier in ("easy", "medium", "hard"):
        t_rows = [r for r in speech_rows if r.get("tier") == tier]
        t_zero = sum(1 for r in t_rows if int(r["edits"]) == 0)
        if t_rows:
            by_tier[tier] = {
                "n_speech": len(t_rows),
                "zero_edit_clips": t_zero,
                "zer_pct": round(100.0 * t_zero / len(t_rows), 4),
            }
    return {
        "n_speech": n_speech,
        "zero_edit_clips": n_zero,
        "zer_pct": round(100.0 * n_zero / n_speech, 4) if n_speech else None,
        "by_tier": by_tier,
    }


def run_grounded_config(
    *,
    port: int,
    clips: Sequence[Any],
    parakeet_records: Mapping[str, Mapping[str, Any]],
    au_mod: Any,
    config_name: str,
    c2_mode: str,
    out_jsonl: Path,
    pre_normalize_text: bool,
    pre_ground_strong: bool,
    filter_vocab: bool,
    screen_mode: str,
    verify_strong_entities: bool,
    guard_distractors: bool,
    force: bool = False,
) -> Path:
    """Decode all clips for one config through asr_uncertainty -> Light v2c -> post-verifier."""
    from bench.phonon_bench_v1.runner import resolve_prompt_context
    from sidecar.refiner_prompt import MODE_LINES, system_prompt, user_turn

    if out_jsonl.exists() and not force:
        existing = sum(1 for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())
        if existing == len(clips):
            print(f"[exp:{config_name}] cache hit {existing}/{len(clips)} in {out_jsonl}", flush=True)
            return out_jsonl

    lexicon = au_mod.load_english_words()
    work_items: list[dict[str, Any]] = []
    for clip in clips:
        pk_rec = parakeet_records[clip.id]
        raw_tx = str(pk_rec.get("text") or "")
        utt_score = pk_rec.get("score")
        raw_tok_scores = pk_rec.get("tokens")
        toks = au_mod.tokens_from_dicts(raw_tok_scores) if raw_tok_scores else None

        resolved = resolve_prompt_context(clip, config_name, c2_mode=c2_mode)
        ctx = clip.session_context if config_name == "C2_context" else None
        raw_before = ctx.before_cursor if ctx is not None else ""
        raw_screen = ctx.on_screen if ctx is not None else ""
        var_names = ctx.variable_names if ctx is not None else ()
        repo_files = ctx.repo_files if ctx is not None else ()

        prepared = au_mod.prepare_refiner_inputs(
            raw_tx,
            vocab=resolved.vocab if config_name == "C2_context" else (),
            on_screen=raw_screen if config_name == "C2_context" else "",
            before_cursor=raw_before if config_name == "C2_context" else "",
            variable_names=var_names if config_name == "C2_context" else (),
            repo_files=repo_files if config_name == "C2_context" else (),
            tokens=toks,
            utterance_score=utt_score,
            lexicon=lexicon,
            pre_normalize_text=pre_normalize_text,
            pre_ground_strong=pre_ground_strong if config_name == "C2_context" else False,
            filter_vocab=filter_vocab,
            screen_mode=screen_mode if config_name == "C2_context" else "none",
        )

        mode_line = MODE_LINES[resolved.writing_mode]
        sys_prompt = system_prompt(
            list(prepared.grounded_vocab),
            mode_line=mode_line,
            screen=prepared.grounded_screen or None,
            before=raw_before if (config_name == "C2_context" and raw_before) else None,
        )
        u_turn = user_turn(prepared.transcript, raw_before if config_name == "C2_context" else None) if prepared.transcript else ""

        work_items.append(
            {
                "id": clip.id,
                "mode": resolved.writing_mode,
                "system_prompt": sys_prompt,
                "user_turn": u_turn,
                "prepared": prepared,
            }
        )

    t0 = time.monotonic()
    outputs: dict[str, dict[str, Any]] = {}

    def _work(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        t_req = time.monotonic()
        prep = item["prepared"]
        final_llm, model_out, guard = call_llama(port, item["system_prompt"], item["user_turn"])
        grounded = au_mod.verify_and_ground_output(
            final_llm,
            prep,
            lexicon=lexicon,
            verify_strong_entities=verify_strong_entities if config_name == "C2_context" else False,
            guard_distractors=guard_distractors if config_name == "C2_context" else False,
        )
        return item["id"], {
            "id": item["id"],
            "text": grounded.text,
            "llm_out": final_llm,
            "model_out": model_out,
            "guard": guard,
            "mode": item["mode"],
            "pre_edits": list(prep.pre_edits),
            "post_verifications": list(grounded.applied_verifications),
            "reverted_distractors": list(grounded.reverted_distractors),
            "n_orig_vocab": len(prep.original_vocab),
            "n_grounded_vocab": len(prep.grounded_vocab),
            "screen_words": len(prep.grounded_screen.split()) if prep.grounded_screen else 0,
            "latency_ms": round((time.monotonic() - t_req) * 1000.0, 1),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_work, item) for item in work_items]
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            cid, rec = fut.result()
            outputs[cid] = rec
            done_n += 1
            if done_n % 50 == 0 or done_n == len(work_items):
                dt = time.monotonic() - t0
                print(
                    f"[exp:{config_name}] {done_n}/{len(work_items)} ({dt:.1f}s, {done_n / max(dt, 0.1):.2f}/s)",
                    flush=True,
                )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for clip in clips:
            fh.write(json.dumps(outputs[clip.id], ensure_ascii=False) + "\n")
    print(f"[exp:{config_name}] DONE in {time.monotonic() - t0:.1f}s -> {out_jsonl}", flush=True)
    return out_jsonl


def score_and_save(
    *,
    clips: Sequence[Any],
    preds_jsonl: Path,
    baseline_jsonl: Path,
    baseline_label: str,
    run_label: str,
    config_name: str,
    c2_mode: str,
    eval_dir: Path,
    run_amend: bool,
    amend_cache_dir: Path,
) -> dict[str, Any]:
    """Score predictions via PhononBench v1 runner metrics + paired bootstrap + cached stratified_120 AMEND."""
    from bench.phonon_bench_v1.amend_scorer import AmendScorer
    from bench.phonon_bench_v1.metrics import compare_runs, evaluate_predictions
    from bench.phonon_bench_v1.runner import (
        format_markdown_report,
        load_predictions_jsonl,
        select_amend_subset,
    )
    from bench.phonon_bench_v1.schema import compute_file_sha256

    preds = load_predictions_jsonl(preds_jsonl)
    base_preds = load_predictions_jsonl(baseline_jsonl)

    ev_cand = evaluate_predictions(clips, preds)
    ev_base = evaluate_predictions(clips, base_preds)
    comparison = compare_runs(ev_base, ev_cand, n_resamples=1000)

    amend_summary = None
    amend_zer: dict[str, Any] | None = None
    base_amend_summary = None
    base_amend_zer: dict[str, Any] | None = None

    if run_amend:
        amend_clips = select_amend_subset(clips, subset="stratified_120")
        scorer = AmendScorer(cache_dir=amend_cache_dir)
        amend_summary = scorer.score(amend_clips, preds, strict_fail_zero=True)
        amend_zer = compute_zer_from_amend(amend_summary.per_clip)
        # Also read/compute exact baseline stratified_120 AMEND + ZER from the same persistent cache.
        base_amend_summary = scorer.score(amend_clips, base_preds, strict_fail_zero=True)
        base_amend_zer = compute_zer_from_amend(base_amend_summary.per_clip)

    eval_dir.mkdir(parents=True, exist_ok=True)
    report_md = format_markdown_report(
        ev_cand,
        run_label=run_label,
        config=config_name,  # type: ignore[arg-type]
        amend_summary=amend_summary,
        comparison=comparison,
        baseline_label=baseline_label,
    )
    payload: dict[str, Any] = {
        "benchmark": "PhononBench v1",
        "label": run_label,
        "config": config_name,
        "c2_mode": c2_mode if config_name == "C2_context" else None,
        "manifest": str(MANIFEST),
        "manifest_sha256": compute_file_sha256(MANIFEST),
        "preds_jsonl": str(preds_jsonl),
        "metrics": ev_cand.to_summary_dict(),
        "comparison_vs_baseline": {
            "baseline_label": baseline_label,
            "baseline_preds_jsonl": str(baseline_jsonl),
            **comparison,
        },
    }
    if amend_summary is not None:
        payload["amend"] = {
            "subset": "stratified_120",
            **amend_summary.to_dict(),
            "zer": amend_zer,
        }
        if base_amend_summary is not None:
            payload["baseline_amend"] = {
                "subset": "stratified_120",
                **base_amend_summary.to_dict(),
                "zer": base_amend_zer,
            }

    (eval_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (eval_dir / "report.md").write_text(report_md, encoding="utf-8")

    o = ev_cand.overall
    bo = ev_base.overall
    print(
        f"\n=== SUMMARY {run_label} ({config_name}) vs {baseline_label} ===\n"
        f"  WER:     {bo['intended_wer_pct']:.2f}% -> {o['intended_wer_pct']:.2f}% "
        f"(delta={comparison['overall']['intended_wer_pct']['delta']:+.2f}%, sig={comparison['overall']['intended_wer_pct']['significant']})\n"
        f"  npWER:   {bo['no_punct_wer_pct']:.2f}% -> {o['no_punct_wer_pct']:.2f}% "
        f"(delta={comparison['overall']['no_punct_wer_pct']['delta']:+.2f}%, sig={comparison['overall']['no_punct_wer_pct']['significant']})\n"
        f"  entCS:   {bo['entity_cs_recall_pct']:.2f}% -> {o['entity_cs_recall_pct']:.2f}% "
        f"({o['counts']['entity_cs_hits']}/{o['counts']['entity_cs_total']})\n"
        f"  distFI:  {bo['distractor_false_insert_pct']:.2f}% -> {o['distractor_false_insert_pct']:.2f}%\n"
        f"  joinAcc: {bo['cursor_join_casing_acc_pct']:.2f}% -> {o['cursor_join_casing_acc_pct']:.2f}%\n"
        f"  nsEmpty: {bo['nonspeech_empty_pct']:.2f}% -> {o['nonspeech_empty_pct']:.2f}%\n"
        f"  Easy:    WER {ev_base.by_tier['easy']['intended_wer_pct']:.2f}% -> {ev_cand.by_tier['easy']['intended_wer_pct']:.2f}% | "
        f"npWER {ev_base.by_tier['easy']['no_punct_wer_pct']:.2f}% -> {ev_cand.by_tier['easy']['no_punct_wer_pct']:.2f}%",
        flush=True,
    )
    if amend_summary is not None and amend_zer is not None:
        base_am = f"{base_amend_summary.speech_amend_pct:.2f}%" if base_amend_summary else "n/a"
        base_z = f"{base_amend_zer['zer_pct']:.2f}%" if base_amend_zer else "n/a"
        print(
            f"  AMEND120: {base_am} -> {amend_summary.speech_amend_pct:.2f}% "
            f"(calls={amend_summary.judge_calls}, cache_hits={amend_summary.cache_hits}, fail={amend_summary.failures})\n"
            f"  ZER120:   {base_z} -> {amend_zer['zer_pct']:.2f}% ({amend_zer['zero_edit_clips']}/{amend_zer['n_speech']})",
            flush=True,
        )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CPU-only PhononBench v1 ASR-to-Refiner experiment runner")
    p.add_argument("--round-name", default="r1_grounded", help="Subdirectory / label for this experiment round")
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Root output directory on tetra")
    p.add_argument("--port", type=int, default=DEFAULT_LLAMA_PORT, help="Local llama-server CPU port (default 19978)")
    p.add_argument("--parakeet-jsonl", default=str(BASELINE_DIR / "parakeet_n8avg.jsonl"))
    p.add_argument("--asr-uncertainty-path", default=None, help="Explicit path to asr_uncertainty.py")
    p.add_argument("--configs", default="C0_cold,C2_context", help="Comma-separated configs to run")
    p.add_argument("--screen-mode", default="full", choices=("full", "gated_full", "relevant_lines", "none"))
    p.add_argument("--no-pre-normalize", action="store_true")
    p.add_argument("--no-pre-ground-strong", action="store_true")
    p.add_argument("--no-filter-vocab", action="store_true")
    p.add_argument("--no-post-verify", action="store_true")
    p.add_argument("--no-guard-distractors", action="store_true")
    p.add_argument("--skip-amend", action="store_true", help="Skip AMEND judge pass for fast deterministic ablations")
    p.add_argument("--force", action="store_true", help="Force re-decoding even if JSONL exists")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from bench.phonon_bench_v1.schema import load_manifest

    args = parse_args(argv)
    assert_zero_nvidia_fds()

    au_path = Path(args.asr_uncertainty_path) if args.asr_uncertainty_path else None
    au_mod = load_asr_uncertainty_module(au_path)
    lex_n = len(au_mod.load_english_words())
    print(f"[exp] loaded asr_uncertainty (english_lexicon={lex_n} words)", flush=True)

    clips = load_manifest(MANIFEST, verify_checksum=True, strict_provenance=True)
    pk_records = load_parakeet_records(Path(args.parakeet_jsonl))
    print(f"[exp] loaded frozen manifest n={len(clips)}, parakeet records={len(pk_records)}", flush=True)

    round_dir = Path(args.out_root) / args.round_name
    round_dir.mkdir(parents=True, exist_ok=True)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    log_path = round_dir / "llama_cpu_server.log"
    log_f = log_path.open("w", encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
    srv = subprocess.Popen(
        [
            LLAMA_SERVER,
            "-m",
            GGUF,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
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
    decoded_paths: dict[str, Path] = {}
    try:
        wait_llama_ready(args.port, timeout_s=90.0)
        assert_zero_nvidia_fds(srv.pid)
        assert_zero_nvidia_fds(os.getpid())
        print(f"[llama] CPU server healthy on :{args.port} pid={srv.pid} (verified 0 /dev/nvidia* fds)", flush=True)

        for cfg in configs:
            fname = "light_v2c_C0_cold.jsonl" if cfg == "C0_cold" else "light_v2c_C2_minimal.jsonl"
            out_jsonl = round_dir / fname
            run_grounded_config(
                port=args.port,
                clips=clips,
                parakeet_records=pk_records,
                au_mod=au_mod,
                config_name=cfg,
                c2_mode="minimal",
                out_jsonl=out_jsonl,
                pre_normalize_text=not args.no_pre_normalize,
                pre_ground_strong=not args.no_pre_ground_strong,
                filter_vocab=not args.no_filter_vocab,
                screen_mode=args.screen_mode,
                verify_strong_entities=not args.no_post_verify,
                guard_distractors=not args.no_guard_distractors,
                force=args.force,
            )
            decoded_paths[cfg] = out_jsonl
        assert_zero_nvidia_fds(srv.pid)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5)
        log_f.close()
        print(f"[llama] CPU server on :{args.port} stopped cleanly", flush=True)

    # Score every decoded config against its matched baseline.
    summaries: dict[str, Any] = {}
    for cfg in configs:
        if cfg == "C0_cold":
            base_path = BASELINE_DIR / "light_v2c_C0_cold.jsonl"
            base_lbl = "light_v2c_C0_cold"
            run_lbl = f"{args.round_name}_C0_cold"
        else:
            base_path = BASELINE_DIR / "light_v2c_C2_minimal.jsonl"
            base_lbl = "light_v2c_C2_minimal"
            run_lbl = f"{args.round_name}_C2_minimal"

        summaries[cfg] = score_and_save(
            clips=clips,
            preds_jsonl=decoded_paths[cfg],
            baseline_jsonl=base_path,
            baseline_label=base_lbl,
            run_label=run_lbl,
            config_name=cfg,
            c2_mode="minimal",
            eval_dir=round_dir / "eval" / cfg,
            run_amend=not args.skip_amend,
            amend_cache_dir=AMEND_CACHE_DIR,
        )

    (round_dir / "round_summary.json").write_text(
        json.dumps(
            {
                "round_name": args.round_name,
                "flags": {
                    "screen_mode": args.screen_mode,
                    "pre_normalize_text": not args.no_pre_normalize,
                    "pre_ground_strong": not args.no_pre_ground_strong,
                    "filter_vocab": not args.no_filter_vocab,
                    "verify_strong_entities": not args.no_post_verify,
                    "guard_distractors": not args.no_guard_distractors,
                },
                "configs": list(summaries.keys()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"EXP_ROUND_DONE:{args.round_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
