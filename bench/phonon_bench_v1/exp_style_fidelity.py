#!/usr/bin/env python3
"""CPU-only PhononBench v1 experiment runner for Orthogonal Style Control, Semantic Fidelity Guard,
and Deterministic Structural Layout (port 19979, zero GPU usage).

Evaluates Light v2c Q4_K_S via llama-server (-ngl 0 -t 16 -tb 16 -np 4, CUDA_VISIBLE_DEVICES="")
across C0_cold, C1_routed, C2_minimal, and C2_routed, then scores with bench.phonon_bench_v1
(deterministic 380-clip suite + paired bootstrap vs frozen baseline + cached stratified_120 AMEND).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from bench.phonon_bench_v1.amend_scorer import (  # noqa: E402
    DEFAULT_AMEND_EFFORT,
    DEFAULT_AMEND_MODE,
    DEFAULT_AMEND_MODEL,
    DEFAULT_AMEND_RETRIES,
    DEFAULT_AMEND_WORKERS,
    AmendScorer,
)
from bench.phonon_bench_v1.metrics import (  # noqa: E402
    compare_runs,
    evaluate_predictions,
)
from bench.phonon_bench_v1.runner import (  # noqa: E402
    build_light_request,
    format_markdown_report,
    load_predictions_jsonl,
    resolve_prompt_context,
    select_amend_subset,
)
from bench.phonon_bench_v1.schema import BenchClip, load_manifest  # noqa: E402
from sidecar.coherence_guard import apply_orthogonal_style_and_fidelity  # noqa: E402
from sidecar.refiner_prompt import (  # noqa: E402
    MODE_LINES as LIGHT_MODE_LINES,
    StylePlan,
    plan_orthogonal_style,
    system_prompt as light_system_prompt,
    user_turn as light_user_turn,
)

DEFAULT_ROOT = Path("/data/phonon/phonon_bench_v1")
DEFAULT_GGUF = "/data/phonon/light_v2c_clean/release/phonon-refiner-1.7b-Q4_K_S-e4.gguf"
DEFAULT_LLAMA_SERVER = "/data/phonon/lfm3_v0/llama.cpp/build/bin/llama-server"
DEFAULT_PORT = 19979

BASELINE_FILE_BY_PRESET = {
    "C0_cold": "light_v2c_C0_cold.jsonl",
    "C1_routed": "light_v2c_C1_routed.jsonl",
    "C2_minimal": "light_v2c_C2_minimal.jsonl",
    "C2_routed": "light_v2c_C2_routed.jsonl",
}


def assert_zero_nvidia_fds(pid: int | None = None) -> None:
    """Verify the target process has zero open /dev/nvidia* file descriptors."""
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


class LiveLlamaSession:
    """Thread-safe wrapper around a live CPU llama-server session with exact prompt memoization."""

    def __init__(self, port: int) -> None:
        self.port = port
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], tuple[str, str, bool]] = {}
        self.live_calls = 0
        self.dedup_hits = 0

    def decode(self, system_prompt: str, user_text: str) -> tuple[str, str, bool]:
        if not user_text.strip():
            return "", "", False
        key = (system_prompt, user_text)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self.dedup_hits += 1
                return cached

        head = llama_post(
            self.port,
            "/tokenize",
            {
                "content": f"<|startoftext|><|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n",
                "add_special": False,
                "parse_special": True,
            },
        )["tokens"]
        tail = llama_post(
            self.port,
            "/tokenize",
            {
                "content": f"{user_text}<|im_end|>\n<|im_start|>assistant\n<think></think>",
                "add_special": False,
                "parse_special": True,
            },
        )["tokens"]
        raw_toks = llama_post(
            self.port,
            "/tokenize",
            {"content": user_text, "add_special": False, "parse_special": True},
        )["tokens"]
        cap = max(int(1.5 * len(raw_toks)) + 32, 64)
        res = llama_post(
            self.port,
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
        result = (final, text, fired)

        with self._lock:
            self._cache[key] = result
            self.live_calls += 1
        return result


def build_prompt_for_mode(
    clip: BenchClip,
    *,
    use_context: bool,
    decode_mode: str,
    raw_transcript: str,
) -> tuple[str, str, list[str], str, str | None]:
    """Build exact refiner (system_prompt, user_turn, vocab, on_screen, raw_before)."""
    if not use_context or clip.session_context is None:
        sys_p = light_system_prompt([], mode_line=LIGHT_MODE_LINES[decode_mode], screen=None, before=None)
        u_turn = light_user_turn(raw_transcript, None) if raw_transcript else ""
        return sys_p, u_turn, [], "", None

    resolved = resolve_prompt_context(clip, "C2_context", c2_mode="minimal")
    raw_screen = clip.session_context.on_screen
    raw_before = clip.session_context.before_cursor
    sys_p = light_system_prompt(
        list(resolved.vocab),
        mode_line=LIGHT_MODE_LINES[decode_mode],
        screen=raw_screen,
        before=raw_before,
    )
    u_turn = light_user_turn(raw_transcript, raw_before) if raw_transcript else ""
    return sys_p, u_turn, list(resolved.vocab), resolved.on_screen, raw_before


def run_preset(
    session: LiveLlamaSession,
    clips: Sequence[BenchClip],
    parakeet_map: dict[str, str],
    preset: str,
    out_path: Path,
    *,
    use_prompt_decode: bool = False,
    enable_discourse_restore: bool = True,
    enable_layout: bool = True,
) -> tuple[dict[str, str], Counter[str]]:
    """Decode and post-process all clips for one config preset."""
    use_context = preset in ("C2_minimal", "C2_routed")
    is_routed = preset in ("C1_routed", "C2_routed")
    t0 = time.monotonic()
    outputs: dict[str, dict[str, Any]] = {}
    action_counts: Counter[str] = Counter()

    def _work(clip: BenchClip) -> tuple[str, dict[str, Any]]:
        t_req = time.monotonic()
        raw_asr = parakeet_map[clip.id]
        app_cat = clip.session_context.app_category if (clip.session_context and is_routed) else None
        dom_arg = clip.domain if is_routed else None
        plan = (
            plan_orthogonal_style(
                app_cat,
                domain=dom_arg,
                use_prompt_decode=use_prompt_decode,
            )
            if is_routed
            else StylePlan()
        )

        if not raw_asr.strip():
            return clip.id, {
                "id": clip.id,
                "text": "",
                "model_out": "",
                "guard": False,
                "decode_mode": plan.decode_mode,
                "surface_style": plan.surface_style,
                "diag": {"fallback_used": "none", "repairs": [], "layout_actions": [], "cursor_adjusted": False},
                "latency_ms": round((time.monotonic() - t_req) * 1000.0, 1),
            }

        sys_p, u_turn, vocab, on_screen, raw_before = build_prompt_for_mode(
            clip, use_context=use_context, decode_mode=plan.decode_mode, raw_transcript=raw_asr
        )
        refined, model_out, guard = session.decode(sys_p, u_turn)

        # If decoding in a non-minimal mode (e.g., prompt), lazily fetch minimal fallback ONLY if needed.
        min_fallback: str | None = None
        if plan.decode_mode != "minimal":
            # Probe fidelity first so we only pay a second decode on actual fidelity failures.
            from sidecar.coherence_guard import check_semantic_fidelity

            probe = check_semantic_fidelity(
                raw_asr, refined, mode=plan.decode_mode, vocab=vocab, on_screen=on_screen
            )
            if probe["recommended_action"] == "fallback_minimal":
                min_sys, min_u, _, _, _ = build_prompt_for_mode(
                    clip, use_context=use_context, decode_mode="minimal", raw_transcript=raw_asr
                )
                min_fallback, _, _ = session.decode(min_sys, min_u)

        final, diag = apply_orthogonal_style_and_fidelity(
            raw_asr,
            refined,
            style_plan=plan,
            before_cursor=raw_before if use_context else None,
            vocab=vocab,
            on_screen=on_screen,
            minimal_fallback=min_fallback,
            enable_discourse_restore=enable_discourse_restore,
            enable_layout=enable_layout,
        )
        return clip.id, {
            "id": clip.id,
            "text": final,
            "model_out": model_out,
            "guard": guard,
            "decode_mode": plan.decode_mode,
            "surface_style": plan.surface_style,
            "diag": {
                "fallback_used": diag["fallback_used"],
                "divergence_score": diag["fidelity"]["divergence_score"],
                "fidelity_reasons": diag["fidelity"]["reasons"],
                "repairs": diag["repairs"],
                "layout_actions": diag["layout_actions"],
                "cursor_adjusted": diag["cursor_adjusted"],
            },
            "latency_ms": round((time.monotonic() - t_req) * 1000.0, 1),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_work, c) for c in clips]
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            cid, rec = fut.result()
            outputs[cid] = rec
            done_n += 1
            if done_n % 75 == 0 or done_n == len(clips):
                dt = time.monotonic() - t0
                print(
                    f"[{preset}] {done_n}/{len(clips)} ({dt:.1f}s, {done_n / max(dt, 0.1):.2f}/s, "
                    f"live_calls={session.live_calls}, dedup={session.dedup_hits})",
                    flush=True,
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for clip in clips:
            rec = outputs[clip.id]
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if not clip.is_nonspeech:
                d = rec["diag"]
                if d["fallback_used"] != "none":
                    action_counts[f"fallback:{d['fallback_used']}"] += 1
                for rep in d["repairs"]:
                    action_counts[f"repair:{rep.split(':')[0]}"] += 1
                for lay in d["layout_actions"]:
                    action_counts[f"layout:{lay}"] += 1
                if d["cursor_adjusted"]:
                    action_counts["cursor_adjusted"] += 1

    print(f"[{preset}] DONE in {time.monotonic() - t0:.1f}s -> {out_path}", flush=True)
    return {cid: outputs[cid]["text"] for cid in outputs}, action_counts


def compute_zer_pct(amend_summary: Any) -> float | None:
    """Compute speech Zero-Edit Rate (%) from AmendRunSummary.per_clip."""
    if amend_summary is None:
        return None
    speech = [
        r for r in amend_summary.per_clip.values()
        if not r.get("is_nonspeech") and r.get("edits") is not None
    ]
    if not speech:
        return None
    zero = sum(1 for r in speech if int(r["edits"]) == 0)
    return round(100.0 * zero / len(speech), 4)


def score_preset(
    clips: Sequence[BenchClip],
    preds: dict[str, str],
    preset: str,
    baseline_dir: Path,
    eval_dir: Path,
    *,
    run_amend: bool = False,
    amend_cache_dir: Path | None = None,
    amend_subset: str = "stratified_120",
    amend_model: str = DEFAULT_AMEND_MODEL,
    amend_effort: str = DEFAULT_AMEND_EFFORT,
    amend_workers: int = DEFAULT_AMEND_WORKERS,
) -> dict[str, Any]:
    """Score one preset with full 380-clip deterministic metrics, paired bootstrap, and optional AMEND."""
    config_name = "C2_context" if preset.startswith("C2_") else preset
    ev = evaluate_predictions(clips, preds)

    base_path = baseline_dir / BASELINE_FILE_BY_PRESET[preset]
    base_preds = load_predictions_jsonl(base_path)
    base_ev = evaluate_predictions(clips, base_preds)
    cmp_base = compare_runs(base_ev, ev)

    c2m_preds = load_predictions_jsonl(baseline_dir / "light_v2c_C2_minimal.jsonl")
    c2m_ev = evaluate_predictions(clips, c2m_preds)
    cmp_c2m = compare_runs(c2m_ev, ev)

    amend_summary = None
    zer_pct = None
    if run_amend:
        if amend_cache_dir is None:
            raise ValueError("amend_cache_dir is required when run_amend=True")
        amend_clips = select_amend_subset(clips, subset=amend_subset)  # type: ignore[arg-type]
        scorer = AmendScorer(
            cache_dir=amend_cache_dir,
            model=amend_model,
            effort=amend_effort,
            workers=amend_workers,
            mode=DEFAULT_AMEND_MODE,
            retries=DEFAULT_AMEND_RETRIES,
        )
        amend_summary = scorer.score(amend_clips, preds, strict_fail_zero=True)
        zer_pct = compute_zer_pct(amend_summary)

    eval_dir.mkdir(parents=True, exist_ok=True)
    md = format_markdown_report(
        ev,
        run_label=f"exp_style_fidelity_{preset}",
        config=config_name,  # type: ignore[arg-type]
        amend_summary=amend_summary,
        comparison=cmp_base,
        baseline_label=f"baseline_{preset}",
    )
    (eval_dir / "report.md").write_text(md, encoding="utf-8")

    summary_payload: dict[str, Any] = {
        "preset": preset,
        "overall": ev.overall,
        "by_tier": ev.by_tier,
        "by_domain": ev.by_domain,
        "by_phenomena_tag": ev.by_phenomena_tag,
        "comparison_vs_same_baseline": cmp_base,
        "comparison_vs_baseline_C2_minimal": cmp_c2m,
    }
    if amend_summary is not None:
        summary_payload["amend"] = {
            **amend_summary.to_dict(),
            "speech_zer_pct": zer_pct,
        }
    (eval_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PhononBench v1 CPU experiment: Orthogonal Style & Fidelity")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--round", required=True, help="Round label (e.g. r1, r2)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--gguf", default=DEFAULT_GGUF)
    p.add_argument("--llama-server", default=DEFAULT_LLAMA_SERVER)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--use-prompt-decode", action="store_true", help="Decode code/ai_prompt in prompt mode with fidelity fallback")
    p.add_argument("--no-discourse-restore", action="store_true")
    p.add_argument("--no-layout", action="store_true")
    p.add_argument("--run-amend", action="store_true")
    p.add_argument("--amend-subset", default="stratified_120", choices=("all", "stratified_120"))
    p.add_argument("--presets", default="C0_cold,C1_routed,C2_minimal,C2_routed")
    args = p.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    assert_zero_nvidia_fds()

    root = Path(args.root)
    manifest_path = root / "manifest.jsonl"
    baseline_dir = root / "runs" / "baseline"
    round_dir = root / "runs" / "exp_style_fidelity" / args.round
    round_dir.mkdir(parents=True, exist_ok=True)

    clips = load_manifest(manifest_path, verify_checksum=True, strict_provenance=True)
    parakeet_map = load_predictions_jsonl(baseline_dir / "parakeet_n8avg.jsonl")
    presets = [x.strip() for x in args.presets.split(",") if x.strip()]
    print(
        f"[exp:{args.round}] manifest n={len(clips)} presets={presets} "
        f"use_prompt_decode={args.use_prompt_decode} port={args.port}",
        flush=True,
    )

    log_path = round_dir / "llama_cpu_server.log"
    log_f = log_path.open("w", encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    srv = subprocess.Popen(
        [
            args.llama_server,
            "-m",
            args.gguf,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "-ngl",
            "0",
            "-t",
            str(args.threads),
            "-tb",
            str(args.threads),
            "-np",
            str(args.slots),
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

    preds_by_preset: dict[str, dict[str, str]] = {}
    actions_by_preset: dict[str, dict[str, int]] = {}
    session = LiveLlamaSession(args.port)

    try:
        wait_llama_ready(args.port, timeout_s=90.0)
        assert_zero_nvidia_fds(srv.pid)
        assert_zero_nvidia_fds()
        print(f"[llama] CPU server healthy on :{args.port} pid={srv.pid} (0 nvidia fds)", flush=True)

        for preset in presets:
            out_path = round_dir / f"light_v2c_{preset}.jsonl"
            preds, counts = run_preset(
                session,
                clips,
                parakeet_map,
                preset,
                out_path,
                use_prompt_decode=args.use_prompt_decode,
                enable_discourse_restore=not args.no_discourse_restore,
                enable_layout=not args.no_layout,
            )
            preds_by_preset[preset] = preds
            actions_by_preset[preset] = dict(counts)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        log_f.close()
        print(f"[llama] stopped cleanly on :{args.port}", flush=True)

    # Score all presets cleanly after llama-server is stopped.
    summaries: dict[str, Any] = {}
    for preset in presets:
        print(f"[score:{args.round}] scoring {preset} (run_amend={args.run_amend})...", flush=True)
        summaries[preset] = score_preset(
            clips,
            preds_by_preset[preset],
            preset,
            baseline_dir,
            round_dir / "eval" / preset,
            run_amend=args.run_amend,
            amend_cache_dir=root / ".amend_cache",
            amend_subset=args.amend_subset,
        )
        o = summaries[preset]["overall"]
        am = summaries[preset].get("amend")
        am_str = (
            f" AMEND={am['speech_amend_pct']:.2f}% ZER={am['speech_zer_pct']:.2f}% "
            f"(calls={am['judge_calls']}, cache={am['cache_hits']}, fail={am['failures']})"
            if am
            else ""
        )
        print(
            f"[RESULT:{args.round}:{preset}] WER={o['intended_wer_pct']:.2f}% "
            f"npWER={o['no_punct_wer_pct']:.2f}% CER={o['intended_cer_pct']:.2f}% "
            f"entCS={o['entity_cs_recall_pct']:.2f}% distFI={o['distractor_false_insert_pct']:.2f}% "
            f"joinAcc={o['cursor_join_casing_acc_pct']:.2f}% nsE={o['nonspeech_empty_pct']:.2f}% "
            f"trunc={o['truncation_drop_pct']:.2f}%{am_str}",
            flush=True,
        )

    round_summary = {
        "round": args.round,
        "use_prompt_decode": args.use_prompt_decode,
        "enable_discourse_restore": not args.no_discourse_restore,
        "enable_layout": not args.no_layout,
        "live_llm_calls": session.live_calls,
        "session_dedup_hits": session.dedup_hits,
        "actions_by_preset": actions_by_preset,
        "presets": {
            k: {
                "overall": v["overall"],
                "by_tier": v["by_tier"],
                "amend": v.get("amend"),
                "delta_vs_same_baseline": {
                    m: v["comparison_vs_same_baseline"]["overall"][m]
                    for m in (
                        "intended_wer_pct",
                        "no_punct_wer_pct",
                        "intended_cer_pct",
                        "entity_cs_recall_pct",
                        "cursor_join_casing_acc_pct",
                        "truncation_drop_pct",
                    )
                },
                "delta_vs_baseline_C2_minimal": {
                    m: v["comparison_vs_baseline_C2_minimal"]["overall"][m]
                    for m in (
                        "intended_wer_pct",
                        "no_punct_wer_pct",
                        "intended_cer_pct",
                        "entity_cs_recall_pct",
                        "cursor_join_casing_acc_pct",
                        "truncation_drop_pct",
                    )
                },
            }
            for k, v in summaries.items()
        },
    }
    (round_dir / "round_summary.json").write_text(
        json.dumps(round_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"EXP_STYLE_FIDELITY_{args.round.upper()}_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
