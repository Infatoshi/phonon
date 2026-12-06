#!/usr/bin/env python3
"""Evaluate composed Thinker 1 (ASR Uncertainty + Entity Grounding) + Thinker 2 (Orthogonal Style + Fidelity Guard)
on frozen PhononBench v1 (CPU-only, cached stratified-120 AMEND)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/data/phonon/phonon_bench_v1")
CODE = ROOT / "code"
MANIFEST = ROOT / "manifest.jsonl"
R4B_DIR = ROOT / "runs" / "exp_asr_interface" / "r4b_final_full"
BASE_DIR = ROOT / "runs" / "baseline"
OUT_DIR = ROOT / "runs" / "combined_t1_t2"

sys.path.insert(0, str(CODE))


def main() -> None:
    from bench.phonon_bench_v1.metrics import compare_runs, evaluate_predictions
    from bench.phonon_bench_v1.runner import load_predictions_jsonl, resolve_prompt_context
    from bench.phonon_bench_v1.schema import load_manifest
    from sidecar.coherence_guard import apply_orthogonal_style_and_fidelity
    from sidecar.refiner_prompt import StylePlan, plan_orthogonal_style

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = load_manifest(MANIFEST, verify_checksum=True, strict_provenance=True)
    pk_map = load_predictions_jsonl(BASE_DIR / "parakeet_n8avg.jsonl")
    r4b_c0 = load_predictions_jsonl(R4B_DIR / "light_v2c_C0_cold.jsonl")
    r4b_c2 = load_predictions_jsonl(R4B_DIR / "light_v2c_C2_minimal.jsonl")

    presets = [
        ("C0_cold", "C0_cold", "minimal", False, False, r4b_c0, BASE_DIR / "light_v2c_C0_cold.jsonl"),
        ("C1_routed", "C1_routed", "routed", True, False, r4b_c0, BASE_DIR / "light_v2c_C1_routed.jsonl"),
        ("C2_minimal", "C2_context", "minimal", False, True, r4b_c2, BASE_DIR / "light_v2c_C2_minimal.jsonl"),
        ("C2_routed", "C2_context", "routed", True, True, r4b_c2, BASE_DIR / "light_v2c_C2_routed.jsonl"),
    ]

    combined_summary: dict[str, dict] = {}
    for label, cfg, c2_mode, is_routed, use_ctx, src_map, base_path in presets:
        preds_path = OUT_DIR / f"combined_{label}.jsonl"
        preds_map: dict[str, str] = {}
        with preds_path.open("w", encoding="utf-8") as f:
            for clip in clips:
                raw_asr = pk_map[clip.id]
                refined = src_map[clip.id]
                if not raw_asr.strip():
                    final = ""
                else:
                    ctx = clip.session_context
                    app_cat = ctx.app_category if ctx is not None else ""
                    plan = (
                        plan_orthogonal_style(app_cat, domain=clip.domain, use_prompt_decode=False)
                        if is_routed
                        else StylePlan()
                    )
                    resolved = resolve_prompt_context(clip, cfg, c2_mode=c2_mode)
                    raw_before = ctx.before_cursor if (use_ctx and ctx is not None) else None
                    vocab = list(resolved.vocab) if use_ctx else []
                    on_screen = (ctx.on_screen or "") if (use_ctx and ctx is not None) else ""
                    final, _diag = apply_orthogonal_style_and_fidelity(
                        raw_asr,
                        refined,
                        style_plan=plan,
                        before_cursor=raw_before,
                        vocab=vocab,
                        on_screen=on_screen,
                        minimal_fallback=refined,
                        enable_discourse_restore=True,
                        enable_layout=True,
                    )
                preds_map[clip.id] = final
                f.write(json.dumps({"id": clip.id, "text": final}, ensure_ascii=False) + "\n")

        eval_out = OUT_DIR / "eval" / label
        eval_out.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                shutil.which("uv") or "uv",
                "run",
                "--with",
                "jiwer",
                "--with",
                "amend-va==0.2.2",
                "python",
                "-m",
                "bench.phonon_bench_v1.runner",
                "--manifest",
                str(MANIFEST),
                "--verify-checksum",
                "--config",
                cfg,
                "--c2-mode",
                c2_mode,
                "--label",
                f"combined_{label}",
                "--preds-jsonl",
                str(preds_path),
                "--baseline-preds-jsonl",
                str(base_path),
                "--run-amend",
                "--amend-subset",
                "stratified_120",
                "--strict-amend-fail-zero",
                "--amend-cache-dir",
                str(ROOT / ".amend_cache"),
                "--out-dir",
                str(eval_out),
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(CODE)},
            check=True,
        )
        s = json.loads((eval_out / "summary.json").read_text(encoding="utf-8"))
        # Compute ZER from amend_details.jsonl if present, else from amend cache
        am = s["amend"]
        recs = am.get("records") or []
        zer_sp = None
        if not recs:
            # load from amend_cache directly for the stratified_120 subset
            from bench.phonon_bench_v1.amend_scorer import AmendCache
            from bench.phonon_bench_v1.runner import select_amend_subset
            cache = AmendCache(ROOT / ".amend_cache")
            sub = select_amend_subset(clips, "stratified_120")
            sp_clips = [c for c in sub if not c.is_nonspeech]
            zeros = 0
            for c in sp_clips:
                hit = cache.get(c.id, preds_map[c.id], model=am["model"], effort=am["effort"])
                if hit is not None and hit.get("edits") == 0:
                    zeros += 1
            zer_sp = round(zeros / max(len(sp_clips), 1) * 100.0, 2)
        else:
            sp_recs = [r for r in recs if not r.get("is_nonspeech")]
            zer_sp = round(sum(1 for r in sp_recs if r.get("edits") == 0) / max(len(sp_recs), 1) * 100.0, 2)

        ov = s["metrics"]["overall"]
        combined_summary[label] = {
            "overall": ov,
            "by_tier": s["metrics"]["by_tier"],
            "comparison_vs_baseline": s["comparison_vs_baseline"]["overall"],
            "amend_speech_pct": am["speech_amend_pct"],
            "amend_by_tier": am["by_tier"],
            "amend_zer_speech_pct": zer_sp,
            "amend_fail": am.get("failed", 0),
            "amend_cache_hits": am.get("cache_hits", 0),
            "amend_judge_calls": am.get("judge_calls", 0),
        }
        print(
            f"[COMBINED {label:10s}] WER={ov['intended_wer_pct']:.2f}% npWER={ov['no_punct_wer_pct']:.2f}% "
            f"CER={ov['intended_cer_pct']:.2f}% entCS={ov['entity_cs_recall_pct']:.2f}% "
            f"distFI={ov['distractor_false_insert_pct']:.2f}% join={ov['cursor_join_casing_acc_pct']:.2f}% "
            f"AMEND={am['speech_amend_pct']:.2f}% ZER={zer_sp:.2f}% (hits={am.get('cache_hits')}, calls={am.get('judge_calls')})",
            flush=True,
        )

    (OUT_DIR / "combined_summary.json").write_text(json.dumps(combined_summary, indent=2), encoding="utf-8")
    print("COMBINED_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
