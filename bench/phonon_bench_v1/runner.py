"""Unified CLI & Python runner for PhononBench v1 (config matrix, request builders, scoring, AMEND)."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import logging
import math
import random
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

# Ensure repo root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sidecar.refiner_prompt import (  # noqa: E402
    MODE_LINES as LIGHT_MODE_LINES,
    before_text as refiner_before_text,
    screen_text as refiner_screen_text,
    system_prompt as light_system_prompt,
    user_turn as light_user_turn,
)

from .amend_scorer import (  # noqa: E402
    DEFAULT_AMEND_EFFORT,
    DEFAULT_AMEND_MODE,
    DEFAULT_AMEND_MODEL,
    DEFAULT_AMEND_RETRIES,
    DEFAULT_AMEND_WORKERS,
    AmendRunSummary,
    AmendScorer,
)
from .metrics import (  # noqa: E402
    EvalResult,
    compare_runs,
    evaluate_predictions,
)
from .schema import BenchClip, compute_file_sha256, load_manifest  # noqa: E402

ConfigName = Literal["C0_cold", "C1_routed", "C2_context"]
C2Mode = Literal["minimal", "routed"]
AmendSubset = Literal["all", "stratified_120"]

VALID_CONFIGS: tuple[str, ...] = ("C0_cold", "C1_routed", "C2_context")
VALID_C2_MODES: tuple[str, ...] = ("minimal", "routed")
VALID_REQUEST_TARGETS: tuple[str, ...] = ("parakeet", "light_v2c", "frontier_v7")

# Official Frontier v7 writing mode descriptions matching /scratch/phonon_frontier/train/prompts.py.
FRONTIER_WRITING_MODES: dict[str, str] = {
    "minimal": "minimal (notes and documents)",
    "casual": "casual (a chat message)",
    "formal": "formal (an email or document)",
    "prompt": "prompt (an instruction to an AI assistant)",
}

# PhononBench v1 app-category -> writing mode routing table for C1_routed (and C2_context --c2-mode routed).
APP_CATEGORY_TO_MODE: dict[str, str] = {
    "personal_messaging": "casual",
    "chat": "casual",
    "messaging": "casual",
    "email": "formal",
    "work_chat": "formal",
    "code": "prompt",
    "ai_prompt": "prompt",
    "coding": "prompt",
    "terminal": "prompt",
    "ide": "prompt",
    "docs_notes": "minimal",
    "docs": "minimal",
    "long_form": "minimal",
    "technical": "minimal",
    "medical": "minimal",
    "other": "minimal",
}


def build_sys_prompt_v7(
    vocab: Sequence[str] | None = None,
    screen: str = "",
    raw_lower: bool = False,
    writing_mode: str = "",
    before_cursor: str = "",
) -> str:
    """Exact Frontier v7 composable system prompt matching /scratch/phonon_frontier/train/prompts.py."""
    if raw_lower:
        parts = [
            "Transcribe the spoken audio accurately in the exact language spoken (raw lowercase, no punctuation); never translate."
        ]
    else:
        parts = [
            "Transcribe the spoken audio accurately in the exact language spoken; never translate."
        ]
    if writing_mode and writing_mode in FRONTIER_WRITING_MODES:
        parts.append(f"Writing mode: {FRONTIER_WRITING_MODES[writing_mode]}.")
    if vocab:
        parts.append(
            "Domain vocabulary terms if spoken (ignore any not spoken): " + ", ".join(vocab) + "."
        )
    if screen:
        parts.append("On screen (use only if spoken): " + screen)
    if before_cursor:
        parts.append("Before cursor: " + before_cursor)
    return " ".join(parts)


def route_writing_mode(clip: BenchClip) -> str:
    """Resolve writing mode for a clip from session_context.app_category (falling back to clip.domain)."""
    cat = ""
    if clip.session_context and clip.session_context.app_category:
        cat = clip.session_context.app_category.strip().lower()
    if cat in APP_CATEGORY_TO_MODE:
        return APP_CATEGORY_TO_MODE[cat]
    dom = (clip.domain or "").strip().lower()
    return APP_CATEGORY_TO_MODE.get(dom, "minimal")


def shuffle_vocab_deterministic(
    clip_id: str,
    vocab_positive: Sequence[str],
    vocab_distractors: Sequence[str],
) -> list[str]:
    """Combine positive + distractor vocab and shuffle deterministically by clip_id so position never leaks."""
    deduped: list[str] = []
    seen: set[str] = set()
    for term in list(vocab_positive) + list(vocab_distractors):
        cleaned = term.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    # Sort canonically before seeded shuffle so order is independent of positive/distractor split order.
    deduped.sort()
    seed = int(hashlib.sha256(clip_id.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    rng.shuffle(deduped)
    return deduped


@dataclass(frozen=True)
class ResolvedPromptContext:
    """Exact config-resolved inputs fed to Light v2c and Frontier v7 prompt builders."""

    config: ConfigName
    writing_mode: str
    vocab: tuple[str, ...]
    on_screen: str
    before_cursor: str


def resolve_prompt_context(
    clip: BenchClip,
    config: ConfigName,
    *,
    c2_mode: C2Mode = "minimal",
) -> ResolvedPromptContext:
    """Resolve writing mode, vocabulary, on-screen, and before-cursor context for a config preset."""
    if config not in VALID_CONFIGS:
        raise ValueError(f"unknown config {config!r}; expected one of {VALID_CONFIGS}")
    if c2_mode not in VALID_C2_MODES:
        raise ValueError(f"unknown c2_mode {c2_mode!r}; expected one of {VALID_C2_MODES}")

    if config == "C0_cold":
        return ResolvedPromptContext(
            config=config,
            writing_mode="minimal",
            vocab=(),
            on_screen="",
            before_cursor="",
        )

    if config == "C1_routed":
        return ResolvedPromptContext(
            config=config,
            writing_mode=route_writing_mode(clip),
            vocab=(),
            on_screen="",
            before_cursor="",
        )

    # C2_context
    mode = route_writing_mode(clip) if c2_mode == "routed" else "minimal"
    ctx = clip.session_context
    if ctx is None:
        return ResolvedPromptContext(
            config=config,
            writing_mode=mode,
            vocab=(),
            on_screen="",
            before_cursor="",
        )

    vocab = tuple(
        shuffle_vocab_deterministic(clip.id, ctx.vocab_positive, ctx.vocab_distractors)
    )
    return ResolvedPromptContext(
        config=config,
        writing_mode=mode,
        vocab=vocab,
        on_screen=refiner_screen_text(ctx.on_screen),
        before_cursor=refiner_before_text(ctx.before_cursor),
    )


def plan_pause_chunks(
    wav_path: str | Path,
    *,
    chunk_s: float = 25.0,
    min_chunk_s: float = 8.0,
    search_window_s: float = 4.0,
    frame_ms: int = 20,
) -> list[dict[str, float]]:
    """Compute silence-valley pause chunk boundaries for a 16-bit PCM WAV file."""
    path = Path(wav_path)
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        if sr <= 0 or n_frames <= 0:
            return []
        total_s = n_frames / sr
        if total_s <= chunk_s:
            return [{"start_s": 0.0, "end_s": round(total_s, 3)}]
        if sampwidth != 2:
            # Fallback to uniform splits for non-PCM16 wavs.
            chunks: list[dict[str, float]] = []
            cur = 0.0
            while cur < total_s:
                nxt = min(total_s, cur + chunk_s)
                chunks.append({"start_s": round(cur, 3), "end_s": round(nxt, 3)})
                cur = nxt
            return chunks
        raw = wf.readframes(n_frames)

    samples = array.array("h")
    samples.frombytes(raw)
    if n_channels > 1:
        mono = [
            sum(samples[i + c] for c in range(n_channels)) / n_channels
            for i in range(0, len(samples), n_channels)
        ]
    else:
        mono = list(samples)

    frame_len = max(1, int(sr * frame_ms / 1000))
    energies: list[float] = []
    for i in range(0, len(mono), frame_len):
        window = mono[i : i + frame_len]
        rms = math.sqrt(sum(s * s for s in window) / len(window)) if window else 0.0
        energies.append(rms)

    frame_s = frame_len / sr
    chunks = []
    start_s = 0.0
    while start_s < total_s - 1e-6:
        if total_s - start_s <= chunk_s:
            chunks.append({"start_s": round(start_s, 3), "end_s": round(total_s, 3)})
            break
        target_s = start_s + chunk_s
        lo_s = max(start_s + min_chunk_s, target_s - search_window_s)
        hi_s = min(total_s - 0.5, target_s)
        lo_f = max(0, int(lo_s / frame_s))
        hi_f = min(len(energies) - 1, int(hi_s / frame_s))
        if hi_f <= lo_f:
            split_s = target_s
        else:
            best_f = min(range(lo_f, hi_f + 1), key=lambda f: energies[f])
            split_s = (best_f + 0.5) * frame_s
        chunks.append({"start_s": round(start_s, 3), "end_s": round(split_s, 3)})
        start_s = split_s
    return chunks


def build_parakeet_request(
    clip: BenchClip,
    config: ConfigName,
    *,
    chunk_s: float | None = None,
    compute_chunks: bool = False,
) -> dict[str, Any]:
    """Build Parakeet ASR request record."""
    req: dict[str, Any] = {
        "id": clip.id,
        "target": "parakeet",
        "config": config,
        "tier": clip.tier,
        "domain": clip.domain,
        "wav_path": clip.wav_path,
        "wav_sha256": clip.wav_sha256,
        "duration_s": clip.duration_s,
        "is_nonspeech": clip.is_nonspeech,
        "chunk_s": chunk_s,
        "needs_chunking": bool(chunk_s is not None and clip.duration_s > chunk_s),
    }
    if compute_chunks and chunk_s is not None and Path(clip.wav_path).is_file():
        req["pause_chunks"] = plan_pause_chunks(clip.wav_path, chunk_s=chunk_s)
    return req


def build_light_request(
    clip: BenchClip,
    config: ConfigName,
    *,
    c2_mode: C2Mode = "minimal",
    raw_transcript: str = "",
    chunk_s: float | None = None,
) -> dict[str, Any]:
    """Build exact Light v2c (`llm_run.py` / sidecar refiner) request matching sidecar/refiner_prompt.py."""
    resolved = resolve_prompt_context(clip, config, c2_mode=c2_mode)
    raw_before = (
        clip.session_context.before_cursor
        if (config == "C2_context" and clip.session_context is not None)
        else None
    )
    raw_screen = (
        clip.session_context.on_screen
        if (config == "C2_context" and clip.session_context is not None)
        else None
    )
    mode_line = LIGHT_MODE_LINES[resolved.writing_mode]
    sys_prompt = light_system_prompt(
        list(resolved.vocab),
        mode_line=mode_line,
        screen=raw_screen,
        before=raw_before,
    )
    u_turn = light_user_turn(raw_transcript, raw_before) if raw_transcript else ""

    return {
        "id": clip.id,
        "target": "light_v2c",
        "config": config,
        "c2_mode": c2_mode if config == "C2_context" else None,
        "tier": clip.tier,
        "domain": clip.domain,
        "writing_mode": resolved.writing_mode,
        "wav_path": clip.wav_path,
        "duration_s": clip.duration_s,
        "chunk_s": chunk_s,
        "needs_chunking": bool(chunk_s is not None and clip.duration_s > chunk_s),
        "vocab": list(resolved.vocab),
        "on_screen": resolved.on_screen,
        "before_cursor": resolved.before_cursor,
        "raw_transcript": raw_transcript,
        "system_prompt": sys_prompt,
        "user_turn": u_turn,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": u_turn},
        ],
    }


def build_frontier_request(
    clip: BenchClip,
    config: ConfigName,
    *,
    c2_mode: C2Mode = "minimal",
    chunk_s: float | None = None,
    compute_chunks: bool = False,
) -> dict[str, Any]:
    """Build exact Frontier v7 (`phonon_cuda`) request matching /scratch/phonon_frontier/train/prompts.py."""
    resolved = resolve_prompt_context(clip, config, c2_mode=c2_mode)
    sys_prompt = build_sys_prompt_v7(
        vocab=list(resolved.vocab) if resolved.vocab else None,
        screen=resolved.on_screen,
        raw_lower=False,
        writing_mode=resolved.writing_mode,
        before_cursor=resolved.before_cursor,
    )
    req: dict[str, Any] = {
        "id": clip.id,
        "target": "frontier_v7",
        "config": config,
        "c2_mode": c2_mode if config == "C2_context" else None,
        "tier": clip.tier,
        "domain": clip.domain,
        "writing_mode": resolved.writing_mode,
        "wav_path": clip.wav_path,
        "wav_sha256": clip.wav_sha256,
        "duration_s": clip.duration_s,
        "is_nonspeech": clip.is_nonspeech,
        "chunk_s": chunk_s,
        "needs_chunking": bool(chunk_s is not None and clip.duration_s > chunk_s),
        "vocab": list(resolved.vocab),
        "on_screen": resolved.on_screen,
        "before_cursor": resolved.before_cursor,
        "system_prompt": sys_prompt,
    }
    if compute_chunks and chunk_s is not None and Path(clip.wav_path).is_file():
        req["pause_chunks"] = plan_pause_chunks(clip.wav_path, chunk_s=chunk_s)
    return req


def emit_requests(
    clips: Sequence[BenchClip],
    out_dir: str | Path,
    *,
    config: ConfigName,
    c2_mode: C2Mode = "minimal",
    targets: Sequence[str] = VALID_REQUEST_TARGETS,
    asr_transcripts: Mapping[str, str] | None = None,
    chunk_s: float | None = None,
    compute_chunks: bool = False,
) -> dict[str, Path]:
    """Write request JSONL files for requested inference targets."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    suffix = f"{config}_{c2_mode}" if config == "C2_context" else config

    for target in targets:
        if target not in VALID_REQUEST_TARGETS:
            raise ValueError(f"unknown request target {target!r}; expected one of {VALID_REQUEST_TARGETS}")
        path = dest / f"requests_{target}_{suffix}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for clip in clips:
                if target == "parakeet":
                    row = build_parakeet_request(
                        clip, config, chunk_s=chunk_s, compute_chunks=compute_chunks
                    )
                elif target == "light_v2c":
                    raw_tx = (asr_transcripts or {}).get(clip.id, "")
                    row = build_light_request(
                        clip, config, c2_mode=c2_mode, raw_transcript=raw_tx, chunk_s=chunk_s
                    )
                else:
                    row = build_frontier_request(
                        clip,
                        config,
                        c2_mode=c2_mode,
                        chunk_s=chunk_s,
                        compute_chunks=compute_chunks,
                    )
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        written[target] = path
    return written


def load_predictions_jsonl(path: str | Path) -> dict[str, str]:
    """Load pre-decoded predictions JSONL keyed by clip id."""
    preds: dict[str, str] = {}
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            clip_id = obj.get("id") or obj.get("clip_id")
            if not isinstance(clip_id, str) or not clip_id.strip():
                raise ValueError(f"{p}:{lineno}: missing string 'id' field")
            pred_val: Any = None
            for key in ("pred", "prediction", "text", "hyp", "output"):
                if key in obj and obj[key] is not None:
                    pred_val = obj[key]
                    break
            if pred_val is None:
                pred_val = ""
            if not isinstance(pred_val, str):
                raise ValueError(f"{p}:{lineno}: prediction for {clip_id!r} must be string")
            preds[clip_id.strip()] = pred_val
    return preds


def select_amend_subset(
    clips: Sequence[BenchClip],
    subset: AmendSubset = "all",
    *,
    target_n: int = 120,
    seed: int = 20261204,
) -> list[BenchClip]:
    """Select either all clips or a deterministic tier+domain stratified subset for AMEND."""
    if subset == "all" or len(clips) <= target_n:
        return list(clips)
    if subset != "stratified_120":
        raise ValueError(f"unknown amend subset {subset!r}; expected 'all' or 'stratified_120'")

    tiers = [t for t in ("easy", "medium", "hard") if any(c.tier == t for c in clips)]
    if not tiers:
        return []

    by_tier: dict[str, list[BenchClip]] = {
        t: sorted((c for c in clips if c.tier == t), key=lambda c: c.id) for t in tiers
    }

    # Allocate tier quotas evenly, spilling surplus to remaining tiers.
    base_q = target_n // len(tiers)
    rem = target_n % len(tiers)
    quotas: dict[str, int] = {}
    for i, t in enumerate(tiers):
        quotas[t] = min(len(by_tier[t]), base_q + (1 if i < rem else 0))

    deficit = target_n - sum(quotas.values())
    while deficit > 0:
        progressed = False
        for t in tiers:
            if quotas[t] < len(by_tier[t]):
                quotas[t] += 1
                deficit -= 1
                progressed = True
                if deficit == 0:
                    break
        if not progressed:
            break

    selected: list[BenchClip] = []
    for t in tiers:
        t_clips = by_tier[t]
        q = quotas[t]
        by_dom: dict[str, list[BenchClip]] = {}
        for c in t_clips:
            by_dom.setdefault(c.domain, []).append(c)
        doms = sorted(by_dom)
        # Deterministically shuffle within each domain using clip-independent hash seed.
        for dom in doms:
            dom_seed = int(hashlib.sha256(f"{seed}:{t}:{dom}".encode("utf-8")).hexdigest()[:16], 16)
            rng = random.Random(dom_seed)
            rng.shuffle(by_dom[dom])

        # Round-robin across domains inside the tier so every domain is covered proportionally.
        picked: list[BenchClip] = []
        idx = 0
        while len(picked) < q:
            added_any = False
            for dom in doms:
                bucket = by_dom[dom]
                if idx < len(bucket):
                    picked.append(bucket[idx])
                    added_any = True
                    if len(picked) == q:
                        break
            if not added_any:
                break
            idx += 1
        selected.extend(picked)

    # Restore original manifest order for clean readability.
    chosen_ids = {c.id for c in selected}
    return [c for c in clips if c.id in chosen_ids]


def _fmt_metric(val: float | None, suffix: str = "%") -> str:
    if val is None:
        return "n/a"
    return f"{val:.2f}{suffix}"


def format_markdown_report(
    eval_result: EvalResult,
    *,
    run_label: str,
    config: ConfigName,
    amend_summary: AmendRunSummary | None = None,
    comparison: Mapping[str, Any] | None = None,
    baseline_label: str = "baseline",
) -> str:
    """Render a crisp, narrow markdown report with tier table, optional delta table, and top-10 worst failures."""
    lines: list[str] = []
    lines.append(f"# PhononBench v1 Report: {run_label} ({config})")
    lines.append("")

    # Primary tier summary table (4 columns max for readability)
    lines.append("## Core Metrics by Tier")
    lines.append("")
    lines.append("| Slice | WER (%) | No-Punct (%) | Entity CS (%) |")
    lines.append("|---|---:|---:|---:|")
    slices: list[tuple[str, dict[str, Any]]] = [("overall", eval_result.overall)]
    for t in ("easy", "medium", "hard"):
        if t in eval_result.by_tier:
            slices.append((t, eval_result.by_tier[t]))
    for name, m in slices:
        lines.append(
            f"| {name} (n={m['n_clips']}) | {_fmt_metric(m['intended_wer_pct'], '')} "
            f"| {_fmt_metric(m['no_punct_wer_pct'], '')} | {_fmt_metric(m['entity_cs_recall_pct'], '')} |"
        )
    lines.append("")

    # Safety / context / guardrails table
    lines.append("## Context & Guardrail Metrics")
    lines.append("")
    lines.append("| Slice | Distract (%) | Cursor (%) | Nonspeech (%) |")
    lines.append("|---|---:|---:|---:|")
    for name, m in slices:
        lines.append(
            f"| {name} | {_fmt_metric(m['distractor_false_insert_pct'], '')} "
            f"| {_fmt_metric(m['cursor_join_casing_acc_pct'], '')} "
            f"| {_fmt_metric(m['nonspeech_empty_pct'], '')} |"
        )
    lines.append("")

    lines.append("| Slice | CER (%) | Filler (%) | Trunc (%) |")
    lines.append("|---|---:|---:|---:|")
    for name, m in slices:
        lines.append(
            f"| {name} | {_fmt_metric(m['intended_cer_pct'], '')} "
            f"| {_fmt_metric(m['filler_leak_pct'], '')} "
            f"| {_fmt_metric(m['truncation_drop_pct'], '')} |"
        )
    lines.append("")

    if amend_summary is not None:
        lines.append("## AMEND Judge Summary")
        lines.append("")
        lines.append(
            f"Model: {amend_summary.model} (effort={amend_summary.effort}, mode={amend_summary.mode}), "
            f"judge_calls={amend_summary.judge_calls}, cache_hits={amend_summary.cache_hits}, "
            f"nonspeech_skipped={amend_summary.nonspeech_skipped}, fail={amend_summary.failures}."
        )
        lines.append("")
        lines.append("| Slice | Speech AMEND (%) | Overall AMEND (%) | Fails |")
        lines.append("|---|---:|---:|---:|")
        lines.append(
            f"| overall | {_fmt_metric(amend_summary.speech_amend_pct, '')} "
            f"| {_fmt_metric(amend_summary.overall_amend_pct, '')} | {amend_summary.failures} |"
        )
        for t in ("easy", "medium", "hard"):
            if t in amend_summary.by_tier:
                tm = amend_summary.by_tier[t]
                lines.append(
                    f"| {t} | {_fmt_metric(tm['speech_amend_pct'], '')} "
                    f"| {_fmt_metric(tm['overall_amend_pct'], '')} | {tm['failures']} |"
                )
        lines.append("")

    if comparison is not None:
        lines.append(f"## Paired Bootstrap Delta vs {baseline_label}")
        lines.append("")
        lines.append("| Metric | Base | Cand | Delta (95% CI) |")
        lines.append("|---|---:|---:|---:|")
        for metric_name, stats in comparison.get("overall", {}).items():
            if stats.get("delta") is None:
                continue
            sig = "*" if stats.get("significant") else ""
            lines.append(
                f"| {metric_name} | {stats['base']:.2f} | {stats['cand']:.2f} "
                f"| {stats['delta']:+.2f} [{stats['ci_low']:+.2f}, {stats['ci_high']:+.2f}]{sig} |"
            )
        lines.append("")

    # Top-10 worst failures per tier
    lines.append("## Top-10 Worst Failures by Tier")
    lines.append("")
    for tier in ("easy", "medium", "hard"):
        fails = eval_result.worst_failures_by_tier.get(tier)
        if not fails:
            continue
        lines.append(f"### {tier.capitalize()} Tier")
        lines.append("")
        for rank, item in enumerate(fails, start=1):
            flags = item["flags"]
            active_flags = [k for k, v in flags.items() if v]
            flag_str = ", ".join(active_flags) if active_flags else "none"
            lines.append(
                f"{rank}. `{item['id']}` ({item['domain']}, {item['duration_s']}s, "
                f"WER={item['wer_pct']}%, flags={flag_str})"
            )
            lines.append(f"   - intended: {item['intended_text']!r}")
            lines.append(f"   - pred: {item['pred']!r}")
            if amend_summary is not None and item["id"] in amend_summary.per_clip:
                am = amend_summary.per_clip[item["id"]]
                lines.append(f"   - amend_fixed: {am['fixed']!r} (edits={am['edits']})")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PhononBench v1 evaluation & request-matrix runner")
    p.add_argument("--manifest", required=True, help="Path to PhononBench v1 JSONL manifest")
    p.add_argument(
        "--config",
        default="C0_cold",
        choices=VALID_CONFIGS,
        help="Prompt/context configuration preset",
    )
    p.add_argument(
        "--c2-mode",
        default="minimal",
        choices=VALID_C2_MODES,
        help="Writing mode strategy under C2_context (default: minimal)",
    )
    p.add_argument("--label", default="candidate", help="Run label for summaries/reports")

    # Integrity options
    p.add_argument("--verify-checksum", action="store_true", help="Verify <manifest>.sha256 sidecar")
    p.add_argument("--expected-sha256", default=None, help="Explicit frozen manifest SHA-256")
    p.add_argument("--verify-wav-files", action="store_true", help="Verify every clip wav exists and matches wav_sha256")
    p.add_argument("--no-strict-provenance", action="store_true", help="Disable zero-TTS/zero-leak provenance checks (not recommended)")

    # Request generation
    p.add_argument("--build-requests", action="store_true", help="Emit request JSONLs for Parakeet, Light v2c, and Frontier v7")
    p.add_argument(
        "--request-targets",
        default="parakeet,light_v2c,frontier_v7",
        help="Comma-separated request targets when --build-requests is set",
    )
    p.add_argument("--asr-jsonl", default=None, help="Optional Parakeet ASR JSONL to populate light_v2c user_turn")
    p.add_argument("--chunk-s", type=float, default=None, help="Optional pause chunking window in seconds (e.g. 25)")
    p.add_argument("--compute-pause-chunks", action="store_true", help="Compute exact WAV silence-valley chunk boundaries")
    p.add_argument("--requests-dir", default=None, help="Output directory for generated request JSONLs")

    # Scoring pre-decoded predictions
    p.add_argument("--preds-jsonl", default=None, help="Pre-decoded predictions JSONL to evaluate")
    p.add_argument("--baseline-preds-jsonl", default=None, help="Optional baseline predictions JSONL for paired bootstrap deltas")
    p.add_argument("--baseline-label", default="baseline", help="Label for baseline comparison")
    p.add_argument("--allow-missing", action="store_true", help="Allow missing predictions (treated as empty string)")
    p.add_argument("--top-k-failures", type=int, default=10, help="Worst failure diagnostics per tier (default: 10)")
    p.add_argument("--bootstrap-resamples", type=int, default=1000, help="Bootstrap resamples for compare_runs")

    # AMEND options
    p.add_argument("--run-amend", action="store_true", help="Run VoiceArenaAI/AMEND judge pass")
    p.add_argument("--amend-subset", default="stratified_120", choices=("all", "stratified_120"))
    p.add_argument("--amend-cache-dir", default=None, help="Persistent AMEND JSONL cache directory")
    p.add_argument("--amend-model", default=DEFAULT_AMEND_MODEL)
    p.add_argument("--amend-effort", default=DEFAULT_AMEND_EFFORT)
    p.add_argument("--amend-workers", type=int, default=DEFAULT_AMEND_WORKERS)
    p.add_argument("--amend-mode", default=DEFAULT_AMEND_MODE, choices=("sync", "batch"))
    p.add_argument("--amend-retries", type=int, default=DEFAULT_AMEND_RETRIES)
    p.add_argument("--strict-amend-fail-zero", action="store_true", help="Raise non-zero exit if any AMEND clip fails")

    # Outputs
    p.add_argument("--out-dir", default=None, help="Directory for summary.json, report.md, and requests/")
    p.add_argument("--out-json", default=None, help="Explicit path for summary JSON")
    p.add_argument("--out-md", default=None, help="Explicit path for markdown report")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)

    manifest_path = Path(args.manifest)
    clips = load_manifest(
        manifest_path,
        expected_sha256=args.expected_sha256,
        verify_checksum=args.verify_checksum,
        verify_wav_files=args.verify_wav_files,
        strict_provenance=not args.no_strict_provenance,
    )
    manifest_sha256 = compute_file_sha256(manifest_path)

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.build_requests:
        targets = [t.strip() for t in args.request_targets.split(",") if t.strip()]
        req_dir = Path(args.requests_dir) if args.requests_dir else (out_dir / "requests" if out_dir else Path("requests"))
        asr_map = load_predictions_jsonl(args.asr_jsonl) if args.asr_jsonl else None
        written = emit_requests(
            clips,
            req_dir,
            config=args.config,
            c2_mode=args.c2_mode,
            targets=targets,
            asr_transcripts=asr_map,
            chunk_s=args.chunk_s,
            compute_chunks=args.compute_pause_chunks,
        )
        for target, path in written.items():
            print(f"wrote {target} requests ({len(clips)} clips): {path}")

    if not args.preds_jsonl:
        if not args.build_requests:
            raise SystemExit("Provide --preds-jsonl and/or --build-requests.")
        return 0

    preds = load_predictions_jsonl(args.preds_jsonl)
    eval_result = evaluate_predictions(
        clips,
        preds,
        top_k_failures=args.top_k_failures,
        allow_missing=args.allow_missing,
    )

    comparison: dict[str, Any] | None = None
    if args.baseline_preds_jsonl:
        base_preds = load_predictions_jsonl(args.baseline_preds_jsonl)
        base_eval = evaluate_predictions(
            clips,
            base_preds,
            top_k_failures=args.top_k_failures,
            allow_missing=args.allow_missing,
        )
        comparison = compare_runs(
            base_eval,
            eval_result,
            n_resamples=args.bootstrap_resamples,
        )

    amend_summary: AmendRunSummary | None = None
    if args.run_amend:
        amend_clips = select_amend_subset(clips, subset=args.amend_subset)
        cache_dir = (
            Path(args.amend_cache_dir)
            if args.amend_cache_dir
            else (out_dir / "amend_cache" if out_dir else manifest_path.parent / ".amend_cache")
        )
        scorer = AmendScorer(
            cache_dir=cache_dir,
            model=args.amend_model,
            effort=args.amend_effort,
            workers=args.amend_workers,
            mode=args.amend_mode,
            retries=args.amend_retries,
        )
        amend_summary = scorer.score(
            amend_clips,
            preds,
            strict_fail_zero=args.strict_amend_fail_zero,
        )

    payload: dict[str, Any] = {
        "benchmark": "PhononBench v1",
        "label": args.label,
        "config": args.config,
        "c2_mode": args.c2_mode if args.config == "C2_context" else None,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "preds_jsonl": str(args.preds_jsonl),
        "metrics": eval_result.to_summary_dict(),
    }
    if comparison is not None:
        payload["comparison_vs_baseline"] = {
            "baseline_label": args.baseline_label,
            "baseline_preds_jsonl": str(args.baseline_preds_jsonl),
            **comparison,
        }
    if amend_summary is not None:
        payload["amend"] = {
            "subset": args.amend_subset,
            **amend_summary.to_dict(),
        }

    report_md = format_markdown_report(
        eval_result,
        run_label=args.label,
        config=args.config,
        amend_summary=amend_summary,
        comparison=comparison,
        baseline_label=args.baseline_label,
    )

    out_json = Path(args.out_json) if args.out_json else (out_dir / "summary.json" if out_dir else None)
    out_md = Path(args.out_md) if args.out_md else (out_dir / "report.md" if out_dir else None)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report_md, encoding="utf-8")

    print(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
