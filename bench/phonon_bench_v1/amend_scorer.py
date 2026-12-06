"""Official VoiceArenaAI/AMEND (amend-va==0.2.2) judge integration with persistent JSONL cache.

Key guarantees:
- Persistent content-addressed JSONL cache keyed by (clip_id, sha256(pred), model, effort)
  under `cache_dir`, so iterative hill-climbing never re-pays for identical predictions.
- Cleanly skips `is_nonspeech` clips (empty=0 edits, non-empty=len(pred.strip()) edits)
  deterministically without spending judge calls.
- Tracks and logs exact judge call counts, cache hits, nonspeech skips, and failure counts
  (`fail=0` invariant).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import jiwer

from .schema import BenchClip

logger = logging.getLogger(__name__)

DEFAULT_AMEND_MODEL = "anthropic/claude-opus-5.5"
DEFAULT_AMEND_EFFORT = "max"
DEFAULT_AMEND_WORKERS = 16
DEFAULT_AMEND_MODE = "sync"
DEFAULT_AMEND_RETRIES = 3
DEFAULT_AMEND_VERSION = "v1"

# Fallback normalization & char_edits matching amend-va==0.2.2 byte-for-byte when
# running offline unit tests with a fake judge and without amend-va installed.
_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
_LEAD = "\"'([{<*_`~\u2022\u00b7\u2026\u2014\u2013,;:!?"
_TRAIL = "\"')]}>*_`~\u2022\u00b7\u2026\u2014\u2013,;:!?.-"
_JUNK = set(_LEAD) | set(_TRAIL) | set("#")
_ELLIPSIS = re.compile(r"\.{2,}")


class JudgeLike(Protocol):
    """Minimal protocol matching amend.Judge (also implemented by unit-test fake judges)."""

    def fix_many(self, prompts: list[str], mode: str = "sync") -> list[str | None]:
        ...


def _fallback_normalize(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    cleaned: list[str] = []
    for raw in _ELLIPSIS.sub(" ", text).split():
        tok = _ELLIPSIS.sub(" ", raw).strip()
        if not tok or all(ch in _JUNK for ch in tok):
            continue
        tok = tok.lstrip(_LEAD).rstrip(_TRAIL)
        if tok:
            cleaned.append(tok)
    return " ".join(cleaned)


def _fallback_char_edits(pred: str | None, fixed: str | None) -> tuple[int, int]:
    ref = _fallback_normalize(fixed)
    hyp = _fallback_normalize(pred)
    if not ref:
        return len(hyp), 0
    if not hyp:
        return len(ref), len(ref)
    out = jiwer.process_characters(ref, hyp)
    return out.substitutions + out.deletions + out.insertions, out.hits + out.substitutions + out.deletions


def _try_import_amend() -> Any | None:
    try:
        import amend  # type: ignore[import-not-found]

        return amend
    except ImportError:
        return None


def compute_char_edits(pred: str | None, fixed: str | None) -> tuple[int, int]:
    """Use amend.metric.char_edits when amend-va is installed, else exact fallback."""
    amend_mod = _try_import_amend()
    if amend_mod is not None:
        return amend_mod.char_edits(pred, fixed)
    return _fallback_char_edits(pred, fixed)


def build_amend_prompt(intended: str, pred: str, spoken: str, version: str = DEFAULT_AMEND_VERSION) -> str:
    """Build official AMEND prompt via amend-va==0.2.2 when installed, else deterministic fallback."""
    amend_mod = _try_import_amend()
    if amend_mod is not None:
        return amend_mod.build_prompt(intended, pred, spoken, version)
    if version != "v1":
        raise ValueError(f"unknown AMEND prompt version {version!r}")
    return (
        f"<spoken>\n{spoken or ''}\n</spoken>\n\n"
        f"<intended>\n{intended or ''}\n</intended>\n\n"
        f"<draft>\n{pred or ''}\n</draft>"
    )


def pred_sha256(pred: str) -> str:
    return hashlib.sha256((pred or "").encode("utf-8")).hexdigest()


CacheKey = tuple[str, str, str, str]  # (clip_id, sha256(pred), model, effort)


class AmendCache:
    """Persistent content-addressed JSONL cache keyed by (clip_id, sha256(pred), model, effort)."""

    def __init__(self, cache_dir: str | Path, filename: str = "amend_cache.jsonl") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_path = self.cache_dir / filename
        self._entries: dict[CacheKey, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.cache_path.is_file():
            return
        with self.cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("fixed") is None:
                    continue
                key = (
                    str(rec.get("clip_id", "")),
                    str(rec.get("pred_sha256", "")),
                    str(rec.get("model", "")),
                    str(rec.get("effort", "")),
                )
                if key[0] and key[1]:
                    self._entries[key] = rec

    def get(self, clip_id: str, pred_hash: str, model: str, effort: str) -> dict[str, Any] | None:
        return self._entries.get((clip_id, pred_hash, model, effort))

    def put(self, record: dict[str, Any]) -> None:
        if record.get("fixed") is None:
            return
        key: CacheKey = (
            str(record["clip_id"]),
            str(record["pred_sha256"]),
            str(record["model"]),
            str(record["effort"]),
        )
        self._entries[key] = record
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    def __len__(self) -> int:
        return len(self._entries)


@dataclass
class AmendRunSummary:
    """Structured AMEND scoring output including exact call/cache/failure telemetry."""

    model: str
    effort: str
    version: str
    mode: str
    total_clips: int
    speech_clips: int
    nonspeech_skipped: int
    cache_hits: int
    uncached_clips: int
    judge_calls: int
    retry_calls: int
    failures: int
    fail_zero_ok: bool
    speech_amend_pct: float | None
    overall_amend_pct: float | None
    speech_edits: int
    speech_chars: int
    nonspeech_edits: int
    by_tier: dict[str, dict[str, Any]]
    per_clip: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "effort": self.effort,
            "version": self.version,
            "mode": self.mode,
            "total_clips": self.total_clips,
            "speech_clips": self.speech_clips,
            "nonspeech_skipped": self.nonspeech_skipped,
            "cache_hits": self.cache_hits,
            "uncached_clips": self.uncached_clips,
            "judge_calls": self.judge_calls,
            "retry_calls": self.retry_calls,
            "failures": self.failures,
            "fail_zero_ok": self.fail_zero_ok,
            "speech_amend_pct": self.speech_amend_pct,
            "overall_amend_pct": self.overall_amend_pct,
            "speech_edits": self.speech_edits,
            "speech_chars": self.speech_chars,
            "nonspeech_edits": self.nonspeech_edits,
            "by_tier": self.by_tier,
        }


class AmendScorer:
    """Cached VoiceArenaAI/AMEND scorer enforcing nonspeech skipping and fail=0 visibility."""

    def __init__(
        self,
        *,
        cache_dir: str | Path,
        model: str = DEFAULT_AMEND_MODEL,
        effort: str = DEFAULT_AMEND_EFFORT,
        workers: int = DEFAULT_AMEND_WORKERS,
        mode: str = DEFAULT_AMEND_MODE,
        retries: int = DEFAULT_AMEND_RETRIES,
        version: str = DEFAULT_AMEND_VERSION,
        api_key: str | None = None,
        judge: JudgeLike | None = None,
        verbose: bool = False,
    ) -> None:
        self.cache = AmendCache(cache_dir)
        self.model = model
        self.effort = effort or ""
        self.workers = workers
        self.mode = mode
        self.retries = retries
        self.version = version
        self.api_key = api_key
        self._judge = judge
        self.verbose = verbose

    def _get_judge(self) -> JudgeLike:
        if self._judge is not None:
            return self._judge
        amend_mod = _try_import_amend()
        if amend_mod is None:
            raise ImportError(
                "amend-va==0.2.2 is required for live AMEND judging. "
                "Install/run with `uv run --with amend-va==0.2.2`."
            )
        self._judge = amend_mod.Judge(
            model=self.model,
            effort=self.effort or None,
            workers=self.workers,
            api_key=self.api_key,
            verbose=self.verbose,
        )
        return self._judge

    def score(
        self,
        clips: Sequence[BenchClip],
        predictions: Mapping[str, str],
        *,
        strict_fail_zero: bool = False,
    ) -> AmendRunSummary:
        """Score clips with AMEND, reusing cached results and deterministically handling nonspeech."""
        per_clip: dict[str, dict[str, Any]] = {}
        nonspeech_skipped = 0
        cache_hits = 0
        pending: list[tuple[BenchClip, str, str]] = []  # (clip, pred, pred_hash)

        for clip in clips:
            if clip.id not in predictions:
                raise KeyError(f"missing prediction for clip id={clip.id!r}")
            pred = predictions[clip.id] if isinstance(predictions[clip.id], str) else ""

            # Deterministic nonspeech scoring: 0 judge calls ever.
            if clip.is_nonspeech:
                nonspeech_skipped += 1
                trimmed = pred.strip()
                edits = 0 if not trimmed else len(trimmed)
                per_clip[clip.id] = {
                    "clip_id": clip.id,
                    "tier": clip.tier,
                    "is_nonspeech": True,
                    "pred": pred,
                    "fixed": "",
                    "edits": edits,
                    "chars": 0,
                    "amend": 0.0 if edits == 0 else 1.0,
                    "source": "nonspeech_deterministic",
                }
                continue

            p_hash = pred_sha256(pred)
            cached = self.cache.get(clip.id, p_hash, self.model, self.effort)
            if cached is not None:
                cache_hits += 1
                per_clip[clip.id] = {
                    "clip_id": clip.id,
                    "tier": clip.tier,
                    "is_nonspeech": False,
                    "pred": pred,
                    "fixed": cached["fixed"],
                    "edits": int(cached["edits"]),
                    "chars": int(cached["chars"]),
                    "amend": float(cached["amend"]),
                    "source": "cache",
                }
                continue

            pending.append((clip, pred, p_hash))

        judge_calls = 0
        retry_calls = 0
        failures = 0

        if pending:
            judge = self._get_judge()
            prompts = [
                build_amend_prompt(c.intended_text, p, c.spoken_text, self.version)
                for c, p, _ in pending
            ]
            judge_calls += len(prompts)
            fixed_list = list(judge.fix_many(prompts, mode=self.mode))

            def _failed_indices() -> list[int]:
                bad: list[int] = []
                for idx, fixed in enumerate(fixed_list):
                    clip_i = pending[idx][0]
                    if fixed is None or (not fixed.strip() and clip_i.intended_text.strip()):
                        bad.append(idx)
                return bad

            for attempt in range(1, self.retries + 1):
                bad = _failed_indices()
                if not bad:
                    break
                retry_prompts = [prompts[i] for i in bad]
                retry_calls += len(retry_prompts)
                judge_calls += len(retry_prompts)
                logger.warning(
                    "AMEND retry %d/%d: re-running %d failed clip(s) in sync mode",
                    attempt,
                    self.retries,
                    len(bad),
                )
                retried = judge.fix_many(retry_prompts, mode="sync")
                for idx, val in zip(bad, retried):
                    fixed_list[idx] = val

            bad_set = set(_failed_indices())
            failures = len(bad_set)

            for idx, (clip, pred, p_hash) in enumerate(pending):
                if idx in bad_set:
                    per_clip[clip.id] = {
                        "clip_id": clip.id,
                        "tier": clip.tier,
                        "is_nonspeech": False,
                        "pred": pred,
                        "fixed": None,
                        "edits": None,
                        "chars": None,
                        "amend": None,
                        "source": "judge_failed",
                    }
                    continue
                fixed = fixed_list[idx] or ""
                edits, chars = compute_char_edits(pred, fixed)
                score = (edits / chars) if chars else (1.0 if edits > 0 else 0.0)
                cache_rec = {
                    "clip_id": clip.id,
                    "pred_sha256": p_hash,
                    "model": self.model,
                    "effort": self.effort,
                    "version": self.version,
                    "fixed": fixed,
                    "edits": edits,
                    "chars": chars,
                    "amend": score,
                    "ts": int(time.time()),
                }
                self.cache.put(cache_rec)
                per_clip[clip.id] = {
                    "clip_id": clip.id,
                    "tier": clip.tier,
                    "is_nonspeech": False,
                    "pred": pred,
                    "fixed": fixed,
                    "edits": edits,
                    "chars": chars,
                    "amend": score,
                    "source": "judge",
                }

        speech_recs = [
            per_clip[c.id]
            for c in clips
            if not c.is_nonspeech and per_clip[c.id]["edits"] is not None
        ]
        ns_recs = [per_clip[c.id] for c in clips if c.is_nonspeech]

        speech_edits = sum(int(r["edits"]) for r in speech_recs)
        speech_chars = sum(int(r["chars"]) for r in speech_recs)
        nonspeech_edits = sum(int(r["edits"]) for r in ns_recs)

        speech_amend_pct = round(100.0 * speech_edits / speech_chars, 4) if speech_chars > 0 else None
        overall_amend_pct = (
            round(100.0 * (speech_edits + nonspeech_edits) / speech_chars, 4)
            if speech_chars > 0
            else None
        )

        by_tier: dict[str, dict[str, Any]] = {}
        for tier in ("easy", "medium", "hard"):
            t_clips = [c for c in clips if c.tier == tier]
            if not t_clips:
                continue
            t_speech = [
                per_clip[c.id]
                for c in t_clips
                if not c.is_nonspeech and per_clip[c.id]["edits"] is not None
            ]
            t_ns = [per_clip[c.id] for c in t_clips if c.is_nonspeech]
            t_fail = sum(
                1 for c in t_clips if not c.is_nonspeech and per_clip[c.id]["edits"] is None
            )
            se = sum(int(r["edits"]) for r in t_speech)
            sc = sum(int(r["chars"]) for r in t_speech)
            ne = sum(int(r["edits"]) for r in t_ns)
            by_tier[tier] = {
                "n_clips": len(t_clips),
                "n_speech_scored": len(t_speech),
                "n_nonspeech": len(t_ns),
                "failures": t_fail,
                "speech_amend_pct": round(100.0 * se / sc, 4) if sc > 0 else None,
                "overall_amend_pct": round(100.0 * (se + ne) / sc, 4) if sc > 0 else None,
                "speech_edits": se,
                "speech_chars": sc,
                "nonspeech_edits": ne,
            }

        summary = AmendRunSummary(
            model=self.model,
            effort=self.effort,
            version=self.version,
            mode=self.mode,
            total_clips=len(clips),
            speech_clips=sum(1 for c in clips if not c.is_nonspeech),
            nonspeech_skipped=nonspeech_skipped,
            cache_hits=cache_hits,
            uncached_clips=len(pending),
            judge_calls=judge_calls,
            retry_calls=retry_calls,
            failures=failures,
            fail_zero_ok=(failures == 0),
            speech_amend_pct=speech_amend_pct,
            overall_amend_pct=overall_amend_pct,
            speech_edits=speech_edits,
            speech_chars=speech_chars,
            nonspeech_edits=nonspeech_edits,
            by_tier=by_tier,
            per_clip=per_clip,
        )

        logger.info(
            "AMEND finished: total=%d speech=%d nonspeech_skipped=%d cache_hits=%d "
            "judge_calls=%d retries=%d fail=%d speech_amend_pct=%s overall_amend_pct=%s",
            summary.total_clips,
            summary.speech_clips,
            summary.nonspeech_skipped,
            summary.cache_hits,
            summary.judge_calls,
            summary.retry_calls,
            summary.failures,
            summary.speech_amend_pct,
            summary.overall_amend_pct,
        )

        if strict_fail_zero and not summary.fail_zero_ok:
            raise RuntimeError(
                f"AMEND fail=0 invariant violated: {summary.failures} clip(s) failed after {self.retries} retries"
            )
        return summary
