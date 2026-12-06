"""Fast, zero-API-cost deterministic metrics suite and paired bootstrap deltas for PhononBench v1."""

from __future__ import annotations

import math
import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import jiwer

from .schema import BenchClip

_SMART_QUOTES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)

# Standalone filler tokens um/uh/er/ah (plus elongated umm/uhh/ahh); all-caps "ER" is excluded.
_FILLER_RE = re.compile(r"\b(um+|uh+|er|ah+)\b", re.IGNORECASE)
_LEADING_PUNCT = "\"'(\u201c\u2018[{"
_TRAILING_NON_WORD_RE = re.compile(r"[^\w'\u2019]+$")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9'\s]+")
_EDGE_APOSTROPHE_RE = re.compile(r"(?:^|\s)'+|'+(?:\s|$)")

TRUNCATION_WORD_RATIO_THRESHOLD = 0.72

DURATION_BUCKETS: tuple[str, ...] = ("<=10s", "10-20s", "20-35s", ">35s")

# Metric directionality: True means lower values are better; False means higher values are better.
METRIC_LOWER_IS_BETTER: dict[str, bool] = {
    "intended_wer_pct": True,
    "intended_cer_pct": True,
    "no_punct_wer_pct": True,
    "entity_cs_recall_pct": False,
    "distractor_false_insert_pct": True,
    "cursor_join_casing_acc_pct": False,
    "nonspeech_empty_pct": False,
    "filler_leak_pct": True,
    "truncation_drop_pct": True,
}


def duration_bucket(duration_s: float) -> str:
    """Assign clip duration to a PhononBench v1 bucket."""
    if duration_s <= 10.0:
        return "<=10s"
    if duration_s <= 20.0:
        return "10-20s"
    if duration_s <= 35.0:
        return "20-35s"
    return ">35s"


def normalize_whitespace(text: str) -> str:
    return " ".join((text or "").split())


def normalize_no_punct(text: str) -> str:
    """Lowercase, NFKC, normalize quotes/dashes, strip punctuation while keeping intra-word apostrophes."""
    s = unicodedata.normalize("NFKC", text or "").translate(_SMART_QUOTES).lower()
    s = _NON_ALNUM_SPACE_RE.sub(" ", s)
    s = _EDGE_APOSTROPHE_RE.sub(" ", s)
    return " ".join(s.split())


def _word_error_counts(ref: str, hyp: str) -> tuple[int, int]:
    """Return (word_edits, ref_word_count) for whitespace-normalized strings."""
    ref_norm = normalize_whitespace(ref)
    hyp_norm = normalize_whitespace(hyp)
    ref_words = ref_norm.split()
    if not ref_words:
        return len(hyp_norm.split()), 0
    if not hyp_norm:
        return len(ref_words), len(ref_words)
    out = jiwer.process_words(ref_norm, hyp_norm)
    edits = out.substitutions + out.deletions + out.insertions
    return edits, len(ref_words)


def _char_error_counts(ref: str, hyp: str) -> tuple[int, int]:
    """Return (char_edits, ref_char_count) for whitespace-normalized strings."""
    ref_norm = normalize_whitespace(ref)
    hyp_norm = normalize_whitespace(hyp)
    if not ref_norm:
        return len(hyp_norm), 0
    if not hyp_norm:
        return len(ref_norm), len(ref_norm)
    out = jiwer.process_characters(ref_norm, hyp_norm)
    edits = out.substitutions + out.deletions + out.insertions
    return edits, len(ref_norm)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def term_in_text(term: str, text: str, *, case_sensitive: bool = True) -> bool:
    """Boundary-aware substring match supporting code symbols (e.g. billing.ts, C++, PgBouncer)."""
    cleaned = term.strip()
    if not cleaned or not text:
        return False
    escaped = re.escape(cleaned)
    prefix = r"(?<![A-Za-z0-9_])" if _is_word_char(cleaned[0]) else r"(?<!\S|\w)" if cleaned[0] in "@#$" else ""
    if cleaned[0] in "@#$":
        prefix = r"(?<![A-Za-z0-9_])"
    suffix = r"(?![A-Za-z0-9_])" if _is_word_char(cleaned[-1]) else r"(?![A-Za-z0-9_+#])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.search(f"{prefix}{escaped}{suffix}", text, flags=flags) is not None


def _canonical_fillers(text: str) -> set[str]:
    found: set[str] = set()
    for match in _FILLER_RE.finditer(text or ""):
        raw = match.group(1)
        if raw == "ER":
            # Avoid misclassifying all-caps "ER" (emergency room / entity-relationship) as filler.
            continue
        low = raw.lower()
        if low.startswith("um"):
            found.add("um")
        elif low.startswith("uh"):
            found.add("uh")
        elif low.startswith("ah"):
            found.add("ah")
        else:
            found.add("er")
    return found


def has_filler_leak(pred: str, intended: str) -> tuple[bool, list[str]]:
    """Return (leaked, leaked_tokens) for fillers um/uh/er/ah in pred but absent from intended."""
    pred_fillers = _canonical_fillers(pred)
    if not pred_fillers:
        return False, []
    intended_fillers = _canonical_fillers(intended)
    leaked = sorted(pred_fillers - intended_fillers)
    return bool(leaked), leaked


def _first_token_core(text: str) -> tuple[str, str]:
    """Return (first_token_stripped_lead, core_word) matching sidecar/refiner_prompt.py."""
    stripped = (text or "").lstrip()
    if not stripped:
        return "", ""
    first_tok = stripped.split(None, 1)[0]
    cleaned = first_tok.lstrip(_LEADING_PUNCT)
    if not cleaned:
        return "", ""
    core = _TRAILING_NON_WORD_RE.sub("", cleaned)
    return cleaned, core


def _is_refiner_join_protected_upper(core: str) -> bool:
    """Exceptions from sidecar/refiner_prompt.py join_rule that stay uppercase mid-sentence."""
    if not core:
        return False
    if core == "I" or core.startswith(("I'", "I\u2019")):
        return True
    if any(ch.isupper() for ch in core[1:]):
        return True
    return False


def check_cursor_join_casing(
    pred: str,
    intended: str,
    expected_join_case: str,
    vocab_positive: Sequence[str] = (),
) -> bool:
    """Check first alphabetic word casing against expected_join_case ('lower' or 'upper').

    Respects safe proper-noun / 'I' / acronym / inner-cap exceptions matching sidecar/refiner_prompt.py.
    """
    cleaned, core = _first_token_core(pred)
    if not core:
        return False

    # Find first alphabetic character in core.
    first_alpha = next((ch for ch in core if ch.isalpha()), None)
    if first_alpha is None:
        # Starts with digits/symbols (e.g. "3 items"): match intended if intended also starts non-alpha.
        _, int_core = _first_token_core(intended)
        int_alpha = next((ch for ch in int_core if ch.isalpha()), None) if int_core else None
        return int_alpha is None

    _, int_core = _first_token_core(intended)
    pos_tokens = {v.strip() for v in vocab_positive if v.strip()}

    if expected_join_case == "lower":
        if first_alpha.islower():
            return True
        # Uppercase is allowed only for protected exceptions matching sidecar/refiner_prompt.py
        # or genuine proper nouns that are capitalized in intended_text / vocab_positive.
        if _is_refiner_join_protected_upper(core):
            return True
        if core in pos_tokens and core[0].isupper():
            return True
        if int_core and int_core[0].isupper() and int_core.lower() == core.lower():
            return True
        return False

    if expected_join_case == "upper":
        if first_alpha.isupper():
            return True
        # Lowercase start at sentence boundary is acceptable only for intentionally lowercase-initial
        # camelCase/code/brand identifiers (e.g. cuBLAS, iPhone, macOS, billing.ts).
        if any(ch.isupper() for ch in core[1:]):
            return True
        if core in pos_tokens and core[0].islower():
            return True
        if int_core and int_core[0].islower() and int_core == core:
            return True
        return False

    raise ValueError(f"unsupported expected_join_case={expected_join_case!r}")


@dataclass
class ClipEvalRecord:
    """Deterministic per-clip metric numerators, denominators, and failure diagnostics."""

    id: str
    tier: str
    domain: str
    duration_s: float
    duration_bucket: str
    is_nonspeech: bool
    phenomena_tags: list[str]
    spoken_text: str
    intended_text: str
    pred: str

    # Pooled numerators / denominators
    wer_edits: int = 0
    wer_ref_words: int = 0
    cer_edits: int = 0
    cer_ref_chars: int = 0
    no_punct_wer_edits: int = 0
    no_punct_wer_ref_words: int = 0

    entity_cs_hits: int = 0
    entity_cs_total: int = 0
    entity_misses: list[str] = field(default_factory=list)

    distractor_eligible: bool = False
    distractor_false_insert: bool = False
    distractor_leaks: list[str] = field(default_factory=list)

    cursor_eligible: bool = False
    cursor_correct: bool = False
    expected_join_case: str = ""

    nonspeech_empty: bool = False

    filler_leak: bool = False
    filler_tokens: list[str] = field(default_factory=list)

    word_ratio: float | None = None
    truncation_drop: bool = False

    @property
    def clip_wer(self) -> float:
        if self.is_nonspeech:
            return 0.0 if self.nonspeech_empty else 1.0
        return self.wer_edits / self.wer_ref_words if self.wer_ref_words else 0.0

    @property
    def clip_cer(self) -> float:
        if self.is_nonspeech:
            return 0.0 if self.nonspeech_empty else 1.0
        return self.cer_edits / self.cer_ref_chars if self.cer_ref_chars else 0.0

    def to_diagnostic_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tier": self.tier,
            "domain": self.domain,
            "duration_s": round(self.duration_s, 2),
            "duration_bucket": self.duration_bucket,
            "is_nonspeech": self.is_nonspeech,
            "phenomena_tags": list(self.phenomena_tags),
            "wer_pct": round(self.clip_wer * 100.0, 2),
            "cer_pct": round(self.clip_cer * 100.0, 2),
            "word_ratio": round(self.word_ratio, 3) if self.word_ratio is not None else None,
            "flags": {
                "entity_misses": list(self.entity_misses),
                "distractor_leaks": list(self.distractor_leaks),
                "cursor_case_miss": self.cursor_eligible and not self.cursor_correct,
                "nonspeech_hallucination": self.is_nonspeech and not self.nonspeech_empty,
                "filler_leak": self.filler_tokens if self.filler_leak else [],
                "truncation_drop": self.truncation_drop,
            },
            "spoken_text": self.spoken_text,
            "intended_text": self.intended_text,
            "pred": self.pred,
        }


def score_clip(clip: BenchClip, pred: str) -> ClipEvalRecord:
    """Compute all deterministic per-clip metrics and diagnostics."""
    pred_str = pred if isinstance(pred, str) else ""
    rec = ClipEvalRecord(
        id=clip.id,
        tier=clip.tier,
        domain=clip.domain,
        duration_s=clip.duration_s,
        duration_bucket=duration_bucket(clip.duration_s),
        is_nonspeech=clip.is_nonspeech,
        phenomena_tags=list(clip.phenomena_tags),
        spoken_text=clip.spoken_text,
        intended_text=clip.intended_text,
        pred=pred_str,
    )

    ctx = clip.session_context

    # Distractor false-insert check applies to any clip carrying absent vocab_distractors.
    if ctx and ctx.vocab_distractors:
        absent_distractors: list[str] = []
        seen_d: set[str] = set()
        for term in ctx.vocab_distractors:
            t = term.strip()
            if not t or t.lower() in seen_d:
                continue
            seen_d.add(t.lower())
            if not term_in_text(t, clip.intended_text, case_sensitive=False):
                absent_distractors.append(t)
        if absent_distractors:
            rec.distractor_eligible = True
            leaks = [t for t in absent_distractors if term_in_text(t, pred_str, case_sensitive=False)]
            rec.distractor_leaks = leaks
            rec.distractor_false_insert = bool(leaks)

    if clip.is_nonspeech:
        rec.nonspeech_empty = pred_str.strip() == ""
        return rec

    # Speech metrics
    rec.wer_edits, rec.wer_ref_words = _word_error_counts(clip.intended_text, pred_str)
    rec.cer_edits, rec.cer_ref_chars = _char_error_counts(clip.intended_text, pred_str)

    int_np = normalize_no_punct(clip.intended_text)
    pred_np = normalize_no_punct(pred_str)
    rec.no_punct_wer_edits, rec.no_punct_wer_ref_words = _word_error_counts(int_np, pred_np)

    # Exact case-sensitive entity recall on vocab_positive terms present in intended_text
    if ctx and ctx.vocab_positive:
        seen_p: set[str] = set()
        for term in ctx.vocab_positive:
            t = term.strip()
            if not t or t in seen_p:
                continue
            seen_p.add(t)
            if term_in_text(t, clip.intended_text, case_sensitive=True):
                rec.entity_cs_total += 1
                if term_in_text(t, pred_str, case_sensitive=True):
                    rec.entity_cs_hits += 1
                else:
                    rec.entity_misses.append(t)

    # Cursor join casing accuracy
    if (
        ctx
        and ctx.before_cursor.strip()
        and ctx.expected_join_case in ("lower", "upper")
    ):
        rec.cursor_eligible = True
        rec.expected_join_case = ctx.expected_join_case
        rec.cursor_correct = check_cursor_join_casing(
            pred_str,
            clip.intended_text,
            ctx.expected_join_case,
            ctx.vocab_positive,
        )

    # Filler leak
    rec.filler_leak, rec.filler_tokens = has_filler_leak(pred_str, clip.intended_text)

    # Truncation drop (< 0.72 word ratio vs intended)
    int_words = int_np.split() if int_np else normalize_whitespace(clip.intended_text).split()
    pred_words = pred_np.split() if pred_np else normalize_whitespace(pred_str).split()
    if int_words:
        rec.word_ratio = len(pred_words) / len(int_words)
        rec.truncation_drop = rec.word_ratio < TRUNCATION_WORD_RATIO_THRESHOLD

    return rec


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round((100.0 * num) / den, 4)


def aggregate_records(records: Sequence[ClipEvalRecord]) -> dict[str, Any]:
    """Pool deterministic metrics across a slice of ClipEvalRecord objects."""
    n_total = len(records)
    speech = [r for r in records if not r.is_nonspeech]
    nonspeech = [r for r in records if r.is_nonspeech]

    wer_edits = sum(r.wer_edits for r in speech)
    wer_ref = sum(r.wer_ref_words for r in speech)
    cer_edits = sum(r.cer_edits for r in speech)
    cer_ref = sum(r.cer_ref_chars for r in speech)
    np_edits = sum(r.no_punct_wer_edits for r in speech)
    np_ref = sum(r.no_punct_wer_ref_words for r in speech)

    ent_hits = sum(r.entity_cs_hits for r in speech)
    ent_total = sum(r.entity_cs_total for r in speech)

    dist_elig = [r for r in records if r.distractor_eligible]
    dist_leaks = sum(1 for r in dist_elig if r.distractor_false_insert)

    cur_elig = [r for r in speech if r.cursor_eligible]
    cur_ok = sum(1 for r in cur_elig if r.cursor_correct)

    ns_empty = sum(1 for r in nonspeech if r.nonspeech_empty)

    filler_leaks = sum(1 for r in speech if r.filler_leak)
    trunc_drops = sum(1 for r in speech if r.truncation_drop)

    return {
        "n_clips": n_total,
        "n_speech": len(speech),
        "n_nonspeech": len(nonspeech),
        "intended_wer_pct": _pct(wer_edits, wer_ref),
        "intended_cer_pct": _pct(cer_edits, cer_ref),
        "no_punct_wer_pct": _pct(np_edits, np_ref),
        "entity_cs_recall_pct": _pct(ent_hits, ent_total),
        "distractor_false_insert_pct": _pct(dist_leaks, len(dist_elig)),
        "cursor_join_casing_acc_pct": _pct(cur_ok, len(cur_elig)),
        "nonspeech_empty_pct": _pct(ns_empty, len(nonspeech)),
        "filler_leak_pct": _pct(filler_leaks, len(speech)),
        "truncation_drop_pct": _pct(trunc_drops, len(speech)),
        "counts": {
            "wer_edits": wer_edits,
            "wer_ref_words": wer_ref,
            "cer_edits": cer_edits,
            "cer_ref_chars": cer_ref,
            "no_punct_wer_edits": np_edits,
            "no_punct_wer_ref_words": np_ref,
            "entity_cs_hits": ent_hits,
            "entity_cs_total": ent_total,
            "distractor_false_insert_clips": dist_leaks,
            "distractor_eval_clips": len(dist_elig),
            "cursor_correct_clips": cur_ok,
            "cursor_eval_clips": len(cur_elig),
            "nonspeech_empty_clips": ns_empty,
            "nonspeech_clips": len(nonspeech),
            "filler_leak_clips": filler_leaks,
            "truncation_drop_clips": trunc_drops,
        },
    }


def _failure_severity_key(rec: ClipEvalRecord) -> tuple[float, int, float, str]:
    """Sort key placing worst failures first (deterministic tie-break by id)."""
    flag_penalty = (
        (1 if (rec.is_nonspeech and not rec.nonspeech_empty) else 0)
        + (1 if rec.distractor_false_insert else 0)
        + (1 if (rec.cursor_eligible and not rec.cursor_correct) else 0)
        + (1 if rec.truncation_drop else 0)
        + (1 if rec.filler_leak else 0)
        + len(rec.entity_misses)
    )
    if rec.is_nonspeech:
        score = 1.0 + min(len(rec.pred.strip()) / 20.0, 2.0) if not rec.nonspeech_empty else 0.0
    else:
        score = rec.clip_wer + 0.15 * flag_penalty
    return (-score, -flag_penalty, -rec.clip_cer, rec.id)


@dataclass
class EvalResult:
    """Complete deterministic evaluation summary + per-clip records for bootstrap comparisons."""

    overall: dict[str, Any]
    by_tier: dict[str, dict[str, Any]]
    by_domain: dict[str, dict[str, Any]]
    by_duration_bucket: dict[str, dict[str, Any]]
    by_phenomena_tag: dict[str, dict[str, Any]]
    worst_failures_by_tier: dict[str, list[dict[str, Any]]]
    per_clip: list[ClipEvalRecord]
    missing_prediction_ids: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "by_tier": self.by_tier,
            "by_domain": self.by_domain,
            "by_duration_bucket": self.by_duration_bucket,
            "by_phenomena_tag": self.by_phenomena_tag,
            "worst_failures_by_tier": self.worst_failures_by_tier,
            "missing_prediction_count": len(self.missing_prediction_ids),
        }


def evaluate_predictions(
    clips: Sequence[BenchClip],
    predictions: Mapping[str, str],
    *,
    top_k_failures: int = 10,
    allow_missing: bool = False,
) -> EvalResult:
    """Evaluate predictions across all clips and compute every tier/domain/duration/tag breakdown."""
    records: list[ClipEvalRecord] = []
    missing_ids: list[str] = []

    for clip in clips:
        if clip.id not in predictions:
            if not allow_missing:
                raise KeyError(f"missing prediction for clip id={clip.id!r}")
            missing_ids.append(clip.id)
            pred = ""
        else:
            pred = predictions[clip.id]
        records.append(score_clip(clip, pred))

    overall = aggregate_records(records)

    by_tier: dict[str, dict[str, Any]] = {}
    for tier in ("easy", "medium", "hard"):
        tier_recs = [r for r in records if r.tier == tier]
        if tier_recs:
            by_tier[tier] = aggregate_records(tier_recs)

    by_domain: dict[str, dict[str, Any]] = {}
    for domain in sorted({r.domain for r in records}):
        by_domain[domain] = aggregate_records([r for r in records if r.domain == domain])

    by_duration: dict[str, dict[str, Any]] = {}
    for bucket in DURATION_BUCKETS:
        b_recs = [r for r in records if r.duration_bucket == bucket]
        if b_recs:
            by_duration[bucket] = aggregate_records(b_recs)

    all_tags = sorted({tag for r in records for tag in r.phenomena_tags})
    by_tag: dict[str, dict[str, Any]] = {}
    for tag in all_tags:
        t_recs = [r for r in records if tag in r.phenomena_tags]
        if t_recs:
            by_tag[tag] = aggregate_records(t_recs)

    worst_by_tier: dict[str, list[dict[str, Any]]] = {}
    for tier in ("easy", "medium", "hard"):
        tier_recs = [r for r in records if r.tier == tier]
        if not tier_recs:
            continue
        ranked = sorted(tier_recs, key=_failure_severity_key)
        worst_by_tier[tier] = [r.to_diagnostic_dict() for r in ranked[:top_k_failures]]

    return EvalResult(
        overall=overall,
        by_tier=by_tier,
        by_domain=by_domain,
        by_duration_bucket=by_duration,
        by_phenomena_tag=by_tag,
        worst_failures_by_tier=worst_by_tier,
        per_clip=records,
        missing_prediction_ids=missing_ids,
    )


def _extract_num_den(rec: ClipEvalRecord, metric: str) -> tuple[int, int]:
    if metric == "intended_wer_pct":
        return (0, 0) if rec.is_nonspeech else (rec.wer_edits, rec.wer_ref_words)
    if metric == "intended_cer_pct":
        return (0, 0) if rec.is_nonspeech else (rec.cer_edits, rec.cer_ref_chars)
    if metric == "no_punct_wer_pct":
        return (0, 0) if rec.is_nonspeech else (rec.no_punct_wer_edits, rec.no_punct_wer_ref_words)
    if metric == "entity_cs_recall_pct":
        return (0, 0) if rec.is_nonspeech else (rec.entity_cs_hits, rec.entity_cs_total)
    if metric == "distractor_false_insert_pct":
        return (1 if rec.distractor_false_insert else 0, 1) if rec.distractor_eligible else (0, 0)
    if metric == "cursor_join_casing_acc_pct":
        return (1 if rec.cursor_correct else 0, 1) if (not rec.is_nonspeech and rec.cursor_eligible) else (0, 0)
    if metric == "nonspeech_empty_pct":
        return (1 if rec.nonspeech_empty else 0, 1) if rec.is_nonspeech else (0, 0)
    if metric == "filler_leak_pct":
        return (0, 0) if rec.is_nonspeech else (1 if rec.filler_leak else 0, 1)
    if metric == "truncation_drop_pct":
        return (0, 0) if rec.is_nonspeech else (1 if rec.truncation_drop else 0, 1)
    raise ValueError(f"unknown metric: {metric!r}")


def _paired_bootstrap_slice(
    base_recs: Sequence[ClipEvalRecord],
    cand_recs: Sequence[ClipEvalRecord],
    *,
    n_resamples: int,
    seed: int,
    confidence: float,
) -> dict[str, dict[str, Any]]:
    n = len(base_recs)
    if n == 0:
        return {}

    rng = random.Random(seed)
    alpha = 1.0 - confidence
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))

    # Pre-generate paired bootstrap index draws once so all metrics share exact sample coupling.
    sample_indices = [[rng.randrange(n) for _ in range(n)] for _ in range(n_resamples)]

    out: dict[str, dict[str, Any]] = {}
    for metric, lower_is_better in METRIC_LOWER_IS_BETTER.items():
        b_nd = [_extract_num_den(r, metric) for r in base_recs]
        c_nd = [_extract_num_den(r, metric) for r in cand_recs]

        b_den_tot = sum(d for _, d in b_nd)
        c_den_tot = sum(d for _, d in c_nd)
        if b_den_tot == 0 or c_den_tot == 0:
            out[metric] = {
                "base": None,
                "cand": None,
                "delta": None,
                "ci_low": None,
                "ci_high": None,
                "p_value": None,
                "improved": None,
                "significant": False,
            }
            continue

        base_val = 100.0 * sum(num for num, _ in b_nd) / b_den_tot
        cand_val = 100.0 * sum(num for num, _ in c_nd) / c_den_tot
        delta_val = cand_val - base_val

        deltas: list[float] = []
        for idxs in sample_indices:
            bn = bd = cn = cd = 0
            for i in idxs:
                n1, d1 = b_nd[i]
                n2, d2 = c_nd[i]
                bn += n1
                bd += d1
                cn += n2
                cd += d2
            if bd > 0 and cd > 0:
                deltas.append((100.0 * cn / cd) - (100.0 * bn / bd))

        if not deltas:
            ci_low = ci_high = delta_val
            p_val = 1.0
        else:
            deltas.sort()
            if len(deltas) == n_resamples:
                ci_low = deltas[lo_idx]
                ci_high = deltas[hi_idx]
            else:
                l_i = max(0, min(len(deltas) - 1, int(math.floor((alpha / 2.0) * len(deltas)))))
                h_i = max(0, min(len(deltas) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(deltas))) - 1))
                ci_low = deltas[l_i]
                ci_high = deltas[h_i]
            n_ge = sum(1 for d in deltas if d >= 0.0)
            n_le = sum(1 for d in deltas if d <= 0.0)
            p_val = min(1.0, 2.0 * min(n_ge, n_le) / len(deltas))

        improved = (delta_val < 0.0) if lower_is_better else (delta_val > 0.0)
        significant = (ci_high < 0.0) or (ci_low > 0.0)

        out[metric] = {
            "base": round(base_val, 4),
            "cand": round(cand_val, 4),
            "delta": round(delta_val, 4),
            "ci_low": round(ci_low, 4),
            "ci_high": round(ci_high, 4),
            "p_value": round(p_val, 4),
            "improved": improved,
            "significant": significant,
        }
    return out


def compare_runs(
    base: EvalResult,
    cand: EvalResult,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Paired bootstrap comparison between baseline and candidate EvalResult objects."""
    base_by_id = {r.id: r for r in base.per_clip}
    cand_by_id = {r.id: r for r in cand.per_clip}
    common_ids = [r.id for r in base.per_clip if r.id in cand_by_id]
    if not common_ids:
        raise ValueError("no overlapping clip IDs between base and cand runs")
    if len(common_ids) != len(base_by_id) or len(common_ids) != len(cand_by_id):
        raise ValueError(
            f"clip ID sets differ between base ({len(base_by_id)}) and cand ({len(cand_by_id)}); "
            f"common={len(common_ids)}"
        )

    base_aligned = [base_by_id[cid] for cid in common_ids]
    cand_aligned = [cand_by_id[cid] for cid in common_ids]

    overall = _paired_bootstrap_slice(
        base_aligned,
        cand_aligned,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )

    by_tier: dict[str, dict[str, dict[str, Any]]] = {}
    for tier_idx, tier in enumerate(("easy", "medium", "hard"), start=1):
        b_t = [r for r in base_aligned if r.tier == tier]
        c_t = [r for r in cand_aligned if r.tier == tier]
        if b_t:
            by_tier[tier] = _paired_bootstrap_slice(
                b_t,
                c_t,
                n_resamples=n_resamples,
                seed=seed + tier_idx * 97,
                confidence=confidence,
            )

    return {
        "n_clips": len(common_ids),
        "n_resamples": n_resamples,
        "confidence": confidence,
        "overall": overall,
        "by_tier": by_tier,
    }
