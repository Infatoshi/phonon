"""Overlap-aware pause chunk planner, anti-echo transcript stitcher, and cross-boundary self-correction repair.

Pure Python standard library (zero required third-party dependencies) so it can run inside any
PhononBench, sidecar, or training worker environment.

Core capabilities:
1. `plan_overlap_chunks` / `plan_overlap_chunks_from_samples`:
   Adaptive energy-valley pause finder that prefers sustained silence gaps (>= 250 ms) over
   single-frame dips and emits consecutive 18-24 s windows with configurable acoustic overlap
   (default 2.0 s) so chunk boundaries never clip mid-word or drop acoustic onset context.
2. `stitch_overlapping_chunks`:
   Word/token-level overlap alignment (exact + bounded fuzzy/ITN-aware LCS) plus generalized
   delayed post-bridge tail-echo removal (eliminating mid-clause `Before cursor:` / `Prev text:`
   parroting while protecting legitimate repeated words), boundary casing normalization, and
   spurious chunk-end punctuation repair.
3. `detect_boundary_correction`, `plan_repair_windows`, and `splice_repair_transcript`:
   Detects cross-boundary self-correction markers ("sorry", "actually no", "wait", "make that",
   "I mean", "scratch that", etc.) while distinguishing literal apologies ("I'm sorry about ..."),
   plans a centered 20 s repair audio window around the seam, and splices the re-decoded repair
   transcript back into the surrounding chunks via left/right phrase anchors.
"""

from __future__ import annotations

import array
import math
import re
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Normalization & token helpers
# ---------------------------------------------------------------------------

_SMART_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)

_LEAD_PUNCT = "\"'(\u201c\u2018[{"
_TRAIL_PUNCT = "\"')]}\u201d\u2019.,!?;:"
_TERMINAL_PUNCT = (".", "?", "!", ":")
_ABBREV_END_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|Inc|Ltd|Corp|vs|etc|e\.g|i\.e|U\.S|U\.K|a\.m|p\.m|A\.M|P\.M)\.$"
)

# Common English number words mapped to canonical digit strings ONLY for overlap alignment
# comparison (never alters emitted surface tokens).
_WORD_TO_DIGIT: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}

# Words that commonly appear consecutively in genuine English prose ("that that", "had had",
# "no no", "very very"); never treat a single-word match of these as an overlap echo.
_INTENTIONAL_DOUBLES: frozenset[str] = frozenset(
    {
        "a",
        "all",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "for",
        "from",
        "had",
        "has",
        "have",
        "here",
        "in",
        "is",
        "it",
        "just",
        "like",
        "more",
        "no",
        "not",
        "now",
        "of",
        "ok",
        "okay",
        "on",
        "or",
        "out",
        "really",
        "right",
        "so",
        "that",
        "the",
        "then",
        "there",
        "this",
        "to",
        "too",
        "up",
        "very",
        "was",
        "well",
        "were",
        "will",
        "with",
        "yes",
        "you",
    }
)

# Ordinary English non-proper-noun words that are safe to lowercase when joining mid-sentence
# across a chunk boundary (never proper nouns, days/months, 'I', or acronyms).
_SAFE_LOWER_STARTERS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "across",
        "actually",
        "add",
        "added",
        "adding",
        "after",
        "again",
        "against",
        "all",
        "almost",
        "along",
        "already",
        "also",
        "although",
        "always",
        "am",
        "among",
        "an",
        "and",
        "another",
        "any",
        "anybody",
        "anyone",
        "anything",
        "anyway",
        "are",
        "aren't",
        "around",
        "as",
        "ask",
        "asked",
        "asking",
        "at",
        "away",
        "back",
        "basically",
        "be",
        "became",
        "because",
        "become",
        "been",
        "before",
        "began",
        "begin",
        "behind",
        "being",
        "below",
        "between",
        "both",
        "bring",
        "brought",
        "build",
        "built",
        "but",
        "by",
        "call",
        "called",
        "calling",
        "came",
        "can",
        "can't",
        "cannot",
        "change",
        "changed",
        "check",
        "checked",
        "checking",
        "close",
        "closed",
        "come",
        "comes",
        "coming",
        "could",
        "couldn't",
        "cut",
        "daily",
        "did",
        "didn't",
        "do",
        "does",
        "doesn't",
        "doing",
        "don't",
        "done",
        "down",
        "during",
        "each",
        "early",
        "either",
        "else",
        "end",
        "enough",
        "especially",
        "even",
        "ever",
        "every",
        "everybody",
        "everyone",
        "everything",
        "except",
        "far",
        "feel",
        "feels",
        "felt",
        "few",
        "finally",
        "find",
        "finding",
        "first",
        "fix",
        "fixed",
        "fixing",
        "follow",
        "following",
        "for",
        "found",
        "from",
        "full",
        "further",
        "gave",
        "get",
        "gets",
        "getting",
        "give",
        "given",
        "giving",
        "go",
        "goes",
        "going",
        "gone",
        "good",
        "got",
        "gotten",
        "great",
        "had",
        "hadn't",
        "half",
        "has",
        "hasn't",
        "have",
        "haven't",
        "having",
        "he",
        "he'd",
        "he'll",
        "he's",
        "help",
        "helped",
        "helping",
        "her",
        "here",
        "here's",
        "hers",
        "high",
        "him",
        "his",
        "hit",
        "hold",
        "holding",
        "honestly",
        "hopefully",
        "hourly",
        "how",
        "however",
        "if",
        "in",
        "including",
        "inside",
        "instead",
        "into",
        "is",
        "isn't",
        "it",
        "it'd",
        "it'll",
        "it's",
        "its",
        "just",
        "keep",
        "keeping",
        "kept",
        "kind",
        "knew",
        "know",
        "knowing",
        "known",
        "last",
        "late",
        "later",
        "least",
        "leave",
        "leaving",
        "left",
        "less",
        "let",
        "let's",
        "like",
        "likely",
        "little",
        "long",
        "look",
        "looked",
        "looking",
        "lot",
        "low",
        "made",
        "main",
        "make",
        "makes",
        "making",
        "many",
        "may",
        "maybe",
        "me",
        "mean",
        "means",
        "meant",
        "meet",
        "meeting",
        "met",
        "might",
        "monthly",
        "more",
        "most",
        "mostly",
        "move",
        "moved",
        "moving",
        "much",
        "must",
        "my",
        "near",
        "nearly",
        "need",
        "needed",
        "needs",
        "neither",
        "never",
        "new",
        "next",
        "no",
        "nobody",
        "none",
        "nor",
        "not",
        "nothing",
        "now",
        "of",
        "off",
        "often",
        "oh",
        "okay",
        "old",
        "on",
        "once",
        "one",
        "only",
        "onto",
        "open",
        "opened",
        "opening",
        "or",
        "other",
        "others",
        "otherwise",
        "our",
        "ours",
        "out",
        "outside",
        "over",
        "own",
        "paid",
        "part",
        "past",
        "pay",
        "paying",
        "per",
        "perhaps",
        "pick",
        "picked",
        "picking",
        "please",
        "plus",
        "probably",
        "pull",
        "pulled",
        "push",
        "pushed",
        "put",
        "putting",
        "quite",
        "ran",
        "rather",
        "read",
        "reading",
        "ready",
        "real",
        "really",
        "right",
        "run",
        "running",
        "said",
        "same",
        "saw",
        "say",
        "saying",
        "says",
        "second",
        "see",
        "seeing",
        "seem",
        "seemed",
        "seems",
        "seen",
        "send",
        "sending",
        "sent",
        "set",
        "setting",
        "several",
        "shall",
        "she",
        "she'd",
        "she'll",
        "she's",
        "should",
        "shouldn't",
        "show",
        "showed",
        "showing",
        "shown",
        "since",
        "small",
        "so",
        "some",
        "somebody",
        "someone",
        "something",
        "sometimes",
        "somewhere",
        "soon",
        "sort",
        "start",
        "started",
        "starting",
        "stay",
        "staying",
        "still",
        "stop",
        "stopped",
        "such",
        "sure",
        "take",
        "taken",
        "takes",
        "taking",
        "talk",
        "talked",
        "talking",
        "tell",
        "telling",
        "than",
        "that",
        "that'd",
        "that'll",
        "that's",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "there'd",
        "there'll",
        "there's",
        "these",
        "they",
        "they'd",
        "they'll",
        "they're",
        "they've",
        "thing",
        "things",
        "think",
        "thinking",
        "third",
        "this",
        "those",
        "though",
        "thought",
        "through",
        "throughout",
        "to",
        "today",
        "together",
        "told",
        "tomorrow",
        "too",
        "took",
        "top",
        "toward",
        "towards",
        "tried",
        "try",
        "trying",
        "turn",
        "turned",
        "turning",
        "under",
        "unless",
        "until",
        "up",
        "upon",
        "us",
        "use",
        "used",
        "using",
        "usually",
        "very",
        "wait",
        "waited",
        "waiting",
        "want",
        "wanted",
        "wanting",
        "wants",
        "was",
        "wasn't",
        "way",
        "we",
        "we'd",
        "we'll",
        "we're",
        "we've",
        "weekly",
        "well",
        "went",
        "were",
        "weren't",
        "what",
        "what's",
        "whatever",
        "when",
        "whenever",
        "where",
        "where's",
        "whereas",
        "wherever",
        "whether",
        "which",
        "while",
        "who",
        "who's",
        "whole",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "won't",
        "work",
        "worked",
        "working",
        "works",
        "would",
        "wouldn't",
        "write",
        "writing",
        "written",
        "wrote",
        "yearly",
        "yes",
        "yesterday",
        "yet",
        "you",
        "you'd",
        "you'll",
        "you're",
        "you've",
        "your",
        "yours",
    }
)


@dataclass(frozen=True)
class ChunkPlan:
    """Audio chunk interval with both overlap boundaries and nominal core seam."""

    index: int
    start_s: float
    end_s: float
    core_start_s: float
    core_end_s: float
    overlap_left_s: float
    overlap_right_s: float
    pause_gap_ms: float
    seam_energy_ratio: float

    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "core_start_s": self.core_start_s,
            "core_end_s": self.core_end_s,
            "duration_s": self.duration_s,
            "overlap_left_s": self.overlap_left_s,
            "overlap_right_s": self.overlap_right_s,
            "pause_gap_ms": self.pause_gap_ms,
            "seam_energy_ratio": self.seam_energy_ratio,
        }


@dataclass(frozen=True)
class CorrectionBoundaryFlag:
    """Detected cross-boundary self-correction candidate with centered repair window."""

    boundary_index: int
    marker: str
    side: str  # "prev_tail" | "next_head" | "both"
    seam_s: float | None
    repair_start_s: float | None
    repair_end_s: float | None
    prev_excerpt: str
    next_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary_index": self.boundary_index,
            "marker": self.marker,
            "side": self.side,
            "seam_s": self.seam_s,
            "repair_start_s": self.repair_start_s,
            "repair_end_s": self.repair_end_s,
            "prev_excerpt": self.prev_excerpt,
            "next_excerpt": self.next_excerpt,
        }


@dataclass(frozen=True)
class StitchJoinEvent:
    """Audit record for a single chunk-to-chunk boundary join."""

    boundary_index: int
    overlap_words_removed: int
    overlap_mode: str  # "none" | "exact_prefix" | "fuzzy_prefix" | "delayed_tail_echo"
    removed_text: str
    casing_adjusted: bool
    punct_repaired: bool
    correction_flag: CorrectionBoundaryFlag | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary_index": self.boundary_index,
            "overlap_words_removed": self.overlap_words_removed,
            "overlap_mode": self.overlap_mode,
            "removed_text": self.removed_text,
            "casing_adjusted": self.casing_adjusted,
            "punct_repaired": self.punct_repaired,
            "correction_flag": self.correction_flag.to_dict() if self.correction_flag else None,
        }


@dataclass
class StitchResult:
    """Full stitched transcript plus boundary join diagnostics and repair flags."""

    text: str
    events: list[StitchJoinEvent] = field(default_factory=list)
    correction_flags: list[CorrectionBoundaryFlag] = field(default_factory=list)
    total_echo_words_removed: int = 0
    delayed_echoes_removed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "total_echo_words_removed": self.total_echo_words_removed,
            "delayed_echoes_removed": self.delayed_echoes_removed,
            "correction_flags": [f.to_dict() for f in self.correction_flags],
            "events": [e.to_dict() for e in self.events],
        }


# ---------------------------------------------------------------------------
# 1. Energy-valley pause finder & overlap chunk planner
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_frame_rms(samples: Sequence[float], sr: int, frame_ms: int = 20) -> list[float]:
    """Compute per-frame RMS energy for a mono waveform sequence."""
    if sr <= 0 or frame_ms <= 0:
        raise ValueError("sr and frame_ms must be positive")
    n = len(samples)
    if n == 0:
        return []
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    energies: list[float] = []
    # Support both Python lists/arrays and numpy 1D arrays without requiring numpy.
    is_ndarray = hasattr(samples, "dtype") and hasattr(samples, "reshape")
    if is_ndarray:
        n_full = n // frame_len
        if n_full > 0:
            arr = samples[: n_full * frame_len].reshape(n_full, frame_len)
            # numpy float64 square-mean-sqrt
            sq = (arr.astype("float64") ** 2).mean(axis=1)
            energies.extend(float(math.sqrt(v)) for v in sq.tolist())
        rem = n - n_full * frame_len
        if rem > 0:
            tail = samples[n_full * frame_len :].astype("float64")
            energies.append(float(math.sqrt(float((tail ** 2).mean()))))
        return energies

    for i in range(0, n, frame_len):
        end = min(n, i + frame_len)
        acc = 0.0
        for j in range(i, end):
            v = float(samples[j])
            acc += v * v
        energies.append(math.sqrt(acc / max(1, end - i)))
    return energies


def _choose_pause_seam(
    energies: Sequence[float],
    frame_s: float,
    lo_s: float,
    hi_s: float,
    target_s: float,
    *,
    speech_rms: float,
    silence_thresh: float,
    min_pause_ms: int,
) -> tuple[float, float, float]:
    """Choose best seam timestamp in [lo_s, hi_s], strongly preferring >= min_pause_ms silence runs.

    Returns (seam_s, gap_ms, energy_ratio).
    """
    if not energies or hi_s <= lo_s:
        return target_s, 0.0, 1.0

    lo_f = max(0, int(math.floor(lo_s / frame_s)))
    hi_f = min(len(energies) - 1, int(math.ceil(hi_s / frame_s)))
    if hi_f <= lo_f:
        e = energies[min(lo_f, len(energies) - 1)]
        return target_s, 0.0, (e / speech_rms) if speech_rms > 0 else 0.0

    min_frames = max(1, int(math.ceil((min_pause_ms / 1000.0) / frame_s)))
    denom = max(speech_rms, 1e-9)
    span_s = max(hi_s - lo_s, frame_s)

    # Identify contiguous silence runs within [lo_f, hi_f], allowing tiny runs to extend
    # slightly outside [lo_f, hi_f] so we measure true pause duration accurately.
    ext_lo = max(0, lo_f - min_frames)
    ext_hi = min(len(energies) - 1, hi_f + min_frames)

    runs: list[tuple[int, int]] = []
    f = ext_lo
    while f <= ext_hi:
        if energies[f] <= silence_thresh:
            start_f = f
            while f <= ext_hi and energies[f] <= silence_thresh:
                f += 1
            end_f = f - 1
            # Keep only runs whose midpoint or overlap falls in [lo_f, hi_f].
            if end_f >= lo_f and start_f <= hi_f:
                runs.append((start_f, end_f))
        else:
            f += 1

    qualifying: list[tuple[float, float, float, float]] = []
    for start_f, end_f in runs:
        run_len = end_f - start_f + 1
        gap_ms = run_len * frame_s * 1000.0
        if run_len < min_frames:
            continue
        # Clamp chosen seam center inside [lo_f, hi_f] while staying near the quiet midpoint.
        clamped_lo = max(start_f, lo_f)
        clamped_hi = min(end_f, hi_f)
        mid_f = 0.5 * (clamped_lo + clamped_hi)
        seam_s = (mid_f + 0.5) * frame_s
        seam_s = max(lo_s, min(hi_s, seam_s))
        mean_e = sum(energies[start_f : end_f + 1]) / run_len
        e_ratio = mean_e / denom
        # Score: strongly favor longer pauses (saturating around 800 ms), quieter valleys, and target proximity.
        dur_bonus = min(gap_ms, 800.0) / 800.0
        prox_penalty = abs(seam_s - target_s) / span_s
        score = 2.0 * dur_bonus - 0.8 * min(e_ratio, 1.0) - 0.35 * prox_penalty
        qualifying.append((score, seam_s, gap_ms, e_ratio))

    if qualifying:
        qualifying.sort(key=lambda item: item[0], reverse=True)
        _, seam_s, gap_ms, e_ratio = qualifying[0]
        return seam_s, round(gap_ms, 1), round(e_ratio, 4)

    # Fallback: no sustained silence >= min_pause_ms. Pick the quietest multi-frame smoothed valley
    # (width = min(min_frames, window_frames)) instead of a single 20 ms frame click.
    win = max(1, min(min_frames, hi_f - lo_f + 1, max(3, int(round(0.16 / frame_s)))))
    best_cost = float("inf")
    best_seam = target_s
    best_ratio = 1.0
    # Prefix sums for O(N) window averages.
    prefix = [0.0]
    for e in energies[lo_f : hi_f + 1]:
        prefix.append(prefix[-1] + e)
    n_win = (hi_f - lo_f + 1) - win + 1
    for i in range(max(1, n_win)):
        w_end = min(len(prefix) - 1, i + win)
        mean_e = (prefix[w_end] - prefix[i]) / max(1, w_end - i)
        e_ratio = mean_e / denom
        center_f = lo_f + i + 0.5 * (w_end - i - 1)
        seam_s = max(lo_s, min(hi_s, (center_f + 0.5) * frame_s))
        prox = abs(seam_s - target_s) / span_s
        cost = e_ratio + 0.12 * prox
        if cost < best_cost:
            best_cost = cost
            best_seam = seam_s
            best_ratio = e_ratio

    # Measure if any short silence run surrounded best_seam
    best_f = max(lo_f, min(hi_f, int(best_seam / frame_s)))
    short_gap_ms = 0.0
    if energies[best_f] <= silence_thresh:
        l_f = best_f
        while l_f > ext_lo and energies[l_f - 1] <= silence_thresh:
            l_f -= 1
        r_f = best_f
        while r_f < ext_hi and energies[r_f + 1] <= silence_thresh:
            r_f += 1
        short_gap_ms = (r_f - l_f + 1) * frame_s * 1000.0

    return best_seam, round(short_gap_ms, 1), round(best_ratio, 4)


def plan_overlap_chunks_from_samples(
    samples: Sequence[float],
    sr: int,
    *,
    target_chunk_s: float = 20.0,
    min_chunk_s: float = 12.0,
    max_chunk_s: float = 24.0,
    overlap_s: float = 2.0,
    search_window_s: float = 4.0,
    min_pause_ms: int = 250,
    frame_ms: int = 20,
    pause_energy_ratio: float = 0.20,
    min_tail_s: float = 4.0,
) -> list[ChunkPlan]:
    """Plan pause-aligned overlapping audio chunks directly from mono waveform samples."""
    if sr <= 0:
        raise ValueError("sr must be positive")
    if target_chunk_s <= 0 or max_chunk_s <= 0 or min_chunk_s <= 0:
        raise ValueError("chunk durations must be positive")
    if min_chunk_s > target_chunk_s or target_chunk_s > max_chunk_s:
        raise ValueError("require min_chunk_s <= target_chunk_s <= max_chunk_s")
    if overlap_s < 0.0:
        raise ValueError("overlap_s must be >= 0")

    n_frames = len(samples)
    if n_frames == 0:
        return []
    total_s = n_frames / float(sr)
    if total_s <= max_chunk_s:
        return [
            ChunkPlan(
                index=0,
                start_s=0.0,
                end_s=round(total_s, 3),
                core_start_s=0.0,
                core_end_s=round(total_s, 3),
                overlap_left_s=0.0,
                overlap_right_s=0.0,
                pause_gap_ms=0.0,
                seam_energy_ratio=0.0,
            )
        ]

    eff_overlap_s = min(overlap_s, min_chunk_s * 0.45)
    half_ov = 0.5 * eff_overlap_s

    energies = compute_frame_rms(samples, sr, frame_ms=frame_ms)
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    frame_s = frame_len / float(sr)

    sorted_e = sorted(energies)
    p10 = _percentile(sorted_e, 0.10)
    p75 = _percentile(sorted_e, 0.75)
    speech_rms = max(p75, 1e-6)
    silence_thresh = max(p10 * 1.6, speech_rms * pause_energy_ratio, 1e-5)
    silence_thresh = min(silence_thresh, speech_rms * 0.45)

    seams: list[float] = [0.0]
    seam_gaps: list[float] = []
    seam_ratios: list[float] = []

    core_start = 0.0
    while core_start < total_s - 1e-6:
        remaining = total_s - core_start
        left_pad = half_ov if core_start > 0.0 else 0.0
        # If the remainder fits within max_chunk_s (including left overlap), finish here.
        if remaining + left_pad <= max_chunk_s:
            seams.append(total_s)
            seam_gaps.append(0.0)
            seam_ratios.append(0.0)
            break

        # Cap core_end so actual decoded chunk (with left + right overlap) stays <= max_chunk_s.
        max_core_dur = max(min_chunk_s, max_chunk_s - left_pad - half_ov)
        nom_target = core_start + min(target_chunk_s, max_core_dur)
        lo_s = max(core_start + min_chunk_s, nom_target - search_window_s)
        hi_s = min(core_start + max_core_dur, total_s - min_tail_s)

        # Avoid leaving a tiny orphaned tail (< min_tail_s): pull the search window earlier if needed.
        if hi_s <= lo_s:
            hi_s = min(total_s - max(1.0, min_tail_s * 0.5), core_start + max_core_dur)
            lo_s = min(lo_s, max(core_start + min_chunk_s * 0.6, hi_s - search_window_s))

        if total_s - nom_target < min_tail_s and total_s - (core_start + min_chunk_s) >= min_tail_s:
            nom_target = max(lo_s, min(hi_s, 0.5 * (core_start + total_s)))

        seam_s, gap_ms, e_ratio = _choose_pause_seam(
            energies,
            frame_s,
            lo_s,
            hi_s,
            nom_target,
            speech_rms=speech_rms,
            silence_thresh=silence_thresh,
            min_pause_ms=min_pause_ms,
        )
        # Safety guarantee of forward progress.
        if seam_s <= core_start + 1.0:
            seam_s = min(total_s, core_start + max(min_chunk_s, 1.0))

        seams.append(seam_s)
        seam_gaps.append(gap_ms)
        seam_ratios.append(e_ratio)
        core_start = seam_s

    plans: list[ChunkPlan] = []
    n_chunks = len(seams) - 1
    for i in range(n_chunks):
        c_start = seams[i]
        c_end = seams[i + 1]
        a_start = max(0.0, c_start - half_ov) if i > 0 else 0.0
        a_end = min(total_s, c_end + half_ov) if i < n_chunks - 1 else total_s
        plans.append(
            ChunkPlan(
                index=i,
                start_s=round(a_start, 3),
                end_s=round(a_end, 3),
                core_start_s=round(c_start, 3),
                core_end_s=round(c_end, 3),
                overlap_left_s=round(c_start - a_start, 3),
                overlap_right_s=round(a_end - c_end, 3),
                pause_gap_ms=seam_gaps[i],
                seam_energy_ratio=seam_ratios[i],
            )
        )
    return plans


def plan_overlap_chunks(
    wav_path: str | Path,
    *,
    target_chunk_s: float = 20.0,
    min_chunk_s: float = 12.0,
    max_chunk_s: float = 24.0,
    overlap_s: float = 2.0,
    search_window_s: float = 4.0,
    min_pause_ms: int = 250,
    frame_ms: int = 20,
    pause_energy_ratio: float = 0.20,
    min_tail_s: float = 4.0,
) -> list[ChunkPlan]:
    """Plan overlap-aware pause chunks from a 16-bit PCM WAV file."""
    path = Path(wav_path)
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        if sr <= 0 or n_frames <= 0:
            return []
        total_s = n_frames / float(sr)
        if total_s <= max_chunk_s:
            return [
                ChunkPlan(
                    index=0,
                    start_s=0.0,
                    end_s=round(total_s, 3),
                    core_start_s=0.0,
                    core_end_s=round(total_s, 3),
                    overlap_left_s=0.0,
                    overlap_right_s=0.0,
                    pause_gap_ms=0.0,
                    seam_energy_ratio=0.0,
                )
            ]
        if sampwidth != 2:
            # Uniform overlapping fallback for non-PCM16 wavs.
            eff_ov = min(max(0.0, overlap_s), min_chunk_s * 0.45)
            half_ov = 0.5 * eff_ov
            seams = [0.0]
            cur = 0.0
            step = max(min_chunk_s, min(target_chunk_s, max_chunk_s - eff_ov))
            while cur + step < total_s:
                cur += step
                seams.append(cur)
            seams.append(total_s)
            out: list[ChunkPlan] = []
            for i in range(len(seams) - 1):
                c0, c1 = seams[i], seams[i + 1]
                s0 = max(0.0, c0 - half_ov) if i > 0 else 0.0
                s1 = min(total_s, c1 + half_ov) if i < len(seams) - 2 else total_s
                out.append(
                    ChunkPlan(
                        index=i,
                        start_s=round(s0, 3),
                        end_s=round(s1, 3),
                        core_start_s=round(c0, 3),
                        core_end_s=round(c1, 3),
                        overlap_left_s=round(c0 - s0, 3),
                        overlap_right_s=round(s1 - c1, 3),
                        pause_gap_ms=0.0,
                        seam_energy_ratio=1.0,
                    )
                )
            return out
        raw = wf.readframes(n_frames)

    samples = array.array("h")
    samples.frombytes(raw)
    if n_channels > 1:
        inv = 1.0 / (32768.0 * n_channels)
        mono = [
            sum(samples[i + c] for c in range(n_channels)) * inv
            for i in range(0, len(samples), n_channels)
        ]
    else:
        inv = 1.0 / 32768.0
        mono = [s * inv for s in samples]

    return plan_overlap_chunks_from_samples(
        mono,
        sr,
        target_chunk_s=target_chunk_s,
        min_chunk_s=min_chunk_s,
        max_chunk_s=max_chunk_s,
        overlap_s=overlap_s,
        search_window_s=search_window_s,
        min_pause_ms=min_pause_ms,
        frame_ms=frame_ms,
        pause_energy_ratio=pause_energy_ratio,
        min_tail_s=min_tail_s,
    )


# ---------------------------------------------------------------------------
# 2. Tokenization & alignment helpers for overlap stitching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    raw: str
    norm: str  # lowercased, punctuation-stripped, ITN-equivalent canonical key
    ends_sentence: bool
    ends_clause: bool


def _norm_token(raw: str) -> str:
    s = unicodedata.normalize("NFKC", raw).translate(_SMART_TRANS).lower()
    s = s.lstrip(_LEAD_PUNCT).rstrip(_TRAIL_PUNCT)
    if not s:
        return ""
    # Strip currency symbols and thousands commas inside pure numbers for equivalence ("$16,000" == "16000").
    num_cand = s.lstrip("$€£").replace(",", "")
    if num_cand and num_cand.isdigit():
        return num_cand
    if s in _WORD_TO_DIGIT:
        return _WORD_TO_DIGIT[s]
    # Normalize hyphenated compounds mildly for matching (e.g. "12-month" -> "12month" kept vs "12-month")
    return s


def _tokenize(text: str) -> list[_Tok]:
    out: list[_Tok] = []
    for raw in (text or "").split():
        norm = _norm_token(raw)
        stripped = raw.rstrip("\"'”’)]}")
        ends_sent = bool(stripped) and stripped[-1] in ".?!" and not _ABBREV_END_RE.search(stripped)
        ends_clause = bool(stripped) and stripped[-1] in ",;:"
        out.append(_Tok(raw=raw, norm=norm, ends_sentence=ends_sent, ends_clause=ends_clause))
    return out


def _tokens_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    # Handle hyphen-split equivalence like "web-socket" vs "websocket"
    if a.replace("-", "") == b.replace("-", ""):
        return True
    return False


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(m):
        cur = [0] * (n + 1)
        ai = seq_a[i]
        for j in range(n):
            if _tokens_match(ai, seq_b[j]):
                cur[j + 1] = prev[j] + 1
            else:
                cur[j + 1] = prev[j + 1] if prev[j + 1] >= cur[j] else cur[j]
        prev = cur
    return prev[n]


def _find_leading_overlap(
    prev_toks: Sequence[_Tok],
    next_toks: Sequence[_Tok],
    *,
    expect_overlap: bool,
    max_overlap_words: int = 28,
) -> tuple[int, int, str]:
    """Find overlapping suffix of prev_toks repeated at the start of next_toks.

    Returns (prev_overlap_len, next_drop_len, mode).
    `next_drop_len` is the number of leading tokens to drop from `next_toks`.
    """
    if not prev_toks or not next_toks:
        return 0, 0, "none"

    p_tail = prev_toks[-max_overlap_words:]
    n_head = next_toks[:max_overlap_words]
    p_norms = [t.norm for t in p_tail]
    n_norms = [t.norm for t in n_head]
    lp, ln = len(p_norms), len(n_norms)
    prev_ended_sent = prev_toks[-1].ends_sentence

    # 1. Exact suffix-prefix match (longest first).
    max_k = min(lp, ln)
    for k in range(max_k, 0, -1):
        if all(_tokens_match(p_norms[lp - k + j], n_norms[j]) for j in range(k)):
            if k == 1:
                # Single-word overlap guard: never strip genuine doubled words or post-sentence subjects.
                tok_n = n_norms[0]
                if not expect_overlap or prev_ended_sent:
                    continue
                if not tok_n or tok_n in _INTENTIONAL_DOUBLES:
                    continue
                if len(tok_n) < 4 and not tok_n.isdigit():
                    continue
            return k, k, "exact_prefix"

    # 2. Exact suffix match after a single leading filler token ("uh", "um", ...) at start of next.
    if ln >= 4 and lp >= 3 and n_norms[0] in {"um", "uh", "er", "ah", "hmm", "mm"}:
        max_k_skip = min(lp, ln - 1)
        for k in range(max_k_skip, 2, -1):
            if all(_tokens_match(p_norms[lp - k + j], n_norms[1 + j]) for j in range(k)):
                return k, k + 1, "fuzzy_prefix"

    # 3. Fuzzy LCS overlap (handles 1-word ASR/ITN jitter inside a true leading overlap >= 3 or 4 words).
    # Always anchor BOTH start (index 0 of next) and end so leading bridging words are NEVER swallowed;
    # shifted echoes after bridging words are handled by `_find_delayed_tail_echo` while preserving the bridge.
    min_fuzzy = 3 if expect_overlap else 4
    best: tuple[float, int, int] | None = None
    max_span_p = min(lp, max_overlap_words)
    max_span_n = min(ln, max_overlap_words)
    for kp in range(min_fuzzy, max_span_p + 1):
        p_sub = p_norms[lp - kp :]
        if not _tokens_match(p_sub[0], n_norms[0]):
            continue
        for kn in range(max(min_fuzzy, kp - 2), min(max_span_n, kp + 2) + 1):
            n_sub = n_norms[:kn]
            if not _tokens_match(p_sub[-1], n_sub[-1]):
                continue
            lcs = _lcs_length(p_sub, n_sub)
            denom = max(kp, kn)
            ratio = lcs / float(denom)
            max_edits = 1 if denom <= 5 else max(1, int(math.floor(denom * 0.22)))
            if lcs >= min_fuzzy and (denom - lcs) <= max_edits and ratio >= 0.75:
                score = lcs + 0.1 * ratio
                if best is None or score > best[0]:
                    best = (score, kp, kn)
    if best is not None:
        _, kp, kn = best
        return kp, kn, "fuzzy_prefix"

    return 0, 0, "none"


def _find_delayed_tail_echo(
    prev_toks: Sequence[_Tok],
    next_toks: Sequence[_Tok],
    *,
    max_bridge_words: int = 8,
    max_tail_words: int = 16,
) -> tuple[int, int] | None:
    """Detect a delayed post-bridge tail echo inside the start of `next_toks`.

    Handles the classic mid-clause continuation failure (e.g. VoiceArena `dict_0119`):
      prev: "...Would you consider 1750 a month on a 12-month lease? And I'd be open to an 18"
      next: "month lease. And I'd be open to an 18. The notice says..."

    `next` first finishes the cut clause ("month lease."), hits a sentence boundary, and then
    parrots a trailing suffix of `prev` ("And I'd be open to an 18.").

    Returns (start_idx, end_idx) in `next_toks` to excise, or None if no delayed echo found.
    """
    if len(prev_toks) < 3 or len(next_toks) < 4:
        return None

    p_tail = prev_toks[-max_tail_words:]
    p_norms = [t.norm for t in p_tail]
    lp = len(p_norms)
    prev_ended_sent = prev_toks[-1].ends_sentence

    max_pos = min(max_bridge_words, len(next_toks) - 3)
    best_span: tuple[tuple[int, int], int, int] | None = None  # ((after_sent_break, match_len), start_idx, end_idx)

    for pos in range(1, max_pos + 1):
        after_sent_break = next_toks[pos - 1].ends_sentence
        after_clause_break = next_toks[pos - 1].ends_clause
        if not (after_sent_break or after_clause_break or not prev_ended_sent):
            continue
        # Never swallow the final token of the bridging clause/sentence into a delayed echo.
        if not after_sent_break and next_toks[pos].ends_sentence:
            continue

        # Try matching a suffix of p_tail (ending at lp or lp-1) starting at next_toks[pos].
        for tail_end in (lp, lp - 1) if lp >= 5 else (lp,):
            max_l = min(tail_end, len(next_toks) - pos)
            for L in range(max_l, 2, -1):
                # Do not straddle a sentence boundary inside the echoed span when starting mid-sentence
                # (otherwise the bridging completion's last word can get merged into the echoed sentence).
                if not after_sent_break and any(next_toks[pos + j].ends_sentence for j in range(L - 1)):
                    continue
                p_sub = p_norms[tail_end - L : tail_end]
                n_sub = [next_toks[pos + j].norm for j in range(L)]

                exact = all(_tokens_match(a, b) for a, b in zip(p_sub, n_sub))
                fuzzy_ok = False
                if not exact and L >= 5:
                    if _tokens_match(p_sub[0], n_sub[0]) and _tokens_match(p_sub[-1], n_sub[-1]):
                        lcs = _lcs_length(p_sub, n_sub)
                        fuzzy_ok = (L - lcs) <= 1

                if not (exact or fuzzy_ok):
                    continue

                echo_ends_sent = next_toks[pos + L - 1].ends_sentence or (pos + L == len(next_toks))

                # Strict precision guards so genuine rhetorical repetition is never stripped:
                # - 3-word match: must follow sentence break AND end at sentence break AND prev was mid-clause.
                # - 4-word match: must end at sentence break (standalone parroted fragment) OR follow break on mid-clause cut.
                # - >=5-word match: must match a true trailing suffix (tail_end == lp) or end at sentence break.
                if L == 3:
                    has_content = any((len(w) >= 4 or w.isdigit()) and w not in _INTENTIONAL_DOUBLES for w in p_sub)
                    if not (after_sent_break and echo_ends_sent and (not prev_ended_sent) and has_content):
                        continue
                elif L == 4:
                    if not (echo_ends_sent or (after_sent_break and not prev_ended_sent)):
                        continue
                else:
                    if not (echo_ends_sent or tail_end == lp or after_sent_break):
                        continue

                # Prefer echoes cleanly aligned right after a sentence break, then longer match length.
                cand_key = (1 if after_sent_break else 0, L)
                if best_span is None or cand_key > best_span[0]:
                    best_span = (cand_key, pos, pos + L)
                break  # longest L at this (pos, tail_end)

    if best_span is None:
        return None
    return best_span[1], best_span[2]


# ---------------------------------------------------------------------------
# 3. Boundary casing & punctuation smoothing
# ---------------------------------------------------------------------------


def _is_protected_upper_word(tok: str, protected_lower: frozenset[str]) -> bool:
    cleaned = tok.lstrip(_LEAD_PUNCT)
    core = cleaned.rstrip(_TRAIL_PUNCT)
    if not core:
        return True
    if core == "I" or core.startswith(("I'", "I\u2019")):
        return True
    if any(ch.isupper() for ch in core[1:]):
        return True
    if core.lower() in protected_lower:
        return True
    return False


def _lowercase_first_alpha(tok: str) -> str:
    for idx, ch in enumerate(tok):
        if ch.isalpha():
            return tok[:idx] + ch.lower() + tok[idx + 1 :]
    return tok


def _smooth_boundary(
    prev_text: str,
    next_text: str,
    *,
    protected_lower: frozenset[str],
    repair_casing: bool = True,
    repair_spurious_period: bool = True,
) -> tuple[str, str, bool, bool]:
    """Repair spurious chunk-end periods and mid-clause capitalized starters across a join."""
    p = prev_text.rstrip()
    n = next_text.lstrip()
    if not p or not n:
        return p, n, False, False

    casing_adjusted = False
    punct_repaired = False

    first_tok = n.split(None, 1)[0]
    first_clean = first_tok.lstrip(_LEAD_PUNCT)
    first_core = first_clean.rstrip(_TRAIL_PUNCT)
    first_alpha = next((c for c in first_clean if c.isalpha()), None)

    # Case 1: prev ends with a spurious period (not ellipsis/abbrev) while next begins lowercase
    # (e.g. "...submit a draft budget." + "in the new template by December 5th.").
    if (
        repair_spurious_period
        and p.endswith(".")
        and not p.endswith("...")
        and not _ABBREV_END_RE.search(p)
        and first_alpha is not None
        and first_alpha.islower()
        and not any(c.isupper() for c in first_core[1:])
    ):
        p = p[:-1].rstrip()
        punct_repaired = True

    # Case 2: prev does NOT end a sentence (no . ? ! :) and next begins with a capitalized
    # ordinary English word (not I, acronym, inner-cap, or proper noun).
    p_stripped_close = p.rstrip("\"'”’)]}")
    prev_ends_terminal = bool(p_stripped_close) and (
        p_stripped_close[-1] in _TERMINAL_PUNCT or p.endswith("\n")
    )
    if (
        repair_casing
        and not prev_ends_terminal
        and first_alpha is not None
        and first_alpha.isupper()
        and not _is_protected_upper_word(first_tok, protected_lower)
        and first_core.lower() in _SAFE_LOWER_STARTERS
    ):
        low_tok = _lowercase_first_alpha(first_tok)
        n = low_tok + n[len(first_tok) :]
        casing_adjusted = True

    return p, n, casing_adjusted, punct_repaired


# ---------------------------------------------------------------------------
# 4. Cross-boundary self-correction detection, repair planning & splicing
# ---------------------------------------------------------------------------

# Strong dictation self-correction phrases (case-insensitive).
_STRONG_CORRECTION_RE = re.compile(
    r"\b("
    r"actually\s+no|"
    r"wait\s+no|"
    r"no\s+wait|"
    r"make\s+that|"
    r"scratch\s+that|"
    r"or\s+rather|"
    r"never\s*mind|"
    r"i\s+meant|"
    r"i\s+mean|"
    r"change\s+that\s+to|"
    r"let\s+me\s+rephrase|"
    r"my\s+bad|"
    r"oops|"
    r"correction"
    r")\b",
    re.IGNORECASE,
)

# Standalone "sorry" used as a self-correction marker (distinct from "I'm sorry about/for...").
_SORRY_RE = re.compile(r"\bsorry\b", re.IGNORECASE)
_APOLOGY_BEFORE_RE = re.compile(r"\b(?:i'm|i\s+am|so|really|very|truly|feel|felt)\s+$", re.IGNORECASE)
_APOLOGY_AFTER_RE = re.compile(r"^\s*(?:about|for|to\s+hear|if|that\s+i|to\s+bother|to\s+interrupt)\b", re.IGNORECASE)

# Contextual boundary-head markers ("Wait, ...", "Actually, ...", "No, ...").
_HEAD_CONTEXTUAL_RE = re.compile(r"^\s*(wait|actually|no|rather)\s*[,;:\u2014-]", re.IGNORECASE)


def _find_correction_marker(excerpt: str, *, is_head: bool) -> str | None:
    if not excerpt:
        return None
    m = _STRONG_CORRECTION_RE.search(excerpt)
    if m:
        return " ".join(m.group(1).lower().split())

    for sm in _SORRY_RE.finditer(excerpt):
        before = excerpt[: sm.start()]
        after = excerpt[sm.end() :]
        if _APOLOGY_BEFORE_RE.search(before) or _APOLOGY_AFTER_RE.search(after):
            continue
        return "sorry"

    if is_head:
        hm = _HEAD_CONTEXTUAL_RE.match(excerpt)
        if hm:
            return hm.group(1).lower()
    return None


def detect_boundary_correction(
    prev_text: str,
    next_text: str,
    *,
    boundary_index: int = 0,
    seam_s: float | None = None,
    total_s: float | None = None,
    repair_window_s: float = 20.0,
    tail_words: int = 8,
    head_words: int = 8,
) -> CorrectionBoundaryFlag | None:
    """Detect whether a self-correction marker straddles the boundary between two chunks.

    Returns a `CorrectionBoundaryFlag` with a centered `repair_window_s` (default 20 s) interval
    when a correction cue appears near the tail of `prev_text` or the head of `next_text`.
    """
    p_words = (prev_text or "").split()
    n_words = (next_text or "").split()
    prev_excerpt = " ".join(p_words[-tail_words:])
    next_excerpt = " ".join(n_words[:head_words])

    m_prev = _find_correction_marker(prev_excerpt, is_head=False)
    m_next = _find_correction_marker(next_excerpt, is_head=True)

    if not m_prev and not m_next:
        return None

    if m_prev and m_next:
        side = "both"
        marker = m_prev if m_prev == m_next else f"{m_prev}+{m_next}"
    elif m_prev:
        side = "prev_tail"
        marker = m_prev
    else:
        side = "next_head"
        marker = m_next or ""

    r_start: float | None = None
    r_end: float | None = None
    if seam_s is not None:
        half = 0.5 * max(4.0, repair_window_s)
        r_start = max(0.0, seam_s - half)
        r_end = seam_s + half
        if total_s is not None:
            r_end = min(total_s, r_end)
            # Re-center window within [0, total_s] if clamped on either side so width stays ~repair_window_s.
            if r_end - r_start < repair_window_s and total_s >= repair_window_s:
                if r_start == 0.0:
                    r_end = min(total_s, repair_window_s)
                elif r_end == total_s:
                    r_start = max(0.0, total_s - repair_window_s)
        r_start = round(r_start, 3)
        r_end = round(r_end, 3)

    return CorrectionBoundaryFlag(
        boundary_index=boundary_index,
        marker=marker,
        side=side,
        seam_s=round(seam_s, 3) if seam_s is not None else None,
        repair_start_s=r_start,
        repair_end_s=r_end,
        prev_excerpt=prev_excerpt,
        next_excerpt=next_excerpt,
    )


def plan_repair_windows(
    chunks: Sequence[ChunkPlan | dict[str, Any]],
    chunk_texts: Sequence[str],
    total_s: float | None = None,
    *,
    repair_window_s: float = 20.0,
) -> list[CorrectionBoundaryFlag]:
    """Scan all consecutive chunk boundaries and return centered repair windows for self-corrections."""
    if len(chunks) != len(chunk_texts):
        raise ValueError("chunks and chunk_texts must have the same length")
    if len(chunks) < 2:
        return []

    if total_s is None:
        last = chunks[-1]
        total_s = last.end_s if isinstance(last, ChunkPlan) else float(last["end_s"])

    flags: list[CorrectionBoundaryFlag] = []
    for i in range(len(chunks) - 1):
        c = chunks[i]
        seam_s = c.core_end_s if isinstance(c, ChunkPlan) else float(c.get("core_end_s", c["end_s"]))
        flag = detect_boundary_correction(
            chunk_texts[i],
            chunk_texts[i + 1],
            boundary_index=i,
            seam_s=seam_s,
            total_s=total_s,
            repair_window_s=repair_window_s,
        )
        if flag is not None:
            flags.append(flag)
    return flags


def splice_repair_transcript(
    prev_text: str,
    next_text: str,
    repair_text: str,
    *,
    min_anchor_words: int = 2,
) -> str:
    """Splice a re-decoded centered repair window back into (prev_text, next_text).

    Finds the best left anchor phrase matching the tail of `prev_text` to the start of
    `repair_text`, and the best right anchor phrase matching the end of `repair_text` to the
    head of `next_text`, replacing the entire split self-correction region cleanly.
    """
    p_toks = _tokenize(prev_text)
    n_toks = _tokenize(next_text)
    r_toks = _tokenize(repair_text)
    if not r_toks:
        return stitch_overlapping_chunks([prev_text, next_text]).text

    p_norms = [t.norm for t in p_toks]
    n_norms = [t.norm for t in n_toks]
    r_norms = [t.norm for t in r_toks]

    # Left anchor: find longest contiguous match between prev_text and early repair_text.
    best_left: tuple[int, int, int] | None = None  # (length, p_idx, r_idx)
    max_r_start = min(len(r_norms), max(12, len(r_norms) // 2))
    for p_i in range(len(p_norms)):
        for r_i in range(max_r_start):
            if not _tokens_match(p_norms[p_i], r_norms[r_i]):
                continue
            L = 1
            while (
                p_i + L < len(p_norms)
                and r_i + L < len(r_norms)
                and _tokens_match(p_norms[p_i + L], r_norms[r_i + L])
            ):
                L += 1
            if L >= min_anchor_words:
                # Prefer longer anchors; break ties toward earlier repair start and later prev position.
                key = (L, -r_i, p_i)
                if best_left is None or key > (best_left[0], -best_left[2], best_left[1]):
                    best_left = (L, p_i, r_i)

    # Right anchor: find longest contiguous match between late repair_text and next_text.
    best_right: tuple[int, int, int] | None = None  # (length, r_idx, n_idx)
    min_r_end = max(0, len(r_norms) // 3)
    for r_i in range(min_r_end, len(r_norms)):
        for n_i in range(len(n_norms)):
            if not _tokens_match(r_norms[r_i], n_norms[n_i]):
                continue
            L = 1
            while (
                r_i + L < len(r_norms)
                and n_i + L < len(n_norms)
                and _tokens_match(r_norms[r_i + L], n_norms[n_i + L])
            ):
                L += 1
            if L >= min_anchor_words:
                # Prefer longer anchors; break ties toward later repair end and earlier next position.
                key = (L, r_i + L, -n_i)
                if best_right is None or key > (best_right[0], best_right[1] + best_right[0], -best_right[2]):
                    best_right = (L, r_i, n_i)

    if best_left is None or best_right is None:
        return stitch_overlapping_chunks([prev_text, next_text]).text

    l_len, p_idx, r_start = best_left
    r_len, r_end, n_idx = best_right
    if r_end + r_len <= r_start:
        return stitch_overlapping_chunks([prev_text, next_text]).text

    left_part = [t.raw for t in p_toks[:p_idx]]
    mid_part = [t.raw for t in r_toks[r_start : r_end + r_len]]
    right_part = [t.raw for t in n_toks[n_idx + r_len :]]
    return " ".join(left_part + mid_part + right_part).strip()


# ---------------------------------------------------------------------------
# 5. Main stitcher API
# ---------------------------------------------------------------------------


def stitch_overlapping_chunks(
    chunk_texts: Sequence[str],
    *,
    chunks: Sequence[ChunkPlan | dict[str, Any]] | None = None,
    expect_overlap: bool = True,
    max_overlap_words: int = 28,
    enable_delayed_echo_strip: bool = True,
    repair_casing: bool = True,
    repair_spurious_period: bool = True,
    protected_terms: Iterable[str] = (),
    repair_window_s: float = 20.0,
) -> StitchResult:
    """Stitch consecutive chunk transcripts with overlap deduplication, anti-echo stripping,
    casing/punctuation smoothing, and cross-boundary self-correction flagging.
    """
    non_empty_pairs: list[tuple[int, str]] = [
        (idx, (t or "").strip()) for idx, t in enumerate(chunk_texts) if (t or "").strip()
    ]
    if not non_empty_pairs:
        return StitchResult(text="")
    if len(non_empty_pairs) == 1:
        return StitchResult(text=non_empty_pairs[0][1])

    protected_lower = frozenset(t.strip().lower() for t in protected_terms if t and t.strip())
    total_s: float | None = None
    if chunks:
        last_c = chunks[-1]
        total_s = last_c.end_s if isinstance(last_c, ChunkPlan) else float(last_c["end_s"])

    acc_text = non_empty_pairs[0][1]
    events: list[StitchJoinEvent] = []
    flags: list[CorrectionBoundaryFlag] = []
    total_echo_words = 0
    delayed_echoes = 0

    for step in range(1, len(non_empty_pairs)):
        prev_orig_idx, prev_raw = non_empty_pairs[step - 1]
        _, next_raw = non_empty_pairs[step]

        seam_s: float | None = None
        if chunks and prev_orig_idx < len(chunks):
            c = chunks[prev_orig_idx]
            seam_s = c.core_end_s if isinstance(c, ChunkPlan) else float(c.get("core_end_s", c["end_s"]))

        corr_flag = detect_boundary_correction(
            prev_raw,
            next_raw,
            boundary_index=prev_orig_idx,
            seam_s=seam_s,
            total_s=total_s,
            repair_window_s=repair_window_s,
        )
        if corr_flag is not None:
            flags.append(corr_flag)

        prev_toks = _tokenize(acc_text)
        next_toks = _tokenize(next_raw)

        # Stage A: leading overlap / prefix echo removal.
        prev_ov_len, next_drop_len, ov_mode = _find_leading_overlap(
            prev_toks,
            next_toks,
            expect_overlap=expect_overlap,
            max_overlap_words=max_overlap_words,
        )

        removed_toks: list[str] = []
        if next_drop_len > 0:
            removed_toks.extend(t.raw for t in next_toks[:next_drop_len])
            # If prev's final overlap word had a hallucinated trailing period while next's matching
            # token continues mid-sentence without terminal punctuation, drop prev's spurious period.
            if (
                prev_ov_len > 0
                and prev_toks[-1].ends_sentence
                and not next_toks[next_drop_len - 1].ends_sentence
                and acc_text.endswith(".")
                and not acc_text.endswith("...")
                and not _ABBREV_END_RE.search(acc_text)
            ):
                acc_text = acc_text[:-1].rstrip()
            next_toks = next_toks[next_drop_len:]

        # Stage B: delayed post-bridge tail echo removal (e.g. dict_0119).
        if enable_delayed_echo_strip and next_toks:
            delayed = _find_delayed_tail_echo(prev_toks, next_toks)
            if delayed is not None:
                d_start, d_end = delayed
                removed_toks.extend(t.raw for t in next_toks[d_start:d_end])
                next_toks = next_toks[:d_start] + next_toks[d_end:]
                ov_mode = "delayed_tail_echo" if ov_mode == "none" else f"{ov_mode}+delayed_tail_echo"
                delayed_echoes += 1

        next_cleaned = " ".join(t.raw for t in next_toks).strip()
        total_echo_words += len(removed_toks)

        if not next_cleaned:
            events.append(
                StitchJoinEvent(
                    boundary_index=prev_orig_idx,
                    overlap_words_removed=len(removed_toks),
                    overlap_mode=ov_mode,
                    removed_text=" ".join(removed_toks),
                    casing_adjusted=False,
                    punct_repaired=False,
                    correction_flag=corr_flag,
                )
            )
            continue

        # Stage C: smooth casing and spurious chunk-end punctuation across the seam.
        acc_adj, next_adj, casing_adj, punct_rep = _smooth_boundary(
            acc_text,
            next_cleaned,
            protected_lower=protected_lower,
            repair_casing=repair_casing,
            repair_spurious_period=repair_spurious_period,
        )
        sep = "" if (acc_adj.endswith("\n") or next_adj.startswith("\n")) else " "
        acc_text = f"{acc_adj}{sep}{next_adj}"

        events.append(
            StitchJoinEvent(
                boundary_index=prev_orig_idx,
                overlap_words_removed=len(removed_toks),
                overlap_mode=ov_mode,
                removed_text=" ".join(removed_toks),
                casing_adjusted=casing_adj,
                punct_repaired=punct_rep,
                correction_flag=corr_flag,
            )
        )

    return StitchResult(
        text=acc_text.strip(),
        events=events,
        correction_flags=flags,
        total_echo_words_removed=total_echo_words,
        delayed_echoes_removed=delayed_echoes,
    )


__all__ = [
    "ChunkPlan",
    "CorrectionBoundaryFlag",
    "StitchJoinEvent",
    "StitchResult",
    "compute_frame_rms",
    "detect_boundary_correction",
    "plan_overlap_chunks",
    "plan_overlap_chunks_from_samples",
    "plan_repair_windows",
    "splice_repair_transcript",
    "stitch_overlapping_chunks",
]
