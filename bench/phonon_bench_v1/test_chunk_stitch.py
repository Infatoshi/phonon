"""Comprehensive unit tests for bench/phonon_bench_v1/chunk_stitch.py."""

from __future__ import annotations

import array
import importlib.util
import json
import math
import os
import sys
import wave
from pathlib import Path

import pytest


def _load_chunk_stitch():
    """Import chunk_stitch without requiring optional sibling package deps (e.g. jiwer)."""
    try:
        from bench.phonon_bench_v1 import chunk_stitch as mod

        return mod
    except ModuleNotFoundError:
        path = Path(__file__).with_name("chunk_stitch.py")
        spec = importlib.util.spec_from_file_location("chunk_stitch_standalone", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["chunk_stitch_standalone"] = mod
        spec.loader.exec_module(mod)
        return mod


CS = _load_chunk_stitch()


def _write_pcm16_wav(path: Path, samples: list[float], sr: int = 16000) -> Path:
    pcm = array.array(
        "h",
        [max(-32767, min(32767, int(round(x * 32767.0)))) for x in samples],
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_speech_with_pauses(
    total_s: float,
    pauses: list[tuple[float, float]],
    *,
    sr: int = 16000,
    amp: float = 0.25,
    floor: float = 0.001,
) -> list[float]:
    """Generate a synthetic mono speech-like waveform with explicit silence intervals."""
    n = int(round(total_s * sr))
    out = [0.0] * n
    two_pi_f = 2.0 * math.pi * 220.0 / sr
    for i in range(n):
        t = i / sr
        in_pause = any(a <= t <= b for a, b in pauses)
        a = floor if in_pause else amp
        out[i] = a * math.sin(two_pi_f * i)
    return out


def _norm_words(text: str) -> list[str]:
    import re

    return re.findall(r"[a-z0-9']+", text.lower())


def _edit_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# 1. Energy-valley pause finder & overlap chunk planner
# ---------------------------------------------------------------------------


def test_plan_overlap_chunks_short_clip_single_chunk(tmp_path: Path):
    wav = _write_pcm16_wav(tmp_path / "short.wav", _make_speech_with_pauses(14.5, []))
    plans = CS.plan_overlap_chunks(wav, target_chunk_s=20.0, max_chunk_s=24.0, overlap_s=2.0)
    assert len(plans) == 1
    p = plans[0]
    assert p.start_s == 0.0
    assert abs(p.end_s - 14.5) < 0.01
    assert p.overlap_left_s == 0.0 and p.overlap_right_s == 0.0


def test_plan_overlap_chunks_prefers_long_pause_over_short_dip(tmp_path: Path):
    # At 19.6s there is only a tiny 80ms intra-word dip; at 18.4s there is a 420ms sentence pause.
    # At 38.8s there is a 500ms sentence pause.
    pauses = [(18.19, 18.61), (19.56, 19.64), (38.55, 39.05)]
    wav = _write_pcm16_wav(tmp_path / "long.wav", _make_speech_with_pauses(54.0, pauses))
    plans = CS.plan_overlap_chunks(
        wav,
        target_chunk_s=20.0,
        min_chunk_s=12.0,
        max_chunk_s=24.0,
        overlap_s=2.0,
        min_pause_ms=250,
    )
    assert len(plans) == 3
    # Seam 0 must land inside the 420ms pause near 18.4s, NOT the 80ms dip near 19.6s.
    assert 18.15 <= plans[0].core_end_s <= 18.65, plans[0]
    assert plans[0].pause_gap_ms >= 350.0
    # Seam 1 must land inside the 500ms pause near 38.8s.
    assert 38.5 <= plans[1].core_end_s <= 39.1, plans[1]
    assert plans[1].pause_gap_ms >= 400.0
    # Verify exact 2.0s acoustic overlap across each interior boundary and max_chunk_s bound.
    for i in range(len(plans) - 1):
        actual_overlap = round(plans[i].end_s - plans[i + 1].start_s, 3)
        assert abs(actual_overlap - 2.0) < 0.02, (i, actual_overlap, plans[i], plans[i + 1])
    assert all(p.duration_s <= 24.05 for p in plans)
    assert plans[0].start_s == 0.0
    assert abs(plans[-1].end_s - 54.0) < 0.02


def test_plan_overlap_chunks_configurable_overlap_and_quiet_scale_invariance():
    # Quiet -42 dBFS signal (amp=0.008) with real 400ms pauses at 18.5s and 37.5s.
    samples = _make_speech_with_pauses(50.0, [(18.3, 18.7), (37.3, 37.7)], amp=0.008, floor=0.0001)
    for ov in (0.0, 1.5, 2.5):
        plans = CS.plan_overlap_chunks_from_samples(
            samples,
            16000,
            target_chunk_s=20.0,
            max_chunk_s=24.0,
            overlap_s=ov,
            min_pause_ms=250,
        )
        assert len(plans) == 3
        assert 18.2 <= plans[0].core_end_s <= 18.8
        actual_ov = round(plans[0].end_s - plans[1].start_s, 3)
        assert abs(actual_ov - ov) < 0.02


def test_plan_overlap_chunks_continuous_speech_fallback_no_orphaned_tail():
    # No silence gaps at all; 43s clip should split cleanly into 2 balanced chunks without tiny tail.
    samples = _make_speech_with_pauses(43.0, [], amp=0.2, floor=0.2)
    plans = CS.plan_overlap_chunks_from_samples(
        samples,
        16000,
        target_chunk_s=20.0,
        min_chunk_s=12.0,
        max_chunk_s=24.0,
        overlap_s=2.0,
    )
    assert len(plans) in (2, 3)
    assert plans[0].start_s == 0.0
    assert abs(plans[-1].end_s - 43.0) < 0.02
    assert all(p.duration_s >= 4.0 for p in plans)


# ---------------------------------------------------------------------------
# 2. Leading overlap deduplication & delayed tail-echo removal
# ---------------------------------------------------------------------------


def test_stitch_exact_and_fuzzy_leading_overlap():
    c1 = "So far this morning we moved about 85% of active accounts off PayBridge and onto Stripe."
    c2 = "off PayBridge and onto Stripe. Next milestone is shutting off the old cron jobs."
    res = CS.stitch_overlapping_chunks([c1, c2], expect_overlap=True)
    assert res.text == (
        "So far this morning we moved about 85% of active accounts off PayBridge and onto Stripe. "
        "Next milestone is shutting off the old cron jobs."
    )
    assert res.total_echo_words_removed == 5
    assert res.events[0].overlap_mode == "exact_prefix"

    # ITN/punctuation normalization across acoustic overlap ("seventeen fifty" == "17 50", "$1,700" == "1700").
    f1 = "Most of them are listed between 1700 and seventeen fifty on Zillow."
    f2 = "$1,700 and 17 50 on Zillow, and I've paid on time every month."
    res_itn = CS.stitch_overlapping_chunks([f1, f2], expect_overlap=True)
    assert res_itn.text == (
        "Most of them are listed between 1700 and seventeen fifty on Zillow "
        "and I've paid on time every month."
    )
    assert res_itn.total_echo_words_removed == 6
    assert res_itn.events[0].overlap_mode == "exact_prefix"

    # Fuzzy LCS overlap with 1-word ASR substitution inside the overlap window ("off" vs "from").
    z1 = "We moved active accounts off PayBridge onto Stripe today."
    z2 = "active accounts from PayBridge onto Stripe today, and next week we clean up."
    res_f = CS.stitch_overlapping_chunks([z1, z2], expect_overlap=True)
    assert res_f.text == (
        "We moved active accounts off PayBridge onto Stripe today "
        "and next week we clean up."
    )
    assert res_f.total_echo_words_removed == 7
    assert res_f.events[0].overlap_mode == "fuzzy_prefix"

    # Leading filler token before overlap echo ("uh off PayBridge and onto Stripe").
    res_fil = CS.stitch_overlapping_chunks(
        [c1, "uh off PayBridge and onto Stripe. Next milestone is ready."],
        expect_overlap=True,
    )
    assert res_fil.text == (
        "So far this morning we moved about 85% of active accounts off PayBridge and onto Stripe. "
        "Next milestone is ready."
    )
    assert res_fil.total_echo_words_removed == 6
    assert res_fil.events[0].overlap_mode == "fuzzy_prefix"


def test_stitch_edge_cases_empty_single_and_blank_chunks():
    assert CS.stitch_overlapping_chunks([]).text == ""
    assert CS.stitch_overlapping_chunks(["", "   "]).text == ""
    assert CS.stitch_overlapping_chunks(["Only one chunk."]).text == "Only one chunk."
    res = CS.stitch_overlapping_chunks(["First part.", "  ", "Second part."])
    assert res.text == "First part. Second part."


def test_stitch_removes_mid_phrase_delayed_tail_echo_dict_0119():
    c2 = (
        "Would you consider 1750 a month on a 12-month lease? "
        "And I'd be open to an 18"
    )
    c3 = (
        "month lease. And I'd be open to an 18. "
        "The notice says you need an answer by December 1st."
    )
    res = CS.stitch_overlapping_chunks([c2, c3], expect_overlap=False)
    assert res.text == (
        "Would you consider 1750 a month on a 12-month lease? "
        "And I'd be open to an 18 month lease. "
        "The notice says you need an answer by December 1st."
    )
    assert res.delayed_echoes_removed == 1
    assert res.total_echo_words_removed == 7
    assert res.events[0].removed_text == "And I'd be open to an 18."


def test_stitch_removes_general_delayed_tail_echo_with_continuation_intact():
    c1 = "The Stripe webhook handler is timing out, so we should bump its timeout to 20"
    c2 = "seconds. So we should bump its timeout to 20. Then add a retry with backoff."
    res = CS.stitch_overlapping_chunks([c1, c2], expect_overlap=False)
    assert res.text == (
        "The Stripe webhook handler is timing out, so we should bump its timeout to 20 seconds. "
        "Then add a retry with backoff."
    )
    assert res.delayed_echoes_removed == 1
    assert res.total_echo_words_removed == 8


# ---------------------------------------------------------------------------
# 3. Clean sentence boundaries, casing smoothing, and spurious period repair
# ---------------------------------------------------------------------------


def test_stitch_clean_sentence_boundaries_and_protected_proper_nouns():
    # Complete sentence boundary: keep capital starter.
    r1 = CS.stitch_overlapping_chunks(["We shipped the fix today.", "Tomorrow we monitor alerts."])
    assert r1.text == "We shipped the fix today. Tomorrow we monitor alerts."
    assert not r1.events[0].casing_adjusted and not r1.events[0].punct_repaired

    # Mid-clause join with ordinary capitalized word: lowercase it.
    r2 = CS.stitch_overlapping_chunks(
        ["And the crew's just going to keep", "Going on everything else in the meantime."],
        expect_overlap=False,
    )
    assert r2.text == "And the crew's just going to keep going on everything else in the meantime."
    assert r2.events[0].casing_adjusted

    # Mid-clause join before protected proper nouns, 'I', acronyms, or inner-caps: NEVER lowercase.
    for tail in ("Hannah on Tuesday.", "I'm ready to ship.", "API endpoints.", "GitHub Actions."):
        r_prot = CS.stitch_overlapping_chunks(
            ["We need to check with", tail],
            expect_overlap=False,
            protected_terms=["Hannah"],
        )
        assert r_prot.text == f"We need to check with {tail}"
        assert not r_prot.events[0].casing_adjusted


def test_stitch_repairs_spurious_chunk_end_period_but_preserves_abbreviations():
    # Spurious chunk-end period before lowercase continuation (dict_0565 pattern).
    r1 = CS.stitch_overlapping_chunks(
        ["Finance wants every team to submit a draft budget.", "in the new template by December 5th."],
        expect_overlap=False,
    )
    assert r1.text == "Finance wants every team to submit a draft budget in the new template by December 5th."
    assert r1.events[0].punct_repaired

    # Abbreviation period MUST be preserved.
    r2 = CS.stitch_overlapping_chunks(
        ["The meeting ends at 6:30 p.m.", "and we can grab dinner after."],
        expect_overlap=False,
    )
    assert r2.text == "The meeting ends at 6:30 p.m. and we can grab dinner after."
    assert not r2.events[0].punct_repaired


# ---------------------------------------------------------------------------
# 4. Genuine repeated words vs boundary echoes (zero false positives)
# ---------------------------------------------------------------------------


def test_stitch_preserves_genuine_repeated_words():
    cases = [
        ("I know that", "that makes total sense.", "I know that that makes total sense."),
        ("She told me she had", "had enough already.", "She told me she had had enough already."),
        ("It was really", "really fast today.", "It was really really fast today."),
        ("We need it by Friday.", "Friday is the hard cutoff.", "We need it by Friday. Friday is the hard cutoff."),
        (
            "We should go now.",
            "Really, we should go now before the storm hits.",
            "We should go now. Really, we should go now before the storm hits.",
        ),
    ]
    for a, b, expected in cases:
        res = CS.stitch_overlapping_chunks([a, b], expect_overlap=True)
        assert res.text == expected, (a, b, res.text)
        assert res.total_echo_words_removed == 0


# ---------------------------------------------------------------------------
# 5. Cross-boundary self-correction detection, repair planning & splicing
# ---------------------------------------------------------------------------


def test_detect_boundary_correction_and_apology_distinction():
    # Real self-corrections straddling chunk boundaries.
    f1 = CS.detect_boundary_correction(
        "The cutoff for that rate is January 23rd. Sorry",
        "January 29th. I just double checked the contract.",
        boundary_index=0,
        seam_s=20.19,
        total_s=62.72,
    )
    assert f1 is not None
    assert f1.marker == "sorry" and f1.side == "prev_tail"
    assert f1.repair_start_s == 10.19 and f1.repair_end_s == 30.19

    f2 = CS.detect_boundary_correction(
        "We were at 18,600 against the plan of 15,000.",
        "Sorry, 16,000, and that's almost all the new design tool seats.",
        boundary_index=1,
        seam_s=39.6,
        total_s=90.25,
    )
    assert f2 is not None and f2.marker == "sorry" and f2.side == "next_head"

    for prev, nxt, exp_marker in (
        ("Set the rate limit to 10 requests a minute,", "make that 5 requests a minute.", "make that"),
        ("Book the big conference room this time.", "Actually no, book the training room.", "actually no"),
        ("Let's deploy on Thursday.", "Wait, let's push it to Friday instead.", "wait"),
    ):
        fl = CS.detect_boundary_correction(prev, nxt, seam_s=20.0, total_s=45.0)
        assert fl is not None and fl.marker == exp_marker, (prev, nxt, fl)

    # Literal apologies MUST NOT trigger self-correction repair windows.
    for prev, nxt in (
        ("I've started this email five times.", "I'm sorry about how things went at Mom's birthday dinner."),
        ("Thanks for waiting on the report.", "So sorry for the delay on my end."),
        ("I was really sorry to hear", "about the outage last night."),
    ):
        assert CS.detect_boundary_correction(prev, nxt, seam_s=20.0, total_s=45.0) is None


def test_plan_and_splice_repair_window():
    chunks = [
        CS.ChunkPlan(0, 0.0, 21.0, 0.0, 20.0, 0.0, 1.0, 320.0, 0.05),
        CS.ChunkPlan(1, 19.0, 42.0, 20.0, 42.0, 1.0, 0.0, 0.0, 0.0),
    ]
    c0 = "Room block at the Harborview Hotel is 110 rooms and the cutoff for that rate is January 23rd. Sorry"
    c1 = "January 29th. I just double checked the contract and we have 94 people registered."
    flags = CS.plan_repair_windows(chunks, [c0, c1], total_s=42.0, repair_window_s=20.0)
    assert len(flags) == 1
    assert flags[0].repair_start_s == 10.0 and flags[0].repair_end_s == 30.0

    # Simulated re-decode of the centered [10.0, 30.0] repair window resolves the self-correction cleanly.
    repaired = "110 rooms and the cutoff for that rate is January 29th. I just double checked the contract"
    spliced = CS.splice_repair_transcript(c0, c1, repaired)
    assert "January 23rd" not in spliced
    assert "Sorry" not in spliced
    assert spliced == (
        "Room block at the Harborview Hotel is 110 rooms and the cutoff for that rate is "
        "January 29th. I just double checked the contract and we have 94 people registered."
    )


# ---------------------------------------------------------------------------
# 6. Real VoiceArena frontier_ablation_raw.json dry replay
# ---------------------------------------------------------------------------

# Frozen real VoiceArena ablation excerpts (chunks_b / chunks_a) for deterministic offline replay.
_VOICEARENA_FROZEN_REPLAY = {
    "dict_0119_cursor": {
        "chunks_s": [19.89, 19.83, 19.87, 26.17],
        "chunks": [
            "Hi Mr. Gustavo, I'm writing about the lease renewal notice you left for unit 4B at 29 15th Lyndon Street. I wanted to",
            "talk about the new rent. Most of them are listed somewhere between 1700",
            "and 17, 50. Would you consider 17, 150 a month on a 12-month lease? And I'd be open to an 18",
            "month lease. And I'd be open to an 18. The notice says you need an answer by December 1st.",
        ],
        "expected_removed": "And I'd be open to an 18.",
        "gold_excerpt": (
            "Hi Mr. Gustavo, I'm writing about the lease renewal notice you left for unit 4B at 29 15th Lyndon Street. "
            "I wanted to talk about the new rent. Most of them are listed somewhere between 1700 and 17, 50. "
            "Would you consider 17, 150 a month on a 12-month lease? And I'd be open to an 18 month lease. "
            "The notice says you need an answer by December 1st."
        ),
    },
    "dict_0533_boundary_corr": {
        "chunks_s": [20.19, 21.63, 20.9],
        "chunks": [
            "Room block at the Harborview Hotel is 110 rooms at 169 a night and the cutoff for that rate is January 23rd. Sorry",
            "January 29th. I just double checked the contract. Keynote confirmed: Dana Whitlock is opening at 9 am.",
            "We still need someone to lead the breakout on the new pricing model.",
        ],
        "expect_corr_boundaries": [0],
    },
    "dict_0565_spurious_period_and_corr": {
        "chunks_s": [19.59, 20.01, 21.03, 19.55, 10.07],
        "chunks": [
            "Notes from the Q3 budget review with Finance Thursday, October 23rd.",
            "Software spend was over. We were at $18,600 against the plan of $15,000.",
            "Sorry, $16,000, and finance wants every team to submit a draft budget.",
            "in the new template by December 5th. And we meet",
            "Again with Hannah on November 12th at 2 pm to finalize.",
        ],
        "expect_corr_boundaries": [1],
    },
}


def test_voicearena_frozen_replay_echo_and_wer_reduction():
    # 1. dict_0119 delayed tail echo removal strictly reduces word edits & eliminates the 7-word echo.
    d119 = _VOICEARENA_FROZEN_REPLAY["dict_0119_cursor"]
    naive_text = " ".join(d119["chunks"])
    res = CS.stitch_overlapping_chunks(d119["chunks"], expect_overlap=False)
    assert res.delayed_echoes_removed == 1
    assert res.total_echo_words_removed == 7
    assert any(ev.removed_text == d119["expected_removed"] for ev in res.events)
    gold_w = _norm_words(d119["gold_excerpt"])
    naive_we = _edit_distance(gold_w, _norm_words(naive_text))
    stitch_we = _edit_distance(gold_w, _norm_words(res.text))
    assert stitch_we < naive_we, (naive_we, stitch_we)
    assert naive_we - stitch_we == 7

    # 2. dict_0533 & dict_0565 detect cross-boundary self-corrections and repair punctuation/casing.
    for key in ("dict_0533_boundary_corr", "dict_0565_spurious_period_and_corr"):
        rec = _VOICEARENA_FROZEN_REPLAY[key]
        t = 0.0
        plans = []
        for idx, dur in enumerate(rec["chunks_s"]):
            plans.append(CS.ChunkPlan(idx, t, t + dur, t, t + dur, 0.0, 0.0, 0.0, 0.0))
            t += dur
        r = CS.stitch_overlapping_chunks(rec["chunks"], chunks=plans, expect_overlap=False)
        assert [f.boundary_index for f in r.correction_flags] == rec["expect_corr_boundaries"]
    assert "draft budget in the new template" in r.text
    assert "And we meet again with Hannah" in r.text


def test_voicearena_full_raw_json_replay_if_present():
    """If frontier_ablation_raw.json is available locally, replay all 14 clips."""
    env_path = os.environ.get("PHONON_VOICEARENA_RAW_JSON", "")
    candidates = [
        *( [Path(env_path)] if env_path else [] ),
        Path("/data/phonon/eval_voicearena_v0/frontier_ablation_raw.json"),
    ]
    raw_path = next((p for p in candidates if p.is_file()), None)
    if raw_path is None:
        pytest.skip("frontier_ablation_raw.json not present on this host")

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    assert len(raw) >= 14
    d119_removed = 0
    flagged_ids: list[str] = []
    for cid, rec in sorted(raw.items()):
        t = 0.0
        plans = []
        for idx, dur in enumerate(rec["chunks_s"]):
            plans.append(CS.ChunkPlan(idx, t, t + dur, t, t + dur, 0.0, 0.0, 0.0, 0.0))
            t += dur
        res_a = CS.stitch_overlapping_chunks(rec["chunks_a"], chunks=plans, expect_overlap=False)
        res_b = CS.stitch_overlapping_chunks(rec["chunks_b"], chunks=plans, expect_overlap=False)
        assert res_a.text and res_b.text
        if cid == "dict_0119":
            assert res_b.delayed_echoes_removed == 1
            assert res_b.total_echo_words_removed == 7
            d119_removed = res_b.total_echo_words_removed
        if res_b.correction_flags:
            flagged_ids.append(cid)
    assert d119_removed == 7
    assert "dict_0533" in flagged_ids and "dict_0565" in flagged_ids
    assert "dict_0536" not in flagged_ids  # literal apology must not false-flag
