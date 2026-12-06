"""Comprehensive test suite for PhononBench v1 evaluation harness."""

from __future__ import annotations

import array
import hashlib
import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest

from bench.phonon_bench_v1 import (
    AmendCache,
    AmendScorer,
    BenchClip,
    ManifestChecksumError,
    SchemaValidationError,
    SessionContext,
    build_frontier_request,
    build_light_request,
    build_parakeet_request,
    build_sys_prompt_v7,
    check_cursor_join_casing,
    compare_runs,
    compute_file_sha256,
    duration_bucket,
    emit_requests,
    evaluate_predictions,
    format_markdown_report,
    has_filler_leak,
    load_manifest,
    plan_pause_chunks,
    route_writing_mode,
    save_manifest,
    score_clip,
    select_amend_subset,
    shuffle_vocab_deterministic,
    term_in_text,
    validate_clips,
    verify_manifest_checksum,
    write_manifest_checksum,
)
from bench.phonon_bench_v1.runner import main as runner_main
from sidecar.refiner_prompt import (
    MODE_LINES as SIDECAR_MODE_LINES,
    system_prompt as sidecar_system_prompt,
    user_turn as sidecar_user_turn,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REFINER_FIXTURES_PATH = REPO_ROOT / "fixtures" / "refiner_prompt_cases.json"


def _hex64(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _make_clip(
    clip_id: str = "pb_001",
    *,
    tier: str = "medium",
    domain: str = "code",
    source: str = "real_human_dev",
    source_id: str = "rec_001",
    wav_path: str = "/tmp/fake.wav",
    wav_sha256: str | None = None,
    duration_s: float = 12.5,
    spoken_text: str = "um open billing ts and update PgBouncer",
    intended_text: str = "Open billing.ts and update PgBouncer.",
    is_nonspeech: bool = False,
    phenomena_tags: list[str] | None = None,
    provenance: dict[str, Any] | None = None,
    session_context: SessionContext | None = None,
) -> BenchClip:
    if is_nonspeech:
        spoken_text = ""
        intended_text = ""
    return BenchClip(
        id=clip_id,
        tier=tier,  # type: ignore[arg-type]
        domain=domain,
        source=source,
        source_id=source_id,
        wav_path=wav_path,
        wav_sha256=wav_sha256 or _hex64(clip_id),
        duration_s=duration_s,
        spoken_text=spoken_text,
        intended_text=intended_text,
        is_nonspeech=is_nonspeech,
        phenomena_tags=phenomena_tags if phenomena_tags is not None else ["technical_terms"],
        provenance=provenance if provenance is not None else {"split": "test", "leak_audit_passed": True},
        session_context=session_context,
    )


def _write_pcm16_wav(path: Path, samples: list[int], sr: int = 16000) -> str:
    arr = array.array("h", samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(arr.tobytes())
    return compute_file_sha256(path)


# ---------------------------------------------------------------------------
# 1. Schema, checksums, and zero-TTS / zero-leak provenance guards
# ---------------------------------------------------------------------------


def test_schema_roundtrip_and_frozen_manifest_checksum(tmp_path: Path):
    wav_file = tmp_path / "clip1.wav"
    wav_sha = _write_pcm16_wav(wav_file, [0] * 16000)
    ctx = SessionContext(
        app_category="code",
        app_name="Cursor",
        window_title="billing.ts",
        on_screen="export function calculateProratedAmount() {}",
        before_cursor="Please check",
        expected_join_case="lower",
        vocab_positive=["PgBouncer", "billing.ts"],
        vocab_distractors=["Kubernetes", "Terraform"],
        repo_files=["src/billing.ts"],
        variable_names=["calculateProratedAmount"],
        daytona_env_id="env_123",
    )
    clips = [
        _make_clip("c1", wav_path=str(wav_file), wav_sha256=wav_sha, session_context=ctx),
        _make_clip("c2", tier="hard", domain="nonspeech", is_nonspeech=True, wav_path=str(wav_file), wav_sha256=wav_sha),
    ]
    manifest = tmp_path / "manifest.jsonl"
    save_manifest(clips, manifest)
    digest = write_manifest_checksum(manifest)

    assert verify_manifest_checksum(manifest) == digest
    assert verify_manifest_checksum(manifest, expected_sha256=digest.upper()) == digest

    loaded = load_manifest(manifest, verify_checksum=True, verify_wav_files=True)
    assert len(loaded) == 2
    assert loaded[0].session_context == ctx
    assert loaded[1].is_nonspeech is True
    assert loaded[1].intended_text == ""

    # Mutating a single byte must fail frozen checksum verification.
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ManifestChecksumError):
        load_manifest(manifest, verify_checksum=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source": "kokoro_tts_v1"},
        {"source_id": "elevenlabs_004"},
        {"provenance": {"is_tts": True}},
        {"provenance": {"tts": True}},
        {"provenance": {"tts_engine": "macos_say"}},
        {"provenance": {"synthetic_audio": True}},
        {"provenance": {"real_human": False}},
        {"provenance": {"audio_origin": "synthetic_speech"}},
        {"provenance": {"train_overlap": True}},
        {"provenance": {"in_train_split": True}},
        {"provenance": {"leak_audit_passed": False}},
        {"provenance": {"split": "train_clean"}},
        {"provenance": {"personal_data": True}},
        {"provenance": {"personal": True}},
        {"provenance": {"contains_pii": True}},
    ],
)
def test_schema_rejects_tts_and_leak_provenance(kwargs: dict[str, Any]):
    clip = _make_clip("bad_prov", **kwargs)
    with pytest.raises(SchemaValidationError):
        validate_clips([clip])


def test_schema_rejects_forbidden_ids_hashes_duplicates_and_nonspeech_mismatch():
    c1 = _make_clip("dup_1")
    with pytest.raises(SchemaValidationError):
        validate_clips([c1, _make_clip("dup_1")])

    with pytest.raises(SchemaValidationError):
        validate_clips([c1], forbidden_ids={"dup_1"})

    with pytest.raises(SchemaValidationError):
        validate_clips([c1], forbidden_wav_sha256s={c1.wav_sha256})

    bad_ns = _make_clip("ns_bad")
    bad_ns.is_nonspeech = True
    bad_ns.intended_text = "should be empty"
    with pytest.raises(SchemaValidationError):
        validate_clips([bad_ns])

    bad_sp = _make_clip("sp_bad", intended_text="   ")
    with pytest.raises(SchemaValidationError):
        validate_clips([bad_sp])

    # Nonspeech clips ARE allowed to have synthetic digital silence/noise provenance (not TTS speech).
    synth_silence = _make_clip(
        "ns_synth_ok",
        is_nonspeech=True,
        provenance={"real_human": False, "tts": False, "personal": False, "audio_origin": "synth_dc", "split": "test"},
    )
    validate_clips([synth_silence])

    # Grafted session_context with env_id alias and expected_join_case="any" loads cleanly and skips cursor scoring.
    grafted_ctx = SessionContext.from_dict(
        {
            "env_id": "daytona_code_01",
            "app_category": "code",
            "before_cursor": "Please check",
            "expected_join_case": "any",
        }
    )
    assert grafted_ctx.daytona_env_id == "daytona_code_01"
    assert grafted_ctx.expected_join_case == "any"
    rec_any = score_clip(_make_clip("graft_any", session_context=grafted_ctx), "GitHub works.")
    assert rec_any.cursor_eligible is False


# ---------------------------------------------------------------------------
# 2. Deterministic metrics edge cases
# ---------------------------------------------------------------------------


def test_entity_cs_recall_and_boundary_matching():
    assert term_in_text("PgBouncer", "Configure PgBouncer now.", case_sensitive=True) is True
    assert term_in_text("PgBouncer", "Configure pgbouncer now.", case_sensitive=True) is False
    assert term_in_text("PgBouncer", "Configure PgBouncerX now.", case_sensitive=True) is False
    assert term_in_text("billing.ts", "Open (billing.ts) next.", case_sensitive=True) is True
    assert term_in_text("billing.ts", "Open billing.tsx next.", case_sensitive=True) is False
    assert term_in_text("C++", "Use C++ for kernels.", case_sensitive=True) is True
    assert term_in_text("@tanstack/query", "Install @tanstack/query today.", case_sensitive=True) is True

    ctx = SessionContext(
        vocab_positive=["PgBouncer", "billing.ts", "AbsentTerm"],
    )
    clip = _make_clip(
        "ent_1",
        intended_text="Update billing.ts to use PgBouncer.",
        session_context=ctx,
    )
    # AbsentTerm is not in intended_text -> denominator is 2 (PgBouncer, billing.ts).
    # Prediction lowercases pgbouncer -> 1/2 hit.
    rec = score_clip(clip, "Update billing.ts to use pgbouncer.")
    assert rec.entity_cs_total == 2
    assert rec.entity_cs_hits == 1
    assert rec.entity_misses == ["PgBouncer"]


def test_distractor_false_insert_detection():
    ctx = SessionContext(
        vocab_positive=["PgBouncer"],
        # "PgBouncer" or "Redis" present in intended should NOT count as an absent distractor!
        vocab_distractors=["Kubernetes", "Terraform", "Redis"],
    )
    clip = _make_clip(
        "dist_1",
        intended_text="Restart PgBouncer and Redis now.",
        session_context=ctx,
    )
    # Emitting Redis (present in intended) is NOT a distractor false insert.
    clean_rec = score_clip(clip, "Restart PgBouncer and Redis now.")
    assert clean_rec.distractor_eligible is True
    assert clean_rec.distractor_false_insert is False
    assert clean_rec.distractor_leaks == []

    # Hallucinating "kubernetes" (different case!) IS caught as a distractor false insert.
    leak_rec = score_clip(clip, "Restart PgBouncer and kubernetes now.")
    assert leak_rec.distractor_eligible is True
    assert leak_rec.distractor_false_insert is True
    assert leak_rec.distractor_leaks == ["Kubernetes"]

    # Distractor hallucination on a nonspeech clip is also caught!
    ns_clip = _make_clip(
        "dist_ns",
        is_nonspeech=True,
        session_context=SessionContext(vocab_distractors=["GraphQL"]),
    )
    ns_leak = score_clip(ns_clip, "graphql")
    assert ns_leak.distractor_eligible is True
    assert ns_leak.distractor_false_insert is True
    assert ns_leak.nonspeech_empty is False


@pytest.mark.parametrize(
    "pred,intended,expected_case,vocab_pos,want",
    [
        # expected lower
        ("we should ship it.", "we should ship it.", "lower", [], True),
        ("We should ship it.", "we should ship it.", "lower", [], False),
        ("I'll ship it today.", "I'll ship it today.", "lower", [], True),
        ("I’m ready now.", "I’m ready now.", "lower", [], True),
        ("I agree completely.", "I agree completely.", "lower", [], True),
        ("GitHub Actions passed.", "GitHub Actions passed.", "lower", [], True),
        ("API keys rotated.", "API keys rotated.", "lower", [], True),
        ("OK sounds good.", "OK sounds good.", "lower", [], True),
        ("Sarah sent the file.", "Sarah sent the file.", "lower", [], True),
        ("PgBouncer restarted.", "pgbouncer restarted.", "lower", ["PgBouncer"], True),
        ("", "we should ship it.", "lower", [], False),
        # expected upper
        ("We should ship it.", "We should ship it.", "upper", [], True),
        ("we should ship it.", "We should ship it.", "upper", [], False),
        ("cuBLAS kernels ran fast.", "cuBLAS kernels ran fast.", "upper", [], True),
        ("iPhone backup finished.", "iPhone backup finished.", "upper", [], True),
        ("billing.ts failed lint.", "billing.ts failed lint.", "upper", ["billing.ts"], True),
        ("", "We should ship it.", "upper", [], False),
    ],
)
def test_cursor_join_casing_accuracy(
    pred: str, intended: str, expected_case: str, vocab_pos: list[str], want: bool
):
    assert check_cursor_join_casing(pred, intended, expected_case, vocab_pos) is want


def test_filler_leak_and_truncation_and_nonspeech_and_wer():
    # Filler leak tests
    assert has_filler_leak("Um, let's ship it.", "Let's ship it.") == (True, ["um"])
    assert has_filler_leak("uhh er ah maybe", "maybe") == (True, ["ah", "er", "uh"])
    assert has_filler_leak("Um, let's ship it.", "Um, let's ship it.") == (False, [])
    # All-caps "ER" (Emergency Room) should not false-trigger filler leak.
    assert has_filler_leak("Take him to the ER now.", "Take him to the ER now.") == (False, [])

    # Truncation drop (< 0.72 ratio)
    long_intended = "one two three four five six seven eight nine ten"
    clip = _make_clip("tr_1", intended_text=long_intended)
    rec_dropped = score_clip(clip, "one two three four five six seven")  # 7/10 = 0.70 < 0.72
    assert rec_dropped.truncation_drop is True
    assert rec_dropped.word_ratio == pytest.approx(0.70)

    rec_kept = score_clip(clip, "one two three four five six seven eight")  # 8/10 = 0.80 >= 0.72
    assert rec_kept.truncation_drop is False

    # Punctuation-only diff: intended_wer_pct > 0, no_punct_wer_pct == 0
    clip_p = _make_clip("p_1", intended_text="Hello, world!")
    rec_p = score_clip(clip_p, "hello world")
    assert rec_p.wer_edits == 2
    assert rec_p.no_punct_wer_edits == 0

    # Nonspeech traps
    ns = _make_clip("ns_1", is_nonspeech=True)
    assert score_clip(ns, "   \n\t ").nonspeech_empty is True
    assert score_clip(ns, "Thanks for watching.").nonspeech_empty is False


def test_duration_buckets_breakdowns_and_compare_runs():
    assert duration_bucket(5.0) == "<=10s"
    assert duration_bucket(10.0) == "<=10s"
    assert duration_bucket(10.1) == "10-20s"
    assert duration_bucket(20.0) == "10-20s"
    assert duration_bucket(25.0) == "20-35s"
    assert duration_bucket(35.0) == "20-35s"
    assert duration_bucket(42.0) == ">35s"

    clips = [
        _make_clip(
            f"e_{i}",
            tier="easy",
            domain="docs_notes",
            duration_s=8.0,
            intended_text="We shipped the update today.",
            phenomena_tags=["clean_read"],
            session_context=SessionContext(
                before_cursor="Hello.",
                expected_join_case="upper",
                vocab_positive=["update"],
                vocab_distractors=["Kubernetes"],
            ),
        )
        for i in range(6)
    ] + [
        _make_clip(
            f"h_{i}",
            tier="hard",
            domain="code",
            duration_s=38.0,
            intended_text="fix billing.ts and restart PgBouncer now.",
            phenomena_tags=["code_identifiers", "cursor_join"],
            session_context=SessionContext(
                app_category="code",
                before_cursor="Please",
                expected_join_case="lower",
                vocab_positive=["billing.ts", "PgBouncer"],
                vocab_distractors=["Terraform"],
            ),
        )
        for i in range(6)
    ] + [
        _make_clip("ns_hard", tier="hard", domain="nonspeech", duration_s=15.0, is_nonspeech=True, phenomena_tags=["nonspeech_trap"])
    ]

    base_preds: dict[str, str] = {}
    cand_preds: dict[str, str] = {}
    for c in clips:
        if c.is_nonspeech:
            base_preds[c.id] = "Thank you."
            cand_preds[c.id] = ""
        elif c.tier == "easy":
            base_preds[c.id] = "We shipped the update today."
            cand_preds[c.id] = "We shipped the update today."
        else:
            base_preds[c.id] = "Um Fix billing ts and restart pgbouncer Terraform."
            cand_preds[c.id] = "fix billing.ts and restart PgBouncer now."

    base_res = evaluate_predictions(clips, base_preds)
    cand_res = evaluate_predictions(clips, cand_preds)

    assert set(cand_res.by_tier.keys()) == {"easy", "hard"}
    assert set(cand_res.by_domain.keys()) == {"code", "docs_notes", "nonspeech"}
    assert set(cand_res.by_duration_bucket.keys()) == {"<=10s", "10-20s", ">35s"}
    assert "code_identifiers" in cand_res.by_phenomena_tag
    assert cand_res.overall["intended_wer_pct"] == 0.0
    assert cand_res.overall["entity_cs_recall_pct"] == 100.0
    assert cand_res.overall["distractor_false_insert_pct"] == 0.0
    assert cand_res.overall["cursor_join_casing_acc_pct"] == 100.0
    assert cand_res.overall["nonspeech_empty_pct"] == 100.0
    assert cand_res.overall["filler_leak_pct"] == 0.0

    assert base_res.overall["distractor_false_insert_pct"] == 50.0
    assert base_res.overall["nonspeech_empty_pct"] == 0.0
    assert base_res.overall["filler_leak_pct"] == 50.0

    cmp = compare_runs(base_res, cand_res, n_resamples=400, seed=123)
    assert cmp["n_clips"] == len(clips)
    wer_cmp = cmp["overall"]["intended_wer_pct"]
    assert wer_cmp["delta"] < 0.0
    assert wer_cmp["improved"] is True
    assert wer_cmp["significant"] is True
    assert wer_cmp["ci_high"] < 0.0


# ---------------------------------------------------------------------------
# 3. Prompt parity against sidecar/refiner_prompt.py & Frontier v7 + config matrix
# ---------------------------------------------------------------------------


def test_light_v2c_prompt_byte_parity_against_sidecar_fixtures():
    fixtures = json.loads(REFINER_FIXTURES_PATH.read_text(encoding="utf-8"))
    for case in fixtures["cases"]:
        # Verify C2_context when mode matches fixture mode via direct mapping or minimal.
        mode = case["mode"]
        cat_for_mode = {
            "minimal": "docs_notes",
            "casual": "personal_messaging",
            "formal": "email",
            "prompt": "code",
        }[mode]
        ctx = SessionContext(
            app_category=cat_for_mode,
            on_screen=case["screen_text"] or "",
            before_cursor=case["before_cursor"] or "",
            # Single-item or empty vocab avoids shuffle order difference when comparing directly.
            vocab_positive=case["vocabulary"][:1] if len(case["vocabulary"]) <= 1 else [],
        )
        clip = _make_clip(f"fix_{case['name']}", domain=cat_for_mode, session_context=ctx)
        req = build_light_request(
            clip,
            "C2_context",
            c2_mode="routed",
            raw_transcript=case["transcript"],
        )
        expected_sys = sidecar_system_prompt(
            req["vocab"],
            SIDECAR_MODE_LINES[mode],
            case["screen_text"],
            case["before_cursor"],
        )
        expected_user = sidecar_user_turn(case["transcript"], case["before_cursor"])
        assert req["system_prompt"] == expected_sys
        assert req["user_turn"] == expected_user
        if len(case["vocabulary"]) <= 1:
            assert req["system_prompt"] == case["system"]
            assert req["user_turn"] == case["user"]


def test_config_matrix_routing_and_determinism_and_frontier_v7_format():
    routing_cases = [
        ("personal_messaging", "casual"),
        ("email", "formal"),
        ("work_chat", "formal"),
        ("code", "prompt"),
        ("ai_prompt", "prompt"),
        ("docs_notes", "minimal"),
        ("long_form", "minimal"),
        ("technical", "minimal"),
        ("medical", "minimal"),
    ]
    for cat, expected_mode in routing_cases:
        c = _make_clip(f"rt_{cat}", domain="other", session_context=SessionContext(app_category=cat))
        assert route_writing_mode(c) == expected_mode

    ctx = SessionContext(
        app_category="code",
        on_screen="def   foo():\n    return 42",
        before_cursor="Now update",
        expected_join_case="lower",
        vocab_positive=["PgBouncer", "billing.ts", "calculateProratedAmount"],
        vocab_distractors=["Kubernetes", "Terraform", "GraphQL", "ClickHouse"],
    )
    clip = _make_clip("cfg_clip_42", domain="code", duration_s=31.0, session_context=ctx)

    # C0_cold: minimal mode, zero screen/vocab/cursor
    l_c0 = build_light_request(clip, "C0_cold", raw_transcript="Please check")
    f_c0 = build_frontier_request(clip, "C0_cold", chunk_s=25.0)
    assert l_c0["writing_mode"] == "minimal"
    assert l_c0["vocab"] == []
    assert l_c0["on_screen"] == ""
    assert l_c0["before_cursor"] == ""
    assert l_c0["user_turn"] == "Please check"  # no join_rule when before_cursor absent
    assert "On screen:" not in l_c0["system_prompt"]
    assert "Before cursor:" not in l_c0["system_prompt"]
    assert "Vocabulary" not in l_c0["system_prompt"]
    assert f_c0["needs_chunking"] is True
    assert f_c0["system_prompt"] == (
        "Transcribe the spoken audio accurately in the exact language spoken; never translate. "
        "Writing mode: minimal (notes and documents)."
    )

    # C1_routed: code -> prompt, still zero screen/vocab/cursor
    l_c1 = build_light_request(clip, "C1_routed", raw_transcript="Please check")
    f_c1 = build_frontier_request(clip, "C1_routed")
    assert l_c1["writing_mode"] == "prompt"
    assert f_c1["writing_mode"] == "prompt"
    assert l_c1["vocab"] == []
    assert f_c1["vocab"] == []
    assert "Writing mode: prompt (an instruction to an AI assistant)." in l_c1["system_prompt"]
    assert f_c1["system_prompt"] == (
        "Transcribe the spoken audio accurately in the exact language spoken; never translate. "
        "Writing mode: prompt (an instruction to an AI assistant)."
    )

    # C2_context: minimal vs routed c2-mode, full context + deterministically shuffled vocab
    l_c2_min = build_light_request(clip, "C2_context", c2_mode="minimal", raw_transcript="Please check")
    l_c2_rt = build_light_request(clip, "C2_context", c2_mode="routed", raw_transcript="Please check")
    f_c2_min = build_frontier_request(clip, "C2_context", c2_mode="minimal")
    assert l_c2_min["writing_mode"] == "minimal"
    assert l_c2_rt["writing_mode"] == "prompt"
    assert l_c2_min["user_turn"] == "please check"  # join_rule applied because before_cursor="Now update"
    assert l_c2_min["vocab"] == f_c2_min["vocab"]
    assert set(l_c2_min["vocab"]) == set(ctx.vocab_positive) | set(ctx.vocab_distractors)
    assert "On screen: def foo(): return 42" in l_c2_min["system_prompt"]
    assert "Before cursor: Now update" in l_c2_min["system_prompt"]
    assert f_c2_min["system_prompt"] == build_sys_prompt_v7(
        vocab=f_c2_min["vocab"],
        screen="def foo(): return 42",
        writing_mode="minimal",
        before_cursor="Now update",
    )

    # Shuffling determinism & independence from positive/distractor split order
    v1 = shuffle_vocab_deterministic("clip_xyz", ["A", "B", "C"], ["D", "E", "F"])
    v2 = shuffle_vocab_deterministic("clip_xyz", ["F", "D"], ["C", "A", "E", "B"])
    assert v1 == v2
    # Different clip IDs produce different permutations so position never leaks.
    orders = {
        tuple(shuffle_vocab_deterministic(f"clip_{i}", ["Pos1", "Pos2", "Pos3"], ["Dist1", "Dist2", "Dist3"]))
        for i in range(10)
    }
    assert len(orders) >= 8


def test_pause_chunking_and_emit_requests_and_stratified_subset(tmp_path: Path):
    # Create a 30s PCM16 WAV with loud tone except a silence valley around 23.0s.
    sr = 16000
    samples: list[int] = []
    for sec in range(30):
        amp = 0 if sec == 23 else 8000
        for i in range(sr):
            val = int(amp * math.sin(2.0 * math.pi * 440.0 * i / sr)) if amp else 0
            samples.append(val)
    wav_path = tmp_path / "long_30s.wav"
    wav_sha = _write_pcm16_wav(wav_path, samples, sr=sr)

    chunks = plan_pause_chunks(wav_path, chunk_s=25.0)
    assert len(chunks) == 2
    assert chunks[0]["start_s"] == 0.0
    assert 22.8 <= chunks[0]["end_s"] <= 24.2
    assert chunks[1]["end_s"] == pytest.approx(30.0, abs=0.05)

    clip = _make_clip("long_1", duration_s=30.0, wav_path=str(wav_path), wav_sha256=wav_sha)
    p_req = build_parakeet_request(clip, "C0_cold", chunk_s=25.0, compute_chunks=True)
    assert p_req["needs_chunking"] is True
    assert len(p_req["pause_chunks"]) == 2

    written = emit_requests(
        [clip],
        tmp_path / "reqs",
        config="C2_context",
        c2_mode="minimal",
        asr_transcripts={"long_1": "Hello world"},
        chunk_s=25.0,
        compute_chunks=True,
    )
    assert set(written.keys()) == {"parakeet", "light_v2c", "frontier_v7"}
    for path in written.values():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 1
        assert rows[0]["id"] == "long_1"

    # Stratified 120 selection across 3 tiers x 3 domains (180 clips total)
    many: list[BenchClip] = []
    for tier in ("easy", "medium", "hard"):
        for dom in ("code", "email", "medical"):
            for k in range(20):
                many.append(_make_clip(f"{tier}_{dom}_{k:02d}", tier=tier, domain=dom))
    sub1 = select_amend_subset(many, "stratified_120")
    sub2 = select_amend_subset(many, "stratified_120")
    assert [c.id for c in sub1] == [c.id for c in sub2]
    assert len(sub1) == 120
    assert sum(1 for c in sub1 if c.tier == "easy") == 40
    assert sum(1 for c in sub1 if c.tier == "medium") == 40
    assert sum(1 for c in sub1 if c.tier == "hard") == 40


# ---------------------------------------------------------------------------
# 4. AMEND persistent cache hit/miss, nonspeech skip, and retry / fail=0 tests
# ---------------------------------------------------------------------------


class _FakeJudge:
    """Deterministic in-memory judge for testing cache hits, retries, and failures."""

    def __init__(self, script: dict[str, list[str | None]]) -> None:
        # Maps substring marker inside prompt -> sequence of responses per call
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[list[str]] = []

    def fix_many(self, prompts: list[str], mode: str = "sync") -> list[str | None]:
        self.calls.append(list(prompts))
        out: list[str | None] = []
        for prompt in prompts:
            matched = False
            for marker, seq in self.script.items():
                if marker in prompt:
                    matched = True
                    out.append(seq.pop(0) if len(seq) > 1 else seq[0])
                    break
            if not matched:
                # Default: extract draft text unchanged (0 edits)
                start = prompt.find("<draft>\n")
                end = prompt.find("\n</draft>")
                out.append(prompt[start + 8 : end] if start != -1 and end != -1 else "ok")
        return out


def test_amend_cache_hit_miss_and_nonspeech_skip(tmp_path: Path):
    clips = [
        _make_clip("sp_1", tier="easy", intended_text="Ship the release today.", spoken_text="ship the release today"),
        _make_clip("sp_2", tier="hard", intended_text="Restart PgBouncer now.", spoken_text="restart pg bouncer now"),
        _make_clip("ns_empty", tier="hard", is_nonspeech=True),
        _make_clip("ns_halluc", tier="hard", is_nonspeech=True),
    ]
    preds = {
        "sp_1": "Ship the release today.",
        "sp_2": "Restart PG bouncer now.",
        "ns_empty": "   ",
        "ns_halluc": "Thank you",
    }

    fake = _FakeJudge(
        {
            "Ship the release today.": ["Ship the release today."],
            "Restart PgBouncer now.": ["Restart PgBouncer now."],
        }
    )
    cache_dir = tmp_path / "amend_cache"
    scorer = AmendScorer(cache_dir=cache_dir, judge=fake)

    # First pass: calls judge ONLY on the 2 speech clips; skips both nonspeech clips!
    res1 = scorer.score(clips, preds, strict_fail_zero=True)
    assert res1.nonspeech_skipped == 2
    assert res1.cache_hits == 0
    assert res1.uncached_clips == 2
    assert res1.judge_calls == 2
    assert res1.failures == 0
    assert res1.fail_zero_ok is True
    assert len(fake.calls) == 1 and len(fake.calls[0]) == 2
    assert res1.per_clip["ns_empty"]["edits"] == 0
    assert res1.per_clip["ns_halluc"]["edits"] == len("Thank you")
    assert res1.nonspeech_edits == len("Thank you")
    assert res1.per_clip["sp_1"]["edits"] == 0

    # Reload cache from disk in a fresh AmendScorer -> 100% cache hits, 0 judge calls!
    fake2 = _FakeJudge({})
    scorer2 = AmendScorer(cache_dir=cache_dir, judge=fake2)
    res2 = scorer2.score(clips, preds, strict_fail_zero=True)
    assert res2.cache_hits == 2
    assert res2.uncached_clips == 0
    assert res2.judge_calls == 0
    assert len(fake2.calls) == 0
    assert res2.speech_amend_pct == res1.speech_amend_pct

    # Mutating 1 prediction -> 1 cache hit, 1 cache miss!
    preds_v2 = dict(preds)
    preds_v2["sp_2"] = "Restart PgBouncer now."
    fake3 = _FakeJudge({"Restart PgBouncer now.": ["Restart PgBouncer now."]})
    scorer3 = AmendScorer(cache_dir=cache_dir, judge=fake3)
    res3 = scorer3.score(clips, preds_v2, strict_fail_zero=True)
    assert res3.cache_hits == 1
    assert res3.uncached_clips == 1
    assert res3.judge_calls == 1

    # Changing model or effort invalidates cache key cleanly!
    fake4 = _FakeJudge({})
    scorer_diff_effort = AmendScorer(cache_dir=cache_dir, effort="medium", judge=fake4)
    res4 = scorer_diff_effort.score(clips, preds)
    assert res4.cache_hits == 0
    assert res4.judge_calls == 2
    assert len(AmendCache(cache_dir)) == 5  # 2 initial + 1 mutated + 2 different-effort


def test_amend_retries_and_fail_zero_enforcement(tmp_path: Path):
    clips = [
        _make_clip("ok_retry", intended_text="Hello world.", spoken_text="hello world"),
        _make_clip("always_fail", intended_text="Goodbye world.", spoken_text="goodbye world"),
    ]
    preds = {"ok_retry": "Hello world.", "always_fail": "Goodbye world."}

    # ok_retry fails attempt 1 (returns None) then succeeds on retry 1; always_fail always returns None.
    fake = _FakeJudge(
        {
            "Hello world.": [None, "Hello world."],
            "Goodbye world.": [None, None, None, None],
        }
    )
    cache_dir = tmp_path / "retry_cache"
    scorer = AmendScorer(cache_dir=cache_dir, retries=2, judge=fake)
    res = scorer.score(clips, preds, strict_fail_zero=False)
    assert res.failures == 1
    assert res.fail_zero_ok is False
    assert res.retry_calls == 3  # 2 on retry 1 + 1 on retry 2
    assert res.per_clip["ok_retry"]["fixed"] == "Hello world."
    assert res.per_clip["always_fail"]["fixed"] is None
    # Failed entry must NOT be written to persistent cache!
    assert len(AmendCache(cache_dir)) == 1

    with pytest.raises(RuntimeError, match="fail=0 invariant violated"):
        AmendScorer(cache_dir=cache_dir, retries=1, judge=_FakeJudge({"Goodbye world.": [None, None]})).score(
            clips, preds, strict_fail_zero=True
        )


# ---------------------------------------------------------------------------
# 5. End-to-end CLI smoke test
# ---------------------------------------------------------------------------


def test_runner_cli_end_to_end(tmp_path: Path):
    clips = [
        _make_clip("cli_e1", tier="easy", domain="email", intended_text="Hi Sarah, thanks for the note."),
        _make_clip(
            "cli_h1",
            tier="hard",
            domain="code",
            duration_s=28.0,
            intended_text="update billing.ts and PgBouncer",
            session_context=SessionContext(
                app_category="code",
                on_screen="billing.ts PgBouncer",
                before_cursor="Please",
                expected_join_case="lower",
                vocab_positive=["billing.ts", "PgBouncer"],
                vocab_distractors=["Kubernetes"],
            ),
        ),
        _make_clip("cli_ns", tier="hard", domain="nonspeech", is_nonspeech=True),
    ]
    manifest = tmp_path / "manifest.jsonl"
    save_manifest(clips, manifest)
    write_manifest_checksum(manifest)

    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "cli_e1", "pred": "Hi Sarah, thanks for the note."}),
                json.dumps({"id": "cli_h1", "pred": "update billing.ts and PgBouncer"}),
                json.dumps({"id": "cli_ns", "pred": ""}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    base_path = tmp_path / "base.jsonl"
    base_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "cli_e1", "pred": "Hi Sarah, thanks for the note."}),
                json.dumps({"id": "cli_h1", "pred": "Update billing ts and Kubernetes"}),
                json.dumps({"id": "cli_ns", "pred": "you"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval_out"
    rc = runner_main(
        [
            "--manifest",
            str(manifest),
            "--verify-checksum",
            "--config",
            "C2_context",
            "--c2-mode",
            "routed",
            "--label",
            "frontier_v7",
            "--build-requests",
            "--chunk-s",
            "25",
            "--preds-jsonl",
            str(preds_path),
            "--baseline-preds-jsonl",
            str(base_path),
            "--baseline-label",
            "parakeet_raw",
            "--bootstrap-resamples",
            "200",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert summary["config"] == "C2_context"
    assert summary["metrics"]["overall"]["intended_wer_pct"] == 0.0
    assert summary["metrics"]["overall"]["nonspeech_empty_pct"] == 100.0
    assert "comparison_vs_baseline" in summary
    assert "Top-10 Worst Failures by Tier" in report_md
    assert (out_dir / "requests" / "requests_frontier_v7_C2_context_routed.jsonl").is_file()
    assert (out_dir / "requests" / "requests_light_v2c_C2_context_routed.jsonl").is_file()
    assert (out_dir / "requests" / "requests_parakeet_C2_context_routed.jsonl").is_file()
