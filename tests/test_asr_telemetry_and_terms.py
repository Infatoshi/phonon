"""Comprehensive unit tests for Lane C deliverables:
1. Metal Parakeet v2 per-token confidence, top-2 margin, runner-up ID, pause gaps & telemetry plumbing
2. Spoken-form code/tech expansion (`C++`, dotfiles, CamelCase/snake_case, short 3-4 char tech terms)
3. Close-margin acoustic runner-up forwarding (`asr_alternatives`) & common-word anti-snap guard
4. `asr_uncertainty` real telemetry ingestion, phrase-level anti-snap guard, & fused phonetic melds
5. Swap-stall timeout hardening & key-down prewarm (`0xFFFFFFFC`)
"""

from __future__ import annotations

import stat
import sys
import types

import numpy as np
import pytest

from sidecar import asr_server, asr_terms, pa_client, stream_asr
from sidecar import asr_uncertainty as au


def _rich_vocab():
    v = ["<unk>", "▁"] + list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,'-"
    )
    return v + [f"<pad{i}>" for i in range(1024 - len(v))]


def _rich_model():
    return types.SimpleNamespace(
        vocabulary=_rich_vocab(),
        durations=[0, 1, 2, 3, 4],
        time_ratio=0.08,
        preprocessor_config=pa_client._PreprocessConfig(sample_rate=16000),
    )


# ---------------------------------------------------------------------------
# 1. Protocol v2 telemetry, word grouping, pause gaps, and end-to-end plumbing
# ---------------------------------------------------------------------------

FAKE_V2_PA = """#!{python}
import os, struct, sys, time
mode = sys.argv[1]
log = open(mode + ".log", "a")
inp, out = sys.stdin.buffer, sys.stdout.buffer
while True:
    h = inp.read(4)
    if len(h) < 4:
        break
    (n,) = struct.unpack("<I", h)
    if n == 0:
        break
    log.write(f"op={{n:#x}}\\n"); log.flush()
    if n == 0xFFFFFFFD:  # trim
        out.write(struct.pack("<I", 0)); out.flush()
        continue
    if n == 0xFFFFFFFC:  # prewarm
        if mode.endswith("prewarm_hang"):
            time.sleep(10)
        out.write(struct.pack("<I", 0)); out.flush()
        continue
    if n == 0xFFFFFFFE:  # rescore
        (nj,) = struct.unpack("<I", inp.read(4))
        res = []
        for _ in range(nj):
            inp.read(8)
            for _ in range(3):
                (m,) = struct.unpack("<I", inp.read(4))
                inp.read(4 * m)
            if mode.endswith("near_miss"):
                # cand + boost (say 2 pieces * 2.5 = 5.0) - heard = -1.2 (within [-3.0, 0.0))
                res += [-1.0, -7.2]
            elif mode.endswith("borderline"):
                # cand + boost - heard = +0.5 (within [0.0, 1.5])
                res += [-1.0, -5.5]
            elif mode.endswith("far"):
                res += [-1.0, -50.0]
            else:
                res += [-1.0, -0.2]
        out.write(struct.pack(f"<{{len(res)}}f", *res)); out.flush()
        continue
    if n == 0xFFFFFFFF:
        (m,) = struct.unpack("<I", inp.read(4))
        inp.read(4 * m)
        out.write(struct.pack("<I", 0)); out.flush()
        continue
    words = n & 0x7FFFFFFF if n >> 31 else n * 128
    inp.read(4 * words)
    # Emit v2 header (bit 30 set) with 3 tokens forming 2 words with a 0.48s pause gap:
    # Word 1: "▁" (1) + "a" (2) at frame 0 (dur 1 -> end 0.08s), high margin 6.5
    # Word 2: "▁" (1) + "b" (3) at frame 7 (start 0.56s -> pause 480ms), low margin 0.85, runner-up "c" (4)
    rows = [
        (1, 0, 0, 0.98, 7.5, 2),
        (2, 1, 0, 0.96, 6.5, 3),
        (1, 0, 7, 0.91, 5.0, 2),
        (3, 2, 7, 0.62, 0.85, 4),
    ]
    out.write(struct.pack("<I", len(rows) | 0x40000000))
    for t, d, s, c, mg, r2 in rows:
        out.write(struct.pack("<3IffI", t, d, s, c, mg, r2))
    out.write(struct.pack("<3f", 4.0, 0.8, 5.0) + struct.pack("<I", 0) + struct.pack("<2I", 0, 0))
    out.flush()
"""


@pytest.fixture
def fake_v2_pa(tmp_path):
    path = tmp_path / "pa_v2"
    path.write_text(FAKE_V2_PA.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)

    def make(kind="ok", **kw):
        m = pa_client.MetalParakeet(
            _rich_model(), weights=str(tmp_path / kind), pa=str(path), **kw
        )
        return m, tmp_path / f"{kind}.log"

    return make


def test_v2_protocol_exports_margin_runner_up_pause_and_prewarm(fake_v2_pa):
    m, log = fake_v2_pa("ok")
    try:
        samples = np.zeros(16000, dtype=np.float32)
        res = m.transcribe_samples(samples)
        assert m._proto_v2 is True
        assert res.text == "a b"
        tel = asr_server.result_telemetry(res, model=m)
        toks = tel["asr_tokens"]
        assert len(toks) == 2
        assert toks[0]["word"] == "a"
        assert toks[0]["pause_before_ms"] == 0
        assert toks[0]["conf"] == pytest.approx(0.96, abs=1e-3)
        assert toks[0]["margin"] == pytest.approx(6.5, abs=1e-2)
        assert toks[0]["alt"] is None

        assert toks[1]["word"] == "b"
        assert toks[1]["pause_before_ms"] == 480
        assert toks[1]["conf"] == pytest.approx(0.62, abs=1e-3)
        assert toks[1]["margin"] == pytest.approx(0.85, abs=1e-2)
        assert toks[1]["alt"] == "c"

        assert tel["asr_score"] == pytest.approx((0.96 + 0.62) / 2, abs=1e-3)
        assert tel["asr_pauses"] == [{"word_idx": 1, "ms": 480, "at_s": 0.56}]
        assert any(
            a["span"] == "b" and a["alt"] == "c" and a["source"] == "decode_runner_up"
            for a in tel["asr_alternatives"]
        )

        # Prewarm opcode 0xFFFFFFFC works on confirmed v2 helper
        assert m.prewarm() is True
        assert "op=0xfffffffc" in log.read_text()
    finally:
        m.close()


def test_bpe_boundary_overlap_collapse_and_case_only_runner_up_filter():
    # Mimics real Parakeet BPE: [' F', 'l', 'u', 'id'] with runner-up ' fl' on ' F' -> 'fluid' (case-only -> dropped!)
    t0 = pa_client.AlignedToken(1, start=0.0, duration=0.1, confidence=0.89, text=" F", margin=0.2, alt=" fl")
    t1 = pa_client.AlignedToken(2, start=0.1, duration=0.1, confidence=0.99, text="l", margin=10.8)
    t2 = pa_client.AlignedToken(3, start=0.2, duration=0.1, confidence=0.99, text="u", margin=13.0)
    t3 = pa_client.AlignedToken(4, start=0.3, duration=0.1, confidence=0.99, text="id", margin=10.1)
    # Distinct acoustic runner-up: [' Co', 'dex'] with runner-up ' Ko' -> 'Kodex' (kept!)
    t4 = pa_client.AlignedToken(5, start=0.8, duration=0.1, confidence=0.71, text=" Co", margin=0.9, alt=" Ko")
    t5 = pa_client.AlignedToken(6, start=0.9, duration=0.1, confidence=0.95, text="dex", margin=8.0)
    res = pa_client._tokens_to_result([t0, t1, t2, t3, t4, t5])
    words = stream_asr.word_telemetry_of(res, offset_s=0.0)
    assert words[0]["word"] == "Fluid"
    assert words[0]["alt"] is None  # not "flluid" and not case-only "fluid"
    assert words[1]["word"] == "Codex"
    assert words[1]["alt"] == "Kodex"
    assert words[1]["pause_before_ms"] == 400


def test_stream_transcriber_preserves_telemetry_and_recomputes_pauses():
    # Two words across audio with a real pause gap, returned as WordTelemetryList
    def fake_tw(_samples, offset_s):
        return stream_asr.WordTelemetryList(
            [
                {
                    "word": "hello",
                    "start_s": round(offset_s + 0.1, 3),
                    "end_s": round(offset_s + 0.35, 3),
                    "pause_before_ms": 0,
                    "conf": 0.97,
                    "margin": 5.2,
                    "alt": None,
                },
                {
                    "word": "cmux",
                    "start_s": round(offset_s + 0.85, 3),
                    "end_s": round(offset_s + 1.15, 3),
                    "pause_before_ms": 500,
                    "conf": 0.74,
                    "margin": 1.1,
                    "alt": "tmux",
                },
            ],
            alternatives=[
                {
                    "span": "cmux",
                    "alt": "tmux",
                    "margin": 0.4,
                    "delta_logp": -0.4,
                    "conf": 0.74,
                    "source": "rescore_borderline",
                }
            ],
        )

    st = stream_asr.StreamTranscriber(fake_tw, **stream_asr.SCHEME)
    t = np.arange(int(1.5 * 16000)) / 16000
    audio = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    text = st.finish(audio)
    assert text == "hello cmux"
    tel = st.telemetry()
    assert len(tel["asr_tokens"]) == 2
    assert tel["asr_tokens"][1]["pause_before_ms"] == 500
    assert tel["asr_score"] == pytest.approx((0.97 + 0.74) / 2, abs=1e-4)
    assert tel["asr_pauses"] == [{"word_idx": 1, "ms": 500, "at_s": 0.85}]
    assert tel["asr_alternatives"][0]["span"] == "cmux"
    assert tel["asr_alternatives"][0]["alt"] == "tmux"
    # draft_after handles dict word items without crashing
    st.last_round = (0, 75, 0, st.final_words)
    assert asr_server.draft_after(st, 0.5) == "cmux"


# ---------------------------------------------------------------------------
# 2. Spoken-form code/tech expansion & short 3-4 char terms (asr_terms.py)
# ---------------------------------------------------------------------------


def test_bug_a_symbol_to_spoken_form_cpp_dotfiles_flags_models():
    vocab = asr_terms.merge_vocabulary(
        [
            "C++", "g++", "C#", "F#", ".zshrc", ".py", ".rs", ".swift", ".toml",
            "lapis.rs", "Cargo.toml", "biome.json", "decimal.Decimal",
            "--no-cache", "GPT-4o", "LFM3-1.7B", "Q4_K_S", "node:20-alpine",
        ]
    )
    terms = {e.term for e in vocab}
    # C++, g++, C#, F# must NOT be dropped by len < 2 filter!
    assert {"C++", "g++", "C#", "F#"} <= terms

    def apply(sentence):
        words = sentence.split()
        reps = asr_terms.apply_spoken_forms(words, vocab)
        return " ".join(asr_terms.apply_replacements(words, reps))

    assert apply("compile c plus plus with g plus plus") == "compile C++ with g++"
    assert apply("port from c sharp to f sharp") == "port from C# to F#"
    # Musical guard: "C sharp minor" must NOT turn into "C# minor"!
    assert apply("play in c sharp minor") == "play in c sharp minor"
    assert apply("edit dot zshrc and cargo dot toml") == "edit .zshrc and Cargo.toml"
    assert apply("open lapis dot rs and biome dot json") == "open lapis.rs and biome.json"
    assert apply("import decimal dot decimal") == "import decimal.Decimal"
    assert apply("run with dash dash no cache") == "run with --no-cache"
    assert apply("compare gpt four oh against lfm three one point seven b") == "compare GPT-4o against LFM3-1.7B"
    assert apply("use q four k s on node colon twenty alpine") == "use Q4_K_S on node:20-alpine"


def test_bug_b_camelcase_snakecase_and_context_gated_ilike():
    E = asr_terms.VocabEntry
    entries = [
        E("useMemo"), E("plan_orthogonal_style"), E("blockIdx"), E("threadIdx"),
        E("PhononBar"), E("WisprFlow"), E("cmux"), E("ILIKE"), E("Pydantic"),
        E("kubectl"), E("vLLM"), E("cuBLAS"),
    ]
    # Unambiguous 3-part snake_case and OOV CamelCase resolve directly via apply_spoken_forms
    words = ["call", "plan", "orthogonal", "style", "in", "phonon", "bar", "and", "wispr", "flow"]
    reps = asr_terms.apply_spoken_forms(words, entries)
    assert " ".join(asr_terms.apply_replacements(words, reps)) == (
        "call plan_orthogonal_style in PhononBar and WisprFlow"
    )
    # Ambiguous common-English 2-word phrases stay out of blind apply_spoken_forms,
    # and enter acoustic rescore candidates instead!
    assert asr_terms.apply_spoken_forms(["i", "like", "using", "use", "memo"], entries) == []
    cands = asr_terms.find_rescore_candidates(
        ["wrap", "use", "memo", "with", "block", "index", "and", "kube", "control", "on", "v", "llm", "and", "kublass"],
        entries,
    )
    found = {c.text for c in cands}
    assert {"useMemo", "blockIdx", "kubectl", "vLLM", "cuBLAS"} <= found

    # ILIKE: NEVER triggers on ordinary English, ONLY in SQL context!
    assert asr_terms.find_rescore_candidates(["i", "like", "how", "this", "works"], [E("ILIKE")]) == []
    sql_cands = asr_terms.find_rescore_candidates(
        ["select", "rows", "where", "name", "i", "like", "foo", "in", "postgres"], [E("ILIKE")]
    )
    assert [c.text for c in sql_cands] == ["ILIKE"]


def test_bug_c_short_3_4_char_tech_terms_and_common_word_protection():
    E = asr_terms.VocabEntry
    short_terms = [
        "cmux", "brrr", "MLX", "JAX", "LoRA", "RoPE", "CUDA",
        "gRPC", "vLLM", "NVMe", "FP8", "INT8", "B200", "B300", "tmux",
    ]
    for t in short_terms:
        assert asr_terms.is_short_technical_term(t), f"{t} should be recognized as short tech term"
    for bad in ("for", "For", "FOR", "and", "AND", "the", "use", "run", "feed"):
        assert not asr_terms.is_short_technical_term(bad), f"{bad} must NOT be short tech term"

    entries = [E(t) for t in short_terms] + [E("FOR"), E("ARB")]
    # "see mux" / "c mux" -> cmux, "tea mux" -> tmux, "g rpc" -> gRPC, "fp eight" -> FP8, "b 200" -> B200
    assert [c.text for c in asr_terms.find_rescore_candidates(["open", "see", "mux"], entries)] == ["cmux"]
    assert [c.text for c in asr_terms.find_rescore_candidates(["open", "c", "mux"], entries)] == ["cmux"]
    assert [c.text for c in asr_terms.find_rescore_candidates(["start", "tea", "mux"], entries)] == ["tmux"]
    assert [c.text for c in asr_terms.find_rescore_candidates(["run", "g", "rpc"], entries)] == ["gRPC"]
    assert [c.text for c in asr_terms.find_rescore_candidates(["quantize", "fp", "eight", "on", "b", "200"], entries)] == ["FP8", "B200"]
    assert [c.text for c in asr_terms.find_rescore_candidates(["train", "lo", "ra", "on", "m", "l", "x"], entries)] == ["LoRA", "MLX"]
    assert [c.text for c in asr_terms.find_rescore_candidates(["kooda", "brr"], entries)] == ["CUDA", "brrr"]

    # Common English words NEVER hijack to short acronyms!
    for sentence in ("for the win", "tie a rope", "good code could run", "feed them"):
        assert asr_terms.find_rescore_candidates(sentence.split(), entries) == [], sentence

    # Short terms enforce stricter boost cap in rescore_margin
    assert asr_terms.rescore_margin(-1.0, -5.0, 4, 2.5, short_term=False) == pytest.approx(6.0)
    assert asr_terms.rescore_margin(-1.0, -5.0, 4, 2.5, short_term=True) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# 3. Close-margin acoustic runner-up forwarding & anti-snap guard (pa_client)
# ---------------------------------------------------------------------------


def test_rescore_forwards_near_misses_and_borderline_replacements(fake_v2_pa, monkeypatch):
    monkeypatch.setenv("PHONON_VOCAB_BOOST", "normal")
    v = _rich_vocab()
    enc, _ = asr_terms.bpe_encoder(v)

    def rows_of(text):
        return [(t, 1, i, 0.78) for i, t in enumerate(enc(text))]

    # Case 1: Near-miss [-3.0, 0.0) -> NOT replaced, forwarded in last_alternatives!
    m1, _ = fake_v2_pa("near_miss")
    try:
        m1.set_terms(["cmux"])
        # "cmux" is 5 pieces in toy vocab (▁ c m u x), short_term bonus = 1.5 * 2 = 3.0;
        # fake near_miss returns (-1.0, -7.2) -> diff = -7.2 + 3.0 - (-1.0) = -3.2; use 2-char boost via monkeypatch
        monkeypatch.setattr(asr_terms, "rescore_margin", lambda sh, sc, np_, b, short_term=False: -0.65)
        rows = rows_of("open see mux")
        reps = m1.rescore_rows(rows, len(rows) + 4)
        assert reps == []
        assert len(m1.last_alternatives) == 1
        alt = m1.last_alternatives[0]
        assert alt["span"] == "see mux" and alt["alt"] == "cmux"
        assert alt["margin"] == -0.65 and alt["source"] == "rescore_near_miss"
    finally:
        m1.close()

    # Case 2: Borderline replacement [0.0, 1.5] on OOV span -> replaced, original heard forwarded as alt!
    m2, _ = fake_v2_pa("borderline")
    try:
        m2.set_terms(["Kneron"])
        monkeypatch.setattr(asr_terms, "rescore_margin", lambda sh, sc, np_, b, short_term=False: 0.45)
        rows = rows_of("test kneronx chip")
        reps = m2.rescore_rows(rows, len(rows) + 4)
        assert len(reps) == 1 and reps[0][2] == "Kneron"
        assert len(m2.last_alternatives) == 1
        assert m2.last_alternatives[0]["span"] == "Kneron"
        assert m2.last_alternatives[0]["alt"] == "kneronx"
        assert m2.last_alternatives[0]["source"] == "rescore_borderline"
    finally:
        m2.close()

    # Case 3: Common English word anti-snap guard (barely cleared only on synthetic boost -> NOT replaced!)
    m3, _ = fake_v2_pa("borderline")
    try:
        m3.set_terms(["Kneron"])
        monkeypatch.setattr(asr_terms, "rescore_margin", lambda sh, sc, np_, b, short_term=False: 0.45)
        rows = rows_of("ran neuron models")  # "neuron" is a common English word; fake sc=(-1.0, -5.5), raw_delta=-4.5 < 0
        reps = m3.rescore_rows(rows, len(rows) + 4)
        assert reps == []
        assert len(m3.last_alternatives) == 1
        assert m3.last_alternatives[0]["span"] == "neuron"
        assert m3.last_alternatives[0]["alt"] == "Kneron"
        assert m3.last_alternatives[0]["source"] == "rescore_near_miss"
    finally:
        m3.close()


# ---------------------------------------------------------------------------
# 4. asr_uncertainty: real telemetry + phrase anti-snap guard + fused melds
# ---------------------------------------------------------------------------


def test_uncertainty_consumes_word_level_asr_tokens_and_alternatives():
    asr_tokens = [
        {"word": "Use", "start_s": 0.0, "end_s": 0.2, "pause_before_ms": 0, "conf": 0.97, "margin": 6.1, "alt": None},
        {"word": "Brita", "start_s": 0.25, "end_s": 0.55, "pause_before_ms": 50, "conf": 0.92, "margin": 4.0, "alt": None},
        {"word": "Elite", "start_s": 0.85, "end_s": 1.15, "pause_before_ms": 300, "conf": 0.64, "margin": 0.9, "alt": "Elliot"},
        {"word": "filter.", "start_s": 1.2, "end_s": 1.5, "pause_before_ms": 50, "conf": 0.96, "margin": 5.8, "alt": None},
    ]
    toks = au.tokens_from_dicts(asr_tokens)
    alts = [{"span": "Elite", "alt": "Elliot", "margin": -0.45, "conf": 0.64, "source": "rescore_near_miss"}]
    prep = au.prepare_refiner_inputs(
        "Use Brita Elite filter.",
        vocab=["Elliot", "Brita", "UnrelatedTerm"],
        tokens=toks,
        utterance_score=0.8725,
        alternatives=alts,
    )
    # Phrase-level anti-snap guard: "Brita Elite" MUST NOT be overwritten to "Brita Elliot"!
    assert prep.transcript == "Use Brita Elite filter."
    # Yet "Elliot" stays available in grounded_vocab & acoustic_alternatives for LFM3!
    assert "Elliot" in prep.grounded_vocab
    assert "UnrelatedTerm" not in prep.grounded_vocab
    assert prep.uncertainty.words[2].acoustic_confidence == 0.64
    assert prep.uncertainty.words[2].blank_margin == 0.9
    assert prep.uncertainty.words[2].pause_before_ms == 300
    assert 2 in prep.uncertainty.low_confidence_indices
    assert '"Elite" (~"Elliot")' in au.format_acoustic_alternatives(prep)

    # Post-verifier must ALSO not snap "Brita Elite" -> "Brita Elliot"!
    verified = au.verify_and_ground_output("Use Brita Elite filter.", prep)
    assert verified.text == "Use Brita Elite filter."


def test_uncertainty_anti_snap_protects_common_words_and_iphone_and_ilike():
    cases = [
        ("Move forward with this plan.", ["FluidAudio"]),
        ("Check my iPhone right now.", ["Phonon"]),
        ("I like how this works.", ["ILIKE"]),
        ("Carry the page around and claim the weight.", ["Kerry", "Paige", "Arund", "Klem", "Wade"]),
    ]
    for raw, vocab in cases:
        prep = au.prepare_refiner_inputs(raw, vocab=vocab)
        assert prep.transcript == raw, f"false snap on {raw!r} -> {prep.transcript!r}"
        verified = au.verify_and_ground_output(raw, prep)
        assert verified.text == raw


def test_uncertainty_fused_phonetic_melds_and_spoken_symbols():
    # Single-word fused melds & split capitalized names
    p1 = au.prepare_refiner_inputs("Look at Rojay in the sheet.", vocab=["row J"])
    assert p1.transcript == "Look at row J in the sheet."
    assert "row J" in p1.grounded_vocab

    p2 = au.prepare_refiner_inputs("Call Jordan O'Coffer today.", vocab=["Okafor"])
    assert p2.transcript == "Call Jordan Okafor today."
    assert "Okafor" in p2.grounded_vocab

    # 2-word capitalized split ("Oh Coffer"): keeps "Okafor" in grounded_vocab!
    p3 = au.prepare_refiner_inputs("Call Jordan Oh Coffer today.", vocab=["Okafor"])
    assert "Okafor" in p3.grounded_vocab

    # Post-ASR spoken symbol normalization (works even with empty vocab + guards musical C sharp minor!)
    p4 = au.prepare_refiner_inputs(
        "Compile C plus plus with g plus plus and C sharp, not C sharp minor."
    )
    assert p4.transcript == "Compile C++ with g++ and C#, not C sharp minor."

    # Vocab/file spoken dot & flag forms
    p5 = au.prepare_refiner_inputs(
        "Open dot zshrc and cargo dot toml with dash dash no cache.",
        vocab=[".zshrc", "Cargo.toml", "--no-cache"],
    )
    assert p5.transcript == "Open .zshrc and Cargo.toml with --no-cache."


def test_tokens_from_pa_rows_handles_v1_and_v2():
    vocab = ["<unk>", "▁hello", "▁world", "▁word"]
    v1_toks = au.tokens_from_pa_rows([(1, 1, 0, 0.95), (2, 2, 4, 0.80)], vocab)
    assert [t.blank_margin for t in v1_toks] == [None, None]
    v2_toks = au.tokens_from_pa_rows(
        [(1, 1, 0, 0.95, 5.4, 3), (2, 2, 4, 0.61, 0.7, 3)], vocab
    )
    assert v2_toks[0].blank_margin == 5.4 and v2_toks[0].alt is None
    assert v2_toks[1].blank_margin == 0.7 and v2_toks[1].alt == " word"


# ---------------------------------------------------------------------------
# 5. Swap-stall timeout hardening & key-down prewarm
# ---------------------------------------------------------------------------


def test_timeout_hardening_and_prewarm_stall_recovery(fake_v2_pa, monkeypatch):
    monkeypatch.delenv("PHONON_PA_TIMEOUT_S", raising=False)
    m, _ = fake_v2_pa("ok")
    try:
        assert m.timeout_s == 4.0
        assert m.rescore_timeout_s == 1.5
        assert m._timeout_for(400) == 4.0
        assert m._timeout_for(1200) == 8.0
        assert m._timeout_for(3000) == 20.0
    finally:
        m.close()

    # Prewarm stall resets wedged helper early instead of stalling key-up!
    m_hang, _ = fake_v2_pa("prewarm_hang")
    try:
        m_hang._proto_v2 = True
        assert m_hang.prewarm(timeout_s=0.25) is False
        assert m_hang.p is None
        assert not m_hang.dead
    finally:
        m_hang.close()


def test_asr_server_prewarms_on_stream_start_and_prewarm_cmd(monkeypatch):
    prewarm_calls = []

    class FakeModel:
        preprocessor_config = pa_client._PreprocessConfig(sample_rate=16000)
        vocabulary = _rich_vocab()

        def prewarm(self):
            prewarm_calls.append("prewarm")
            return True

        def transcribe_stream(self, context_size=(128, 64)):
            class _Dummy:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            return _Dummy()

    emitted = []
    reqs = [
        {"cmd": "prewarm"},
        {"cmd": "stream_start", "id": "s1", "segments": True},
        {"cmd": "stream_abandon", "id": "s1"},
        {"cmd": "stream_start", "id": "s2"},
        {"cmd": "stream_stop", "id": "s2"},
        {"cmd": "shutdown"},
    ]

    class FakeReader:
        eof = False

        def __init__(self, _fd):
            self._q = list(reqs)

        def poll(self, _timeout):
            if not self._q:
                self.eof = True
                return []
            return [self._q.pop(0)]

    monkeypatch.setattr(asr_server, "metal_asr_config", lambda: {"fake": True})
    monkeypatch.setattr(asr_server, "model_source", lambda *a: "/fake")
    monkeypatch.setattr(asr_server, "load_metal_asr", lambda *a: (FakeModel(), "ready"))
    monkeypatch.setattr(asr_server, "emit", emitted.append)
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(fileno=lambda: 0))
    monkeypatch.setattr(sys, "argv", ["asr_server.py", "--model", "/fake"])
    import sidecar.linereader as lr

    monkeypatch.setattr(lr, "LineReader", FakeReader)
    asr_server.main()

    assert len(prewarm_calls) == 3  # explicit prewarm + segments stream_start + non-segment stream_start
    assert {"type": "prewarmed", "ok": True} in emitted
