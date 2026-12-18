"""Tests for macOS idle-RAM reductions across the Python sidecars."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from sidecar import asr_uncertainty, pa_client, polish_server, stream_vad

ROOT = Path(__file__).resolve().parent.parent


def test_mmap_word_set_matches_english_lexicon_exactly():
    lex_path = ROOT / "assets" / "english_words.txt"
    ws = asr_uncertainty.open_word_set(lex_path)
    assert isinstance(ws, asr_uncertainty.MmapWordSet)
    try:
        with open(lex_path, encoding="utf-8") as fh:
            expected = [ln.strip() for ln in fh if ln.strip()]
        assert expected[0] in ws
        assert expected[len(expected) // 2] in ws
        assert expected[-1] in ws
        for idx in range(0, len(expected), 500):
            assert expected[idx] in ws
        assert "" not in ws
        assert "zzzznotaword12345" not in ws
        assert "Hello" not in ws  # lowercase lexicon only
        assert "café" not in ws  # non-ASCII
        assert len(ws) == len(expected)
    finally:
        ws.close()


def test_mmap_word_set_falls_back_on_unsorted_file(tmp_path: Path):
    p = tmp_path / "unsorted.txt"
    words = [f"zebra{i}" for i in range(15000)] + [f"alpha{i}" for i in range(15000)]
    p.write_text("\n".join(words) + "\n", encoding="utf-8")
    ws = asr_uncertainty.open_word_set(p)
    assert isinstance(ws, frozenset)
    assert "zebra0" in ws
    assert "alpha0" in ws
    assert "missing" not in ws


def test_light_model_and_metal_stream_never_load_mlx(tmp_path: Path):
    cfg = {
        "joint": {"vocabulary": ["▁hello", "▁world", "."]},
        "decoding": {"durations": [0, 1, 2, 3, 4]},
        "preprocessor": {
            "sample_rate": 16000,
            "window_stride": 0.01,
            "window_size": 0.025,
            "features": 128,
            "n_fft": 512,
        },
        "encoder": {"subsampling_factor": 8},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    lm = pa_client.LightModel(str(tmp_path))
    assert lm._m is None
    assert lm.preprocessor_config.sample_rate == 16000

    mp = object.__new__(pa_client.MetalParakeet)
    mp.model = lm
    mp.max_mel = 200  # small cap to verify long-audio chunking
    mp.dead = False
    mp.log = None
    mp.rescore = False
    mp.terms = []
    mp.rewrite = "none"
    mp.last_ms = (0.0, 0.0, 0.0)
    mp.last_spans = []
    mp.last_boost = (0, 0)
    mp._consecutive_failures = 0
    mp._supports_trim = True
    mp.p = None
    calls = []

    def fake_metal_rows(samples, frames, mel_rows):
        calls.append((len(samples), frames))
        return [(0, 1, 0, 0.99), (1, 1, 2, 0.98), (2, 1, 4, 0.99)]

    mp.metal_rows = fake_metal_rows

    # 1. transcribe_stream (used by startup warmup_stream) must stay on Metal pa, never _full().
    with mp.transcribe_stream() as st:
        st.add_audio(np.zeros(3200, dtype=np.float32))
        assert st.result.text == "hello world."
    assert lm._m is None

    # 2. Audio exceeding max_mel must chunk across Metal pa without falling back to MLX.
    calls.clear()
    long_audio = np.zeros(80000, dtype=np.float32)  # 501 mel frames > max_mel=200
    res = mp.transcribe_samples(long_audio)
    assert len(calls) >= 2
    assert all(frames <= mp.max_mel for _, frames in calls)
    assert "hello world." in res.text
    assert lm._m is None


def test_metal_parakeet_trim_sends_opcode_and_evicts_fallback():
    class FakeModel:
        def __init__(self):
            self.evicted = False

        def evict(self):
            self.evicted = True
            return True

    class FakeProc:
        def __init__(self):
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(struct.pack("<I", 0))

        def poll(self):
            return None

    mp = object.__new__(pa_client.MetalParakeet)
    mp.model = FakeModel()
    mp.dead = False
    mp._supports_trim = True
    mp.p = FakeProc()
    mp._read = lambda n, first=False, timeout_s=None: mp.p.stdout.read(n)

    assert mp.trim() is True
    assert mp.model.evicted is True
    assert struct.unpack("<I", mp.p.stdin.getvalue()) == (pa_client._PA_OP_TRIM,)


def _make_fake_engine():
    class FakeEngine:
        bos_id = 1
        eos_id = 7
        _supports_trim = True

        def call(self, req, timeout=None):
            if req.get("op") == "tokenize":
                ids = [10, 20] if req.get("add_special") == 0 else [1, 10, 20]
                return {"ok": True, "ids": ids}
            if req.get("op") == "detok":
                return {"ok": True, "text": "hello world"}
            return {"ok": False}

    return FakeEngine()


def test_engine_tokenizer_and_trim_rpc(tmp_path: Path, monkeypatch):
    import hashlib

    pins = json.loads((ROOT / "sidecar" / "model_pins.json").read_text(encoding="utf-8"))
    fixtures = json.loads(
        (ROOT / "fixtures" / "refiner_prompt_cases.json").read_text(encoding="utf-8")
    )
    assert (
        polish_server._PINNED_REFINER_CHAT_TEMPLATE_SHA256
        == pins["models"]["Infatoshi/phonon-refiner-1.7b"]["files"]["chat_template.jinja"]["sha256"]
        == fixtures["sources_sha256"]["chat_template.jinja"]
    )

    sentinel_tpl = b"enable_thinking"  # triggers render_chat(..., enable_thinking=False)
    (tmp_path / "chat_template.jinja").write_bytes(sentinel_tpl)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 7}), encoding="utf-8")
    monkeypatch.setattr(
        polish_server,
        "_PINNED_REFINER_CHAT_TEMPLATE_SHA256",
        hashlib.sha256(sentinel_tpl).hexdigest(),
    )

    tok = polish_server._EngineTokenizer(str(tmp_path), _make_fake_engine())
    assert tok._template is None  # zero-jinja fast path on pinned refiner template
    assert tok.eos_token_id == 7
    assert 7 in tok.eos_token_ids
    for case in fixtures["cases"]:
        assert polish_server.render_chat(tok, case["system"], case["user"]) == case["prompt"]
    assert tok.encode("hi", add_special_tokens=False) == [10, 20]
    assert tok.encode("hi", add_special_tokens=True) == [1, 10, 20]
    assert tok.decode([10, 20]) == "hello world"


def test_engine_tokenizer_jinja_supports_hf_generation_tag(tmp_path: Path):
    import pytest

    pytest.importorskip("jinja2")
    # Mirrors Infatoshi/phonon-refiner-1.7b's custom HF {% generation %} tag + enable_thinking.
    tpl = (
        "{{- bos_token -}}"
        "{%- set enable_thinking = enable_thinking | default(true) -%}"
        "{%- for m in messages -%}"
        "{{- '<|im_start|>' + m.role + '\n' -}}"
        "{%- if m.role == 'assistant' -%}{%- generation -%}{{- m.content + '<|im_end|>\n' -}}{%- endgeneration -%}"
        "{%- else -%}{{- m.content + '<|im_end|>\n' -}}{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}"
        "{%- if enable_thinking -%}{{- '<think>' -}}{%- else -%}{{- '<think></think>' -}}{%- endif -%}{%- endif -%}"
    )
    (tmp_path / "chat_template.jinja").write_text(tpl, encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 7}), encoding="utf-8")

    tok = polish_server._EngineTokenizer(str(tmp_path), _make_fake_engine())
    rendered = polish_server.render_chat(tok, "sys", "hi")
    assert rendered == (
        "<|startoftext|><|im_start|>system\nsys<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    with_asst = tok.apply_chat_template(
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
        add_generation_prompt=False,
    )
    assert with_asst == "<|startoftext|><|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\na<|im_end|>\n"


def test_stream_vad_history_is_bounded():
    vad = stream_vad.StreamVAD()
    chunk = np.zeros(stream_vad.FRAME * 2000, dtype=np.float32)
    vad.feed(chunk)
    assert len(vad.hist) == 1500
