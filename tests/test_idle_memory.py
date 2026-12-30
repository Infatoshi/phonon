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


def test_mmap_word_set_rejects_mid_file_inversion_and_blank_line(tmp_path: Path):
    # Exceed _MMAP_WORD_SET_MIN_BYTES (262,144 B) so open_word_set actually tests the mmap path.
    words = [f"word{i:06d}" for i in range(40000)]
    sorted_path = tmp_path / "sorted.txt"
    sorted_path.write_text("\n".join(words) + "\n", encoding="utf-8")
    assert sorted_path.stat().st_size > asr_uncertainty._MMAP_WORD_SET_MIN_BYTES
    ws_ok = asr_uncertainty.open_word_set(sorted_path)
    assert isinstance(ws_ok, asr_uncertainty.MmapWordSet)
    try:
        assert words[0] in ws_ok
        assert words[-1] in ws_ok
    finally:
        ws_ok.close()

    # First 5 quartiles look sorted, but an isolated inversion sits between them.
    inverted = list(words)
    inverted[4800], inverted[4801] = inverted[4801], inverted[4800]
    inv_path = tmp_path / "inverted.txt"
    inv_path.write_text("\n".join(inverted) + "\n", encoding="utf-8")
    assert inv_path.stat().st_size > asr_uncertainty._MMAP_WORD_SET_MIN_BYTES
    ws_inv = asr_uncertainty.open_word_set(inv_path)
    assert isinstance(ws_inv, frozenset)
    assert inverted[4800] in ws_inv
    assert inverted[4801] in ws_inv

    # Interior blank line would look like b"" during bisection and must fall back cleanly.
    with_blank = list(words)
    with_blank.insert(len(with_blank) // 2, "")
    blank_path = tmp_path / "blank.txt"
    blank_path.write_text("\n".join(with_blank) + "\n", encoding="utf-8")
    assert blank_path.stat().st_size > asr_uncertainty._MMAP_WORD_SET_MIN_BYTES
    ws_blank = asr_uncertainty.open_word_set(blank_path)
    assert isinstance(ws_blank, frozenset)
    assert words[0] in ws_blank
    assert words[-1] in ws_blank


def test_tokens_to_result_matches_parakeet_mlx_punctuation_and_whitespace():
    tok = pa_client.AlignedToken
    # 3.14, file.py, U.S. must NOT insert a space after an internal period.
    for pieces, expected_text, expected_sentences in [
        ([" 3", ".", "14"], "3.14", 1),
        ([" file", ".", "py"], "file.py", 1),
        ([" U", ".", "S", "."], "U.S.", 1),
        (
            [" Hello", " world", ".", " Next", " sentence", "."],
            "Hello world. Next sentence.",
            2,
        ),
    ]:
        tokens = [
            tok(id=i, text=piece, start=i * 0.1, duration=0.1, confidence=0.9)
            for i, piece in enumerate(pieces)
        ]
        res = pa_client._tokens_to_result(tokens)
        assert res.text == expected_text
        assert len(res.sentences) == expected_sentences
        assert len(res.tokens) == len(pieces)


def test_metal_preview_stream_rollover_does_not_duplicate_prefix():
    mp = object.__new__(pa_client.MetalParakeet)
    mp.model = type(
        "M", (), {"preprocessor_config": pa_client._PreprocessConfig(sample_rate=16000)}
    )()
    mp.max_mel = 20  # max_samples = 20 * 160 - 272 = 2928
    labels = iter(["A", "B", "C", "D"])
    mp.transcribe_samples = lambda _w: pa_client.AlignedResult(text=next(labels), sentences=[])

    with pa_client._MetalPreviewStream(mp) as st:
        chunk = np.zeros(2000, dtype=np.float32)
        st.add_audio(chunk)
        assert st.result.text == "A"
        st.add_audio(chunk)  # rollover 1: prefix becomes "A", window -> "B"
        assert st.result.text == "A B"
        st.add_audio(chunk)  # rollover 2: prefix must become "A B", NOT "A A B"
        assert st.result.text == "A B C"
        st.add_audio(chunk)  # rollover 3
        assert st.result.text == "A B C D"


def test_refiner_engine_trim_timeout_restarts_and_restores_prefix(tmp_path: Path):
    import sys

    # Fake pe helper: first process hangs on `trim`, restarted process answers normally.
    marker = tmp_path / "starts.txt"
    helper = tmp_path / "fake_pe.py"
    helper.write_text(
        "import json, pathlib, sys, time\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "n = int(m.read_text()) + 1 if m.exists() else 1\n"
        "m.write_text(str(n))\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "prefix = ''\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'trim':\n"
        "        if n == 1:\n"
        "            time.sleep(5)\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "    elif 'prefix' in req:\n"
        "        prefix = req['prefix']\n"
        "        print(json.dumps({'ok': True, 'prefix_tokens': len(prefix.split())}), flush=True)\n"
        "    elif req.get('op') == 'tokenize':\n"
        "        print(json.dumps({'ok': True, 'ids': [10, 20]}), flush=True)\n"
        "    elif 'prompt' in req:\n"
        "        print(json.dumps({'ok': True, 'text': f'run={n} prefix={prefix}', 'tokens': 2, 'prompt_tokens': 4, 'prefix_hit': bool(prefix)}), flush=True)\n",
        encoding="utf-8",
    )

    eng = polish_server.RefinerEngine(
        str(tmp_path),
        {},
        command=[sys.executable, str(helper)],
        ready_timeout=5.0,
    )
    try:
        assert eng.set_prefix("sys prompt") == 2
        # Timeout kills run 1, restarts run 2, and restores the cached prefix.
        assert eng.trim(timeout=0.15) is False
        assert int(marker.read_text()) == 2
        tok_res = eng.call({"op": "tokenize", "text": "hi", "add_special": 0})
        assert tok_res["ok"] is True
        gen = eng.generate("hello", max_tokens=16)
        assert gen["ok"] is True
        assert gen["text"] == "run=2 prefix=sys prompt"
        assert gen["prefix_hit"] is True
        # Transient timeout must NOT permanently disable native trim on the restarted engine.
        assert eng.trim(timeout=0.5) is True
    finally:
        eng.close()


def test_refiner_engine_restart_bounds_hung_prefix_restoration(tmp_path: Path):
    import sys
    import time

    import pytest

    # Run 1 hangs on trim; run 2 sends ready then hangs on prefix restore; run 3 works.
    marker = tmp_path / "starts.txt"
    helper = tmp_path / "fake_hung_prefix_pe.py"
    helper.write_text(
        "import json, pathlib, sys, time\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "n = int(m.read_text()) + 1 if m.exists() else 1\n"
        "m.write_text(str(n))\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "prefix = ''\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'trim':\n"
        "        if n == 1:\n"
        "            time.sleep(30)\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "    elif 'prefix' in req:\n"
        "        if n == 2:\n"
        "            time.sleep(30)\n"
        "        prefix = req['prefix']\n"
        "        print(json.dumps({'ok': True, 'prefix_tokens': 2}), flush=True)\n"
        "    elif req.get('op') == 'tokenize':\n"
        "        print(json.dumps({'ok': True, 'ids': [10, 20]}), flush=True)\n"
        "    elif 'prompt' in req:\n"
        "        print(json.dumps({'ok': True, 'text': f'run={n} prefix={prefix}', 'tokens': 2, 'prompt_tokens': 4, 'prefix_hit': bool(prefix)}), flush=True)\n",
        encoding="utf-8",
    )

    eng = polish_server.RefinerEngine(
        str(tmp_path),
        {},
        command=[sys.executable, str(helper)],
        ready_timeout=0.3,
    )
    try:
        assert eng.set_prefix("sys prompt", timeout=1.0) == 2
        # Direct trim raises cleanly within ready_timeout when replacement hangs on prefix.
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="did not answer"):
            eng.trim(timeout=0.15)
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"restart prefix restore hung ({elapsed:.2f}s)"
        assert int(marker.read_text()) == 2
        assert eng.process.poll() is not None  # failed run 2 was killed

        # Now prove `_trim_idle_state` absorbs a failed restart without crashing the loop,
        # and the very next correction request auto-restarts run 3 and succeeds!
        # Reset marker so run 1 (existing dead) triggers a second failed attempt first,
        # or test directly with run 3 succeeding on the next call after `_trim_idle_state`.
        marker.write_text("1")  # next spawn is run 2 (hangs on prefix), then run 3 works
        t1 = time.perf_counter()
        polish_server._trim_idle_state(eng, None, [], None, trim_timeout=0.15)
        assert (time.perf_counter() - t1) < 2.0
        assert int(marker.read_text()) == 2
        assert eng.process.poll() is not None

        # Next correction request auto-restarts run 3, restores prefix, and succeeds.
        gen = eng.generate("next dictation", max_tokens=16)
        assert gen["ok"] is True
        assert gen["text"] == "run=3 prefix=sys prompt"
        assert gen["prefix_hit"] is True
        assert int(marker.read_text()) == 3
        assert eng.trim(timeout=0.5) is True
    finally:
        eng.close()


def test_polish_server_command_loop_recovers_after_failed_trim_restart(tmp_path: Path, monkeypatch):
    import os
    import sys

    # Build a minimal local refiner directory using a fake `pe` helper:
    # - run 1 passes startup probe, then hangs on `trim`
    # - run 2 replies `ready`, then hangs on `prefix` restoration
    # - run 3 recovers on the queued `run` command and completes correction cleanly!
    marker = tmp_path / "starts.txt"
    helper = tmp_path / "fake_pe.py"
    helper.write_text(
        "import json, pathlib, sys, time\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "n = int(m.read_text()) + 1 if m.exists() else 1\n"
        "m.write_text(str(n))\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "prefix = ''\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'trim':\n"
        "        if n == 1:\n"
        "            time.sleep(30)\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "    elif 'prefix' in req:\n"
        "        if n == 2:\n"
        "            time.sleep(30)\n"
        "        prefix = req['prefix']\n"
        "        print(json.dumps({'ok': True, 'prefix_tokens': 4}), flush=True)\n"
        "    elif req.get('op') == 'tokenize':\n"
        "        text = req.get('text', '')\n"
        "        ids = [10 + i for i in range(max(1, len(text.split())))]\n"
        "        print(json.dumps({'ok': True, 'ids': ids}), flush=True)\n"
        "    elif req.get('op') == 'detok':\n"
        "        print(json.dumps({'ok': True, 'text': 'hello'}), flush=True)\n"
        "    elif 'prompt' in req:\n"
        "        prompt = req['prompt']\n"
        f"        if {polish_server.ENGINE_PROBE_TEXT!r} in prompt:\n"
        f"            out = {polish_server.ENGINE_PROBE_TEXT!r}\n"
        "        else:\n"
        "            out = 'Recovered correction output.'\n"
        "        print(json.dumps({'ok': True, 'text': out, 'tokens': 4, 'prompt_tokens': 16, 'prefix_hit': bool(prefix)}), flush=True)\n",
        encoding="utf-8",
    )

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    tpl = (
        "{{- bos_token -}}"
        "{%- for m in messages -%}"
        "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think></think>' -}}{%- endif -%}"
    )
    (model_dir / "chat_template.jinja").write_text(tpl, encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(json.dumps({"eos_token_id": 2}), encoding="utf-8")
    (model_dir / "phonon_refiner.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    (model_dir / "phonon_engine.json").write_text(
        json.dumps({"target": "fake.gguf"}), encoding="utf-8"
    )
    (model_dir / "fake.gguf").write_bytes(b"gguf")

    r_fd, w_fd = os.pipe()
    commands = [
        {"command": "trim"},
        {"command": "run", "inputText": "recovered correction output"},
        {"command": "shutdown"},
    ]
    os.write(w_fd, "".join(json.dumps(c) + "\n" for c in commands).encode("utf-8"))
    os.close(w_fd)

    emitted: list[dict] = []
    monkeypatch.setattr(polish_server, "emit", emitted.append)
    monkeypatch.setattr(polish_server, "isolate_protocol", lambda: None)
    monkeypatch.setattr(polish_server, "ENGINE_READY_TIMEOUT_S", 0.3)
    monkeypatch.setattr(
        polish_server,
        "engine_command",
        lambda *_a, **_kw: ([sys.executable, str(helper)], dict(os.environ)),
    )
    orig_trim_idle = polish_server._trim_idle_state
    monkeypatch.setattr(
        polish_server,
        "_trim_idle_state",
        lambda engine, stream, stream_prefix, mx: orig_trim_idle(
            engine, stream, stream_prefix, mx, trim_timeout=0.15
        ),
    )
    monkeypatch.setenv("PHONON_IDLE_TRIM_S", "0")
    monkeypatch.setenv("PHONON_STREAM_REFINE", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["polish_server.py", "--model", str(model_dir), "--revision", "test"],
    )
    with os.fdopen(r_fd, "r", encoding="utf-8") as proto_in:
        monkeypatch.setattr(polish_server, "PROTOCOL_IN", proto_in)
        polish_server.main()

    assert int(marker.read_text()) == 3
    run_replies = [m for m in emitted if "outputText" in m]
    assert len(run_replies) == 1, emitted
    assert run_replies[0]["ok"] is True
    assert run_replies[0]["outputText"] == "Recovered correction output."


def test_polish_server_startup_bounds_hung_tokenizer_probe(tmp_path: Path, monkeypatch):
    import os
    import sys
    import time

    # Helper reports ready, then hangs on its very first tokenize RPC (inside _EngineTokenizer).
    helper = tmp_path / "hung_tok_pe.py"
    helper.write_text(
        "import json, sys, time\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(json.dumps({"eos_token_id": 2}), encoding="utf-8")
    (model_dir / "phonon_refiner.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    (model_dir / "phonon_engine.json").write_text(
        json.dumps({"target": "fake.gguf"}), encoding="utf-8"
    )
    (model_dir / "fake.gguf").write_bytes(b"gguf")

    emitted: list[dict] = []
    monkeypatch.setattr(polish_server, "emit", emitted.append)
    monkeypatch.setattr(polish_server, "isolate_protocol", lambda: None)
    monkeypatch.setattr(polish_server, "ENGINE_PROBE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(polish_server, "ENGINE_READY_TIMEOUT_S", 1.0)
    monkeypatch.setattr(
        polish_server,
        "engine_command",
        lambda *_a, **_kw: ([sys.executable, str(helper)], dict(os.environ)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["polish_server.py", "--model", str(model_dir), "--revision", "test"],
    )

    t0 = time.perf_counter()
    polish_server.main()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"startup hung on tokenizer probe ({elapsed:.2f}s)"
    errors = [m for m in emitted if m.get("ok") is False]
    assert len(errors) == 1 and "did not answer" in errors[0].get("error", ""), emitted


def _write_fake_refiner_dir(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    tpl = (
        "{{- bos_token -}}"
        "{%- for m in messages -%}"
        "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think></think>' -}}{%- endif -%}"
    )
    (model_dir / "chat_template.jinja").write_text(tpl, encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(json.dumps({"eos_token_id": 2}), encoding="utf-8")
    (model_dir / "phonon_refiner.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    (model_dir / "phonon_engine.json").write_text(
        json.dumps({"target": "fake.gguf"}), encoding="utf-8"
    )
    (model_dir / "fake.gguf").write_bytes(b"gguf")


def test_polish_server_startup_bounds_hung_stream_init(tmp_path: Path, monkeypatch):
    import os
    import sys
    import time

    # Helper passes initial tokenizer + generate probe + set_prefix, then hangs on
    # the streaming-init tokenize(prompt_prefix) RPC before entering the command loop.
    helper = tmp_path / "hung_stream_init_pe.py"
    helper.write_text(
        "import json, sys, time\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "prefix_set = False\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'tokenize':\n"
        "        if prefix_set:\n"
        "            time.sleep(30)\n"
        "        print(json.dumps({'ok': True, 'ids': [10, 20, 30]}), flush=True)\n"
        "    elif 'prefix' in req:\n"
        "        prefix_set = True\n"
        "        print(json.dumps({'ok': True, 'prefix_tokens': 4}), flush=True)\n"
        "    elif 'prompt' in req:\n"
        f"        print(json.dumps({{'ok': True, 'text': {polish_server.ENGINE_PROBE_TEXT!r}, 'tokens': 4, 'prompt_tokens': 16, 'prefix_hit': False}}), flush=True)\n",
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    _write_fake_refiner_dir(model_dir)

    emitted: list[dict] = []
    monkeypatch.setattr(polish_server, "emit", emitted.append)
    monkeypatch.setattr(polish_server, "isolate_protocol", lambda: None)
    monkeypatch.setattr(polish_server, "ENGINE_PROBE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(polish_server, "ENGINE_READY_TIMEOUT_S", 1.0)
    monkeypatch.setattr(
        polish_server,
        "engine_command",
        lambda *_a, **_kw: ([sys.executable, str(helper)], dict(os.environ)),
    )
    monkeypatch.setenv("PHONON_STREAM_REFINE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        ["polish_server.py", "--model", str(model_dir), "--revision", "test"],
    )

    t0 = time.perf_counter()
    polish_server.main()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"startup hung during stream init ({elapsed:.2f}s)"
    errors = [m for m in emitted if m.get("ok") is False]
    assert len(errors) == 1 and "did not answer" in errors[0].get("error", ""), emitted


def test_polish_server_startup_bounds_hung_warmup(tmp_path: Path, monkeypatch):
    import os
    import sys
    import time

    # Helper passes initial probes, set_prefix, and streaming init, then hangs on warmup.
    helper = tmp_path / "hung_warmup_pe.py"
    helper.write_text(
        "import json, sys, time\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'tokenize':\n"
        "        print(json.dumps({'ok': True, 'ids': [10, 20, 30]}), flush=True)\n"
        "    elif 'prefix' in req:\n"
        "        print(json.dumps({'ok': True, 'prefix_tokens': 4}), flush=True)\n"
        "    elif 'prompt' in req:\n"
        "        if 'warmup pass' in req['prompt']:\n"
        "            time.sleep(30)\n"
        f"        print(json.dumps({{'ok': True, 'text': {polish_server.ENGINE_PROBE_TEXT!r}, 'tokens': 4, 'prompt_tokens': 16, 'prefix_hit': False}}), flush=True)\n",
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    _write_fake_refiner_dir(model_dir)

    r_fd, w_fd = os.pipe()
    commands = [{"command": "warmup"}, {"command": "shutdown"}]
    os.write(w_fd, "".join(json.dumps(c) + "\n" for c in commands).encode("utf-8"))
    os.close(w_fd)

    emitted: list[dict] = []
    monkeypatch.setattr(polish_server, "emit", emitted.append)
    monkeypatch.setattr(polish_server, "isolate_protocol", lambda: None)
    monkeypatch.setattr(polish_server, "ENGINE_PROBE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(polish_server, "ENGINE_READY_TIMEOUT_S", 1.0)
    monkeypatch.setattr(
        polish_server,
        "engine_command",
        lambda *_a, **_kw: ([sys.executable, str(helper)], dict(os.environ)),
    )
    monkeypatch.setenv("PHONON_STREAM_REFINE", "1")
    monkeypatch.setenv("PHONON_IDLE_TRIM_S", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["polish_server.py", "--model", str(model_dir), "--revision", "test"],
    )

    t0 = time.perf_counter()
    with os.fdopen(r_fd, "r", encoding="utf-8") as proto_in:
        monkeypatch.setattr(polish_server, "PROTOCOL_IN", proto_in)
        polish_server.main()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"startup hung during warmup ({elapsed:.2f}s)"
    errors = [m for m in emitted if m.get("ok") is False]
    assert len(errors) == 1 and "warmup failed" in errors[0].get("error", ""), emitted


def test_polish_server_startup_bounds_hung_prime_after_warmup(tmp_path: Path, monkeypatch):
    import os
    import sys
    import time

    # Helper passes probes, set_prefix, streaming init, AND warmup, then hangs on
    # the mandatory startup prime check's tokenization (startup: true).
    helper = tmp_path / "hung_prime_pe.py"
    helper.write_text(
        "import json, sys, time\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "warmed = False\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'tokenize':\n"
        "        if warmed:\n"
        "            time.sleep(30)\n"
        "        print(json.dumps({'ok': True, 'ids': [10, 20, 30]}), flush=True)\n"
        "    elif 'prefix' in req:\n"
        "        print(json.dumps({'ok': True, 'prefix_tokens': 4}), flush=True)\n"
        "    elif 'prompt' in req:\n"
        "        if 'warmup pass' in req['prompt']:\n"
        "            warmed = True\n"
        f"        print(json.dumps({{'ok': True, 'text': {polish_server.ENGINE_PROBE_TEXT!r}, 'tokens': 4, 'prompt_tokens': 16, 'prefix_hit': False}}), flush=True)\n",
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    _write_fake_refiner_dir(model_dir)

    r_fd, w_fd = os.pipe()
    commands = [
        {"command": "warmup"},
        {"command": "run", "inputText": "hello fluid voice startup prime", "startup": True},
        {"command": "shutdown"},
    ]
    os.write(w_fd, "".join(json.dumps(c) + "\n" for c in commands).encode("utf-8"))
    os.close(w_fd)

    emitted: list[dict] = []
    monkeypatch.setattr(polish_server, "emit", emitted.append)
    monkeypatch.setattr(polish_server, "isolate_protocol", lambda: None)
    monkeypatch.setattr(polish_server, "ENGINE_PROBE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(polish_server, "ENGINE_READY_TIMEOUT_S", 1.0)
    monkeypatch.setattr(
        polish_server,
        "engine_command",
        lambda *_a, **_kw: ([sys.executable, str(helper)], dict(os.environ)),
    )
    monkeypatch.setenv("PHONON_STREAM_REFINE", "1")
    monkeypatch.setenv("PHONON_IDLE_TRIM_S", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["polish_server.py", "--model", str(model_dir), "--revision", "test"],
    )

    t0 = time.perf_counter()
    with os.fdopen(r_fd, "r", encoding="utf-8") as proto_in:
        monkeypatch.setattr(polish_server, "PROTOCOL_IN", proto_in)
        polish_server.main()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"startup hung during prime check ({elapsed:.2f}s)"
    ready_msgs = [m for m in emitted if (m.get("status") or {}).get("state") == "ready"]
    assert len(ready_msgs) == 1, emitted
    errors = [m for m in emitted if m.get("ok") is False]
    assert len(errors) == 1 and "did not answer" in errors[0].get("error", ""), emitted


def test_trim_idle_with_open_session_and_hung_pe_restarts_without_hanging(tmp_path: Path):
    import sys
    import time

    from sidecar.stream_decode import PeEngine

    # Fake pe helper: run 1 opens a session, then hangs on every subsequent request
    # (including both `close` and `trim`). `_trim_idle_state` must NOT block forever on
    # an untimed `close`; it must hit the bounded trim timeout, restart run 2, restore
    # the prefix, and leave both one-shot and session ops working.
    marker = tmp_path / "starts.txt"
    helper = tmp_path / "fake_hung_pe.py"
    helper.write_text(
        "import json, pathlib, sys, time\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "n = int(m.read_text()) + 1 if m.exists() else 1\n"
        "m.write_text(str(n))\n"
        "print(json.dumps({'ready': True, 'init_s': 0.01, 'bos_id': 1, 'eos_id': 2}), flush=True)\n"
        "prefix = ''\n"
        "opened = False\n"
        "sid = 0\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if n == 1 and opened:\n"
        "        time.sleep(30)\n"
        "    if 'prefix' in req and 'op' not in req:\n"
        "        prefix = req['prefix']\n"
        "        print(json.dumps({'ok': True, 'prefix_tokens': len(prefix.split())}), flush=True)\n"
        "    elif req.get('op') == 'open':\n"
        "        sid += 1\n"
        "        opened = True\n"
        "        print(json.dumps({'ok': True, 'session': sid, 'n': len(req['prefix'])}), flush=True)\n"
        "    elif req.get('op') == 'trim':\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "    elif 'prompt' in req:\n"
        "        print(json.dumps({'ok': True, 'text': f'run={n} prefix={prefix}', 'tokens': 2, 'prompt_tokens': 4, 'prefix_hit': bool(prefix)}), flush=True)\n",
        encoding="utf-8",
    )

    class FakeStream:
        def __init__(self, pe_eng):
            self.e = pe_eng
            self.resets = 0

        def reset(self):
            self.resets += 1

    eng = polish_server.RefinerEngine(
        str(tmp_path),
        {},
        command=[sys.executable, str(helper)],
        ready_timeout=5.0,
    )
    try:
        assert eng.set_prefix("sys prompt") == 2
        pe_eng = PeEngine(eng.call, [1, 10], {2})
        pe_eng.open()
        assert pe_eng.session == 1
        stream = FakeStream(pe_eng)

        t0 = time.perf_counter()
        polish_server._trim_idle_state(eng, stream, [1, 10], None, trim_timeout=0.15)
        elapsed = time.perf_counter() - t0
        assert elapsed < 3.0, f"trim_idle hung ({elapsed:.2f}s) instead of bounding close/trim"
        assert stream.resets == 1
        assert pe_eng.session == 0
        assert int(marker.read_text()) == 2

        gen = eng.generate("hello", max_tokens=16)
        assert gen["ok"] is True
        assert gen["text"] == "run=2 prefix=sys prompt"
        pe_eng.open()
        assert pe_eng.session == 1
    finally:
        eng.close()


def test_asr_server_cached_converted_model_uses_converted_models_dir(tmp_path: Path, monkeypatch):
    import hashlib

    from sidecar import asr_server, cache_gc, model_pins

    monkeypatch.setattr(cache_gc, "phonon_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(model_pins, "default_marker_dir", lambda: str(tmp_path / "markers"))
    repo = "Infatoshi/test-asr"
    rev = "abcdef123456"
    folder = tmp_path / "converted-models" / f"{repo.replace('/', '--')}@{rev}"
    folder.mkdir(parents=True)
    weights = b"weights-bytes"
    (folder / "model.safetensors").write_bytes(weights)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    sha = hashlib.sha256(weights).hexdigest()
    entry = {
        "mlx_layout": {"files": ["config.json"]},
        "converted": {"model.safetensors": {"size": len(weights), "sha256": sha}},
    }
    marker = model_pins._marker_path(str(tmp_path / "markers"), repo + "@converted")
    assert marker is not None
    assert not model_pins.check_snapshot(
        str(folder), rev, {"model.safetensors": entry["converted"]["model.safetensors"]}, marker, lambda _m: None
    )
    assert asr_server._cached_converted_dir(repo, rev, entry) == str(folder)


def test_metal_preview_stream_handles_bfloat16_chunk_without_pep3118_error():
    """Regression test: MLX bfloat16 chunks lack a PEP 3118 buffer format string."""
    from typing import cast

    import pytest

    class FakeBfloat16Array:
        dtype = "mlx.core.bfloat16"

        def __init__(self, data: np.ndarray):
            self._data = data

        def __array__(self, dtype=None):
            raise ValueError("'bfloat16' is not a valid PEP 3118 buffer format string")

        def astype(self, target_dtype):
            return self._data.astype(np.float32)

    seen: list[np.ndarray] = []

    class FakeMetal:
        max_mel = 8192
        model = type("M", (), {"preprocessor_config": type("P", (), {"sample_rate": 16000})()})()

        def transcribe_samples(self, window):
            seen.append(window)
            return pa_client.AlignedResult(text="ok", sentences=[])

    raw = FakeBfloat16Array(np.ones(3200, dtype=np.float32))
    # Negative control: direct np.asarray fails with the exact PEP 3118 error.
    with pytest.raises(ValueError, match="PEP 3118"):
        np.asarray(raw, dtype=np.float32)

    stream = pa_client._MetalPreviewStream(cast(pa_client.MetalParakeet, FakeMetal()))
    with stream:
        stream.add_audio(raw)
        assert stream.result.text == "ok"
    assert len(seen) == 1 and seen[0].dtype == np.float32 and seen[0].shape == (3200,)


def test_asr_server_stream_abandon_unblocks_trim(monkeypatch):
    import os
    import sys

    from sidecar import asr_server

    trimmed = []

    class FakeModel:
        def trim(self):
            trimmed.append("trimmed")
            return True

    class FakeSegStream:
        def __init__(self):
            self.fed = 0

        def feed(self, pcm, work=True):
            self.fed += len(pcm)
            return []

    r_fd, w_fd = os.pipe()
    commands = [
        {"cmd": "stream_start", "id": "p1", "segments": True},
        {"cmd": "trim"},  # must be skipped while segment stream p1 is open
        {"cmd": "stream_stop", "id": "p1"},  # preserves segment stream for normal stop
        {"cmd": "trim"},  # still skipped
        {"cmd": "stream_abandon", "id": "p1"},  # clears segment stream
        {"cmd": "trim"},  # now executes model.trim()
        {"cmd": "shutdown"},
    ]
    payload = "".join(json.dumps(c) + "\n" for c in commands).encode("utf-8")
    os.write(w_fd, payload)
    os.close(w_fd)

    emitted = []
    monkeypatch.setattr(asr_server, "emit", emitted.append)
    monkeypatch.setattr(asr_server, "model_source", lambda _m, _r: "/fake")
    monkeypatch.setattr(asr_server, "metal_asr_config", lambda: {"pa": "/fake/pa"})
    monkeypatch.setattr(
        asr_server, "load_metal_asr", lambda _cfg, _src: (FakeModel(), "fake metal")
    )
    monkeypatch.setattr(asr_server, "stream_transcriber", lambda _m, _req: FakeSegStream())
    monkeypatch.setenv("PHONON_IDLE_TRIM_S", "0")
    monkeypatch.setenv("PHONON_ASR_MODEL", "/fake")
    with os.fdopen(r_fd, "r", encoding="utf-8") as fake_stdin:
        monkeypatch.setattr(sys, "stdin", fake_stdin)
        asr_server.main()

    assert trimmed == ["trimmed"]
    # Normal stream_start and shutdown emitted, NO stray transcript emitted for abandoned p1.
    assert any(e.get("type") == "stream_started" and e.get("id") == "p1" for e in emitted)
    assert not any(e.get("type") == "result" and e.get("id") == "p1" for e in emitted)
