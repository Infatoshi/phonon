"""Adversarial offline benchmark & unit suite for remote_asr.py.

Tests client-side failure modes worse than production dogfooding incidents:
1. Alphabetical starvation (2,000 alphabetical terms hiding L/P/T/Z targets)
2. Typo-key poisoning (100 starred mishearing keys with canonical replacements)
3. Screen-term extraction (camelCase, snake_case, paths, URLs, overflow >24 items)
4. Corrupt / Unicode / duplicate dictionary resilience
5. Silence / click / fan-hum / DC-offset hallucination traps vs short quiet speech in long silence
"""
from __future__ import annotations

import array
import importlib.machinery
import importlib.util
import io
import json
import math
import random
import sys
import tempfile
import unittest
import wave
from pathlib import Path

DEFAULT_MODULE = Path(__file__).resolve().parents[1] / "sidecar" / "remote_asr.py"


def load_remote_asr(path: Path = DEFAULT_MODULE):
    loader = importlib.machinery.SourceFileLoader("remote_asr_under_test", str(path))
    spec = importlib.util.spec_from_loader("remote_asr_under_test", loader)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["remote_asr_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def make_wav(samples: list[int] | array.array, sr: int = 16000) -> bytes:
    arr = samples if isinstance(samples, array.array) else array.array("h", samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def clamp16(v: float) -> int:
    return max(-32767, min(32767, round(v)))


def synth_voiced_burst(duration_s: float, rms: float, sr: int = 16000) -> list[int]:
    """Synthetic speech-like multi-harmonic + AM envelope burst with exact target RMS."""
    n = round(duration_s * sr)
    raw = []
    for i in range(n):
        t = i / sr
        env = 0.65 + 0.35 * math.sin(2 * math.pi * 4.5 * t)
        sig = (
            0.55 * math.sin(2 * math.pi * 145.0 * t)
            + 0.30 * math.sin(2 * math.pi * 435.0 * t)
            + 0.15 * math.sin(2 * math.pi * 1160.0 * t)
        )
        raw.append(env * sig)
    cur_rms = math.sqrt(sum(x * x for x in raw) / max(1, n)) or 1.0
    scale = (rms * 32768.0) / cur_rms
    return [clamp16(x * scale) for x in raw]


def synth_room_noise(duration_s: float, rms: float, seed: int = 42, sr: int = 16000) -> list[int]:
    rng = random.Random(seed)
    n = round(duration_s * sr)
    raw = []
    acc = 0.0
    for _ in range(n):
        acc = 0.92 * acc + 0.08 * rng.uniform(-1.0, 1.0)
        raw.append(acc)
    cur_rms = math.sqrt(sum(x * x for x in raw) / max(1, n)) or 1.0
    scale = (rms * 32768.0) / cur_rms
    return [clamp16(x * scale) for x in raw]


class TestRemoteAsrAdversarial(unittest.TestCase):
    def setUp(self):
        self.mod = load_remote_asr()
        self.tmp = tempfile.TemporaryDirectory()
        self.dict_path = Path(self.tmp.name) / "dictionary.json"
        self.mod.DICT_PATH = self.dict_path
        self._reset_cache()

    def _reset_cache(self):
        if hasattr(self.mod, "_DICT_CACHE"):
            n = len(self.mod._DICT_CACHE)
            if n == 3:
                self.mod._DICT_CACHE = (None, [], {})
            elif n == 4:
                self.mod._DICT_CACHE = (None, [], {}, {})
            else:
                self.mod._DICT_CACHE = (None, [], {}, {}, set())

    def tearDown(self):
        self.tmp.cleanup()

    def _write_dict(self, entries: list[dict]):
        self.dict_path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
        self._reset_cache()

    def test_01_alphabetical_starvation_2000_terms(self):
        """2,000 alphabetical cmd=='terms' entries must NOT crowd out L/P/T/Z personal entries."""
        entries = [
            {"phrase": f"aTerm{i:04d}", "source": "phonon-term-list", "starred": False, "usage_count": 0}
            for i in range(400)
        ] + [
            {"phrase": "Lapis", "source": "wispr-flow:manual", "starred": False, "usage_count": 0},
            {"phrase": "Tetra", "source": "wispr-flow:manual", "starred": False, "usage_count": 76},
            {"phrase": "Zustand", "source": "wispr-flow:manual", "starred": True, "usage_count": 2},
            {"phrase": "Phonon", "source": "phonon-term-list", "starred": True, "usage_count": 0},
        ]
        self._write_dict(entries)
        alpha_terms = [f"a00_{i:04d}" for i in range(2000)]
        req = self.mod.shape_request(alpha_terms, [], {"max_vocab": 285, "topk": 6, "mode": "default"})
        for must_have in ("Lapis", "Tetra", "Zustand", "Phonon"):
            self.assertIn(must_have, req["vocab"], f"Starved out: {must_have}")

    def test_02_typo_key_poisoning_100_entries(self):
        """100 starred typo->replacement entries must emit ONLY canonical replacements, zero typo keys."""
        entries = []
        bad_keys = []
        for i in range(100):
            bad = f"bad typo key {i}"
            bad_keys.append(bad)
            entries.append(
                {
                    "phrase": bad,
                    "replacement": f"CanonicalTerm{i % 10}",
                    "source": "wispr-flow:cuda-eval-curated",
                    "starred": True,
                    "usage_count": 50,
                }
            )
        entries.append({"phrase": "Lapis", "source": "wispr-flow:manual", "starred": False, "usage_count": 0})
        self._write_dict(entries)
        req = self.mod.shape_request([], [], {"max_vocab": 64, "topk": 6, "mode": "default"})
        for bad in bad_keys:
            self.assertNotIn(bad, req["vocab"], f"Typo key leaked: {bad}")
        self.assertIn("CanonicalTerm0", req["vocab"])
        self.assertIn("Lapis", req["vocab"])

    def test_03_screen_camel_case_path_url_promotion(self):
        """Screen tokens with camelCase, paths, and URLs must promote rank-500 dictionary terms."""
        entries = [
            {"phrase": f"Personal{i:03d}", "source": "wispr-flow:manual", "starred": False, "usage_count": 1}
            for i in range(350)
        ] + [
            {"phrase": "Lapis", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            {"phrase": "Netherite", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            {"phrase": "Parakeet", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            {"phrase": "Cairn", "source": "phonon-term-list", "starred": False, "usage_count": 0},
        ]
        self._write_dict(entries)
        screen = [
            "LapisStudioView",
            "NetheriteChatPanel",
            "/opt/dev/parakeet_v2/cairn.py",
            "https://huggingface.co/Infatoshi",
        ]
        req = self.mod.shape_request([], screen, {"max_vocab": 64, "topk": 6, "mode": "default"})
        for expected in ("Lapis", "Netherite", "Parakeet", "Cairn"):
            self.assertIn(expected, req["vocab"][:10], f"Failed to promote {expected} from {screen}")

    def test_04_screen_overflow_past_24_tokens(self):
        """Noisy IDE screen context with 40 junk tokens before LapisStudio must still promote Lapis."""
        entries = [
            {"phrase": f"Personal{i:03d}", "source": "wispr-flow:manual", "starred": False, "usage_count": 1}
            for i in range(350)
        ] + [
            {"phrase": "Lapis", "source": "phonon-term-list", "starred": False, "usage_count": 0},
        ]
        self._write_dict(entries)
        screen = [f"hex_{i:04x}" for i in range(40)] + ["lapis-studio"]
        req = self.mod.shape_request([], screen, {"max_vocab": 64, "topk": 6, "mode": "default"})
        self.assertIn("Lapis", req["vocab"][:5], "Lapis past index 24 in screen_terms was missed")

    def test_05_corrupt_and_unicode_dictionary_resilience(self):
        """Corrupt JSON falls back cleanly to passed vocab; Unicode/None entries never crash."""
        self.dict_path.write_text("{corrupt json", encoding="utf-8")
        req = self.mod.shape_request(["Lapis", "CUDA"], ["SI"], {"max_vocab": 32})
        self.assertEqual(req["vocab"], ["Lapis", "CUDA"])

        self._write_dict(
            [
                {"phrase": None, "replacement": None},
                {"phrase": "   ", "starred": True},
                {"phrase": "café", "source": "wispr-flow:manual", "starred": True, "usage_count": 3},
                {"phrase": "Lapis", "source": "wispr-flow:manual", "starred": False, "usage_count": 0},
                {"phrase": "lapis", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            ]
        )
        req2 = self.mod.shape_request([], [], {"max_vocab": 32})
        self.assertIn("café", req2["vocab"])
        self.assertEqual(sum(1 for t in req2["vocab"] if t.lower() == "lapis"), 1)

    def test_06_silence_pure_zero_70s(self):
        wav = make_wav([0] * (70 * 16000))
        self.assertTrue(hasattr(self.mod, "_is_silence_wav"), "_is_silence_wav missing")
        silent, _ = self.mod._is_silence_wav(wav)
        self.assertTrue(silent)

    def test_07_silence_50_keyboard_clicks_70s(self):
        """70 s quiet room + 50 sharp 15 ms mechanical clicks (peak 0.25) must still gate as silence."""
        samples = synth_room_noise(70.0, rms=0.002, seed=7)
        for k in range(50):
            pos = int((k * 1.35 + 0.5) * 16000)
            for j in range(240):  # 15 ms impulse
                if pos + j < len(samples):
                    decay = math.exp(-j / 40.0)
                    samples[pos + j] = clamp16(samples[pos + j] + 0.25 * 32768.0 * decay * math.sin(j * 0.9))
        wav = make_wav(samples)
        silent, stat = self.mod._is_silence_wav(wav)
        self.assertTrue(silent, f"50-click silence escaped gate (stat={stat})")

    def test_08_silence_dc_offset_30s(self):
        """30 s dead silence with faulty +1200 int16 USB mic DC offset must gate as silence."""
        samples = [1200] * (30 * 16000)
        wav = make_wav(samples)
        silent, stat = self.mod._is_silence_wav(wav)
        self.assertTrue(silent, f"DC-offset silence escaped gate (stat={stat})")

    def test_09_silence_hvac_fan_hum_60s(self):
        """60 s steady 60 Hz + 120 Hz + pink fan hum at 0.0045 RMS must gate as silence."""
        samples = synth_room_noise(60.0, rms=0.0035, seed=11)
        for i in range(len(samples)):
            t = i / 16000.0
            hum = 0.0025 * 32768.0 * (0.7 * math.sin(2 * math.pi * 60.0 * t) + 0.3 * math.sin(2 * math.pi * 120.0 * t))
            samples[i] = clamp16(samples[i] + hum)
        wav = make_wav(samples)
        silent, stat = self.mod._is_silence_wav(wav)
        self.assertTrue(silent, f"HVAC fan hum escaped gate (stat={stat})")

    def test_10_short_speech_buried_in_15s_silence_not_dropped(self):
        """CRITICAL FALSE-POSITIVE TRAP: 0.6 s real speech + 15 s trailing silence (3.8% duty cycle) MUST NOT be dropped!"""
        speech = synth_voiced_burst(0.6, rms=0.045)
        trail = synth_room_noise(15.0, rms=0.001, seed=13)
        wav = make_wav(speech + trail)
        silent, stat = self.mod._is_silence_wav(wav)
        self.assertFalse(silent, f"0.6s speech in 15s silence was FALSE-DROPPED (stat={stat})")

    def test_11_single_quiet_word_in_12s_silence_not_dropped(self):
        """0.45 s quiet speech (0.015 RMS) + 12 s silence (3.6% duty cycle) MUST NOT be dropped."""
        speech = synth_voiced_burst(0.45, rms=0.015)
        lead = synth_room_noise(4.0, rms=0.001, seed=19)
        trail = synth_room_noise(8.0, rms=0.001, seed=23)
        wav = make_wav(lead + speech + trail)
        silent, stat = self.mod._is_silence_wav(wav)
        self.assertFalse(silent, f"0.45s quiet word in 12s silence was FALSE-DROPPED (stat={stat})")

    def test_12_very_quiet_2s_utterance_not_dropped(self):
        """2 s quiet whisper-level speech (0.009 RMS) MUST NOT be dropped."""
        speech = synth_voiced_burst(2.0, rms=0.009)
        wav = make_wav(speech)
        silent, stat = self.mod._is_silence_wav(wav)
        self.assertFalse(silent, f"Quiet 2s utterance was FALSE-DROPPED (stat={stat})")

    def test_13_draft_text_rescues_buried_lapis_at_rank_350(self):
        """At fast max_vocab=64 with no screen context, draft_text 'Labyrinth' must rescue rank-350 'Lapis'."""
        entries = [
            {"phrase": f"Personal{i:03d}", "source": "wispr-flow:manual", "starred": False, "usage_count": 2}
            for i in range(350)
        ] + [
            {"phrase": "Lapis", "source": "wispr-flow:manual", "starred": False, "usage_count": 0},
        ]
        self._write_dict(entries)
        req = self.mod.shape_request([], [], {"max_vocab": 64, "topk": 6}, draft_text="look inside of Labyrinth")
        self.assertIn("Lapis", req["vocab"], "Draft rescue missed Lapis at rank 350")
        self.assertLessEqual(len(req["vocab"]), 72)

    def test_14_draft_text_rescues_alias_without_leaking_typo(self):
        """Draft containing 'hugging base' must promote 'Hugging Face' without leaking 'hugging base'."""
        entries = [
            {"phrase": f"Personal{i:03d}", "source": "wispr-flow:manual", "starred": True, "usage_count": 10}
            for i in range(80)
        ] + [
            {"phrase": "hugging base", "replacement": "Hugging Face", "source": "wispr-flow:manual", "starred": False, "usage_count": 0},
        ]
        self._write_dict(entries)
        req = self.mod.shape_request([], [], {"max_vocab": 64, "topk": 6}, draft_text="push weights to hugging base")
        self.assertIn("Hugging Face", req["vocab"])
        self.assertNotIn("hugging base", req["vocab"])

    def test_15_common_english_words_never_inject_garbage_vocab(self):
        """Ordinary prose ('check my email, second delivery status') must NOT inject unrelated tech terms."""
        entries = [
            {"phrase": f"Starred{i:02d}", "source": "wispr-flow:manual", "starred": True, "usage_count": 5}
            for i in range(64)
        ] + [
            {"phrase": "Emrakul", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            {"phrase": "SpecDeck", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            {"phrase": "TikTok", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            {"phrase": "Deepgram", "source": "phonon-term-list", "starred": False, "usage_count": 0},
            {"phrase": "pallas", "source": "phonon-term-list", "starred": False, "usage_count": 0},
        ]
        self._write_dict(entries)
        req = self.mod.shape_request(
            [],
            [],
            {"max_vocab": 64, "topk": 6},
            draft_text="Okay so check my email I think it has been the second time my delivery status was updated in the past",
        )
        for junk in ("Emrakul", "SpecDeck", "TikTok", "Deepgram", "pallas"):
            self.assertNotIn(junk, req["vocab"], f"Common English word polluted vocab with {junk}")
        self.assertEqual(len(req["vocab"]), 64)

    def test_16_post_json_rejects_malformed_ports_without_fallback(self):
        """Out-of-range and non-numeric ports fail loudly instead of reaching HTTP setup."""
        for bad_url in ("http://127.0.0.1:99999/v1", "http://127.0.0.1:notaport/v1"):
            with self.subTest(bad_url=bad_url):
                with self.assertRaisesRegex(ValueError, f"invalid remote ASR endpoint URL {bad_url!r}") as ctx:
                    self.mod._post_json(bad_url, {}, timeout_s=1.0)
                self.assertIn("port", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
