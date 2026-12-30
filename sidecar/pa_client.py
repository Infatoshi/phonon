"""Metal Parakeet TDT for the ASR sidecar: a drop-in for asr_server.transcribe_samples(model, samples).

MetalParakeet(model) keeps one `pa WEIGHTS serve MAXMEL` process (get_logmel's log-mel, the encoder and the greedy
TDT decode, all on the GPU) and returns the same AlignedResult that parakeet-mlx's generate() builds, so
stream_asr.words_of and everything after it are unchanged. WEIGHTS is the pinned snapshot's model.safetensors (pa
rounds it to bf16 as the MLX app does and keeps it as fp16). Windows over capacity fall back to the MLX model, which
LightModel loads only then; a failed window, a helper that does not answer in time or a dead helper turn the helper
off for the rest of the session (one log line), so a failing GPU path never costs every window its failure time.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import select
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--mlx-community--parakeet-tdt-0.6b-v2/snapshots/"
    "8ae155301e23d820d82aa60d24817c900e69e487"
)
_PA_OP_PREWARM = 0xFFFFFFFC
_PA_OP_TRIM = 0xFFFFFFFD
_PA_HDR_V2_FLAG = 0x40000000
_LOW_MARGIN_ALT_THRESHOLD = 2.2
_RESCORE_NEAR_MISS_FLOOR = -3.0
_RESCORE_BORDERLINE_CEIL = 1.5


@dataclasses.dataclass
class _PreprocessConfig:
    sample_rate: int = 16000
    normalize: str = "per_feature"
    window_size: float = 0.025
    window_stride: float = 0.01
    window: str = "hann"
    features: int = 128
    n_fft: int = 512
    dither: float = 0.0
    pad_to: int = 0
    pad_value: float = 0.0
    preemph: float | None = 0.97
    mag_power: float = 2.0


@dataclasses.dataclass
class AlignedToken:
    id: int
    start: float
    duration: float
    confidence: float = 1.0
    text: str = ""
    margin: float | None = None
    runner_up_id: int | None = None
    alt: str | None = None

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclasses.dataclass
class AlignedSentence:
    text: str
    tokens: list
    start: float
    end: float
    duration: float
    confidence: float


@dataclasses.dataclass
class AlignedResult:
    text: str
    sentences: list
    asr_alternatives: list = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        self.text = self.text.strip()

    @property
    def tokens(self) -> list:
        return [token for sentence in self.sentences for token in sentence.tokens]


def _make_aligned_token(
    token_cls,
    tok_id: int,
    *,
    start: float,
    duration: float,
    confidence: float,
    text: str,
    margin: float | None = None,
    runner_up_id: int | None = None,
    alt: str | None = None,
):
    if token_cls is AlignedToken:
        return AlignedToken(
            tok_id,
            start=start,
            duration=duration,
            confidence=confidence,
            text=text,
            margin=margin,
            runner_up_id=runner_up_id,
            alt=alt,
        )
    tok = token_cls(
        tok_id,
        start=start,
        duration=duration,
        confidence=confidence,
        text=text,
    )
    for attr, val in (("margin", margin), ("runner_up_id", runner_up_id), ("alt", alt)):
        if val is not None:
            try:
                setattr(tok, attr, val)
            except AttributeError:
                pass
    return tok


def _aligned_token_cls():
    mod = sys.modules.get("parakeet_mlx.alignment")
    return getattr(mod, "AlignedToken", AlignedToken) if mod is not None else AlignedToken


def _decode_piece(token_id: int, vocabulary) -> str:
    if 0 <= token_id < len(vocabulary):
        piece = vocabulary[token_id]
        if piece == "<unk>":
            return ""
        return piece.replace("▁", " ")
    return ""


def _tokens_to_result(tokens: list) -> AlignedResult:
    sentences: list[AlignedSentence] = []
    cur: list = []
    for idx, tok in enumerate(tokens):
        cur.append(tok)
        text = tok.text
        is_punctuation = (
            "!" in text
            or "?" in text
            or "。" in text
            or "？" in text
            or "！" in text
            or (
                "." in text
                and (idx == len(tokens) - 1 or " " in tokens[idx + 1].text)
            )
        )
        if is_punctuation:
            sentences.append(_make_sentence(cur))
            cur = []
    if cur:
        sentences.append(_make_sentence(cur))
    full_text = "".join(s.text for s in sentences).strip()
    return AlignedResult(text=full_text, sentences=sentences)


def _make_sentence(tokens: list) -> AlignedSentence:
    ordered = sorted(tokens, key=lambda t: t.start)
    start = ordered[0].start
    end = ordered[-1].start + ordered[-1].duration
    confidences = np.array([t.confidence for t in ordered], dtype=np.float64)
    conf = float(np.exp(np.mean(np.log(confidences + 1e-10))))
    text = "".join(t.text for t in ordered)
    return AlignedSentence(
        text=text,
        tokens=ordered,
        start=start,
        end=end,
        duration=max(0.0, end - start),
        confidence=conf,
    )


def _clear_mlx_cache_if_loaded() -> None:
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        clear = getattr(mx, "clear_cache", None)
        if callable(clear):
            try:
                clear()
            except Exception:  # noqa: BLE001, S110 - best-effort cache trim
                pass


class LightModel:
    """What MetalParakeet needs from the model, from config.json alone (no MLX weights in memory): vocabulary,
    durations, time_ratio. The MLX model (preprocessor config, generate) loads lazily, only for the fallback."""

    def __init__(self, snap=SNAP):
        import json

        with open(f"{snap}/config.json") as f:
            c = json.load(f)
        self.snap = snap
        self.vocabulary = c["joint"]["vocabulary"]
        self.durations = c["decoding"]["durations"]
        p = c["preprocessor"]
        self._preprocessor_raw = dict(p)
        self.time_ratio = (
            c["encoder"]["subsampling_factor"]
            / p["sample_rate"]
            * int(p["window_stride"] * p["sample_rate"])
        )
        # Pure-Python preprocessor metadata so Metal ASR never imports parakeet_mlx or mlx on startup.
        names = {f.name for f in dataclasses.fields(_PreprocessConfig)}
        self.preprocessor_config = _PreprocessConfig(
            **{k: v for k, v in p.items() if k in names}
        )
        self._mlx_pre = None
        self._m = None

    def mlx_preprocessor_config(self):
        if self._mlx_pre is None:
            from parakeet_mlx.audio import PreprocessArgs

            names = {f.name for f in dataclasses.fields(PreprocessArgs)}
            self._mlx_pre = PreprocessArgs(
                **{k: v for k, v in self._preprocessor_raw.items() if k in names}
            )
        return self._mlx_pre

    def _full(self):
        if self._m is None:
            import mlx.core as mx
            from parakeet_mlx import from_pretrained

            mx.set_cache_limit(1 << 30)
            self._m = from_pretrained(self.snap)
        return self._m

    def evict(self) -> bool:
        """Drop a lazily-loaded MLX fallback model when Metal pa is active again."""
        if self._m is None:
            return False
        self._m = None
        gc.collect()
        _clear_mlx_cache_if_loaded()
        return True

    def generate(self, mel):
        return self._full().generate(mel)

    def __getattr__(self, name):
        # anything else (transcribe, transcribe_stream, ...): the MLX model, loaded lazily
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._full(), name)


def _as_float32_array(chunk) -> np.ndarray:
    """Convert audio chunks (including MLX bfloat16 arrays) to float32 ndarray.

    MLX bfloat16 arrays do not expose a PEP 3118 buffer format string, so
    np.asarray(chunk, dtype=np.float32) raises ValueError unless cast first.
    """
    if not isinstance(chunk, np.ndarray) and hasattr(chunk, "astype"):
        dtype_name = str(getattr(chunk, "dtype", ""))
        if "bfloat16" in dtype_name:
            mx = sys.modules.get("mlx.core")
            target_dtype = mx.float32 if mx is not None else np.float32
            chunk = chunk.astype(target_dtype)
    return np.asarray(chunk, dtype=np.float32)


class _MetalPreviewStream:
    """Drop-in context manager for model.transcribe_stream() backed by MetalParakeet.

    Used by startup warmup_stream and non-segment streaming (<16 GB Macs) so neither path
    falls through LightModel.__getattr__ and loads a second 1.24 GB MLX copy of Parakeet.
    """

    accepts_numpy = True

    def __init__(self, metal: MetalParakeet):
        self._metal = metal
        self._chunks: list[np.ndarray] = []
        self._total = 0
        self._prefix_text = ""
        self.result = AlignedResult(text="", sentences=[])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._chunks.clear()
        self._total = 0
        self._prefix_text = ""
        return False

    def add_audio(self, chunk) -> None:
        arr = _as_float32_array(chunk).reshape(-1)
        if arr.size == 0:
            return
        self._chunks.append(arr)
        self._total += arr.size
        sr = getattr(self._metal.model.preprocessor_config, "sample_rate", 16000)
        # Stay under Metal pa's 82 s window cap by committing the current text past 75 s.
        max_samples = min(int(75.0 * sr), max(1600, self._metal.max_mel * 160 - 272))
        if self._total > max_samples:
            if self.result.text:
                self._prefix_text = self.result.text
            self._chunks = [arr]
            self._total = arr.size
        window = self._chunks[0] if len(self._chunks) == 1 else np.concatenate(self._chunks)
        res = self._metal.transcribe_samples(window)
        text = (getattr(res, "text", "") or "").strip()
        if self._prefix_text:
            text = f"{self._prefix_text} {text}".strip() if text else self._prefix_text
        self.result = AlignedResult(text=text, sentences=getattr(res, "sentences", []))


class MetalParakeet:
    def __init__(
        self,
        model,
        weights=f"{HERE}/data/pk.bin",
        pa=f"{HERE}/bin/pa",
        max_mel=8192,
        env=None,
        gpu_mel=True,
        log=None,
        rewrite="boosted",
        pa_dir=None,
        timeout_s=None,
        max_restarts=2,
        rescore=None,
        rescore_timeout_s=1.5,
    ):
        """weights: the Parakeet snapshot's model.safetensors (pa converts it at startup) or an exported .bin;
        pa_dir: pa.metal and melfb.npy (default: the dev layout, the directory above bin/pa); rewrite: boosted
        (default, the ASR lane's cb446: only committed walks a bonus pushed take the dictionary spelling,
        tdt_decode.detok --rewrite boosted), all, none. Dictionary boosting starts off; set_terms turns it on.
        A window over capacity is answered on the MLX model (loaded on first use). Transient failures (timeout
        under GPU contention, helper exit) answer that window on MLX and respawn the helper up to max_restarts
        consecutive times (re-sending any active dictionary); exceeding max_restarts latches Metal ASR off for
        the rest of the session. rescore (default: PHONON_ASR_RESCORE, on unless "0"): the greedy decode runs
        unboosted and dictionary terms come from acoustic span rescoring after it (asr_terms); off: the in-decode
        trie boosting."""
        if rescore is None:
            rescore = os.environ.get("PHONON_ASR_RESCORE", "1").strip() not in (
                "0",
                "false",
                "off",
                "",
            )
        if timeout_s is None:
            try:
                timeout_s = float(os.environ.get("PHONON_PA_TIMEOUT_S", "4.0"))
            except ValueError:
                timeout_s = 4.0
        self.rescore = bool(rescore)
        self.entries, self.screen_terms = [], []
        self.last_rescore = []  # per window: (heard text, term, score heard, score cand, replaced)
        self.last_alternatives = []  # close-margin acoustic rescore near-misses / borderline swaps
        self._encode = None
        self.model = model  # LightModel (or a parakeet-mlx model): vocabulary, durations, time_ratio, fallback
        self.max_mel = max_mel  # 8192 mel frames = 81.9 s (encoder 1024 frames)
        self.gpu_mel = gpu_mel  # send the samples: pa computes get_logmel's log-mel on the GPU (melfb.npy)
        # per window: an answer later than this means a stuck GPU path
        self.timeout_s = float(timeout_s)
        self.rescore_timeout_s = float(rescore_timeout_s)
        self.pa_bin = pa
        self._weights = weights
        self._max_restarts = max(0, int(max_restarts))
        self._consecutive_failures = 0
        # per call JSON lines: samples, frames, path, GPU / wall ms; open for the session
        self.log = open(log, "a") if log else None  # noqa: SIM115
        self.dead = False
        self._pa_env = dict(
            os.environ,
            PA_DIR=pa_dir or os.path.dirname(os.path.abspath(pa)) + "/..",
            **(env or {}),
        )
        self.terms, self.rewrite = None, rewrite
        self.p = self._spawn()
        self.last_ms = (0.0, 0.0, 0.0)
        self.last_spans, self.last_boost = [], (0, 0)
        self._supports_trim = True
        self._supports_prewarm = True
        self._proto_v2 = False

    def _spawn(self):
        return subprocess.Popen(
            [self.pa_bin, self._weights, "serve", str(self.max_mel)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=self._pa_env,
        )

    def __getattr__(self, name):
        # preprocessor_config, transcribe, transcribe_stream, ...: the model's
        if name in (
            "model",
            "p",
            "log",
            "last_ms",
            "max_mel",
            "gpu_mel",
            "terms",
            "rewrite",
            "last_spans",
            "last_boost",
            "dead",
            "timeout_s",
            "rescore_timeout_s",
            "pa_bin",
            "_weights",
            "_pa_env",
            "_max_restarts",
            "_consecutive_failures",
            "rescore",
            "entries",
            "screen_terms",
            "last_rescore",
            "last_alternatives",
            "_encode",
            "_supports_trim",
            "_supports_prewarm",
            "_proto_v2",
        ):
            raise AttributeError(name)
        return getattr(self.model, name)

    def transcribe_stream(self, context_size=(128, 64)):
        """Stream preview via Metal pa when active; delegate to MLX only if pa is dead."""
        if self.dead:
            return self.model.transcribe_stream(context_size=context_size)
        return _MetalPreviewStream(self)

    def trim(self) -> bool:
        """Mark pa's Metal arena volatile/compact and evict any lazily-loaded MLX fallback."""
        evicted = False
        if hasattr(self.model, "evict"):
            evicted = bool(self.model.evict())
        else:
            _clear_mlx_cache_if_loaded()
        if self.dead or not self._supports_trim or self.p is None or self.p.poll() is not None:
            return evicted
        try:
            self.p.stdin.write(struct.pack("<I", _PA_OP_TRIM))
            self.p.stdin.flush()
            (status,) = struct.unpack("<I", self._read(4, first=True, timeout_s=1.0))
            return status == 0 or evicted
        except Exception:  # noqa: BLE001 - older pa helper without trim opcode
            self._supports_trim = False
            self._stop_proc(stuck=True)
            self.p = None
            return evicted

    def prewarm(self, timeout_s: float = 1.5) -> bool:
        """Key-down prewarm: restore abuf non-volatile and advise the OS to page in mmapped weights
        while the user starts speaking so swap page-in overlaps with speech (0 ms at key-up).
        Only sends _PA_OP_PREWARM when the helper is confirmed v2; respawns a stopped helper."""
        if self.dead or not getattr(self, "_supports_prewarm", True):
            return False
        if self.p is None or self.p.poll() is not None:
            try:
                self.p = self._spawn()
                if self.terms and not self.rescore:
                    saved_terms = list(self.terms)
                    self.set_terms(saved_terms, entries=list(self.entries))
            except Exception:  # noqa: BLE001
                self.p = None
                return False
        if not getattr(self, "_proto_v2", False):
            return True
        try:
            self.p.stdin.write(struct.pack("<I", _PA_OP_PREWARM))
            self.p.stdin.flush()
            (status,) = struct.unpack("<I", self._read(4, first=True, timeout_s=timeout_s))
            if status != 0:
                self._stop_proc(stuck=True)
                self.p = None
                return False
            return True
        except Exception:  # noqa: BLE001 - swapped-out stall or broken pipe: reset early before key-up
            self._stop_proc(stuck=True)
            self.p = None
            return False

    def set_terms(self, terms, entries=None):
        """Use these dictionary terms (canonical spellings) from the next window on; an empty list turns the
        dictionary off. entries: the same terms with their spoken forms ({"term", "spoken_forms"} or VocabEntry);
        terms missing from entries count as entries without spoken forms. Rescoring mode keeps them for the
        after-decode rescoring (the helper's decode stays unboosted); otherwise the helper boosts them in-decode.
        Returns a line for the log. The MLX fallback does not boost."""
        asr_terms = _asr_terms()
        terms = [t for t in dict.fromkeys(str(t).strip() for t in terms or ()) if t]
        ents = [asr_terms._entry(e) for e in entries or ()]
        ents = [e for e in ents if e.term]
        known = {e.term.lower() for e in ents}
        ents += [asr_terms.VocabEntry(t) for t in terms if t.lower() not in known]
        if self.dead:
            return "dictionary not applied: Metal ASR is off"
        self.entries = ents
        if self.rescore:
            self.terms = terms or None
            n = len(asr_terms.merge_vocabulary(ents, max_terms=None))
            if not ents:
                return "dictionary rescoring off"
            return f"dictionary rescoring {n} of {len(ents)} terms (acoustic span rescoring)"
        if self.p is None:
            self.p = self._spawn()
        flat = asr_terms.flat_trie(self.model.vocabulary, terms) if terms else None
        words = flat if flat is not None else np.zeros(0, dtype=np.uint32)
        try:
            self.p.stdin.write(
                struct.pack("<2I", 0xFFFFFFFF, len(words))
                + words.astype("<u4").tobytes()
            )
            self.p.stdin.flush()
            (st,) = struct.unpack("<I", self._read(4, first=True))
        except Exception as ex:  # noqa: BLE001  (the helper exited or did not answer)
            self._off(f"dictionary: {ex!r}", stuck=isinstance(ex, TimeoutError))
            return "dictionary not applied: Metal ASR is off"
        if st != 0:
            return f"dictionary of {len(terms)} terms refused ({'too large' if st == 1 else 'malformed'})"
        self.terms = terms if flat is not None else None
        if not self.terms:
            return "dictionary boosting off"
        return f"dictionary boosting {len(terms)} terms ({len(words) * 4 // 1024} KB)"

    def set_screen_terms(self, screen_terms):
        """Terms read off the screen for the dictation under way: rescoring candidates beside the dictionary
        until replaced or cleared ([]). Returns a line for the log."""
        self.screen_terms = [
            t for t in dict.fromkeys(str(t).strip() for t in screen_terms or ()) if t
        ]
        if not self.screen_terms:
            return "screen terms cleared"
        if not self.rescore:
            return f"{len(self.screen_terms)} screen terms kept (rescoring is off: not used)"
        return f"{len(self.screen_terms)} screen terms for this dictation"

    def rescore_vocabulary(self):
        """The rescoring vocabulary: all deduplicated dictionary entries and this dictation's screen terms.
        Post-greedy candidate matching is pure Python and caps acoustic rescoring at max_candidates per window,
        so no alphabetical dictionary truncation is needed."""
        return _asr_terms().merge_vocabulary(
            self.entries, self.screen_terms, max_terms=None
        )

    def rescore_spans(self, jobs, timeout_s=None):
        """jobs: (f_start, f_end, prefix tokens, heard tokens, candidate tokens) over the last decoded window ->
        [(log P(heard), log P(cand))] from pa (request 0xFFFFFFFE), or None when the helper is off or fails (a
        failure turns rescoring off for the session: see _rescore_failed)."""
        if self.dead or self.p is None:
            return None
        jobs = list(jobs)
        if not jobs:
            return []
        parts = [struct.pack("<2I", 0xFFFFFFFE, len(jobs))]
        for f0, f1, prefix, heard, cand in jobs:
            parts.append(struct.pack("<2I", int(f0), int(f1)))
            for seq in (prefix, heard, cand):
                seq = np.asarray(seq, dtype="<u4")
                parts.append(struct.pack("<I", len(seq)) + seq.tobytes())
        try:
            self.p.stdin.write(b"".join(parts))
            self.p.stdin.flush()
            raw = self._read(
                4, first=True, timeout_s=timeout_s or self.rescore_timeout_s
            ) + self._read(8 * len(jobs) - 4)
        except Exception as ex:  # noqa: BLE001  (the helper exited, its pipe broke or it did not answer)
            self._rescore_failed(ex)
            return None
        sc = np.frombuffer(raw, dtype="<f4").reshape(len(jobs), 2)
        return [(float(a), float(b)) for a, b in sc]

    def _rescore_failed(self, ex):
        """Rescoring off for the rest of the session, once: a helper that does not answer it (an older pa reads
        the request as a decode of 2 G samples and waits for them) costs one timeout, not one per window. Its
        pipe is out of step, so it is stopped; the next window respawns it and, rescoring being off, sends the
        dictionary as in-decode boosting. Not a decode failure: the window keeps its transcript and the restart
        budget is untouched."""
        if not self.rescore:
            return
        self.rescore = False
        print(
            f"pa_client: dictionary rescoring off for this session (rescore: {ex!r}); "
            "boosting the dictionary in the decode instead",
            file=sys.stderr,
        )
        self._stop_proc(stuck=True)
        self.p = None

    def _probe_rescore(self):
        """One invalid job (answered with -inf, never scored): a helper without rescoring does not answer."""
        if self.rescore and not self.dead and self.p is not None:
            self.rescore_spans([(0, 0, [], [], [])])

    def rescore_rows(self, rows, n_frames):
        """Dictionary terms into the greedy decode's rows: exact spoken forms first, then acoustic rescoring of the
        spans that look like a term. -> [(row start, row end, text)], sorted, non-overlapping (the rows'
        trailing punctuation stays outside); self.last_rescore keeps each rescored span's scores and
        self.last_alternatives records close-margin near-misses [-3.0, 0.0) and borderline replacements [0.0, 1.5]
        so downstream LFM3 can adjudicate with full sentence semantics."""
        self.last_rescore = []
        self.last_alternatives = []
        vocab = self.rescore_vocabulary()
        if not vocab or not rows:
            return []
        at = _asr_terms()
        voc = self.model.vocabulary
        words = at.align_words(
            rows,
            voc,
            n_frames,
            tuple(getattr(self.model, "durations", (0, 1, 2, 3, 4))),
        )
        reps = []
        locked = set()
        for r in at.apply_spoken_forms(words, vocab):
            a, b = words[r.w_start], words[r.w_end - 1]
            if b.t_end > a.t_start:
                reps.append((a.t_start, b.t_end, r.text))
                locked.update(range(r.w_start, r.w_end))
        if self._encode is None:
            enc, unk = at.bpe_encoder(voc)

            def encode(text):  # no candidate for a spelling the vocabulary cannot write
                ids = enc(text)
                return [] if unk in ids else ids

            self._encode = encode
        cands = [
            c
            for c in at.find_rescore_candidates(
                words, vocab, encode=self._encode, skip=locked
            )
            if c.cand and c.heard and c.f_end > c.f_start
        ]
        if cands:
            toks = [r[0] for r in rows]
            scores = self.rescore_spans(
                [
                    (c.f_start, c.f_end, toks[: c.t_start], c.heard, c.cand)
                    for c in cands
                ]
            )
            boost = at.boost_nats()
            eng = at.english_words()
            for c, sc in zip(cands, scores or ()):
                is_short = len(at._alnum(c.text)) <= 4
                diff = at.rescore_margin(
                    sc[0], sc[1], len(c.cand), boost, short_term=is_short
                )
                heard = " ".join(w.text for w in words[c.w_start : c.w_end])
                if diff is None:
                    self.last_rescore.append((heard, c.text, sc[0], sc[1], False))
                    continue
                raw_delta = sc[1] - sc[0]
                span_confs = [rows[k][3] for k in range(c.t_start, min(c.t_end, len(rows)))]
                span_conf = round(min(span_confs), 4) if span_confs else None
                span_words = words[c.w_start : c.w_end]
                heard_single_common = (
                    len(span_words) == 1
                    and at._core(span_words[0].text).lower() in eng
                )
                # Anti-snap guard: a valid single common English word that only cleared on synthetic
                # boost (raw logP < heard and margin < 1.5 nats) stays unreplaced and goes to LFM3.
                if diff >= 0.0 and heard_single_common and diff < _RESCORE_BORDERLINE_CEIL and raw_delta < 0.0:
                    ok = False
                    self.last_alternatives.append(
                        {
                            "span": heard,
                            "alt": c.text,
                            "margin": round(diff, 2),
                            "delta_logp": round(raw_delta, 2),
                            "conf": span_conf,
                            "source": "rescore_near_miss",
                        }
                    )
                else:
                    ok = diff >= 0.0
                    if not ok and _RESCORE_NEAR_MISS_FLOOR <= diff < 0.0:
                        self.last_alternatives.append(
                            {
                                "span": heard,
                                "alt": c.text,
                                "margin": round(diff, 2),
                                "delta_logp": round(raw_delta, 2),
                                "conf": span_conf,
                                "source": "rescore_near_miss",
                            }
                        )
                    elif ok and 0.0 <= diff <= _RESCORE_BORDERLINE_CEIL:
                        self.last_alternatives.append(
                            {
                                "span": c.text,
                                "alt": heard,
                                "margin": round(diff, 2),
                                "delta_logp": round(raw_delta, 2),
                                "conf": span_conf,
                                "source": "rescore_borderline",
                            }
                        )
                self.last_rescore.append((heard, c.text, sc[0], sc[1], ok))
                if ok:
                    reps.append((c.t_start, c.t_end, c.text))
        return sorted(reps)

    def warmup(self):
        """One short window: the Metal pipelines and the weight pages ready before the first dictation."""
        self.transcribe_samples(np.zeros(16000, dtype=np.float32))

    def self_test(self, budget_ms=250.0, load=True, load_budget_ms=1000.0):
        """Startup gate: 1 s windows through the helper itself (not the fallback): a cold one, a warm one that
        must take under budget_ms of helper wall time, then one while `pa busy` (another process) keeps 16
        threadgroups spinning on the GPU, as the refiner's persistent kernel does during a dictation, which must
        answer within load_budget_ms (a stall guard: a shared GPU only slows the decode, and MLX would share it
        too). Returns (passed, warm window ms); on a failure the caller stays on MLX, so a Mac that cannot run
        the decode under load finds out at startup, not mid-dictation."""
        x = (np.random.default_rng(0).standard_normal(16000) * 0.01).astype(np.float32)
        busy = None
        try:
            for _ in range(2):
                if self.tokens(x, samples=True) is None:
                    return False, self.last_ms[2]
            warm = self.last_ms[2]
            self._probe_rescore()
            if self.p is None and not self.dead:  # the probe stopped a helper that cannot rescore
                self.p = self._spawn()
            if not load:
                return warm < budget_ms, warm
            busy = self._busy()
            if self.tokens(x, samples=True) is None:
                return False, warm
            loaded = self.last_ms[2]
            print(
                f"pa_client: self-test {warm:.1f} ms, {loaded:.1f} ms under load",
                file=sys.stderr,
            )
            return warm < budget_ms and loaded < load_budget_ms, warm
        except Exception as ex:  # noqa: BLE001  (the helper exited or did not answer)
            self._off(f"self-test: {ex!r}", stuck=isinstance(ex, TimeoutError))
            return False, -1.0
        finally:
            if busy is not None:
                busy.kill()
                busy.wait()

    def _busy(self, wait_s=5.0):
        """`pa busy 16 10`: the self-test's concurrent GPU load, started and running (or None if it fails to)."""
        try:
            b = subprocess.Popen(
                [self.pa_bin, "busy", "16", "10"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return None
        if select.select([b.stdout], [], [], wait_s)[0]:
            b.stdout.readline()  # "busy: running"
        return b

    def close(self):
        if self.p is not None and self.p.poll() is None:
            try:
                self.p.stdin.write(struct.pack("<I", 0))
                self.p.stdin.flush()
                self.p.wait(timeout=10)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()

    def _stop_proc(self, stuck=False):
        if self.p is None:
            return
        try:
            if stuck:
                self.p.kill()
                self.p.wait()
            else:
                self.close()
        except Exception as ex:  # noqa: BLE001  (already gone)
            print(f"pa_client: stopping the helper: {ex!r}", file=sys.stderr)

    def _off(self, why, stuck=False):
        """Sticky fallback: the helper stays off for the rest of the session (logged once) and is stopped (killed
        when stuck), so a failing GPU path costs one window, not every window."""
        if self.dead:
            return
        self.dead = True
        print(
            f"pa_client: Metal ASR off for this session ({why}); transcribing on MLX",
            file=sys.stderr,
        )
        self._stop_proc(stuck=stuck)

    def _recover_or_off(self, why, stuck=False):
        """Fall back to MLX for this window and either schedule a helper respawn or latch off once
        consecutive failures exceed max_restarts."""
        self._consecutive_failures += 1
        if self._consecutive_failures > self._max_restarts:
            self._off(why, stuck=stuck)
            return
        self._stop_proc(stuck=stuck)
        self.p = None
        print(
            f"pa_client: Metal ASR window fell back to MLX ({why}); will restart helper "
            f"({self._consecutive_failures}/{self._max_restarts})",
            file=sys.stderr,
        )

    def _timeout_for(self, frames):
        """Scale timeout smoothly: short windows detect swap/GPU stalls fast (4 s default),
        medium windows get 8 s, long meeting spans (>20 s) get 20 s."""
        if frames > 2000:
            return max(self.timeout_s, 20.0)
        if frames > 800:
            return max(self.timeout_s, 8.0)
        return self.timeout_s

    def _read(self, n, first=False, timeout_s=None):
        """n bytes of the helper's answer. first (an answer's first bytes; the pipe's buffer is empty then):
        raises TimeoutError when nothing arrives within timeout_s (a stuck GPU path)."""
        wait_s = self.timeout_s if timeout_s is None else timeout_s
        if first and not select.select([self.p.stdout], [], [], wait_s)[0]:
            raise TimeoutError(f"no answer from pa in {wait_s:g} s")
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise EOFError("pa exited")
        return b

    def tokens(self, mel: np.ndarray, samples: bool = False, timeout_s=None):
        """mel [n, 128] float32 (or samples [n] float32 with samples=True) -> rows, or None when pa could not
        answer the window. v2 helpers return 6-tuples (token, dur_idx, frame, conf, top2_margin, runner_up_id);
        legacy v1 helpers return 4-tuples (token, dur_idx, frame, conf)."""
        n = mel.shape[0]
        head = struct.pack("<I", (n | 0x80000000) if samples else n)
        self.p.stdin.write(head + np.ascontiguousarray(mel, dtype=np.float32).tobytes())
        self.p.stdin.flush()
        (hdr,) = struct.unpack("<I", self._read(4, first=True, timeout_s=timeout_s))
        rows = []
        if hdr != 0xFFFFFFFF:
            if hdr & _PA_HDR_V2_FLAG:
                self._proto_v2 = True
                cnt = hdr & 0x3FFFFFFF
                raw = (
                    np.frombuffer(self._read(24 * cnt), dtype="<u4").reshape(cnt, 6)
                    if cnt
                    else np.zeros((0, 6), np.uint32)
                )
                conf = raw[:, 3].copy().view("<f4")
                margin = raw[:, 4].copy().view("<f4")
                rows = [
                    (
                        int(t),
                        int(d),
                        int(s),
                        float(c),
                        float(mg),
                        None if int(r2) == 0xFFFFFFFF else int(r2),
                    )
                    for (t, d, s, _, _, r2), c, mg in zip(raw, conf, margin)
                ]
            else:
                cnt = hdr
                raw = (
                    np.frombuffer(self._read(16 * cnt), dtype="<u4").reshape(cnt, 4)
                    if cnt
                    else np.zeros((0, 4), np.uint32)
                )
                conf = raw[:, 3].copy().view("<f4")
                rows = [
                    (int(t), int(d), int(s), float(c))
                    for (t, d, s, _), c in zip(raw, conf)
                ]
        self.last_ms = struct.unpack("<3f", self._read(12))
        # committed dictionary spans, then flips / rollbacks
        (nsp,) = struct.unpack("<I", self._read(4))
        sp = (
            np.frombuffer(self._read(16 * nsp), dtype="<u4").reshape(nsp, 4)
            if nsp
            else np.zeros((0, 4), np.uint32)
        )
        self.last_spans = [tuple(int(x) for x in s) for s in sp]
        self.last_boost = struct.unpack("<2I", self._read(8))
        return None if hdr == 0xFFFFFFFF else rows

    def metal_rows(self, samples, frames, mel_rows=None):
        """The helper's rows for one window, or None for the MLX path: over capacity, or the helper is off.
        Transient timeouts or helper exits respawn pa up to max_restarts consecutive times (re-sending any
        active dictionary); repeated failures latch Metal ASR off for the session."""
        if frames > self.max_mel or self.dead:
            return None
        try:
            if self.p is None:
                self.p = self._spawn()
                if self.terms and not self.rescore:
                    saved_terms = list(self.terms)
                    self.set_terms(saved_terms, entries=list(self.entries))
                    if self.dead:
                        return None
            wait_s = self._timeout_for(frames)
            rows = (
                self.tokens(samples, samples=True, timeout_s=wait_s)
                if self.gpu_mel
                else self.tokens(mel_rows(), timeout_s=wait_s)
            )
        except Exception as ex:  # noqa: BLE001  (the helper exited, its pipe broke or it did not answer)
            self._recover_or_off(
                f"helper failed: {ex!r}", stuck=isinstance(ex, TimeoutError)
            )
            return None
        if rows is None:  # a window within capacity that pa could not decode
            self._recover_or_off("pa could not decode a window")
            return None
        if self._consecutive_failures > 0 and hasattr(self.model, "evict"):
            # Recovered after a transient MLX fallback: drop the duplicate MLX weights.
            self.model.evict()
        self._consecutive_failures = 0
        return rows

    def _transcribe_long_metal(self, samples: np.ndarray):
        """Chunk audio longer than pa's window capacity across pa so MLX is not dual-loaded."""
        sr = getattr(self.model.preprocessor_config, "sample_rate", 16000)
        max_chunk = min(int(75.0 * sr), max(1600, self.max_mel * 160 - 272))
        token_cls = _aligned_token_cls()
        all_tokens = []
        all_alternatives = []
        offset = 0
        while offset < len(samples):
            chunk = samples[offset : offset + max_chunk]
            res = self.transcribe_samples(chunk)
            if self.dead:
                return self._mlx_fallback(samples)
            all_alternatives.extend(getattr(res, "asr_alternatives", None) or [])
            shift_s = offset / sr
            for sent in getattr(res, "sentences", None) or []:
                for tok in getattr(sent, "tokens", None) or []:
                    all_tokens.append(
                        _make_aligned_token(
                            token_cls,
                            tok.id,
                            start=tok.start + shift_s,
                            duration=tok.duration,
                            confidence=tok.confidence,
                            text=tok.text,
                            margin=getattr(tok, "margin", None),
                            runner_up_id=getattr(tok, "runner_up_id", None),
                            alt=getattr(tok, "alt", None),
                        )
                    )
            offset += max_chunk
        out = _tokens_to_result(all_tokens)
        out.asr_alternatives = all_alternatives
        return out

    def _mlx_fallback(self, samples: np.ndarray):
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        m = self.model
        pre = (
            m.mlx_preprocessor_config()
            if hasattr(m, "mlx_preprocessor_config")
            else m.preprocessor_config
        )
        return m.generate(get_logmel(mx.array(samples, dtype=mx.float32), pre))[0]

    def transcribe_samples(self, samples):
        m = self.model
        samples = _as_float32_array(samples).reshape(-1)
        if len(samples) < 1600:  # as asr_server.transcribe_samples
            samples = np.concatenate(
                [samples, np.zeros(1600 - len(samples), dtype=np.float32)]
            )
        frames = (len(samples) + 272) // 160  # get_logmel's frame count
        if frames > self.max_mel and not self.dead:
            return self._transcribe_long_metal(samples)

        def mel_rows():
            import mlx.core as mx
            from parakeet_mlx.audio import get_logmel

            pre = (
                m.mlx_preprocessor_config()
                if hasattr(m, "mlx_preprocessor_config")
                else m.preprocessor_config
            )
            mel = get_logmel(mx.array(samples, dtype=mx.float32), pre)
            return np.array(mel[0] if mel.ndim == 3 else mel, dtype=np.float32)

        rows = self.metal_rows(samples, frames, mel_rows)
        if self.log:
            import json

            self.log.write(
                json.dumps(
                    {
                        "samples": len(samples),
                        "frames": int(frames),
                        "path": "metal" if rows is not None else "mlx",
                        "enc_ms": round(self.last_ms[0], 3),
                        "dec_ms": round(self.last_ms[1], 3),
                        "pa_wall_ms": round(self.last_ms[2], 3),
                    }
                )
                + "\n"
            )
            self.log.flush()
        if rows is None:  # over capacity, or the helper is off: the MLX path
            return self._mlx_fallback(samples)
        tr = m.time_ratio
        token_cls = _aligned_token_cls()
        hyp = []
        for row in rows:
            t, d, s, c = row[:4]
            mg = row[4] if len(row) > 4 else None
            r2 = row[5] if len(row) > 5 else None
            alt_piece = (
                _decode_piece(r2, m.vocabulary)
                if (mg is not None and mg < _LOW_MARGIN_ALT_THRESHOLD and r2 is not None)
                else None
            )
            hyp.append(
                _make_aligned_token(
                    token_cls,
                    t,
                    start=s * tr,
                    duration=m.durations[d] * tr,
                    confidence=c,
                    text=_decode_piece(t, m.vocabulary),
                    margin=mg,
                    runner_up_id=r2,
                    alt=alt_piece,
                )
            )
        self.last_alternatives = []
        if getattr(self, "rescore", False):
            try:
                reps = self.rescore_rows(rows, _encoder_frames(frames))
            except Exception as ex:  # noqa: BLE001  (rescoring must never cost the window its transcript)
                print(f"pa_client: rescoring skipped: {ex!r}", file=sys.stderr)
                reps = []
            hyp = _rewrite(hyp, reps, m.vocabulary)
        # committed terms take the dictionary spelling (tdt_decode detok)
        elif getattr(self, "terms", None) and getattr(self, "rewrite", "boosted") != "none":
            keep = sorted(
                (a, b, ci)
                for a, b, ci, boosted in self.last_spans
                if ci != 0xFFFFFFFF and b > a and (self.rewrite == "all" or boosted)
            )
            out, prev = [], 0
            for a, b, ci in keep:
                out += hyp[prev:a]
                first = hyp[a]
                lead = " " if m.vocabulary[first.id].startswith("▁") else ""
                span_margins = [getattr(h, "margin", None) for h in hyp[a:b]]
                valid_margins = [x for x in span_margins if x is not None]
                out.append(
                    _make_aligned_token(
                        token_cls,
                        first.id,
                        start=first.start,
                        duration=hyp[b - 1].start + hyp[b - 1].duration - first.start,
                        confidence=min(h.confidence for h in hyp[a:b]),
                        text=lead + self.terms[ci],
                        margin=min(valid_margins) if valid_margins else None,
                    )
                )
                prev = b
            hyp = out + hyp[prev:]
        res = _tokens_to_result(hyp)
        res.asr_alternatives = list(self.last_alternatives)
        return res


def _asr_terms():
    try:  # the sidecar dir on sys.path, or imported as a package
        import asr_terms
    except ImportError:
        from . import asr_terms
    return asr_terms


def _encoder_frames(mel_frames):
    """The encoder frames of a window of mel_frames (three stride-2 subsamplings, as pa's sub_len)."""
    t = mel_frames
    for _ in range(3):
        t = (t - 1) // 2 + 1
    return t


def _rewrite(hyp, reps, vocabulary):
    """AlignedTokens with each (row start, row end, text) span as one token carrying the text (after a space when
    its first piece starts a word), spanning the span's time, at its lowest confidence."""
    token_cls = _aligned_token_cls()

    out, prev = [], 0
    for a, b, text in sorted(reps):
        if a < prev or b <= a or b > len(hyp):
            continue
        out += hyp[prev:a]
        first = hyp[a]
        lead = " " if vocabulary[first.id].startswith("▁") else ""
        span_margins = [getattr(h, "margin", None) for h in hyp[a:b]]
        valid_margins = [x for x in span_margins if x is not None]
        out.append(
            _make_aligned_token(
                token_cls,
                first.id,
                start=first.start,
                duration=hyp[b - 1].start + hyp[b - 1].duration - first.start,
                confidence=min(h.confidence for h in hyp[a:b]),
                text=lead + text,
                margin=min(valid_margins) if valid_margins else None,
            )
        )
        prev = b
    return out + hyp[prev:]
