#!/usr/bin/env python3
# The engine runs this with `uv run --frozen --script`: these dependencies resolve only from
# asr_server.py.lock next to this file, every wheel sha256-checked (`uv lock --script` to
# update; tests/test_sidecar_locks.py checks the lock matches this block and the engine's pin).
# /// script
# requires-python = "==3.12.*"
# dependencies = ["parakeet-mlx==0.5.2", "onnx==1.23.2"]
# ///
"""JSONL ASR sidecar: load Parakeet MLX, transcribe wav paths.

Segment streaming ({"cmd":"stream_start","id":..,"segments":true}): stream_chunk audio goes
through a causal energy VAD (stream_vad.py) instead of parakeet-mlx's chunked streaming. Each
time a pause closes a speech segment, that segment is transcribed as a batch and emitted as
{"type":"segment","id":..,"index":i,"text":..} plus a partial result with the text so far.
stream_stop keeps the state; {"cmd":"stream_finish","id":..,"path":wav} appends any audio the
wav holds beyond what was streamed, transcribes the open segment, and emits the final
{"type":"result","partial":false,"text": all segments joined}. At key release only the open
segment is transcribed instead of the whole recording.
"""

from __future__ import annotations

import base64
import gc
import json
import os
import sys
import threading
import time
import traceback
import wave
from pathlib import Path

# The sidecar's own modules (linereader, stream_asr, ...) live inside the signed app bundle;
# a __pycache__ written next to them breaks the bundle's code signature.
sys.dont_write_bytecode = True


def stream_refine_enabled() -> bool:
    """Streaming refine's ASR side: the engine sets PHONON_STREAM_REFINE (1/true/on) from
    settings.json `stream_refine` or its own environment."""
    value = os.environ.get("PHONON_STREAM_REFINE", "")
    return value.strip().lower() in ("1", "true", "on")


_EMIT_LOCK = threading.Lock()


def emit(obj: dict) -> None:
    # remote chunk results are emitted from a worker thread; one line per write, never interleaved
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with _EMIT_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def decode_pcm16(encoded: str):
    """Decode little-endian mono PCM16 into normalized float samples."""
    import numpy as np

    pcm = base64.b64decode(encoded, validate=True)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def read_wav(path: str, sample_rate: int):
    """Decode a 16-bit PCM WAV to mono float samples at `sample_rate`.

    parakeet-mlx decodes audio by shelling out to ffmpeg, which a Mac without
    developer tooling does not have. Phonon records its own WAVs, so decode them
    here with the standard library and leave ffmpeg for formats we do not write.
    Returns None when the file is not 16-bit PCM, so the caller can fall back.
    """
    import numpy as np

    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            return None
        channels = wav.getnchannels()
        frames = wav.readframes(wav.getnframes())
        rate = wav.getframerate()
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return resample_linear(samples, rate, sample_rate)


def wav_pcm16_beyond(path: str, start_sample: int) -> bytes:
    """Mono 16 kHz PCM16 of the wav past `start_sample` (audio the stream never received);
    b"" when there is none or the wav is in another format."""
    try:
        with wave.open(path, "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getnchannels() != 1 or wav.getframerate() != 16000:
                return b""
            n = wav.getnframes()
            if n <= start_sample:
                return b""
            wav.setpos(start_sample)
            return wav.readframes(n - start_sample)
    except Exception:  # noqa: BLE001
        return b""


def resample_linear(samples, rate: int, sample_rate: int):
    """Linear resample of mono float samples. Dictation records at the model's rate, so this
    runs for imported audio and for meeting tracks recorded before 2026-11-10 (48 kHz; newer ones
    are 16 kHz and pass through), where exactness matters less than working at all."""
    import numpy as np

    if rate == sample_rate or not samples.size:
        return samples
    duration = samples.size / rate
    target = np.linspace(0.0, duration, num=int(duration * sample_rate), endpoint=False)
    source = np.arange(samples.size, dtype=np.float64) / rate
    return np.interp(target, source, samples).astype(np.float32)


# A span whose loudest 20 ms frame stays under this RMS (-50 dBFS) is treated as silence and
# never reaches the model: digital silence, or a muted or idle track's noise floor.
QUIET_RMS = 10 ** (-50 / 20)


def is_quiet(samples, rate: int) -> bool:
    """True when no 20 ms frame of `samples` rises above QUIET_RMS."""
    import numpy as np

    if not samples.size:
        return True
    frame = max(1, rate // 50)
    usable = samples.size // frame * frame
    if usable == 0:
        return float(np.sqrt(np.mean(samples**2))) < QUIET_RMS
    frames = samples[:usable].reshape(-1, frame)
    loudest = float(np.sqrt(np.max(np.mean(frames.astype(np.float64) ** 2, axis=1))))
    return loudest < QUIET_RMS


def read_span(chunks: list, start_sample: int, end_sample: int):
    """Samples [start_sample, end_sample) of one meeting track, as (mono float samples, rate).

    `chunks`: the track's chunk WAVs that cover the span, each {"path", "start_sample"} with
    start_sample the chunk's first sample on the track. A part no chunk covers (a missing or
    short chunk) is silence, so the span keeps its length and the times stay on the track's clock.
    Only these chunks are read: a long meeting is never held in memory."""
    import numpy as np

    rate = None
    pieces = []
    for chunk in sorted(chunks, key=lambda c: int(c["start_sample"])):
        with wave.open(chunk["path"], "rb") as wav:
            if wav.getsampwidth() != 2:
                raise ValueError("meeting chunks must be 16-bit PCM")
            channels = wav.getnchannels()
            chunk_rate = wav.getframerate()
            first = int(chunk["start_sample"])
            frames = wav.getnframes()
            lo = max(start_sample, first)
            hi = min(end_sample, first + frames)
            if hi <= lo:
                rate = rate or chunk_rate
                continue
            wav.setpos(lo - first)
            data = wav.readframes(hi - lo)
        if rate is not None and chunk_rate != rate:
            raise ValueError("meeting chunks disagree on the sample rate")
        rate = chunk_rate
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        pieces.append((lo, samples))
    if rate is None:
        raise ValueError("no chunk covers the span")
    out = np.zeros(max(0, end_sample - start_sample), dtype=np.float32)
    for lo, samples in pieces:
        at = lo - start_sample
        out[at : at + samples.size] = samples[: out.size - at]
    return out, rate


def words_of(sentence) -> list:
    """A sentence's words as [{"start","end","text"}]: its tokens grouped at each token that
    starts with a space (a word start in Parakeet's vocabulary). Empty when it has no tokens."""
    words = []
    for token in getattr(sentence, "tokens", None) or []:
        text = getattr(token, "text", "") or ""
        start = float(getattr(token, "start", 0.0))
        end = float(getattr(token, "end", start))
        if not words or text.startswith(" "):
            words.append({"start": start, "end": end, "text": text})
        else:
            words[-1]["end"] = end
            words[-1]["text"] += text
    out = []
    for word in words:
        text = word["text"].strip()
        if text:
            start = round(word["start"], 3)
            out.append(
                {"start": start, "end": max(start, round(word["end"], 3)), "text": text}
            )
    return out


def sentences_of(result) -> list:
    """The sentences of an AlignedResult as [{"start","end","text","words"}] in seconds from
    the start of the audio it was given; empty sentences are dropped. `words` lets the bar take
    a dictation made during a meeting out of the "me" track."""
    out = []
    for sentence in getattr(result, "sentences", None) or []:
        text = (getattr(sentence, "text", "") or "").strip()
        if not text:
            continue
        start = float(getattr(sentence, "start", 0.0))
        end = float(getattr(sentence, "end", start))
        row = {"start": round(start, 3), "end": round(max(start, end), 3), "text": text}
        words = words_of(sentence)
        if words:
            row["words"] = words
        out.append(row)
    return out


def model_label(model_id: str) -> str:
    """The model as a meeting transcript names it: the hub id, or a local folder's name only
    (never its full path)."""
    if os.path.isdir(model_id):
        return "local:" + os.path.basename(os.path.normpath(model_id))
    return model_id


def metal_asr_config() -> dict | None:
    """Parakeet on Metal (pa: the GPU log-mel, encoder and TDT decode) instead of MLX, or None.

    Default: the helper bundled with the app, Contents/Helpers/pa with Contents/Resources/asr/{pa.metal,
    melfb.npy} (package-bar.sh), when present. PHONON_METAL_ASR=0 (or off / false / no) keeps MLX.
    PHONON_METAL_ASR=<dir>: a development layout (<dir>/bin/pa, <dir>/pa.metal, <dir>/melfb.npy,
    <dir>/pa_client.py). pa reads the pinned snapshot's model.safetensors itself, so MLX's Parakeet weights are
    never loaded (pa_client.LightModel reads config.json); MLX loads only if a window needs the fallback (over
    82 s, or the helper failing a window, not answering or exiting: then MLX for the rest of the session)."""
    value = os.environ.get("PHONON_METAL_ASR", "").strip()
    if value.lower() in ("0", "off", "false", "no"):
        return None
    if value:
        return {
            "pa": os.path.join(value, "bin", "pa"),
            "pa_dir": value,
            "client": value,
        }
    here = Path(__file__).resolve().parent  # Contents/Resources/sidecar
    pa = here.parent.parent / "Helpers" / "pa"
    shaders = here.parent / "asr"
    if (
        pa.is_file()
        and (shaders / "pa.metal").is_file()
        and (shaders / "melfb.npy").is_file()
    ):
        return {"pa": str(pa), "pa_dir": str(shaders), "client": str(here)}
    return None


def load_metal_asr(cfg: dict, source: str):
    """MetalParakeet over the bundled (or development) helper, or None when it does not pass its startup self-test
    on this Mac (the caller then loads the MLX model, as before)."""
    weights = os.path.join(source, "model.safetensors")
    if not os.path.isfile(weights):
        return None, "no model.safetensors in the Parakeet snapshot"
    if cfg["client"] not in sys.path:
        sys.path.insert(0, cfg["client"])
    from pa_client import LightModel, MetalParakeet

    model = MetalParakeet(
        LightModel(source),
        weights=weights,
        pa=cfg["pa"],
        pa_dir=cfg["pa_dir"],
        log=os.environ.get("PHONON_METAL_ASR_LOG"),
    )
    # no window under `pa busy` here: the refiner probes its grid at the same moment, and a spinning load would make
    # it settle on a smaller grid for the session. The decode has no barrier left to stall; a stuck window at run
    # time still hits pa_client's timeout and the sticky MLX fallback.
    ok, ms = model.self_test(load=False)
    if not ok:
        try:
            model.close()
        except Exception:  # noqa: BLE001  (a helper that failed its self-test may already be gone)
            traceback.print_exc(file=sys.stderr)
        return None, f"Metal ASR self-test failed ({ms:.0f} ms)"
    return model, f"Metal ASR ready (self-test {ms:.1f} ms)"


def transcribe_samples(model, samples):
    """Batch transcription of mono float samples at the model's rate."""
    # MetalParakeet: the same AlignedResult as generate()
    if hasattr(model, "transcribe_samples"):
        return model.transcribe_samples(samples)
    import mlx.core as mx
    import numpy as np
    from parakeet_mlx.audio import get_logmel

    if len(samples) < 1600:  # the STFT needs a few frames; pad a tiny tail with silence
        samples = np.concatenate(
            [samples, np.zeros(1600 - len(samples), dtype=np.float32)]
        )
    # float32, matching what parakeet-mlx's own loader hands the preprocessor.
    # bfloat16 changes the FFT layout and the mel matmul fails on shape.
    mel = get_logmel(mx.array(samples, dtype=mx.float32), model.preprocessor_config)
    return model.generate(mel)[0]


def transcribe_file(model, path: str):
    """Batch transcription without an ffmpeg dependency where possible."""
    rate = model.preprocessor_config.sample_rate
    samples = None
    if path.lower().endswith(".wav"):
        try:
            samples = read_wav(path, rate)
        except (wave.Error, EOFError):
            samples = None
    if samples is None:
        # Not something we can decode ourselves; parakeet-mlx will use ffmpeg,
        # and its own error says so plainly when ffmpeg is absent.
        return model.transcribe(path)
    return transcribe_samples(model, samples)


def _stream_asr_mod():
    try:
        import stream_asr
    except ImportError:
        from sidecar import stream_asr
    return stream_asr


def result_telemetry(result, model=None) -> dict:
    """Extract JSON-serializable telemetry fields (`asr_tokens`, `asr_score`, `asr_alternatives`,
    `asr_pauses`) from an AlignedResult."""
    sa = _stream_asr_mod()
    vocab = getattr(model, "vocabulary", None) if model is not None else None
    words = sa.word_telemetry_of(result, 0.0, vocabulary=vocab)
    alts = list(getattr(words, "alternatives", ()))
    if not alts and model is not None:
        alts = list(getattr(model, "last_alternatives", None) or ())
    return sa.build_asr_telemetry(words, alts)


def stream_transcriber(model, req: dict):
    """StreamTranscriber over this model with stream_asr.SCHEME; stream_start may override its
    settings. Preserves per-word acoustic telemetry (confidence, top-2 margin, runner-up alt,
    pause gaps) and close-margin acoustic rescore alternatives across rounds and release."""
    sa = _stream_asr_mod()
    vocab = getattr(model, "vocabulary", None)

    def transcribe_words(samples, offset_s):
        res = transcribe_samples(model, samples)
        alts = list(getattr(res, "asr_alternatives", None) or ())
        if not alts:
            alts = list(getattr(model, "last_alternatives", None) or ())
        return sa.word_telemetry_of(
            res, offset_s, vocabulary=vocab, alternatives=alts
        )

    settings = dict(sa.SCHEME)
    for key in (
        "pause_s",
        "before_s",
        "after_s",
        "release_before_s",
        "release_overlap_s",
        "soft_max_s",
        "soft_overlap_s",
    ):
        if req.get(key) is not None:
            settings[key] = float(req[key])
    if req.get("round_every") is not None:
        settings["round_every"] = int(req["round_every"])
    return sa.StreamTranscriber(transcribe_words, **settings)


def draft_after(segments, start_s: float) -> str:
    """The local transcript-so-far from `start_s` (seconds on the stream's clock) on, for the
    remote tail's speculative draft: committed pieces ending after start_s (whole: the server
    tolerates extra leading text) plus the last round's words starting at or after start_s."""
    sa = _stream_asr_mod()

    lr = segments.last_round
    k = lr[2] if lr is not None else len(segments.pieces)
    parts = [p["text"] for p in segments.pieces[:k] if p["e"] * sa.FRAME_S > start_s]
    if lr is not None:
        lo = max(start_s, lr[0] * sa.FRAME_S)
        parts.append(
            " ".join(sa._word_text(item) for item in lr[3] if sa._word_start(item) >= lo)
        )
    return sa.join(parts)


def _takes_entries(fn) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "entries" or p.kind is p.VAR_KEYWORD for p in params)


def apply_terms(model, req: dict) -> str:
    """`{"cmd": "terms", "terms": [...], "entries": [{"term", "spoken_forms"}]}` -> the model's dictionary (Metal
    only); entries go along when the model's set_terms takes them. Returns the log line."""
    if not hasattr(model, "set_terms"):
        return "dictionary not applied: speech recognition runs on MLX"
    terms = [str(t) for t in req.get("terms") or []]
    entries = [e for e in req.get("entries") or [] if isinstance(e, dict | str)]
    if entries and _takes_entries(model.set_terms):
        return model.set_terms(terms, entries=entries)
    return model.set_terms(terms)


def apply_screen_terms(model, req: dict) -> str:
    """`{"cmd": "screen_terms", "terms": [...]}`: this dictation's screen terms ([] clears them)."""
    if not hasattr(model, "set_screen_terms"):
        return "screen terms not applied: speech recognition runs on MLX"
    return model.set_screen_terms([str(t) for t in req.get("terms") or []])


def _cached_converted_dir(model_id: str, revision: str | None, entry: dict) -> str | None:
    """Return an already-verified converted ASR folder without importing huggingface_hub or onnx."""
    if not revision:
        return None
    layout = entry.get("mlx_layout")
    converted = (entry.get("converted") or {}).get("model.safetensors")
    if not layout or not converted:
        return None
    try:
        from cache_gc import phonon_data_dir
    except ImportError:
        from sidecar.cache_gc import phonon_data_dir
    data_dir = phonon_data_dir()
    if not data_dir:
        return None
    folder = os.path.join(data_dir, "converted-models", f"{model_id.replace('/', '--')}@{revision}")
    required = ["model.safetensors", *layout.get("files", ())]
    if not all(os.path.isfile(os.path.join(folder, name)) for name in required):
        return None
    try:
        import model_pins
    except ImportError:
        from sidecar import model_pins
    marker_dir = model_pins.default_marker_dir()
    marker = model_pins._marker_path(marker_dir, model_id + "@converted") if marker_dir else None
    if marker is None or not os.path.isfile(marker):
        return None
    pinned = {"model.safetensors": converted}
    if not model_pins.check_snapshot(folder, revision, pinned, marker, lambda _m: None):
        return folder
    return None


def model_source(model_id: str, revision: str | None) -> str:
    """Where the Parakeet weights load from. An existing directory (the engine's PHONON_ASR_MODEL_DIR: a folder in
    the pinned snapshot's layout, config.json + model.safetensors + tokenizer files) is used as it is, revision
    ignored, for both MLX and pa (pa_client reads <source>/model.safetensors). Otherwise a hub id at a revision
    listed in model_pins.json (never a branch): the snapshot is downloaded and sha256-checked first, and
    parakeet_mlx, which has no revision argument, loads that folder.

    A pin with "mlx_layout" (the published fine-tuned int8 ONNX model, the one Windows and Linux run) fetches only
    its listed files plus the MLX repository's config and tokenizer files, both sha256-checked, and loads the
    folder asr_convert builds from them once, itself checked against the pinned sha256 of the result."""
    if os.path.isdir(model_id):
        return model_id
    try:
        import model_pins
    except ImportError:
        from sidecar import model_pins

    entry = model_pins.load_pins().get(model_id) or {}
    layout = entry.get("mlx_layout")
    if layout and revision == entry.get("revision"):
        cached = _cached_converted_dir(model_id, revision, entry)
        if cached is not None:
            return cached
    from huggingface_hub import snapshot_download
    if not layout:
        return model_pins.verified_snapshot(
            model_id, revision, lambda: snapshot_download(model_id, revision=revision), label="speech model"
        )
    files = sorted(entry["files"])
    onnx_dir = model_pins.verified_snapshot(
        model_id,
        revision,
        lambda: snapshot_download(model_id, revision=revision, allow_patterns=files),
        label="speech model",
    )
    layout_repo = layout["repo"]
    layout_revision = model_pins.pinned_revision(layout_repo)
    layout_dir = model_pins.verified_snapshot(
        layout_repo,
        layout_revision,
        lambda: snapshot_download(layout_repo, revision=layout_revision, allow_patterns=layout["files"]),
        label="speech model layout",
        only=layout["files"],
    )
    try:
        from asr_convert import converted_model
    except ImportError:
        from sidecar.asr_convert import converted_model
    return converted_model(model_id, revision, onnx_dir, layout_dir, entry)


def main() -> None:
    model_id = "Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx"
    revision = None
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--model" and i + 1 < len(args):
            model_id = args[i + 1]
        elif a == "--revision" and i + 1 < len(args):
            revision = args[i + 1]
    if revision is None and not os.path.isdir(model_id):
        try:
            from model_pins import pinned_revision
        except ImportError:
            from sidecar.model_pins import pinned_revision
        revision = pinned_revision(model_id)

    emit(
        {
            "type": "status",
            "phase": "loading",
            "pct": 0.05,
            "msg": f"preparing ({model_id})",
        }
    )
    t0 = time.perf_counter()
    metal_cfg = metal_asr_config()
    metal = False
    try:
        source = model_source(model_id, revision)
        if not os.path.isdir(model_id):
            # The pinned version is on disk: note it as Phonon's, and drop older versions of
            # this model that Phonon fetched (cache_gc's manifest) from the cache.
            try:
                from cache_gc import prune_in_background
            except ImportError:
                from sidecar.cache_gc import prune_in_background
            prune_in_background(model_id, revision, "speech model")
        model = None
        if metal_cfg:
            emit(
                {
                    "type": "status",
                    "phase": "loading",
                    "pct": 0.15,
                    "msg": "starting Metal speech engine",
                }
            )
            try:
                model, note = load_metal_asr(metal_cfg, source)
            except Exception as e:  # noqa: BLE001  (the helper did not start): MLX, as before
                model, note = None, f"Metal ASR unavailable: {e}"
                traceback.print_exc(file=sys.stderr)
            metal = model is not None
            emit({"type": "status", "phase": "loading", "pct": 0.3, "msg": note})
        if model is None:
            emit(
                {
                    "type": "status",
                    "phase": "loading",
                    "pct": 0.15,
                    "msg": "loading weights (MLX)",
                }
            )
            try:
                from parakeet_mlx import from_pretrained
            except Exception as e:  # noqa: BLE001
                emit({"type": "error", "msg": f"parakeet_mlx import failed: {e}"})
                return
            model = from_pretrained(source)
    except Exception as e:  # noqa: BLE001
        emit({"type": "error", "msg": f"load failed: {e}"})
        traceback.print_exc(file=sys.stderr)
        return
    if not metal:
        emit(
            {
                "type": "status",
                "phase": "loading",
                "pct": 0.55,
                "msg": "weights mapped; making tensors resident",
            }
        )
        try:
            import mlx.core as mx

            # Cap MLX's freed-buffer cache so varied utterance lengths cannot grow unboundedly;
            # idle trims clear it further without touching active dictation latency.
            mx.set_cache_limit(1 << 30)
            mx.eval(model.parameters())
            if stream_refine_enabled():
                import fast_tdt

                fast_tdt.install()  # same tokens, fewer GPU round trips per decode step
        except Exception as e:  # noqa: BLE001
            emit({"type": "error", "msg": f"weight materialization failed: {e}"})
            traceback.print_exc(file=sys.stderr)
            return
    emit(
        {
            "type": "status",
            "phase": "loading",
            "pct": 0.72,
            "msg": f"weights resident in {time.perf_counter() - t0:.1f}s",
        }
    )
    emit({"type": "ready", "model": model_id})

    streamer = None
    stream_id = None
    segments = None  # StreamTranscriber while a segment stream is open
    segment_seq = 0
    stable_commits = False
    remote_vocab: list[str] = []
    remote_screen_terms: list[str] = []
    remote_pcm_chunks: list[bytes] = []
    remote_chunks = None  # remote_asr.RemoteChunkStream while a remote segment stream is open
    remote_prewarmed = None  # the payload last prewarmed for the open stream
    remote_draft_text = ""  # latest local Parakeet transcript (speculative_draft), never emitted

    try:
        import remote_asr
    except Exception:  # noqa: BLE001
        remote_asr = None

    def close_stream() -> None:
        nonlocal streamer, stream_id, segments, remote_pcm_chunks, remote_chunks, remote_prewarmed
        nonlocal remote_draft_text
        if streamer is not None:
            streamer.__exit__(None, None, None)
        streamer = None
        stream_id = None
        segments = None
        remote_pcm_chunks = []
        remote_prewarmed = None
        remote_draft_text = ""
        if remote_chunks is not None:
            try:
                remote_chunks.close()
            except Exception:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
            remote_chunks = None

    def remote_prewarm() -> None:
        """Warm the server's prompt prefix for the open stream with the vocab/screen terms the
        later dictate request will carry; re-sent only when they changed (screen terms arrive
        from the bar's accessibility read after stream_start)."""
        nonlocal remote_prewarmed
        if remote_asr is None or stream_id is None:
            return
        try:
            cfg = remote_asr.load_config()
            if not cfg:
                return
            if remote_prewarmed is not None and remote_prewarmed == remote_asr.shape_request(
                remote_vocab, remote_screen_terms, cfg
            ):
                return
            sent = remote_asr.prewarm_async(remote_vocab, remote_screen_terms, cfg)
            if sent is not None:
                remote_prewarmed = sent
        except Exception:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)

    try:
        from linereader import LineReader
    except ImportError:
        from sidecar.linereader import LineReader

    def trim_idle() -> None:
        if hasattr(model, "trim"):
            model.trim()
        else:
            mx = sys.modules.get("mlx.core")
            if mx is not None and callable(getattr(mx, "clear_cache", None)):
                try:
                    mx.clear_cache()
                except Exception:  # noqa: BLE001, S110 - best-effort cache trim
                    pass
        gc.collect()

    try:
        idle_trim_s = float(os.environ.get("PHONON_IDLE_TRIM_S", "30"))
    except ValueError:
        idle_trim_s = 30.0
    trimmed_idle = False
    reader = LineReader(sys.stdin.fileno())
    pending: list = []
    try:
      while True:
        if not pending:
            timeout = (
                idle_trim_s
                if idle_trim_s > 0 and not trimmed_idle and streamer is None and segments is None
                else None
            )
            pending = reader.poll(timeout)
            if not pending:
                if reader.eof:
                    break
                if timeout is not None:
                    trim_idle()
                    trimmed_idle = True
                continue
        req = pending.pop(0)
        if isinstance(req, str):
            emit({"type": "error", "msg": f"bad json: {req[:80]}"})
            continue
        cmd = req.get("cmd")
        if cmd == "trim":
            if streamer is None and segments is None:
                trim_idle()
                trimmed_idle = True
            continue
        if cmd == "prewarm":
            prewarm_fn = getattr(model, "prewarm", None)
            ok = False
            if callable(prewarm_fn):
                try:
                    ok = bool(prewarm_fn())
                except Exception:  # noqa: BLE001
                    ok = False
            emit({"type": "prewarmed", "ok": ok})
            continue
        if cmd not in ("ping", "shutdown"):
            trimmed_idle = False
        # the user's dictionary for in-decode boosting (Metal only), from the engine
        if cmd == "terms":
            remote_vocab = [str(t) for t in req.get("terms") or [] if str(t).strip()]
            remote_prewarm()  # a dictionary reload mid-dictation changes the remote prompt
            try:
                note = apply_terms(model, req)
            except Exception as e:  # noqa: BLE001  (a bad list must not take the sidecar down)
                note = f"dictionary not applied: {e}"
                traceback.print_exc(file=sys.stderr)
            print(f"asr_server: {note}", file=sys.stderr, flush=True)
            continue
        # unfamiliar terms read off the screen, for the dictation under way (Metal rescoring only)
        if cmd == "screen_terms":
            remote_screen_terms = [str(t) for t in req.get("terms") or [] if str(t).strip()]
            remote_prewarm()  # usually lands just after stream_start (the bar's AX read)
            try:
                note = apply_screen_terms(model, req)
            except Exception as e:  # noqa: BLE001
                note = f"screen terms not applied: {e}"
                traceback.print_exc(file=sys.stderr)
            print(f"asr_server: {note}", file=sys.stderr, flush=True)
            continue
        if cmd == "shutdown":
            close_stream()
            emit({"type": "status", "phase": "shutdown", "pct": 1.0, "msg": "bye"})
            break
        if cmd == "stream_start" and req.get("segments"):
            close_stream()
            stream_id = req.get("id")
            segment_seq = 0
            stable_commits = bool(req.get("stable_commits", False))
            try:
                segments = stream_transcriber(model, req)
                emit({"type": "stream_started", "id": stream_id, "segments": True})
                prewarm_fn = getattr(model, "prewarm", None)
                if callable(prewarm_fn):
                    try:
                        prewarm_fn()
                    except Exception as prewarm_err:  # noqa: BLE001
                        print(f"asr prewarm skipped: {prewarm_err}", file=sys.stderr, flush=True)
                rcfg = remote_asr.load_config() if remote_asr else None
                if rcfg:
                    remote_prewarm()
                    if remote_asr.rolling_precommit_enabled(rcfg):
                        remote_chunks = remote_asr.RemoteRollingStream(stream_id, rcfg, emit)
                    elif remote_asr.stream_chunks_enabled(rcfg):
                        remote_chunks = remote_asr.RemoteChunkStream(stream_id, rcfg, emit)
            except Exception as e:  # noqa: BLE001
                close_stream()
                emit(
                    {
                        "type": "error",
                        "id": stream_id,
                        "msg": f"stream start failed: {e}",
                    }
                )
            continue
        if cmd == "stream_chunk" and segments is not None:
            rid = req.get("id")
            if rid != stream_id:
                emit({"type": "error", "id": rid, "msg": "no matching ASR stream"})
                continue
            try:
                t1 = time.perf_counter()
                # Fold every chunk already waiting for this stream into one pass: the audio and
                # the VAD take all of them, the transcription work runs once, and not at all when
                # a stream_finish is already queued (the release window covers that audio).
                pending += reader.poll(0.0)
                chunks = [req]
                while (
                    pending
                    and isinstance(pending[0], dict)
                    and pending[0].get("cmd") == "stream_chunk"
                    and pending[0].get("id") == rid
                ):
                    chunks.append(pending.pop(0))
                finishing = any(
                    isinstance(p, dict)
                    and p.get("cmd") == "stream_finish"
                    and p.get("id") == rid
                    for p in pending
                )
                rcfg = remote_asr.load_config() if remote_asr else None
                use_remote = rcfg is not None
                # speculative_draft: local Parakeet keeps its rounds so the remote call can carry
                # its transcript as a draft; the text stays internal (the remote engine's text is the result)
                spec_draft = use_remote and remote_asr.speculative_draft_enabled(rcfg)
                texts = []
                pending_remote_pcm = []
                for i, chunk in enumerate(chunks):
                    raw_b64 = chunk.get("pcm16") or ""
                    if use_remote and raw_b64:
                        import base64 as _b64
                        raw_pcm = _b64.b64decode(raw_b64)
                        remote_pcm_chunks.append(raw_pcm)  # full audio, for the fallback
                        pending_remote_pcm.append(raw_pcm)
                    work = (not use_remote or spec_draft) and (i == len(chunks) - 1) and not finishing
                    texts = (
                        segments.feed(decode_pcm16(raw_b64), work=work)
                        or texts
                    )
                if use_remote:
                    if texts:
                        remote_draft_text = texts[-1]
                    if remote_chunks is not None and pending_remote_pcm:
                        joined_pcm = b"".join(pending_remote_pcm)
                        try:
                            if isinstance(remote_chunks, remote_asr.RemoteRollingStream):
                                remote_chunks.feed(
                                    joined_pcm,
                                    remote_vocab,
                                    remote_screen_terms,
                                    draft_text=remote_draft_text if spec_draft else "",
                                )
                            else:
                                remote_chunks.feed(joined_pcm, remote_vocab, remote_screen_terms)
                        except Exception:  # noqa: BLE001
                            traceback.print_exc(file=sys.stderr)
                    texts = []  # no local partials: the remote stream emits its own
                for text in texts:
                    # the transcript so far for the correction stage to refine early ("text"
                    # leaves out the last words the release may still revise; "preview" has all)
                    emit(
                        {
                            "type": "segment",
                            "id": rid,
                            "index": segment_seq,
                            "text": segments.stable if stable_commits else text,
                            "preview": text,
                            "seconds": time.perf_counter() - t1,
                        }
                    )
                    emit(
                        {
                            "type": "result",
                            "id": rid,
                            "text": text,
                            "partial": True,
                            "seconds": time.perf_counter() - t1,
                        }
                    )
                    segment_seq += 1
            except Exception as e:  # noqa: BLE001
                emit({"type": "error", "id": rid, "msg": f"stream chunk failed: {e}"})
                traceback.print_exc(file=sys.stderr)
            continue
        if cmd == "stream_abandon":
            rid = req.get("id")
            if rid is None or stream_id is None or rid == stream_id:
                close_stream()
            continue
        if cmd == "stream_stop" and segments is not None:
            continue  # the stream stays until stream_finish
        if cmd == "stream_finish":
            rid = req.get("id")
            if segments is None or rid != stream_id:
                emit({"type": "error", "id": rid, "msg": "no matching segment stream"})
                continue
            t1 = time.perf_counter()
            try:
                path = req.get("path") or ""
                text = None
                spec_draft = bool(remote_asr) and remote_asr.speculative_draft_enabled(
                    remote_asr.load_config()
                )
                draft = remote_draft_text if spec_draft else ""
                if remote_asr and remote_asr.is_enabled() and remote_chunks is not None and remote_chunks.submitted:
                    # background chunks went out at pauses: wait for them, send only the tail
                    try:
                        extra = b""
                        if path and Path(path).is_file():
                            streamed = sum(len(c) for c in remote_pcm_chunks) // 2
                            extra = wav_pcm16_beyond(path, streamed)
                        # the tail's draft: the local words timed from the tail's start on
                        tail_draft = (lambda t0, s=segments: draft_after(s, t0)) if draft else ""
                        text, rmeta = remote_chunks.finish(
                            extra, remote_vocab, remote_screen_terms, draft_text=tail_draft
                        )
                        remote_asr.record_remote_result(text, rmeta)
                        print(
                            f"asr_server: remote chunked stream_finish ok ({rmeta.get('ms', 0):.0f}ms after release,"
                            f" hit={rmeta.get('rolling_hit')} srv_ms={rmeta.get('srv_ms')}"
                            f" {rmeta.get('chunks')} chunks, tail sent={rmeta.get('tail_sent')},"
                            f" draft_words={rmeta.get('draft_words')} spec_accept_rate={rmeta.get('spec_accept_rate')})",
                            file=sys.stderr,
                            flush=True,
                        )
                    except Exception as ce:  # noqa: BLE001
                        print(
                            f"asr_server: remote chunked stream_finish failed, single-shot fallback: {ce}",
                            file=sys.stderr,
                            flush=True,
                        )
                        remote_chunks.close()  # no late chunk events for this rid
                        text = None
                if text is None and remote_asr and remote_asr.is_enabled():
                    try:
                        if path and Path(path).is_file():
                            text, rmeta = remote_asr.dictate_wav_path(
                                path, vocab=remote_vocab, screen_terms=remote_screen_terms, draft_text=draft
                            )
                        elif remote_pcm_chunks:
                            wav_bytes = remote_asr.pcm16_to_wav_bytes(remote_pcm_chunks, 16000)
                            text, rmeta = remote_asr.dictate_wav_bytes(
                                wav_bytes, vocab=remote_vocab, screen_terms=remote_screen_terms, draft_text=draft
                            )
                        if text is not None:
                            remote_asr.record_remote_result(text, rmeta)
                            print(
                                f"asr_server: remote stream_finish ok ({rmeta.get('ms', 0):.0f}ms,"
                                f" draft_words={len(draft.split())} spec_steps={rmeta.get('spec_steps')}"
                                f" spec_accept_rate={rmeta.get('spec_accept_rate')})",
                                file=sys.stderr,
                                flush=True,
                            )
                    except Exception as re_err:  # noqa: BLE001
                        print(
                            f"asr_server: remote stream_finish failed, falling back local: {re_err}",
                            file=sys.stderr,
                            flush=True,
                        )
                        text = None
                telemetry = None
                if text is None:
                    tail = None
                    if path and Path(path).is_file():
                        # the recorder sends audio in 0.4 s chunks, so the last part of the
                        # recording is only in the wav
                        full = read_wav(path, model.preprocessor_config.sample_rate)
                        if full is not None and len(full) > segments.n:
                            tail = full[segments.n :]
                    text = segments.finish(tail)
                    telemetry = segments.telemetry()
                payload = {
                    "type": "result",
                    "id": rid,
                    "text": text,
                    "partial": False,
                    "segments": len(segments.pieces) + 1,
                    "seconds": time.perf_counter() - t1,
                }
                if telemetry is not None:
                    payload.update(telemetry)
                emit(payload)
            except Exception as e:  # noqa: BLE001
                emit({"type": "error", "id": rid, "msg": f"stream finish failed: {e}"})
                traceback.print_exc(file=sys.stderr)
            close_stream()
            continue
        if cmd == "stream_start":
            close_stream()
            stream_id = req.get("id")
            try:
                streamer = model.transcribe_stream(context_size=(128, 64))
                streamer.__enter__()
                emit({"type": "stream_started", "id": stream_id})
                prewarm_fn = getattr(model, "prewarm", None)
                if callable(prewarm_fn):
                    try:
                        prewarm_fn()
                    except Exception as prewarm_err:  # noqa: BLE001
                        print(f"asr prewarm skipped: {prewarm_err}", file=sys.stderr, flush=True)
                # the dictation ends in a `transcribe`, which goes remote when enabled
                remote_prewarm()
            except Exception as e:  # noqa: BLE001
                close_stream()
                emit(
                    {
                        "type": "error",
                        "id": stream_id,
                        "msg": f"stream start failed: {e}",
                    }
                )
                traceback.print_exc(file=sys.stderr)
            continue
        if cmd == "stream_chunk":
            rid = req.get("id")
            if streamer is None or rid != stream_id:
                emit({"type": "error", "id": rid, "msg": "no matching ASR stream"})
                continue
            try:
                audio = decode_pcm16(req.get("pcm16") or "")
                if audio.size:
                    if audio.size < 1600:
                        # the recorder's last partial chunk can be tiny; parakeet-mlx's STFT
                        # fails under a few frames, so pad it with silence
                        import numpy as np

                        audio = np.concatenate(
                            [audio, np.zeros(1600 - audio.size, dtype=audio.dtype)]
                        )
                    t1 = time.perf_counter()
                    if getattr(streamer, "accepts_numpy", False):
                        streamer.add_audio(audio)
                    else:
                        import mlx.core as mx

                        streamer.add_audio(mx.array(audio, dtype=mx.bfloat16))
                    text = (getattr(streamer.result, "text", "") or "").strip()
                    emit(
                        {
                            "type": "result",
                            "id": rid,
                            "text": text,
                            "partial": True,
                            "seconds": time.perf_counter() - t1,
                        }
                    )
            except Exception as e:  # noqa: BLE001
                emit({"type": "error", "id": rid, "msg": f"stream chunk failed: {e}"})
                traceback.print_exc(file=sys.stderr)
            continue
        if cmd == "stream_stop":
            rid = req.get("id")
            if stream_id is None or rid == stream_id:
                close_stream()
            continue
        if cmd == "warmup_stream":
            close_stream()
            rid = req.get("id")
            path = req.get("path", "")
            started = time.perf_counter()
            try:
                with wave.open(path, "rb") as wav:
                    if (
                        wav.getnchannels() != 1
                        or wav.getsampwidth() != 2
                        or wav.getframerate() != 16_000
                    ):
                        raise ValueError(
                            "startup WAV must be mono 16-bit PCM at 16 kHz"
                        )
                    audio = decode_pcm16(
                        base64.b64encode(wav.readframes(wav.getnframes())).decode()
                    )
                with model.transcribe_stream(context_size=(128, 64)) as demo_stream:
                    if getattr(demo_stream, "accepts_numpy", False):
                        for offset in range(0, len(audio), 6_400):
                            demo_stream.add_audio(audio[offset : offset + 6_400])
                    else:
                        import mlx.core as mx

                        for offset in range(0, len(audio), 6_400):
                            demo_stream.add_audio(
                                mx.array(audio[offset : offset + 6_400], dtype=mx.bfloat16)
                            )
                    text = (getattr(demo_stream.result, "text", "") or "").strip()
                emit(
                    {
                        "type": "result",
                        "id": rid,
                        "text": text,
                        "seconds": time.perf_counter() - started,
                        "partial": False,
                    }
                )
            except Exception as e:  # noqa: BLE001
                emit({"type": "error", "id": rid, "msg": f"stream warmup failed: {e}"})
            continue
        if cmd == "transcribe":
            path = req.get("path") or ""
            rid = req.get("id")
            if not path or not Path(path).is_file():
                emit({"type": "error", "id": rid, "msg": f"missing file: {path}"})
                continue
            emit(
                {
                    "type": "status",
                    "phase": "transcribing",
                    "pct": 0.0,
                    "msg": Path(path).name,
                }
            )
            t1 = time.perf_counter()
            try:
                text = None
                if remote_asr and remote_asr.is_enabled():
                    try:
                        text, rmeta = remote_asr.dictate_wav_path(
                            path, vocab=remote_vocab, screen_terms=remote_screen_terms
                        )
                        remote_asr.record_remote_result(text, rmeta)
                        print(
                            f"asr_server: remote transcribe ok ({rmeta.get('ms', 0):.0f}ms)",
                            file=sys.stderr,
                            flush=True,
                        )
                    except Exception as re_err:  # noqa: BLE001
                        print(
                            f"asr_server: remote transcribe failed, falling back local: {re_err}",
                            file=sys.stderr,
                            flush=True,
                        )
                        text = None
                telemetry = None
                if text is None:
                    result = transcribe_file(model, path)
                    text = getattr(result, "text", None)
                    if text is None:
                        text = str(result)
                    text = (text or "").strip()
                    if hasattr(result, "sentences"):
                        telemetry = result_telemetry(result, model=model)
                payload = {
                    "type": "result",
                    "id": rid,
                    "path": path,
                    "text": text,
                    "seconds": time.perf_counter() - t1,
                }
                if telemetry is not None:
                    payload.update(telemetry)
                emit(payload)
            except Exception as e:  # noqa: BLE001
                emit({"type": "error", "id": rid, "msg": f"transcribe failed: {e}"})
                traceback.print_exc(file=sys.stderr)
            continue
        if cmd == "transcribe_span":
            # One bounded piece of one meeting track (the engine sends one at a time, only while
            # no dictation is under way). Answers {"type":"span"} with sentence times in seconds
            # from start_sample. Nothing of the audio or its text goes to stderr.
            rid = req.get("id")
            t1 = time.perf_counter()
            try:
                start = int(req.get("start_sample") or 0)
                end = int(req.get("end_sample") or 0)
                if end <= start:
                    raise ValueError("empty span")
                samples, rate = read_span(req.get("chunks") or [], start, end)
                quiet = is_quiet(samples, rate)
                sentences = []
                if not quiet:
                    audio = resample_linear(
                        samples, rate, model.preprocessor_config.sample_rate
                    )
                    sentences = sentences_of(transcribe_samples(model, audio))
                emit(
                    {
                        "type": "span",
                        "id": rid,
                        "sentences": sentences,
                        "quiet": quiet,
                        "audio_seconds": round((end - start) / rate, 3),
                        "seconds": time.perf_counter() - t1,
                        "model": model_label(model_id),
                    }
                )
            except Exception as e:  # noqa: BLE001
                emit(
                    {"type": "error", "id": rid, "msg": f"transcribe span failed: {e}"}
                )
            continue
        if cmd == "ping":
            emit({"type": "pong"})
            continue
        emit({"type": "error", "msg": f"unknown cmd: {cmd}"})
    finally:
        close_stream()
        close_model = getattr(model, "close", None)
        if callable(close_model):
            try:
                close_model()
            except Exception:  # noqa: BLE001, S110 - shutting down
                pass


if __name__ == "__main__":
    main()
