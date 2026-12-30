"""Optional remote end-to-end Phonon dictation client (stdlib-only, live config reload).

Reads ~/.config/phonon/remote_asr.json on each call:
  {
    "enabled": true,
    "url": "http://<your-server>:8765/v1/dictate",
    "prewarm_url": "http://<your-server>:8765/v1/prewarm",   (optional; derived from url)
    "topk": 6,
    "mode": "default",
    "max_vocab": 32,
    "timeout_s": 12.0,
    "prewarm": true,          (optional, default true)
    "stream_chunks": true,    (optional, default true)
    "pause_ms": 480,          (optional)
    "min_chunk_s": 1.6        (optional)
  }

When disabled or missing, local Phonon 1.5 (Parakeet + LFM3) runs untouched.
When enabled, asr_server.py sends the recorded 16 kHz audio + live dictionary/screen terms
to the remote server, records the returned text in /tmp/phonon_remote_last.json, and
polish_server.py passes that already-polished text straight through without LFM3 rewriting it.

Prewarm: at stream_start (and again whenever the dictation's vocab/screen terms change while
the stream is open) asr_server.py calls prewarm_async(), which POSTs the same vocab/screen/
mode/topk fields a later /v1/dictate sends (shape_request() builds both) so the server can
build the system-prompt KV prefix while the user is still talking. Errors (including a 404
from a server without /v1/prewarm) are ignored.

Chunk streaming: RemoteChunkStream runs a PauseChunker over the streamed PCM16 and, at each
pause after enough speech, sends the closed chunk to /v1/dictate on a single worker thread
(strict order). At stream_finish only the open tail goes out; the chunk texts are joined.
"""
from __future__ import annotations

import base64
import difflib
import http.client
import io
import json
import math
import os
import re
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from pathlib import Path

try:
    import numpy as _np
except Exception:  # noqa: BLE001
    _np = None

CONFIG_PATH = Path.home() / ".config" / "phonon" / "remote_asr.json"
DICT_PATH = Path.home() / "Library" / "Application Support" / "Phonon" / "dictionary.json"
LAST_RESULT_PATH = Path("/tmp/phonon_remote_last.json")

SAMPLE_RATE = 16000
PREWARM_TIMEOUT_S = 2.0
_CIRCUIT_OPEN_UNTIL = 0.0
_CIRCUIT_COOLDOWN_S = 15.0


def _trip_circuit() -> None:
    global _CIRCUIT_OPEN_UNTIL
    _CIRCUIT_OPEN_UNTIL = time.monotonic() + _CIRCUIT_COOLDOWN_S


def _reset_circuit() -> None:
    global _CIRCUIT_OPEN_UNTIL
    _CIRCUIT_OPEN_UNTIL = 0.0


def load_config() -> dict | None:
    if time.monotonic() < _CIRCUIT_OPEN_UNTIL:
        return None
    try:
        if not CONFIG_PATH.is_file():
            return None
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or not cfg.get("enabled") or not cfg.get("url"):
            return None
        return cfg
    except Exception:  # noqa: BLE001
        return None


def is_enabled() -> bool:
    return load_config() is not None


def _bool(cfg: dict, key: str, default: bool) -> bool:
    v = cfg.get(key, default)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "yes")
    return bool(v)


def _float(cfg: dict, key: str, default: float) -> float:
    try:
        return float(cfg.get(key, default))
    except (TypeError, ValueError):
        return default


def prewarm_url(cfg: dict) -> str:
    url = str(cfg.get("prewarm_url") or "").strip()
    if url:
        return url
    base = str(cfg.get("url") or "").rstrip("/")
    if base.endswith("/v1/dictate"):
        return base[: -len("/v1/dictate")] + "/v1/prewarm"
    return base.rsplit("/", 1)[0] + "/prewarm" if "/" in base else base


def stream_chunks_enabled(cfg: dict | None) -> bool:
    return bool(cfg) and _bool(cfg, "stream_chunks", True)


def rolling_precommit_enabled(cfg: dict | None) -> bool:
    """Non-destructive rolling full-context pre-compute during trailing silence before key-up."""
    return bool(cfg) and _bool(cfg, "rolling_precommit", False)


def speculative_draft_enabled(cfg: dict | None) -> bool:
    """Send the local Parakeet transcript as "draft_text" for the server to verify."""
    return bool(cfg) and _bool(cfg, "speculative_draft", False)


_DICT_CACHE: tuple[tuple[int, int] | None, list[str], dict[str, str], dict[str, str], set[str]] = (
    None,
    [],
    {},
    {},
    set(),
)
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


def _load_dictionary_index() -> tuple[list[str], dict[str, str], dict[str, str], set[str]]:
    """Return (ranked_terms, lower_to_canonical, alias_to_canonical, personal_lower) from dictionary.json.

    Uses replacement (when present) over phrase so mishearing keys like 'hugging base' or 'kudo'
    never pollute Frontier's vocab prompt, while keeping phrase -> replacement in alias_to_canonical
    so draft_text matching can rescue misheard terms. Ranks starred > used > personal > bundled.
    """
    global _DICT_CACHE
    try:
        if not DICT_PATH.is_file():
            return [], {}, {}, set()
        st = DICT_PATH.stat()
        sig = (st.st_mtime_ns, st.st_size)
        if _DICT_CACHE[0] == sig:
            return _DICT_CACHE[1], _DICT_CACHE[2], _DICT_CACHE[3], _DICT_CACHE[4]
        data = json.loads(DICT_PATH.read_text(encoding="utf-8"))
        entries = data.get("entries") if isinstance(data, dict) else []
        if not isinstance(entries, list):
            return [], {}, {}, set()
        best: dict[str, tuple[tuple[bool, bool, bool, int], str]] = {}
        aliases: dict[str, str] = {}
        personal_lower: set[str] = set()
        for e in entries:
            if not isinstance(e, dict):
                continue
            phrase = str(e.get("phrase") or "").strip()
            repl = str(e.get("replacement") or "").strip()
            term = repl or phrase
            if not term:
                continue
            key = term.lower()
            if phrase and repl and phrase.lower() != key:
                aliases[phrase.lower()] = term
            usage = int(e.get("usage_count") or 0)
            is_personal = bool(e.get("starred")) or usage > 0 or e.get("source") != "phonon-term-list"
            if is_personal:
                personal_lower.add(key)
            score = (
                bool(e.get("starred")),
                usage > 0,
                e.get("source") != "phonon-term-list",
                usage,
            )
            prev = best.get(key)
            if prev is None or score > prev[0]:
                best[key] = (score, term)
        ranked = [term for _, term in sorted(best.values(), key=lambda x: x[0], reverse=True)]
        lookup = {term.lower(): term for term in ranked}
        _DICT_CACHE = (sig, ranked, lookup, aliases, personal_lower)
        return ranked, lookup, aliases, personal_lower
    except Exception:  # noqa: BLE001
        return [], {}, {}, set()


def load_fallback_dictionary(limit: int = 64) -> list[str]:
    ranked, _, _, _ = _load_dictionary_index()
    return ranked[:limit]


def _screen_matched_dict_terms(screen_terms: list[str] | None, lookup: dict[str, str]) -> list[str]:
    if not screen_terms or not lookup:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in screen_terms:
        s = str(raw).strip()
        if not s:
            continue
        candidates = [s]
        norm = s
        for sep in ("-", "_", "/", ":", ".", ",", ";", "(", ")", "[", "]"):
            norm = norm.replace(sep, " ")
        parts = norm.split()
        candidates.extend(parts)
        for part in parts:
            camel_parts = _CAMEL_RE.findall(part)
            if len(camel_parts) > 1:
                candidates.extend(camel_parts)
        for tok in candidates:
            k = tok.strip().lower()
            if len(k) < 2 or k in seen:
                continue
            canon = lookup.get(k)
            if canon:
                seen.add(k)
                out.append(canon)
    return out


_ENGLISH_WORDS = None


def _load_open_word_set():
    try:
        if __package__:
            from .asr_uncertainty import open_word_set
            return open_word_set
    except ImportError:
        pass
    for mod_name in ("asr_uncertainty", "sidecar.asr_uncertainty"):
        try:
            return __import__(mod_name, fromlist=["open_word_set"]).open_word_set
        except ImportError:
            continue
    import importlib.util

    sibling = Path(__file__).resolve().with_name("asr_uncertainty.py")
    if sibling.is_file():
        spec = importlib.util.spec_from_file_location("_phonon_asr_uncertainty", sibling)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.open_word_set
    return None


def _load_english_words():
    global _ENGLISH_WORDS
    if _ENGLISH_WORDS is not None:
        return _ENGLISH_WORDS
    open_word_set = _load_open_word_set()
    candidates = [
        Path(__file__).resolve().parent.parent / "assets" / "english_words.txt",
        Path("/Applications/Phonon.app/Contents/Resources/assets/english_words.txt"),
    ]
    words = frozenset()
    for p in candidates:
        if open_word_set is not None:
            loaded = open_word_set(p)
            if loaded is not None:
                words = loaded
                break
        else:
            try:
                if p.is_file():
                    words = frozenset(
                        ln.strip().lower()
                        for ln in p.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    )
                    break
            except OSError:
                continue
    _ENGLISH_WORDS = words
    return words


def _draft_matched_dict_terms(
    draft_text: str,
    ranked: list[str],
    lookup: dict[str, str],
    aliases: dict[str, str],
    already_lower: set[str],
    limit: int = 8,
    personal_lower: set[str] | None = None,
) -> list[str]:
    """Promote buried dictionary terms that match or sound close to rare/OOV words in draft_text.

    Exact matches cover all dictionary entries; fuzzy rescue runs ONLY against user personal/starred/used
    terms and skips ordinary lowercase English words so prose never injects unrelated bundled tech terms.
    """
    dt = (draft_text or "").strip()
    if not dt or not lookup:
        return []
    dt_low = dt.lower()
    out: list[str] = []
    seen = set(already_lower)

    def _add(canon: str) -> None:
        k = canon.lower()
        if k not in seen and len(out) < limit:
            seen.add(k)
            out.append(canon)

    # 1. Exact alias hit (e.g. 'hugging base' -> 'Hugging Face', 'b two hundred' -> 'B200')
    for alias, canon in aliases.items():
        if alias in dt_low:
            _add(canon)
    if len(out) >= limit:
        return out

    # 2. Exact dictionary hits + fuzzy rescue ONLY against personal/starred/used terms
    en_words = _load_english_words()
    raw_tokens = re.findall(r"[A-Za-z0-9_.-]+", dt)
    pers = personal_lower if personal_lower is not None else {t.lower() for t in ranked}
    buried_single = [
        (t.lower(), t)
        for t in ranked
        if t.lower() not in seen and t.lower() in pers and " " not in t and len(t) >= 4 and t.lower() not in en_words
    ]
    for idx, raw_tok in enumerate(raw_tokens):
        w = raw_tok.lower()
        if len(w) < 3:
            continue
        if w in lookup:
            _add(lookup[w])
            continue
        if len(w) < 5:
            continue
        is_common_english = w in en_words
        is_mid_cap = idx > 0 and raw_tok[0].isupper() and not raw_tok.isupper()
        if is_common_english and not is_mid_cap:
            continue
        best_score = 0.0
        best_term = None
        for tl, canon in buried_single:
            if tl in seen:
                continue
            if abs(len(tl) - len(w)) > 4:
                continue
            same_first = tl[0] == w[0]
            if not same_first and tl[:2] != w[:2] and tl[-3:] != w[-3:]:
                continue
            raw_ratio = difflib.SequenceMatcher(None, w, tl).ratio()
            if is_common_english:
                if not (tl[:2] == w[:2] and raw_ratio >= 0.42) and raw_ratio < 0.72:
                    continue
                score = raw_ratio + (0.18 if tl[:2] == w[:2] else 0.0)
            else:
                if raw_ratio < 0.72:
                    continue
                score = raw_ratio
            if score > best_score:
                best_score = score
                best_term = canon
        if best_term and best_score >= 0.60:
            _add(best_term)
        if len(out) >= limit:
            break
    return out


def shape_request(
    vocab: list[str] | None,
    screen_terms: list[str] | None,
    cfg: dict,
    draft_text: str = "",
) -> dict:
    """The prompt-defining fields of a /v1/dictate (and /v1/prewarm) request. Both go through
    this one function so the server builds the identical system prompt for each."""
    max_vocab = int(cfg.get("max_vocab", 64))
    ranked, lookup, aliases, personal_lower = _load_dictionary_index()
    out: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = str(term).strip()
        if not t or len(out) >= max_vocab:
            return
        k = t.lower()
        if k not in seen:
            seen.add(k)
            out.append(t)

    # 1. Promote any dictionary term appearing inside screen_terms (camelCase, paths, hyphens, etc.).
    for t in _screen_matched_dict_terms(screen_terms, lookup):
        _add(t)
    # 2. Fill from priority-ranked dictionary.json (starred -> used -> personal -> bundled),
    #    avoiding alphabetical truncation of the 600-term cmd=="terms" list.
    for t in ranked:
        if len(out) >= max_vocab:
            break
        _add(t)
    # 3. Fallback to caller-provided vocab only if dictionary.json was unavailable.
    if not out:
        for t in (vocab or []):
            if len(out) >= max_vocab:
                break
            _add(t)
    # 4. When draft_text is present, rescue buried dictionary terms matching/close to the draft
    #    (appended beyond base max_vocab so base prewarm hits whenever no rescue is needed).
    if draft_text:
        out.extend(
            _draft_matched_dict_terms(
                draft_text, ranked, lookup, aliases, seen, limit=8, personal_lower=personal_lower
            )
        )

    scr = ", ".join(str(t).strip() for t in (screen_terms or [])[:20] if str(t).strip())
    return {
        "vocab": out,
        "screen": scr,
        "mode": str(cfg.get("mode", "default")),
        "topk": int(cfg.get("topk", 6)),
    }


def _is_silence_wav(wav_bytes: bytes, min_p95_rms: float = 0.0065) -> tuple[bool, float]:
    """Return (is_silence, metric) for mono 16-bit PCM WAV bytes.

    Uses per-frame DC-centered AC RMS and a 300 ms (15-frame) sliding median so:
    - DC offsets (+1200 int16) compute AC RMS == 0 -> gated as silence.
    - Isolated 15-20 ms keyboard clicks cannot raise a 15-frame median -> gated as silence.
    - Brief real speech (0.45 s) buried in 15 s of silence produces max_med15 >= 0.012 -> kept.
    - Quiet sustained speech (2 s at 0.009 RMS) passes p95 >= 0.0065 and max_med15 >= 0.0065 -> kept.
    """
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
                return False, 1.0
            sr = wf.getframerate() or SAMPLE_RATE
            data = wf.readframes(wf.getnframes())
        frame_samples = max(1, round(sr * 0.020))
        if _np is not None:
            arr = _np.frombuffer(data, dtype=_np.int16)
            n_frames = len(arr) // frame_samples
            if n_frames == 0:
                return True, 0.0
            frames = arr[: n_frames * frame_samples].reshape(n_frames, frame_samples).astype(_np.float32)
            frames = (frames - frames.mean(axis=1, keepdims=True)) / 32768.0
            rms_list = _np.sqrt(_np.mean(frames * frames, axis=1)).tolist()
        else:
            step = frame_samples * 2
            n_frames = len(data) // step
            if n_frames == 0:
                return True, 0.0
            rms_list = []
            for i in range(n_frames):
                s = struct.unpack(f"<{frame_samples}h", data[i * step : (i + 1) * step])
                mean = sum(s) / frame_samples
                rms_list.append(math.sqrt(sum((x - mean) * (x - mean) for x in s) / frame_samples) / 32768.0)

        sorted_rms = sorted(rms_list)
        p10 = sorted_rms[int(0.10 * (n_frames - 1))]
        p95 = sorted_rms[int(0.95 * (n_frames - 1))]
        w = min(15, n_frames)
        max_med15 = 0.0
        for i in range(n_frames - w + 1):
            win = sorted(rms_list[i : i + w])
            med = win[w // 2]
            max_med15 = max(max_med15, med)

        has_sustained_speech = p95 >= min_p95_rms and max_med15 >= min_p95_rms
        has_brief_burst = max_med15 >= 0.012 and max_med15 >= p10 * 2.5
        is_speech = has_sustained_speech or has_brief_burst
        return (not is_speech), round(max(p95, max_med15), 5)
    except Exception:  # noqa: BLE001
        return False, 1.0


def pcm16_to_wav_bytes(pcm_chunks: list[bytes], sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for ch in pcm_chunks:
            if ch:
                wf.writeframes(ch)
    return buf.getvalue()


_HTTP_TLS = threading.local()


def _post_json(url: str, payload: dict, timeout_s: float) -> dict:
    """POST JSON reusing a per-thread HTTP/1.1 keep-alive connection (avoids per-request TCP handshake)."""
    body = json.dumps(payload).encode("utf-8")
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid remote ASR endpoint URL {url!r}: {exc}") from exc
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = port or (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    headers = {
        "Content-Type": "application/json",
        "Connection": "keep-alive",
        "Content-Length": str(len(body)),
    }
    conns = getattr(_HTTP_TLS, "conns", None)
    if conns is None:
        conns = {}
        _HTTP_TLS.conns = conns
    key = (scheme, host, port)
    last_err = None
    for attempt in range(2):
        conn = conns.get(key)
        if conn is None:
            cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            conn = cls(host, port, timeout=timeout_s)
            conns[key] = conn
        else:
            conn.timeout = timeout_s
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout_s)
                except OSError:
                    pass
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status >= 400:
                raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, None)
            _reset_circuit()
            return json.loads(raw.decode("utf-8") or "{}")
        except (http.client.HTTPException, OSError, BrokenPipeError, ConnectionError) as e:
            last_err = e
            try:
                conn.close()
            except Exception:  # noqa: BLE001, S110
                pass
            conns.pop(key, None)
            if attempt == 1:
                _trip_circuit()
                raise
    raise last_err  # unreachable


def dictate_wav_bytes(
    wav_bytes: bytes,
    vocab: list[str] | None = None,
    screen_terms: list[str] | None = None,
    cfg: dict | None = None,
    draft_text: str = "",
) -> tuple[str, dict]:
    cfg = cfg or load_config()
    if not cfg:
        raise RuntimeError("remote_asr not enabled")
    min_p95 = _float(cfg, "silence_min_p95_rms", 0.0065)
    if min_p95 > 0.0:
        silent, stat = _is_silence_wav(wav_bytes, min_p95_rms=min_p95)
        if silent:
            return "", {"skipped": "silence", "ac_rms": round(stat, 5)}
    draft_text = str(draft_text or "").strip()
    payload = {"wav_b64": base64.b64encode(wav_bytes).decode("ascii")}
    payload.update(shape_request(vocab, screen_terms, cfg, draft_text=draft_text))
    if draft_text:
        payload["draft_text"] = draft_text
    data = _post_json(str(cfg["url"]), payload, float(cfg.get("timeout_s", 12.0)))
    text = str(data.get("text") or "").strip()
    return text, data


def dictate_pcm16(
    pcm: bytes,
    vocab: list[str] | None = None,
    screen_terms: list[str] | None = None,
    cfg: dict | None = None,
    draft_text: str = "",
) -> tuple[str, dict]:
    """Mono 16 kHz PCM16 bytes -> (text, response)."""
    return dictate_wav_bytes(
        pcm16_to_wav_bytes([pcm], SAMPLE_RATE),
        vocab=vocab,
        screen_terms=screen_terms,
        cfg=cfg,
        draft_text=draft_text,
    )


def dictate_wav_path(
    path: str | Path,
    vocab: list[str] | None = None,
    screen_terms: list[str] | None = None,
    cfg: dict | None = None,
    draft_text: str = "",
) -> tuple[str, dict]:
    return dictate_wav_bytes(
        Path(path).read_bytes(), vocab=vocab, screen_terms=screen_terms, cfg=cfg, draft_text=draft_text
    )


def prewarm_async(
    vocab: list[str] | None, screen_terms: list[str] | None, cfg: dict | None = None
) -> dict | None:
    """Fire-and-forget POST of the prompt fields to /v1/prewarm on a daemon thread. Returns
    the payload sent (callers compare it to skip duplicate prewarms), None when off."""
    try:
        cfg = cfg or load_config()
        if not cfg or not _bool(cfg, "prewarm", True):
            return None
        payload = shape_request(vocab, screen_terms, cfg)
        url = prewarm_url(cfg)
    except Exception:  # noqa: BLE001
        return None

    def run() -> None:
        try:
            _post_json(url, payload, PREWARM_TIMEOUT_S)
        except Exception:  # noqa: BLE001, S110
            pass

    try:
        threading.Thread(target=run, name="phonon-remote-prewarm", daemon=True).start()
    except Exception:  # noqa: BLE001
        return None
    return payload


def record_remote_result(text: str, meta: dict | None = None) -> None:
    try:
        tmp = LAST_RESULT_PATH.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"text": text.strip(), "ts": time.time(), "meta": meta or {}}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, LAST_RESULT_PATH)
    except Exception as e:  # noqa: BLE001
        print(f"remote_asr: record failed: {e}", file=sys.stderr, flush=True)


def consume_remote_result(transcript: str, max_age_s: float = 20.0) -> tuple[str, dict] | None:
    if not is_enabled():
        return None
    try:
        if not LAST_RESULT_PATH.is_file():
            return None
        data = json.loads(LAST_RESULT_PATH.read_text(encoding="utf-8"))
        ts = float(data.get("ts") or 0.0)
        if time.time() - ts > max_age_s:
            return None
        saved = str(data.get("text") or "").strip()
        if saved and saved == (transcript or "").strip():
            LAST_RESULT_PATH.unlink(missing_ok=True)
            return saved, data.get("meta") or {}
    except Exception:  # noqa: BLE001
        return None
    return None


class PauseChunker:
    """Energy pause detector over streamed 16 kHz mono PCM16 (stdlib only, independent of
    stream_asr / stream_vad state).

    20 ms frames; a frame is speech when RMS (float scale) > the on threshold, and stays
    speech while RMS > off_ratio * on once speech started (hysteresis). The on threshold is
    on_rms (0.012) capped down to max(min_rms, noise_mult x the 10th percentile of the last
    10 s of frame RMS), so a quiet speaker's soft syllables still count (a fixed 0.012 lost
    words on a real clip). A cut fires when the open segment holds >= min_chunk_s of speech
    frames and the trailing silence reaches pause_ms; the chunk ends pad_ms after its last
    speech frame. Chunks tile the stream contiguously: no audio is ever dropped, so the
    remainder (the next chunk's lead-in) starts exactly at the cut. Positions are absolute."""

    FRAME = 320  # 20 ms
    HIST = 500  # frames of level history for the noise floor (10 s)

    def __init__(
        self,
        pause_ms: float = 480.0,
        min_chunk_s: float = 1.6,
        on_rms: float = 0.012,
        min_rms: float = 0.004,
        noise_mult: float = 3.0,
        off_ratio: float = 0.67,
        pad_ms: float = 150.0,
        sample_rate: int = SAMPLE_RATE,
    ):
        self.sr = sample_rate
        self.pause_ms = float(pause_ms)
        self.min_chunk_s = float(min_chunk_s)
        self.on_max, self.min_rms = float(on_rms), float(min_rms)
        self.noise_mult, self.off_ratio = float(noise_mult), float(off_ratio)
        self.on_rms = self.on_max
        self.levels: list[float] = []
        self.nframes = 0
        self.pad = round(pad_ms / 1000.0 * sample_rate)
        self.frame_ms = 1000.0 * self.FRAME / sample_rate
        self.buf = bytearray()  # unflushed PCM16 of the open segment (whole frames)
        self.partial = bytearray()  # < 1 frame not yet analyzed
        self.base = 0  # absolute sample index of buf[0]
        self.speech_samples = 0
        self.trailing_silence_ms = 0.0
        self.in_speech = False
        self.last_speech_end = None  # absolute sample index after the last speech frame

    def _update_threshold(self, rms: float) -> None:
        self.levels.append(rms)
        if len(self.levels) > self.HIST:
            del self.levels[0]
        self.nframes += 1
        if self.nframes >= 25 and self.nframes % 10 == 0:
            s = sorted(self.levels)
            floor = s[int(0.1 * (len(s) - 1))]
            self.on_rms = min(self.on_max, max(self.min_rms, self.noise_mult * floor))

    @staticmethod
    def _rms(frame: bytes) -> float:
        n = len(frame) // 2
        if n == 0:
            return 0.0
        s = struct.unpack(f"<{n}h", frame)
        return math.sqrt(sum(x * x for x in s) / n) / 32768.0

    @property
    def speech_s(self) -> float:
        return self.speech_samples / self.sr

    def feed(self, pcm: bytes) -> list[tuple[bytes, float, float]]:
        """Add audio; returns the chunks it closed as (pcm16, start_s, end_s)."""
        out = []
        self.partial += pcm
        fb = self.FRAME * 2
        nfull = len(self.partial) // fb
        if not nfull:
            return out
        frames = bytes(self.partial[: nfull * fb])
        del self.partial[: nfull * fb]
        for i in range(nfull):
            frame = frames[i * fb : (i + 1) * fb]
            rms = self._rms(frame)
            self._update_threshold(rms)
            speech = rms > (self.on_rms * self.off_ratio if self.in_speech else self.on_rms)
            self.in_speech = speech
            self.buf += frame
            end_abs = self.base + len(self.buf) // 2
            if speech:
                self.speech_samples += self.FRAME
                self.trailing_silence_ms = 0.0
                self.last_speech_end = end_abs
            else:
                self.trailing_silence_ms += self.frame_ms
            if (
                self.speech_samples >= self.min_chunk_s * self.sr
                and self.trailing_silence_ms >= self.pause_ms
                and self.last_speech_end is not None
            ):
                out.append(self._cut(end_abs))
        return out

    def _cut(self, now_abs: int) -> tuple[bytes, float, float]:
        cut_abs = min(self.last_speech_end + self.pad, now_abs)
        n = cut_abs - self.base
        chunk = bytes(self.buf[: n * 2])
        start_s = self.base / self.sr
        del self.buf[: n * 2]  # the remainder (silence after the pad) leads the next chunk
        self.base = cut_abs
        self.speech_samples = 0
        self.last_speech_end = None
        return chunk, start_s, cut_abs / self.sr

    def tail(self) -> tuple[bytes, float, float]:
        """The open segment (unanalyzed remainder included) as (pcm16, start_s, speech_s)."""
        return bytes(self.buf) + bytes(self.partial), self.base / self.sr, self.speech_s

    @property
    def total_samples(self) -> int:
        return self.base + (len(self.buf) + len(self.partial)) // 2


class ChunkFailed(RuntimeError):
    pass


class RemoteChunkStream:
    """Per-stream state of remote chunk streaming: a PauseChunker, a one-worker executor that
    sends closed chunks to /v1/dictate in order, and the committed chunk texts. `emit` is the
    sidecar's (locked) stdout writer; events stop the moment close() returns."""

    def __init__(self, rid, cfg: dict, emit, dictate=None):
        self.rid = rid
        self.cfg = cfg
        self.emit = emit
        self.dictate = dictate or dictate_pcm16
        self.chunker = PauseChunker(
            pause_ms=_float(cfg, "pause_ms", 480.0), min_chunk_s=_float(cfg, "min_chunk_s", 1.6)
        )
        self.executor: ThreadPoolExecutor | None = None
        self.futures: list = []
        self.committed: list[str] = []
        self.metas: list[dict] = []
        self.cuts: list[tuple[float, float]] = []
        self.index = 0
        self.failed: str | None = None
        self.closed = False
        self.lock = threading.Lock()

    @property
    def submitted(self) -> int:
        return len(self.futures)

    def feed(self, pcm: bytes, vocab, screen_terms) -> None:
        for chunk, start_s, end_s in self.chunker.feed(pcm):
            self._submit(chunk, start_s, end_s, list(vocab or []), list(screen_terms or []))

    def _submit(self, chunk, start_s, end_s, vocab, screen) -> None:
        if self.closed or self.failed:
            return
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phonon-remote-chunk")
        self.cuts.append((start_s, end_s))
        self.futures.append(self.executor.submit(self._job, chunk, start_s, end_s, vocab, screen))

    def _job(self, chunk, start_s, end_s, vocab, screen) -> None:
        if self.closed or self.failed:
            return
        t0 = time.perf_counter()
        try:
            text, meta = self.dictate(chunk, vocab=vocab, screen_terms=screen, cfg=self.cfg)
        except Exception as e:  # noqa: BLE001
            self.failed = f"chunk {start_s:.2f}-{end_s:.2f}s: {e}"
            print(f"remote_asr: {self.failed}", file=sys.stderr, flush=True)
            return
        secs = time.perf_counter() - t0
        with self.lock:
            if self.closed:
                return
            self.metas.append(meta if isinstance(meta, dict) else {})
            if not text:
                return
            self.committed.append(text)
            joined = " ".join(self.committed)
            idx = self.index
            self.index += 1
            self.emit(
                {
                    "type": "segment",
                    "id": self.rid,
                    "index": idx,
                    "text": joined,
                    "preview": joined,
                    "seconds": secs,
                }
            )
            self.emit(
                {"type": "result", "id": self.rid, "text": joined, "partial": True, "seconds": secs}
            )

    def finish(
        self, extra_pcm: bytes, vocab, screen_terms, min_tail_speech_s: float = 0.25, draft_text=""
    ):
        """Close the stream: feed `extra_pcm` (audio only in the wav), wait for the chunk
        requests, send the tail if it holds speech. Returns (text, meta); raises ChunkFailed
        when any request failed (the caller falls back to one request over all the audio).
        `draft_text`: the tail's draft for speculative verification, or a callable taking the
        tail's absolute start in seconds and returning it; "" sends none."""
        t0 = time.perf_counter()
        if extra_pcm:
            self.feed(extra_pcm, vocab, screen_terms)
        timeout = float(self.cfg.get("timeout_s", 12.0)) * max(1, len(self.futures)) + 1.0
        if self.futures:
            _done, not_done = futures_wait(self.futures, timeout=timeout)
            if not_done:
                self.failed = self.failed or "chunk requests timed out"
        if self.failed:
            raise ChunkFailed(self.failed)
        tail, tail_start, tail_speech = self.chunker.tail()
        tail_text = ""
        tail_ms = 0.0
        tmeta = {}
        draft = ""
        if tail and tail_speech >= min_tail_speech_s:
            t1 = time.perf_counter()
            try:
                draft = draft_text(tail_start) if callable(draft_text) else draft_text
            except Exception:  # noqa: BLE001  (a bad draft only costs speed)
                draft = ""
            draft = str(draft or "").strip()
            kw = {"draft_text": draft} if draft else {}
            try:
                tail_text, tmeta = self.dictate(
                    tail, vocab=list(vocab or []), screen_terms=list(screen_terms or []), cfg=self.cfg, **kw
                )
            except Exception as e:
                raise ChunkFailed(f"tail: {e}") from e
            tail_ms = (time.perf_counter() - t1) * 1000.0
            tmeta = tmeta if isinstance(tmeta, dict) else {}
            self.metas.append(tmeta)
        with self.lock:
            parts = list(self.committed) + ([tail_text] if tail_text else [])
        text = " ".join(p for p in parts if p).strip()
        meta = {
            "ms": (time.perf_counter() - t0) * 1000.0,
            "tail_ms": tail_ms,
            "chunks": len(self.futures),
            "tail_s": len(tail) / 2 / SAMPLE_RATE if tail else 0.0,
            "tail_speech_s": tail_speech,
            "tail_sent": bool(tail_text) or (bool(tail) and tail_speech >= min_tail_speech_s),
            "cuts": [[round(a, 3), round(b, 3)] for a, b in self.cuts],
            "tokens": sum(int(m.get("tokens") or 0) for m in self.metas),
            "prefix_hit": [m.get("prefix_hit") for m in self.metas],
            "engine": "remote-asr-chunked",
        }
        if draft:  # the tail's speculative verification stats
            meta["draft_words"] = len(draft.split())
            for k in ("spec_steps", "spec_accepted", "spec_accept_rate"):
                meta[k] = tmeta.get(k)
        return text, meta

    def close(self) -> None:
        with self.lock:
            self.closed = True
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None


def _merge_hybrid_draft(prev_v6: str, live_parakeet: str) -> str:
    """Keep cleaned v6 prefix from an earlier rolling pass (~95% spec accept) + new Parakeet tail."""
    pv = str(prev_v6 or "").strip()
    pk = str(live_parakeet or "").strip()
    if not pv:
        return pk
    if not pk:
        return pv
    pv_words = pv.split()
    pk_words = pk.split()
    if len(pk_words) <= len(pv_words):
        return pv
    # Find the last 2-word (or 1-word) anchor from prev_v6 inside live_parakeet (case/punct-insensitive)
    def norm(w: str) -> str:
        return "".join(ch for ch in w.lower() if ch.isalnum())

    pv_n = [norm(w) for w in pv_words]
    pk_n = [norm(w) for w in pk_words]
    cut = None
    if len(pv_n) >= 2:
        a, b = pv_n[-2], pv_n[-1]
        for j in range(len(pk_n) - 1, 0, -1):
            if pk_n[j] == b and pk_n[j - 1] == a:
                cut = j + 1
                break
    if cut is None and pv_n:
        b = pv_n[-1]
        for j in range(len(pk_n) - 1, max(-1, len(pv_n) - 4), -1):
            if pk_n[j] == b:
                cut = j + 1
                break
    if cut is None:
        cut = len(pv_words)
    tail = pk_words[cut:]
    return (pv + " " + " ".join(tail)).strip() if tail else pv


class RemoteRollingStream:
    """Non-destructive full-context rolling pre-compute for near-zero key-up latency.

    Never chops mid-sentence under commit_s (14 s). Instead, as soon as trailing silence hits
    settle_ms (default 120 ms) while the hotkey is still held, a single background worker sends
    the full open utterance + live draft to /v1/dictate. On key-up:
      - If no new voiced speech arrived after the completed pass -> return immediately (~2 ms).
      - If an in-flight pass already covers all voiced speech -> await only its remaining ms.
      - Otherwise -> run one final full-context pass seeded with the previous v6 rolling text +
        Parakeet tail.
    For long utterances (> commit_s with >= commit_pause_ms silence), commits completed text
    and slides the window forward so even multi-minute dictations finish instantly on key-up.
    """

    FRAME = 320  # 20 ms at 16 kHz
    HIST = 500

    def __init__(self, rid, cfg: dict, emit, dictate=None):
        self.rid = rid
        self.cfg = cfg
        self.emit = emit
        self.dictate = dictate or dictate_pcm16
        self.sr = SAMPLE_RATE
        self.frame_ms = 1000.0 * self.FRAME / self.sr
        self.settle_ms = _float(cfg, "settle_ms", 160.0)
        self.pad_samples = round(_float(cfg, "rolling_pad_ms", 120.0) / 1000.0 * self.sr)
        self.grace_samples = round(_float(cfg, "rolling_grace_ms", 80.0) / 1000.0 * self.sr)
        self.commit_s = _float(cfg, "commit_s", 10.0)
        self.commit_pause_ms = _float(cfg, "commit_pause_ms", 700.0)
        self.min_speech_samples = round(0.20 * self.sr)
        self.margin_db = 12.0
        self.abs_floor_db = -55.0
        self.hang_frames = 2
        self._hang = 0
        self._levels_db: list[float] = []
        self._floor_db: float | None = None
        self._nframes = 0

        self.lock = threading.Lock()
        self._buf = bytearray()
        self._partial = bytearray()
        self._base = 0  # absolute sample index of _buf[0]
        self._speech_samples = 0
        self._trailing_sil_ms = 0.0
        self._last_voiced: int | None = None

        self._vocab: list[str] = []
        self._screen: list[str] = []
        self._latest_draft = ""
        self._committed: list[str] = []
        self._metas: list[dict] = []

        self._executor: ThreadPoolExecutor | None = None
        self._inflight_fut = None
        self._inflight_voiced = -1
        self._inflight_base = -1
        self._last_submitted_voiced = -1
        self._done_text = ""
        self._done_meta: dict = {}
        self._done_voiced = -1
        self._done_base = -1
        self._jobs_run = 0
        self._closed = False

    @property
    def submitted(self) -> int:
        # Always handle stream_finish through RemoteRollingStream when active
        return 1

    def _update_threshold(self, db: float) -> float:
        self._levels_db.append(db)
        if len(self._levels_db) > 1500:
            del self._levels_db[0]
        if self._nframes % 10 == 0 or self._floor_db is None:
            s = sorted(self._levels_db)
            self._floor_db = s[int(0.1 * (len(s) - 1))]
        self._nframes += 1
        return max(self._floor_db + self.margin_db, self.abs_floor_db)

    def _ingest_locked(self, pcm: bytes) -> None:
        self._partial += pcm
        fb = self.FRAME * 2
        nfull = len(self._partial) // fb
        if not nfull:
            return
        frames = bytes(self._partial[: nfull * fb])
        del self._partial[: nfull * fb]
        if _np is not None:
            arr = _np.frombuffer(frames, dtype=_np.int16).reshape(nfull, self.FRAME).astype(_np.float32)
            rms_list = (_np.sqrt((arr * arr).mean(axis=1)) / 32768.0).tolist()
        else:
            rms_list = [PauseChunker._rms(frames[i * fb : (i + 1) * fb]) for i in range(nfull)]
        self._buf += frames
        base_end = self._base + len(self._buf) // 2 - nfull * self.FRAME
        for i, rms in enumerate(rms_list):
            db = 20.0 * math.log10(rms + 1e-9)
            thr = self._update_threshold(db)
            if db > thr:
                self._hang = self.hang_frames
                speech = True
            elif self._hang > 0:
                self._hang -= 1
                speech = True
            else:
                speech = False
            end_abs = base_end + (i + 1) * self.FRAME
            if speech:
                self._speech_samples += self.FRAME
                self._trailing_sil_ms = 0.0
                self._last_voiced = end_abs
            else:
                self._trailing_sil_ms += self.frame_ms

    def _maybe_commit_long_locked(self) -> None:
        """For long utterances (> commit_s) at a genuine pause (>= commit_pause_ms), freeze the
        already-decoded prefix and slide _buf forward so long dictations stay fast too."""
        buf_s = len(self._buf) / 2 / self.sr
        if (
            buf_s >= self.commit_s
            and self._trailing_sil_ms >= self.commit_pause_ms
            and self._inflight_fut is None
            and self._last_voiced is not None
            and self._done_base == self._base
            and self._done_voiced >= self._last_voiced - self.grace_samples
            and self._done_text
        ):
            now_abs = self._base + len(self._buf) // 2
            cut_abs = min(self._last_voiced + self.pad_samples, now_abs)
            drop_samples = max(0, cut_abs - self._base)
            del self._buf[: drop_samples * 2]
            self._committed.append(self._done_text)
            self._metas.append(self._done_meta)
            self._base = cut_abs
            self._speech_samples = 0
            self._last_voiced = None
            self._done_text = ""
            self._done_meta = {}
            self._done_voiced = -1
            self._done_base = -1
            self._last_submitted_voiced = -1

    def _maybe_launch_locked(self) -> None:
        if self._closed or self._inflight_fut is not None:
            return
        if self._last_voiced is None or self._speech_samples < self.min_speech_samples:
            return
        if self._last_voiced <= self._last_submitted_voiced:
            return
        if self._trailing_sil_ms < self.settle_ms:
            return
        now_abs = self._base + len(self._buf) // 2
        end_abs = min(self._last_voiced + self.pad_samples, now_abs)
        n_samp = max(0, end_abs - self._base)
        if n_samp <= 0:
            return
        pcm_snap = bytes(self._buf[: n_samp * 2])
        voiced_snap = self._last_voiced
        base_snap = self._base
        vocab_snap = list(self._vocab)
        screen_snap = list(self._screen)
        prev_v6 = self._done_text if self._done_base == base_snap else ""
        draft_snap = _merge_hybrid_draft(prev_v6, self._latest_draft)
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phonon-remote-roll")
        self._inflight_voiced = voiced_snap
        self._inflight_base = base_snap
        self._last_submitted_voiced = voiced_snap
        self._inflight_fut = self._executor.submit(
            self._job, pcm_snap, voiced_snap, base_snap, vocab_snap, screen_snap, draft_snap
        )

    def _job(self, pcm: bytes, voiced_end: int, base_at: int, vocab, screen, draft: str) -> None:
        if self._closed:
            return
        kw = {"draft_text": draft} if draft else {}
        try:
            text, meta = self.dictate(pcm, vocab=vocab, screen_terms=screen, cfg=self.cfg, **kw)
        except Exception as e:  # noqa: BLE001
            print(f"remote_asr rolling precommit err: {e}", file=sys.stderr, flush=True)
            with self.lock:
                self._inflight_fut = None
            return
        meta = meta if isinstance(meta, dict) else {}
        with self.lock:
            self._inflight_fut = None
            self._jobs_run += 1
            if self._closed:
                return
            if base_at == self._base:
                self._done_text = text
                self._done_meta = meta
                self._done_voiced = voiced_end
                self._done_base = base_at
                self._maybe_commit_long_locked()
            # If more speech arrived while we were running and has already settled, chain immediately
            self._maybe_launch_locked()

    def feed(self, pcm: bytes, vocab, screen_terms, draft_text: str = "") -> None:
        with self.lock:
            if self._closed:
                return
            self._vocab = list(vocab or [])
            self._screen = list(screen_terms or [])
            if draft_text:
                self._latest_draft = str(draft_text).strip()
            if pcm:
                self._ingest_locked(pcm)
            self._maybe_commit_long_locked()
            self._maybe_launch_locked()

    def finish(
        self, extra_pcm: bytes, vocab, screen_terms, min_tail_speech_s: float = 0.20, draft_text=""
    ):
        t0 = time.perf_counter()
        with self.lock:
            self._vocab = list(vocab or [])
            self._screen = list(screen_terms or [])
            if extra_pcm:
                self._ingest_locked(extra_pcm)
            # Also count unanalyzed partial bytes if any
            last_v = self._last_voiced
            speech_s = self._speech_samples / self.sr
            base_now = self._base
            done_ok = (
                self._done_base == base_now
                and last_v is not None
                and self._done_voiced >= last_v - self.grace_samples
                and (bool(self._done_text) or speech_s < min_tail_speech_s)
            )
            inflight_fut = self._inflight_fut
            inflight_covers = (
                inflight_fut is not None
                and self._inflight_base == base_now
                and last_v is not None
                and self._inflight_voiced >= last_v - self.grace_samples
            )
            no_speech_open = last_v is None or speech_s < min_tail_speech_s

        hit_mode = "final"
        tail_text = ""
        tmeta: dict = {}
        draft_used = ""

        if no_speech_open:
            hit_mode = "empty_tail"
            tail_text = ""
        elif done_ok:
            hit_mode = "cached"
            with self.lock:
                tail_text = self._done_text
                tmeta = dict(self._done_meta)
        elif inflight_covers and inflight_fut is not None:
            hit_mode = "inflight"
            inflight_fut.result(timeout=float(self.cfg.get("timeout_s", 12.0)) + 1.0)
            with self.lock:
                if self._done_base == base_now and self._done_voiced >= (last_v or 0) - self.grace_samples:
                    tail_text = self._done_text
                    tmeta = dict(self._done_meta)
                else:
                    hit_mode = "final"
        if hit_mode == "final":
            # Wait for any stale in-flight request so the remote worker doesn't pile up & we get its v6 draft
            if inflight_fut is not None:
                try:
                    inflight_fut.result(timeout=float(self.cfg.get("timeout_s", 12.0)) + 1.0)
                except Exception:  # noqa: BLE001, S110
                    pass
            with self.lock:
                tail_pcm = bytes(self._buf) + bytes(self._partial)
                tail_start_s = self._base / self.sr
                prev_v6 = self._done_text if self._done_base == self._base else ""
                pk_draft = self._latest_draft
            if callable(draft_text):
                try:
                    d_from_cb = str(draft_text(tail_start_s) or "").strip()
                    if d_from_cb:
                        pk_draft = d_from_cb
                except Exception:  # noqa: BLE001, S110
                    pass
            elif draft_text:
                pk_draft = str(draft_text).strip()
            draft_used = _merge_hybrid_draft(prev_v6, pk_draft)
            kw = {"draft_text": draft_used} if draft_used else {}
            try:
                tail_text, tmeta = self.dictate(
                    tail_pcm,
                    vocab=list(vocab or []),
                    screen_terms=list(screen_terms or []),
                    cfg=self.cfg,
                    **kw,
                )
            except Exception as e:
                raise ChunkFailed(f"rolling final: {e}") from e
            tmeta = tmeta if isinstance(tmeta, dict) else {}

        with self.lock:
            parts = list(self._committed) + ([tail_text] if tail_text else [])
            jobs_run = self._jobs_run
        text = " ".join(p for p in parts if p).strip()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "ms": wall_ms,
            "srv_ms": tmeta.get("ms"),
            "rolling_hit": hit_mode,
            "rolling_jobs": jobs_run,
            "chunks": len(self._committed),
            "tail_sent": hit_mode == "final",
            "tokens": tmeta.get("tokens") or 0,
            "prefix_hit": tmeta.get("prefix_hit"),
            "engine": "remote-asr-rolling",
        }
        if draft_used or tmeta.get("spec_steps") is not None:
            meta["draft_words"] = len((draft_used or self._latest_draft).split())
            for k in ("spec_steps", "spec_accepted", "spec_accept_rate"):
                meta[k] = tmeta.get(k)
        return text, meta

    def close(self) -> None:
        with self.lock:
            self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
