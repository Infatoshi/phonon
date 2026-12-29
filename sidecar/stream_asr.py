"""Transcribe a dictation while it is spoken, with whole-recording quality at release.

Audio streams in (0.4 s chunks from the app). A causal VAD (stream_vad.py) closes a segment at
each pause; once `after_s` of audio past the segment has arrived, the segment is transcribed inside
a window with `before_s` of audio before it and `after_s` after it, keeping only the words whose
first token starts inside the segment. Every `round_every` chunks a speculative round transcribes
the audio after the last transcribed piece (with `before_s` of left context), so the transcript
so far reaches the current moment. At release only [t_cut - release_before_s, end] is transcribed,
where t_cut = (end of the last round) - release_overlap_s: words before t_cut come from the round,
which heard them with at least release_overlap_s of right context. With soft_max_s > 0 a round
that finds more than soft_max_s of pending audio also commits its words up to
(end - soft_overlap_s) as a piece, so rounds stay short in long stretches without pauses.

The app uses SCHEME: no pause cuts, so every round transcribes the whole recording so far, and
the release re-transcribes from 8 s before the last round's cut with 2 s of overlap. Past 60 s of
pending audio a round commits its words and later rounds keep 20 s of left context, so no window
exceeds 80.4 s (Metal Parakeet's capacity is 82 s). On pubeval_v0 (1,351 public clips of 3-60 s
with human transcripts), windowed minus whole-file verbatim WER, paired bootstrap 95% CI:
SCHEME +0.0009 [-0.0006, +0.0023], every length band's CI includes 0; the same rounds with a 1 s
release window +0.0047 [+0.0029, +0.0064]; pause-cut segments with 4 s of left context and a 1 s
release window +0.0119 [+0.0093, +0.0147]; commits every 30 s with 20 s of left context
+0.0044 [+0.0015, +0.0079] (the 30-60 s band +0.010). Parakeet needs the long left context.

When the speaker stopped before letting go, the release needs no transcription: if every frame
from quiet_reuse_s before the last round's end to the end of the audio is silence, the release is
that round's transcript (it heard every word, with the whole recording as left context, and the
refiner already has it), and rounds pause while that holds, so the refiner can finish its draft.
pubeval_v0 with SCHEME: +0.0005 [-0.0010, +0.0019]. On 40 of the owner's recordings with their real
key-up silence it applied to about a third of releases (the median pause before letting go is
0.24 s), and those reached refined text 12 ms after key up instead of 30 ms (2 runs).

`transcribe_words(samples, offset_s)` returns [(word, absolute start s), ...]; MLX lives in the
caller, so this module is testable without it.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from .stream_vad import FRAME, StreamVAD
except ImportError:
    from stream_vad import FRAME, StreamVAD

FRAME_S = 0.02
LOW_MARGIN_ALT_THRESHOLD = 2.2
PAUSE_GAP_THRESHOLD_MS = 250
# the app's settings (asr_server.stream_transcriber); see the module docstring for the measurements
SCHEME = {
    "pause_s": 1e9,  # no pause cuts: rounds transcribe the whole recording so far
    "before_s": 20.0,  # left context of rounds after a commit
    "soft_max_s": 60.0,  # commit past 60 s of pending audio: windows stay under 82 s
    "soft_overlap_s": 2.0,
    "release_before_s": 8.0,
    "release_overlap_s": 2.0,
    "quiet_reuse_s": 0.1,  # release = the last round when only silence followed it
    "quiet_skip": True,  # and no rounds over that silence
}


class WordTelemetryList(list):
    """A list of word telemetry dicts carrying optional window-level acoustic alternatives."""

    def __init__(self, items=(), alternatives=()):
        super().__init__(items)
        self.alternatives = list(alternatives)


def _decode_vocab_piece(token_id: int | None, vocabulary) -> str | None:
    if token_id is None or vocabulary is None:
        return None
    if 0 <= token_id < len(vocabulary):
        piece = vocabulary[token_id]
        if piece == "<unk>":
            return None
        return piece.replace("▁", " ")
    return None


def _reconstruct_alt_word(
    pieces: list, min_idx: int, alt_piece: str, word_text: str
) -> str | None:
    """Substitute pieces[min_idx] with alt_piece while collapsing BPE boundary overlap
    (e.g. [' F', 'l', 'u', 'id'] with alt_piece=' fl' -> 'fluid', not 'flluid') and
    dropping case-only or non-alnum noise runner-ups."""
    prefix = "".join(getattr(t, "text", "") or "" for t in pieces[:min_idx])
    orig_piece = getattr(pieces[min_idx], "text", "") or ""
    suffix = "".join(getattr(t, "text", "") or "" for t in pieces[min_idx + 1 :])
    orig_s = orig_piece.lstrip()
    alt_s = alt_piece.lstrip()
    if suffix and len(alt_s) > len(orig_s):
        extra = (
            alt_s[len(orig_s) :]
            if alt_s.lower().startswith(orig_s.lower())
            else alt_s
        )
        max_ov = min(len(extra), len(suffix))
        for k in range(max_ov, 0, -1):
            if extra[-k:].lower() == suffix[:k].lower():
                suffix = suffix[k:]
                break
    alt_word = (prefix + alt_piece + suffix).strip()
    if not alt_word or alt_word.lower() == word_text.lower():
        return None
    if any(ch.isalnum() for ch in word_text) and not any(ch.isalnum() for ch in alt_word):
        return None
    return alt_word


def words_of(result, offset_s: float) -> list[tuple[str, float]]:
    """Words with absolute start times from a parakeet-mlx AlignedResult."""
    out: list[list] = []
    for sentence in getattr(result, "sentences", None) or ():
        for token in getattr(sentence, "tokens", None) or ():
            if not out or token.text.startswith(" "):
                out.append([token.text, token.start + offset_s])
            else:
                out[-1][0] += token.text
    return [(w.strip(), s) for w, s in out if w.strip()]


def word_telemetry_of(
    result,
    offset_s: float = 0.0,
    *,
    vocabulary=None,
    alternatives=None,
) -> WordTelemetryList:
    """Group subword tokens of an AlignedResult into word-level telemetry dicts preserving
    timestamps, pause gaps, min confidence, min top-2 logit margin, and runner-up alt."""
    groups: list[list] = []
    for sentence in getattr(result, "sentences", None) or ():
        for token in getattr(sentence, "tokens", None) or ():
            txt = getattr(token, "text", "") or ""
            if not groups or txt.startswith(" "):
                groups.append([token])
            else:
                groups[-1].append(token)

    words: list[dict] = []
    prev_end_s: float | None = None
    for pieces in groups:
        word_text = "".join(getattr(t, "text", "") or "" for t in pieces).strip()
        if not word_text:
            continue
        start_s = round(float(getattr(pieces[0], "start", 0.0)) + offset_s, 3)
        last = pieces[-1]
        last_end = getattr(last, "end", None)
        if last_end is None:
            last_end = float(getattr(last, "start", 0.0)) + float(
                getattr(last, "duration", 0.0)
            )
        end_s = round(max(start_s, float(last_end) + offset_s), 3)
        pause_ms = (
            0
            if prev_end_s is None
            else max(0, round((start_s - prev_end_s) * 1000.0))
        )
        prev_end_s = end_s

        confs = []
        margins: list[tuple[int, float]] = []
        for idx, tok in enumerate(pieces):
            c = getattr(tok, "confidence", None)
            if c is not None and math.isfinite(float(c)):
                confs.append(float(c))
            mg = getattr(tok, "margin", None)
            if mg is None:
                mg = getattr(tok, "blank_margin", None)
            if mg is not None and math.isfinite(float(mg)):
                margins.append((idx, float(mg)))

        conf = round(min(confs), 4) if confs else 1.0
        margin: float | None = None
        alt: str | None = None
        if margins:
            min_idx, min_mg = min(margins, key=lambda pair: pair[1])
            margin = round(min_mg, 3)
            if min_mg < LOW_MARGIN_ALT_THRESHOLD:
                alt_piece = getattr(pieces[min_idx], "alt", None)
                if alt_piece is None:
                    alt_piece = _decode_vocab_piece(
                        getattr(pieces[min_idx], "runner_up_id", None), vocabulary
                    )
                if alt_piece:
                    alt = _reconstruct_alt_word(pieces, min_idx, alt_piece, word_text)

        words.append(
            {
                "word": word_text,
                "start_s": start_s,
                "end_s": end_s,
                "pause_before_ms": pause_ms,
                "conf": conf,
                "margin": margin,
                "alt": alt,
            }
        )

    alts = list(alternatives) if alternatives is not None else list(
        getattr(result, "asr_alternatives", None) or ()
    )
    return WordTelemetryList(words, alternatives=alts)


def build_asr_telemetry(
    words,
    rescore_alternatives=None,
    *,
    pause_threshold_ms: int = PAUSE_GAP_THRESHOLD_MS,
    max_alternatives: int = 12,
) -> dict:
    """Build normalized JSON-serializable telemetry fields (`asr_tokens`, `asr_score`,
    `asr_alternatives`, `asr_pauses`) from word telemetry dicts (or legacy (word, start_s) tuples)."""
    tokens: list[dict] = []
    prev_end_s: float | None = None
    for item in words or ():
        if isinstance(item, dict):
            w_text = str(item.get("word") or "").strip()
            if not w_text:
                continue
            start_s = round(float(item.get("start_s", 0.0)), 3)
            end_s = round(max(start_s, float(item.get("end_s", start_s))), 3)
            pause_ms = (
                0
                if prev_end_s is None
                else max(0, round((start_s - prev_end_s) * 1000.0))
            )
            prev_end_s = end_s
            conf_raw = item.get("conf", 1.0)
            conf = round(float(conf_raw), 4) if conf_raw is not None else 1.0
            mg_raw = item.get("margin")
            mg = round(float(mg_raw), 3) if mg_raw is not None else None
            tokens.append(
                {
                    "word": w_text,
                    "start_s": start_s,
                    "end_s": end_s,
                    "pause_before_ms": pause_ms,
                    "conf": conf,
                    "margin": mg,
                    "alt": item.get("alt"),
                }
            )
        else:
            w_text, start_s = str(item[0]).strip(), round(float(item[1]), 3)
            if not w_text:
                continue
            pause_ms = (
                0
                if prev_end_s is None
                else max(0, round((start_s - prev_end_s) * 1000.0))
            )
            prev_end_s = start_s
            tokens.append(
                {
                    "word": w_text,
                    "start_s": start_s,
                    "end_s": start_s,
                    "pause_before_ms": pause_ms,
                    "conf": 1.0,
                    "margin": None,
                    "alt": None,
                }
            )

    asr_score = (
        round(sum(t["conf"] for t in tokens) / len(tokens), 4) if tokens else None
    )
    asr_pauses = [
        {"word_idx": idx, "ms": t["pause_before_ms"], "at_s": t["start_s"]}
        for idx, t in enumerate(tokens)
        if idx > 0 and t["pause_before_ms"] >= pause_threshold_ms
    ]

    # Merge rescore alternatives first, then low-margin decode runner-ups.
    merged_alts: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    rescore_alt_by_span: dict[str, str] = {}
    for entry in rescore_alternatives or ():
        if not isinstance(entry, dict):
            continue
        span = str(entry.get("span") or entry.get("heard") or "").strip()
        alt = str(entry.get("alt") or "").strip()
        if not span or not alt or span == alt:
            continue
        key = (span.lower(), alt.lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        rescore_alt_by_span.setdefault(span.lower(), alt)
        merged_alts.append(
            {
                "span": span,
                "alt": alt,
                "margin": round(float(entry.get("margin", 0.0)), 2),
                "delta_logp": round(
                    float(entry.get("delta_logp", entry.get("margin", 0.0))), 2
                ),
                "conf": entry.get("conf"),
                "source": str(entry.get("source") or "rescore_near_miss"),
            }
        )

    # Propagate single-word rescore alternatives onto word telemetry records lacking an alt.
    for tok in tokens:
        if tok["alt"] is None:
            alt_match = rescore_alt_by_span.get(tok["word"].lower())
            if alt_match and alt_match != tok["word"]:
                tok["alt"] = alt_match

    decode_runners = [
        tok
        for tok in tokens
        if tok["alt"]
        and tok["margin"] is not None
        and tok["margin"] < LOW_MARGIN_ALT_THRESHOLD
    ]
    decode_runners.sort(key=lambda t: (t["margin"], t["conf"]))
    for tok in decode_runners:
        if len(merged_alts) >= max_alternatives:
            break
        key = (tok["word"].lower(), str(tok["alt"]).lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        merged_alts.append(
            {
                "span": tok["word"],
                "alt": tok["alt"],
                "margin": round(float(tok["margin"]), 2),
                "delta_logp": round(-float(tok["margin"]), 2),
                "conf": tok["conf"],
                "source": "decode_runner_up",
            }
        )

    return {
        "asr_tokens": tokens,
        "asr_score": asr_score,
        "asr_alternatives": merged_alts[:max_alternatives],
        "asr_pauses": asr_pauses,
    }


def _word_text(item) -> str:
    return item["word"] if isinstance(item, dict) else item[0]


def _word_start(item) -> float:
    return item["start_s"] if isinstance(item, dict) else item[1]


def select_words(words, start_f: int, end_f: int) -> list:
    a, b = start_f * FRAME_S, end_f * FRAME_S
    return [item for item in words if a <= _word_start(item) < b]


def select(words, start_f: int, end_f: int) -> str:
    return " ".join(_word_text(item) for item in select_words(words, start_f, end_f)).strip()


def join(texts) -> str:
    return " ".join(t.strip() for t in texts if t and t.strip()).strip()


class StreamTranscriber:
    def __init__(
        self,
        transcribe_words,
        pause_s: float = 0.5,
        before_s: float = 4.0,
        after_s: float = 2.0,
        release_before_s: float = 1.0,
        release_overlap_s: float = 0.5,
        round_every: int = 1,
        min_seg_s: float = 1.0,
        soft_max_s: float = 0.0,
        soft_overlap_s: float = 1.0,
        quiet_reuse_s: float = 0.0,
        quiet_skip: bool = False,
    ):
        self.tw = transcribe_words
        self.vad = StreamVAD(pause_s, min_seg_s)
        self.before_f = round(before_s / FRAME_S)
        self.after_f = round(after_s / FRAME_S)
        self.rel_before_f = round(release_before_s / FRAME_S)
        self.overlap_f = round(release_overlap_s / FRAME_S)
        self.soft_f = round(soft_max_s / FRAME_S)
        self.soft_overlap_f = round(soft_overlap_s / FRAME_S)
        self.round_every = round_every
        self.audio = np.zeros(16000 * 30, dtype=np.float32)
        self.n = 0
        self.cuts: list[int] = []  # VAD pause cuts, in frames
        self.next_cut = 0  # first cut whose segment is not transcribed yet
        self.pieces: list[
            dict
        ] = []  # committed {"s", "e", "text"}, contiguous from frame 0
        self.pend = 0  # end of the last piece: everything after it is pending
        self.chunks = 0
        self.round_chunk = 0  # chunk count at the last round
        self.last_round = None  # (pend, f1, pieces before the round, words)
        self.stable = ""  # transcript so far without the words the release may revise
        self.asr_calls = 0
        self.soft_cuts = 0
        # quiet_reuse_s > 0: when nothing but silence follows (the last round's end - quiet_reuse_s),
        # the release is that round's transcript; quiet_skip: no round while that holds either
        self.quiet_f = round(quiet_reuse_s / FRAME_S) if quiet_reuse_s > 0 else -1
        self.quiet_skip = quiet_skip and self.quiet_f >= 0
        self.reused = False
        self.skipped_rounds = 0
        self.final_words: list = []
        self.final_alternatives: list = []

    def _committed_words(self, k: int | None = None) -> list:
        out: list = []
        for p in self.pieces[: len(self.pieces) if k is None else k]:
            out.extend(p.get("words") or ())
        return out

    def _committed_alternatives(self, k: int | None = None) -> list:
        out: list = []
        for p in self.pieces[: len(self.pieces) if k is None else k]:
            out.extend(p.get("alts") or ())
        return out

    def telemetry(self) -> dict:
        """Normalized word telemetry, utterance score, pauses, and close alternatives from finish()."""
        return build_asr_telemetry(self.final_words, self.final_alternatives)

    # -- audio ----------------------------------------------------------------------------
    def _append(self, samples) -> list[tuple[int, int]]:
        need = self.n + len(samples)
        if need > len(self.audio):
            grown = np.zeros(max(need, 2 * len(self.audio)), dtype=np.float32)
            grown[: self.n] = self.audio[: self.n]
            self.audio = grown
        self.audio[self.n : need] = samples
        self.n = need
        return self.vad.feed(samples)

    def frames(self) -> int:
        return (self.n + FRAME - 1) // FRAME

    def _words(self, start_f: int, end_f: int):
        self.asr_calls += 1
        x = self.audio[start_f * FRAME : min(end_f * FRAME, self.n)]
        return self.tw(x, start_f * FRAME_S)

    def _speech(self, start_f: int, end_f: int) -> bool:
        return self.vad.has_speech(start_f, end_f)

    def _quiet_after_round(self) -> bool:
        """Every frame since quiet_f before the last round's end is silence to the VAD and far
        below speech: under the recording's 5th percentile frame RMS plus a tenth of the way to
        its 95th. Both must agree: the VAD's moving floor rises to speech level in long stretches
        without pauses, and fixed levels can miss soft speech next to loud speech."""
        if self.quiet_f < 0 or self.last_round is None:
            return False
        h = self.vad.hist
        f = max(0, self.last_round[1] - self.quiet_f)
        if f >= len(h) or self._speech(f, len(h)):
            return False
        lv = 10 ** (np.asarray(h, dtype=np.float64) / 20)
        lo, hi = np.percentile(lv, 5), np.percentile(lv, 95)
        return bool(lv[f:].max() < lo + 0.1 * (hi - lo))

    def committed(self, k: int | None = None) -> str:
        return join(
            p["text"] for p in self.pieces[: len(self.pieces) if k is None else k]
        )

    # -- streaming --------------------------------------------------------------------------
    def feed(self, samples, work: bool = True) -> list[str]:
        """Add a chunk. Returns the transcript so far when it changed (at most one string).
        With work=False only the audio and the VAD advance (the caller is behind real time and
        folds several chunks into one pass, or the release is already queued).
        self.stable then holds the same transcript without the round's last
        release_overlap_s, the words the release window may still revise."""
        for cut, _detected in self._append(np.asarray(samples, dtype=np.float32)):
            self.cuts.append(cut)
        if not work:
            self.chunks += 1
            return []
        have = self.frames()
        changed = False
        while (
            self.next_cut < len(self.cuts)
            and have >= self.cuts[self.next_cut] + self.after_f
        ):
            e = self.cuts[self.next_cut]
            self.next_cut += 1
            if e <= self.pend:
                continue  # a soft cut already committed this stretch
            s = self.pend
            # The VAD only decides where to cut, never what to transcribe: a segment it
            # scores as silence is still transcribed. On recordings with little silence its
            # noise floor sits at speech level, and skipping such segments dropped words
            # (public pubeval_v0: +0.023 WER against whole-file ASR, empty transcripts).
            win_words = self._words(max(0, s - self.before_f), e + self.after_f)
            seg_words = select_words(win_words, s, e)
            text = " ".join(_word_text(w) for w in seg_words).strip()
            self.pieces.append(
                {
                    "s": s,
                    "e": e,
                    "text": text,
                    "words": seg_words,
                    "alts": list(getattr(win_words, "alternatives", ())),
                }
            )
            self.pend = e
            changed = True
        out = None
        if changed:
            out = self.stable = self.committed()
        self.chunks += 1
        if self.round_every and self.chunks - self.round_chunk >= self.round_every:
            self.round_chunk = self.chunks
            pend = self.pend
            # Rounds start with the first speech of the stream and then run whatever the VAD says: in
            # long stretches without pauses its noise floor rises to speech level, and rounds gated on
            # the pending audio stopped, leaving the release window everything since the last round.
            if self.quiet_skip and self._quiet_after_round():
                # only silence since the last round: it heard every word
                self.skipped_rounds += 1
            elif have - pend >= 25 and self._speech(0, have):
                words = self._words(max(0, pend - self.before_f), have)
                k = len(self.pieces)
                self.last_round = (pend, have, k, words)
                out = join([self.committed(k), select(words, pend, have)])
                self.stable = join(
                    [self.committed(k), select(words, pend, have - self.overlap_f)]
                )
                c = have - self.soft_overlap_f
                if self.soft_f and have - pend > self.soft_f and c - pend >= 25:
                    soft_words = select_words(words, pend, c)
                    self.pieces.append(
                        {
                            "s": pend,
                            "e": c,
                            "text": " ".join(_word_text(w) for w in soft_words).strip(),
                            "words": soft_words,
                            "alts": list(getattr(words, "alternatives", ())),
                        }
                    )
                    self.pend = c
                    self.soft_cuts += 1
        return [out] if out else []

    def finish(self, tail=None) -> str:
        """Key release: the rest of the audio (`tail`, if the stream missed it) then the final
        transcript."""
        if tail is not None and len(tail):
            self._append(np.asarray(tail, dtype=np.float32))
        end = self.frames()
        if self.last_round is not None:
            pend, f1, k, words = self.last_round
            t_cut = f1 - self.overlap_f
            if t_cut - pend >= 25 and self._quiet_after_round():
                # Only silence since just before the round's end: the round heard every word, with
                # the whole recording as left context, and its transcript went to the refiner.
                self.reused = True
                round_sel = select_words(words, pend, end)
                self.final_words = self._committed_words(k) + round_sel
                self.final_alternatives = self._committed_alternatives(k) + list(
                    getattr(words, "alternatives", ())
                )
                return join([self.committed(k), " ".join(_word_text(w) for w in round_sel).strip()])
            if t_cut - pend >= 25:
                # Always transcribe the release window, even when the VAD hears nothing after
                # the cut: it under-detects speech when its noise floor is at speech level.
                rel = self._words(max(0, t_cut - self.rel_before_f), end)
                pre_sel = select_words(words, pend, t_cut)
                rel_sel = select_words(rel, t_cut, end) or select_words(words, t_cut, end)
                self.final_words = self._committed_words(k) + pre_sel + rel_sel
                self.final_alternatives = (
                    self._committed_alternatives(k)
                    + list(getattr(words, "alternatives", ()))
                    + list(getattr(rel, "alternatives", ()))
                )
                return join(
                    [
                        self.committed(k),
                        " ".join(_word_text(w) for w in pre_sel).strip(),
                        " ".join(_word_text(w) for w in rel_sel).strip(),
                    ]
                )
        pend = self.pend
        if end > pend:  # no usable round: the open stretch, whatever the VAD says
            words = self._words(max(0, pend - self.before_f), end)
            sel = select_words(words, pend, end)
            self.final_words = self._committed_words() + sel
            self.final_alternatives = self._committed_alternatives() + list(
                getattr(words, "alternatives", ())
            )
            return join([self.committed(), " ".join(_word_text(w) for w in sel).strip()])
        self.final_words = self._committed_words()
        self.final_alternatives = self._committed_alternatives()
        return self.committed()
