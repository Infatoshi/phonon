#!/usr/bin/env python3
"""
PhononBench v1 Audio Pool Curator & Zero-Leak Auditor.

Builds the clean-room, zero-TTS, zero-personal-data, zero-train-leak audio pool
(380 items: 350 real human speech clips + 30 non-speech traps) on tetra CPU-only:
  - /data/phonon/phonon_bench_v1/raw_clips.jsonl
  - /data/phonon/phonon_bench_v1/leak_audit.json
  - /data/phonon/phonon_bench_v1/wavs/<id>.wav  (16kHz mono PCM16 WAV)

Usage (on tetra, CPU-only):
  CUDA_VISIBLE_DEVICES="" python3 curate_clips.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
import random
import re
import subprocess
import sys
import time
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Hard guard: strictly CPU-only
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import requests

SEED = 20261204

VOICEARENA_MANIFEST = "/data/phonon/eval_voicearena_v0/manifest.jsonl"
PUBEVAL_MANIFEST = "/data/phonon/pubeval_v0/pubeval_v0.jsonl"
PUBEVAL_ROOT = "/data/phonon/pubeval_v0"
OMNIDOMAIN_MANIFEST = "/scratch/phonon_moonshot/omnidomain_v3/eval/manifest.jsonl"
ROBUST_WHISPER_META = "/data/phonon/robust_v0/manifests/whisper.jsonl"

POOLS_V7_PKL = "/data/phonon/frontier_v5_data/pools_v7.pkl"
LIGHT_V2C_FILES = [
    "/data/phonon/light_v2c_clean/data/clips.jsonl",
    "/data/phonon/light_v2c_clean/data/light_v2c_mix/train.jsonl",
    "/data/phonon/light_v2c_clean/data/light_v2c2_mix/train.jsonl",
    "/data/phonon/light_v2c_clean/data/distill_pairs_v2c.jsonl",
    "/data/phonon/light_v2c_clean/raw/train_parakeet.jsonl",
]

OUT_DIR = "/data/phonon/phonon_bench_v1"
OUT_WAVS = os.path.join(OUT_DIR, "wavs")
OUT_JSONL = os.path.join(OUT_DIR, "raw_clips.jsonl")
OUT_AUDIT = os.path.join(OUT_DIR, "leak_audit.json")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "anthropic/claude-sonnet-5.5"
PRICE_PROMPT_PER_TOK = 2.0 / 1_000_000
PRICE_COMPLETION_PER_TOK = 10.0 / 1_000_000

BANNED_TTS_TOKENS = ("gt2", "rl_dev", "rl_train", "dict_v2", "med_extra_en", "kokoro", "tts", "synthetic")
BANNED_PERSONAL_TOKENS = ("/data/phonon/personal", "/personal/")

STOPWORDS = frozenset({
    "a", "about", "all", "also", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "being", "but", "by", "can", "could", "did", "do",
    "does", "doing", "done", "dont", "for", "from", "get", "go", "going", "got",
    "had", "has", "have", "he", "her", "here", "him", "his", "how", "i", "if",
    "im", "in", "into", "is", "it", "its", "ive", "just", "know", "like", "me",
    "more", "my", "no", "not", "now", "of", "on", "one", "or", "other", "our",
    "out", "over", "part", "really", "right", "said", "say", "see", "she",
    "should", "so", "some", "something", "still", "than", "that", "thats",
    "the", "their", "them", "then", "there", "these", "they", "theyre", "thing",
    "things", "think", "this", "those", "to", "too", "um", "uh", "up", "us",
    "very", "want", "was", "way", "we", "well", "were", "what", "whats", "when",
    "where", "which", "who", "why", "will", "with", "would", "yeah", "yes",
    "you", "your", "youre",
})

SELF_CORRECTION_RE = re.compile(
    r"\b(actually|scratch that|wait no|no wait|i mean|sorry|make that|change that|never mind|let me rephrase|oh wait)\b",
    re.IGNORECASE,
)

PUBEVAL_DOMAIN_MAP = {
    "libri": "audiobook",
    "fleurs": "general_read",
    "lecture": "technical_lecture",
    "acl6060": "technical_nlp",
    "voxpopuli": "parliamentary",
    "ami": "meeting",
    "earnings22": "earnings_call",
}

OMNI_DOMAIN_MAP = {
    "disfluency_clean": "conversational_disfluency",
    "bluetooth_hfp_8k": "medical_clinical",
    "fast_speech_1p45x": "medical_clinical",
    "medical_en": "medical_clinical",
    "whisper_real": "whispered_speech",
    "quiet_neg42": "quiet_farfield",
    "nonspeech_reject": "nonspeech",
}

OMNI_LICENSE_MAP = {
    "disfluency_clean": "LDC/Switchboard held-out conversational eval",
    "bluetooth_hfp_8k": "US-Gov-Public-Domain (NIH/ME-CFS seminar, 8kHz BT HFP)",
    "fast_speech_1p45x": "US-Gov-Public-Domain (NIH/ME-CFS seminar, 1.45x speed)",
    "medical_en": "US-Gov-Public-Domain (NIH/ME-CFS clinical seminar)",
    "whisper_real": "CC-BY-NC-4.0 (Expresso / EARS real human whisper)",
    "quiet_neg42": "CC-BY-4.0 (LibriSpeech test-clean attenuated -40/-50 dBFS)",
    "nonspeech_reject": "CC0-1.0 (room/ambient noise trap)",
}


def norm_text(s: str) -> str:
    """Normalize text for leak matching, keeping contractions as single tokens."""
    s = (s or "").lower()
    s = re.sub(r"(?<=[a-z0-9])['’](?=[a-z0-9])", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def extract_ngrams(norm_s: str, n: int = 8) -> list[str]:
    toks = norm_s.split()
    if len(toks) < n:
        return []
    return [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def stem_of(p: str) -> str:
    if not p:
        return ""
    return os.path.splitext(os.path.basename(p))[0]


def is_stopword_only_ngram(ngram: str) -> bool:
    return all(tok in STOPWORDS for tok in ngram.split())


def check_banned(path: str, source: str, source_id: str) -> list[str]:
    hits = []
    combined = f"{path} {source} {source_id}".lower()
    for tok in BANNED_TTS_TOKENS:
        if tok in combined:
            hits.append(f"banned_tts:{tok}")
    for tok in BANNED_PERSONAL_TOKENS:
        if tok in path.lower():
            hits.append(f"banned_personal:{tok}")
    return hits


@dataclass
class TrainIndex:
    paths: set[str] = field(default_factory=set)
    stems: set[str] = field(default_factory=set)
    norm_texts: set[str] = field(default_factory=set)
    ngrams8: set[str] = field(default_factory=set)
    ngrams9: set[str] = field(default_factory=set)
    pools_v7_rows: int = 0
    light_v2c_rows: int = 0

    def add_row(self, path: str, *texts: str) -> None:
        if path:
            self.paths.add(path)
            if os.path.exists(path):
                self.paths.add(os.path.realpath(path))
            st = stem_of(path)
            if len(st) >= 12:
                self.stems.add(st)
        for t in texts:
            nt = norm_text(t)
            if not nt:
                continue
            toks = nt.split()
            if len(toks) >= 3:
                self.norm_texts.add(nt)
            if len(toks) >= 8:
                for g in extract_ngrams(nt, 8):
                    self.ngrams8.add(g)
            if len(toks) >= 9:
                for g in extract_ngrams(nt, 9):
                    self.ngrams9.add(g)

    def check(self, path: str, *texts: str, allow_stopword_only_8gram: bool = False) -> dict[str, Any]:
        reasons: list[str] = []
        stopword_8grams: list[str] = []
        if path and (path in self.paths or (os.path.exists(path) and os.path.realpath(path) in self.paths)):
            reasons.append("exact_wav_path")
        st = stem_of(path)
        if len(st) >= 12 and st in self.stems:
            reasons.append(f"wav_stem:{st}")

        found_exact_text = False
        found_substantive_8g = False
        found_9g = False
        for t in texts:
            nt = norm_text(t)
            if not nt:
                continue
            toks = nt.split()
            if len(toks) >= 3 and nt in self.norm_texts:
                found_exact_text = True
            if len(toks) >= 9:
                for g9 in extract_ngrams(nt, 9):
                    if g9 in self.ngrams9:
                        found_9g = True
                        break
            if len(toks) >= 8:
                for g8 in extract_ngrams(nt, 8):
                    if g8 in self.ngrams8:
                        if allow_stopword_only_8gram and is_stopword_only_ngram(g8):
                            if g8 not in stopword_8grams:
                                stopword_8grams.append(g8)
                        else:
                            found_substantive_8g = True
                            break

        if found_exact_text:
            reasons.append("norm_text_ge3words")
        if found_substantive_8g:
            reasons.append("8gram_containment")
        if found_9g and "8gram_containment" not in reasons:
            reasons.append("9gram_containment")

        return {
            "leaked": len(reasons) > 0,
            "reasons": reasons,
            "stopword_8gram_coincidences": stopword_8grams,
        }


def build_train_index() -> TrainIndex:
    t0 = time.time()
    idx = TrainIndex()
    with open(POOLS_V7_PKL, "rb") as f:
        p7 = pickle.load(f)
    for pool_name, rows in p7["pools"].items():
        for r in rows:
            idx.pools_v7_rows += 1
            wav = r[0] if len(r) > 0 and isinstance(r[0], str) else ""
            t1 = r[1] if len(r) > 1 and isinstance(r[1], str) else ""
            t2 = r[5] if len(r) > 5 and isinstance(r[5], str) else ""
            idx.add_row(wav, t1, t2)

    for fp in LIGHT_V2C_FILES:
        if not os.path.exists(fp):
            continue
        with open(fp) as f:
            for line in f:
                if not line.strip():
                    continue
                idx.light_v2c_rows += 1
                r = json.loads(line)
                wav = r.get("wav", "")
                for kfield in ("key", "id", "chunk_id"):
                    kv = r.get(kfield, "")
                    if isinstance(kv, str) and "|" in kv:
                        for part in kv.split("|"):
                            if part.endswith((".wav", ".flac", ".mp3")):
                                st = stem_of(part)
                                if len(st) >= 12:
                                    idx.stems.add(st)
                texts = [
                    r.get(fld, "")
                    for fld in ("gold", "alt", "input", "target", "raw", "text")
                    if isinstance(r.get(fld), str)
                ]
                idx.add_row(wav, *texts)

    dt = time.time() - t0
    print(
        f"[index] pools_v7={idx.pools_v7_rows}, light_v2c={idx.light_v2c_rows}, "
        f"paths={len(idx.paths)}, stems={len(idx.stems)}, texts={len(idx.norm_texts)}, "
        f"8grams={len(idx.ngrams8)} ({dt:.1f}s)",
        flush=True,
    )
    return idx


def va_edit_ratio(spoken: str, intended: str) -> float:
    sw = norm_text(spoken).split()
    iw = norm_text(intended).split()
    if not sw and not iw:
        return 0.0
    # symmetric token difference ratio + case/punct difference signal
    s_set = Counter(sw)
    i_set = Counter(iw)
    diff = sum((s_set - i_set).values()) + sum((i_set - s_set).values())
    raw_diff = 0.0 if spoken.strip() == intended.strip() else 0.05
    return diff / max(1, max(len(sw), len(iw))) + raw_diff


def va_complexity_score(row: dict[str, Any]) -> float:
    spoken = row.get("spoken_text", "")
    intended = row.get("intended_text", "")
    dur = float(row.get("duration", 0.0))
    er = va_edit_ratio(spoken, intended)
    has_sc = 1.0 if SELF_CORRECTION_RE.search(spoken) else 0.0
    symbols = len(re.findall(r"[@_/\[\]{}()<>:=`#*$%\\]", intended))
    digits = len(re.findall(r"\d", intended))
    newlines = intended.count("\n")
    return (
        dur * 0.25
        + er * 18.0
        + has_sc * 4.0
        + min(symbols, 15) * 0.45
        + min(digits, 12) * 0.20
        + newlines * 1.5
    )


def detect_va_tags(row: dict[str, Any], tier: str) -> list[str]:
    tags = [f"domain:{row['domain']}"]
    spoken = row.get("spoken_text", "")
    intended = row.get("intended_text", "")
    dur = float(row.get("duration", 0.0))
    if dur <= 12.0:
        tags.append("short_clip")
    if dur >= 50.0 or row["domain"] == "long_form":
        tags.append("long_form")
    if spoken.strip() != intended.strip():
        tags.append("dictation_cleanup")
    else:
        tags.append("clean_verbatim")
    if SELF_CORRECTION_RE.search(spoken):
        tags.append("self_correction")
    if re.search(r"[@_/\[\]{}()<>:=`#]|--", intended):
        tags.append("code_or_symbols")
    if re.search(r"\d", intended):
        tags.append("itn_numbers")
    if "\n" in intended:
        tags.append("formatting_newlines")
    return sorted(set(tags))


def select_voicearena(
    train_idx: TrainIndex,
    dropped_log: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    va_rows = [json.loads(l) for l in open(VOICEARENA_MANIFEST) if l.strip()]
    assert len(va_rows) == 151, f"Expected 151 VoiceArena rows, got {len(va_rows)}"

    # Verify every wav exists, zero banned, zero true train leak
    for r in va_rows:
        wav = r["wav"]
        assert os.path.exists(wav) and os.path.getsize(wav) > 0, f"Missing VA wav: {wav}"
        banned = check_banned(wav, "voicearena_v0", r["id"])
        assert not banned, f"Banned VA row {r['id']}: {banned}"
        res = train_idx.check(
            wav,
            r.get("spoken_text", ""),
            r.get("intended_text", ""),
            allow_stopword_only_8gram=True,
        )
        assert not res["leaked"], f"Unexpected VoiceArena leak on {r['id']}: {res}"
        r["_stopword_8g"] = res["stopword_8gram_coincidences"]

    # 1. Hard (31): all 10 long_form + 21 hardest remaining code/ai_prompt/docs_notes/email
    hard_lf = sorted([r for r in va_rows if r["domain"] == "long_form"], key=lambda r: r["id"])
    assert len(hard_lf) == 10, f"Expected 10 long_form, got {len(hard_lf)}"

    hard_domains = {"code", "ai_prompt", "docs_notes", "email"}
    # Prefer dur > 12s first so <= 12s clips remain intact for Easy
    hard_cands = [r for r in va_rows if r["domain"] in hard_domains]
    hard_cands.sort(
        key=lambda r: (
            1 if float(r["duration"]) > 12.0 else 0,
            va_complexity_score(r),
            float(r["duration"]),
            r["id"],
        ),
        reverse=True,
    )
    hard_other = hard_cands[:21]
    hard_va = hard_lf + hard_other
    hard_ids = {r["id"] for r in hard_va}
    assert len(hard_ids) == 31

    # 2. Easy (40): short clean <= 12s across domains, preferring non-self-correction & cleanest
    easy_pool = [r for r in va_rows if r["id"] not in hard_ids and float(r["duration"]) <= 12.0]
    assert len(easy_pool) >= 40, f"Only {len(easy_pool)} VA <=12s candidates"

    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in easy_pool:
        by_dom[r["domain"]].append(r)
    for dom in by_dom:
        by_dom[dom].sort(
            key=lambda r: (
                1 if SELF_CORRECTION_RE.search(r.get("spoken_text", "")) else 0,
                0 if r.get("spoken_text", "").strip() == r.get("intended_text", "").strip() else 1,
                va_edit_ratio(r.get("spoken_text", ""), r.get("intended_text", "")),
                float(r["duration"]),
                r["id"],
            )
        )

    easy_va: list[dict[str, Any]] = []
    easy_ids: set[str] = set()
    dom_order = sorted(by_dom.keys())
    while len(easy_va) < 40:
        progressed = False
        for dom in dom_order:
            if len(easy_va) >= 40:
                break
            if by_dom[dom]:
                cand = by_dom[dom].pop(0)
                easy_va.append(cand)
                easy_ids.add(cand["id"])
                progressed = True
        if not progressed:
            break
    assert len(easy_va) == 40

    # 3. Medium (80): all remaining VoiceArena clips
    med_va = [r for r in va_rows if r["id"] not in hard_ids and r["id"] not in easy_ids]
    med_va.sort(key=lambda r: (va_complexity_score(r), float(r["duration"]), r["id"]))
    assert len(med_va) == 80, f"Expected 80 Medium VA clips, got {len(med_va)}"

    # Final partition check
    all_ids = [r["id"] for r in easy_va + med_va + hard_va]
    assert len(all_ids) == 151 and len(set(all_ids)) == 151

    def to_item(r: dict[str, Any], tier: str) -> dict[str, Any]:
        return {
            "tier": tier,
            "domain": r["domain"],
            "source": "voicearena_v0",
            "source_id": r["id"],
            "source_wav": r["wav"],
            "spoken_text": r["spoken_text"],
            "intended_text": r["intended_text"],
            "needs_curation": False,
            "clean_hint": None,
            "is_nonspeech": False,
            "phenomena_tags": detect_va_tags(r, tier),
            "provenance": {
                "real_human": True,
                "tts": False,
                "personal": False,
                "license": "VoiceArena held-out human eval (non-commercial research)",
                "source_manifest": VOICEARENA_MANIFEST,
            },
            "_stopword_8g": r.get("_stopword_8g", []),
        }

    return (
        [to_item(r, "easy") for r in easy_va],
        [to_item(r, "medium") for r in med_va],
        [to_item(r, "hard") for r in hard_va],
    )


def select_balanced(
    pools_by_key: dict[str, list[dict[str, Any]]],
    quotas: dict[str, int],
    rng: random.Random,
    used_ids: set[str],
    used_norm_texts: set[str],
    text_getter,
    id_getter,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for key in sorted(quotas.keys()):
        need = quotas[key]
        cands = list(pools_by_key.get(key, []))
        rng.shuffle(cands)
        picked = 0
        for c in cands:
            if picked >= need:
                break
            cid = id_getter(c)
            nt = norm_text(text_getter(c))
            if cid in used_ids:
                continue
            if nt and nt in used_norm_texts:
                continue
            used_ids.add(cid)
            if nt:
                used_norm_texts.add(nt)
            selected.append(c)
            picked += 1
        assert picked == need, f"Shortfall for key={key}: needed {need}, got {picked}"
    return selected


def select_pubeval(
    train_idx: TrainIndex,
    rng: random.Random,
    used_norm_texts: set[str],
    dropped_log: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    pe_rows = [json.loads(l) for l in open(PUBEVAL_MANIFEST) if l.strip()]
    clean_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in pe_rows:
        wav = os.path.join(PUBEVAL_ROOT, r["wav"])
        if not os.path.exists(wav) or os.path.getsize(wav) == 0:
            dropped_log.append({"source": f"pubeval_{r['source']}", "source_id": r["id"], "reasons": ["missing_wav"]})
            continue
        banned = check_banned(wav, f"pubeval_{r['source']}", r["id"])
        if banned:
            dropped_log.append({"source": f"pubeval_{r['source']}", "source_id": r["id"], "reasons": banned})
            continue
        ref = (r.get("reference") or "").strip()
        if not ref:
            dropped_log.append({"source": f"pubeval_{r['source']}", "source_id": r["id"], "reasons": ["empty_text"]})
            continue
        res = train_idx.check(wav, ref, allow_stopword_only_8gram=False)
        if res["leaked"]:
            dropped_log.append({"source": f"pubeval_{r['source']}", "source_id": r["id"], "reasons": res["reasons"]})
            continue
        r["_abs_wav"] = wav
        clean_by_src[r["source"]].append(r)

    used_ids: set[str] = set()

    # Easy bucket A: 40 short clean (libri 14, fleurs 13, lecture 13), 3 <= dur <= 15
    easy_a_pools = {
        s: [r for r in clean_by_src[s] if 3.0 <= float(r["duration_s"]) <= 15.0]
        for s in ("libri", "fleurs", "lecture")
    }
    easy_a = select_balanced(
        easy_a_pools,
        {"libri": 14, "fleurs": 13, "lecture": 13},
        rng,
        used_ids,
        used_norm_texts,
        lambda r: r["reference"],
        lambda r: r["id"],
    )

    # Easy bucket B: 20 short clean (acl6060 10, voxpopuli 10), 3 <= dur <= 15
    easy_b_pools = {
        s: [r for r in clean_by_src[s] if 3.0 <= float(r["duration_s"]) <= 15.0]
        for s in ("acl6060", "voxpopuli")
    }
    easy_b = select_balanced(
        easy_b_pools,
        {"acl6060": 10, "voxpopuli": 10},
        rng,
        used_ids,
        used_norm_texts,
        lambda r: r["reference"],
        lambda r: r["id"],
    )

    # Medium: 30 acl6060 (15) + lecture (15), 12 <= dur <= 35, prefer > 15s first
    med_pools: dict[str, list[dict[str, Any]]] = {}
    for s in ("acl6060", "lecture"):
        cands = [r for r in clean_by_src[s] if 12.0 <= float(r["duration_s"]) <= 35.0 and r["id"] not in used_ids]
        med_pools[s] = cands
    med_pe = select_balanced(
        med_pools,
        {"acl6060": 15, "lecture": 15},
        rng,
        used_ids,
        used_norm_texts,
        lambda r: r["reference"],
        lambda r: r["id"],
    )

    # Hard: 24 long clips > 35s and <= 90s (ami, earnings22, acl6060, voxpopuli; acl6060 has 0 > 35s)
    hard_pools = {
        s: [r for r in clean_by_src[s] if 35.0 < float(r["duration_s"]) <= 90.0 and r["id"] not in used_ids]
        for s in ("ami", "earnings22", "voxpopuli")
    }
    hard_pe = select_balanced(
        hard_pools,
        {"ami": 8, "earnings22": 8, "voxpopuli": 8},
        rng,
        used_ids,
        used_norm_texts,
        lambda r: r["reference"],
        lambda r: r["id"],
    )

    def to_item(r: dict[str, Any], tier: str) -> dict[str, Any]:
        src = r["source"]
        ref = r["reference"]
        tags = [f"pubeval:{src}"]
        dur = float(r["duration_s"])
        if tier == "easy":
            tags.append("clean_short")
        elif tier == "medium":
            tags.append("technical_speech")
        elif tier == "hard":
            tags.append("long_form")
        if ref.isupper():
            tags.append("all_caps_transcript")
        if src in ("ami", "earnings22"):
            tags.append("spontaneous")
        if src in ("acl6060", "lecture"):
            tags.append("technical_terms")
        if re.search(r"\b(um|uh|er|hmm)\b", ref, re.IGNORECASE):
            tags.append("disfluency")
        return {
            "tier": tier,
            "domain": PUBEVAL_DOMAIN_MAP[src],
            "source": f"pubeval_{src}",
            "source_id": r["id"],
            "source_wav": r["_abs_wav"],
            "spoken_text": ref,
            "intended_text": "",
            "needs_curation": True,
            "clean_hint": None,
            "is_nonspeech": False,
            "phenomena_tags": sorted(set(tags)),
            "provenance": {
                "real_human": True,
                "tts": False,
                "personal": False,
                "license": r.get("license", "CC-BY-4.0"),
                "repo": r.get("repo", ""),
                "source_manifest": PUBEVAL_MANIFEST,
            },
            "_stopword_8g": [],
        }

    return (
        [to_item(r, "easy") for r in easy_a + easy_b],
        [to_item(r, "medium") for r in med_pe],
        [to_item(r, "hard") for r in hard_pe],
    )


def select_omnidomain(
    train_idx: TrainIndex,
    rng: random.Random,
    used_norm_texts: set[str],
    dropped_log: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    om_rows = [json.loads(l) for l in open(OMNIDOMAIN_MANIFEST) if l.strip()]
    by_set: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in om_rows:
        by_set[r["eval_set"]].append(r)

    verb_by_path = {r["path"]: r["text"] for r in by_set["disfluency_verbatim"]}

    whisper_meta: dict[str, dict[str, Any]] = {}
    if os.path.exists(ROBUST_WHISPER_META):
        with open(ROBUST_WHISPER_META) as f:
            for line in f:
                if line.strip():
                    wm = json.loads(line)
                    whisper_meta[wm["wav"]] = wm

    def filter_clean(eval_set: str) -> list[dict[str, Any]]:
        out = []
        for r in by_set[eval_set]:
            p = r["path"]
            if not os.path.exists(p) or os.path.getsize(p) == 0:
                dropped_log.append({"source": f"omnidomain_{eval_set}", "source_id": r["id"], "reasons": ["missing_wav"]})
                continue
            banned = check_banned(p, f"omnidomain_{eval_set}", r["id"])
            if banned:
                dropped_log.append({"source": f"omnidomain_{eval_set}", "source_id": r["id"], "reasons": banned})
                continue
            texts = [r.get("text", "")]
            if eval_set == "disfluency_clean":
                texts.append(verb_by_path.get(p, ""))
            res = train_idx.check(p, *texts, allow_stopword_only_8gram=False)
            if res["leaked"]:
                dropped_log.append({"source": f"omnidomain_{eval_set}", "source_id": r["id"], "reasons": res["reasons"]})
                continue
            out.append(r)
        return out

    # 1. Medium: 30 disfluency_clean (5s <= dur <= 28s, prefer clean != verbatim)
    disf_clean = filter_clean("disfluency_clean")
    disf_cands = [
        r
        for r in disf_clean
        if 5.0 <= float(r["duration_s"]) <= 28.0
        and norm_text(r["text"]) != norm_text(verb_by_path.get(r["path"], ""))
    ]
    rng.shuffle(disf_cands)
    med_disf_raw: list[dict[str, Any]] = []
    for r in disf_cands:
        if len(med_disf_raw) >= 30:
            break
        nt_c = norm_text(r["text"])
        nt_v = norm_text(verb_by_path.get(r["path"], ""))
        if nt_c in used_norm_texts or nt_v in used_norm_texts:
            continue
        used_norm_texts.add(nt_c)
        if nt_v:
            used_norm_texts.add(nt_v)
        med_disf_raw.append(r)
    assert len(med_disf_raw) == 30, f"Expected 30 disfluency_clean, got {len(med_disf_raw)}"

    # 2. Hard: bluetooth_hfp_8k (20), fast_speech_1p45x (10), medical_en (10) — ALL disjoint utterances!
    bt_clean = filter_clean("bluetooth_hfp_8k")
    fast_clean = filter_clean("fast_speech_1p45x")
    med_clean = filter_clean("medical_en")

    bt_fast_texts = {norm_text(r["text"]) for r in bt_clean} | {norm_text(r["text"]) for r in fast_clean}
    med_exclusive = [r for r in med_clean if norm_text(r["text"]) not in bt_fast_texts]

    rng.shuffle(bt_clean)
    hard_bt_raw: list[dict[str, Any]] = []
    for r in bt_clean:
        if len(hard_bt_raw) >= 20:
            break
        nt = norm_text(r["text"])
        if nt in used_norm_texts:
            continue
        used_norm_texts.add(nt)
        hard_bt_raw.append(r)
    assert len(hard_bt_raw) == 20

    rng.shuffle(fast_clean)
    hard_fast_raw: list[dict[str, Any]] = []
    for r in fast_clean:
        if len(hard_fast_raw) >= 10:
            break
        nt = norm_text(r["text"])
        if nt in used_norm_texts:
            continue
        used_norm_texts.add(nt)
        hard_fast_raw.append(r)
    assert len(hard_fast_raw) == 10

    rng.shuffle(med_exclusive)
    hard_med_raw: list[dict[str, Any]] = []
    for r in med_exclusive:
        if len(hard_med_raw) >= 10:
            break
        nt = norm_text(r["text"])
        if nt in used_norm_texts:
            continue
        used_norm_texts.add(nt)
        hard_med_raw.append(r)
    assert len(hard_med_raw) == 10

    # 3. Hard: whisper_real (10) — prefer dur >= 2.5s, stratified across whisper / whisper+bg25 / whisper+bg10
    wh_clean = [r for r in filter_clean("whisper_real") if float(r["duration_s"]) >= 2.5]
    wh_by_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in wh_clean:
        grp = whisper_meta.get(r["path"], {}).get("group", "whisper")
        r["_whisper_group"] = grp
        wh_by_grp[grp].append(r)
    used_wh_ids: set[str] = set()
    hard_wh_raw = select_balanced(
        wh_by_grp,
        {"whisper": 4, "whisper+bg25": 3, "whisper+bg10": 3},
        rng,
        used_wh_ids,
        used_norm_texts,
        lambda r: r["text"],
        lambda r: r["id"],
    )
    assert len(hard_wh_raw) == 10

    # 4. Hard: quiet_neg42 (5) — distinct utterances, prefer -50 dBFS / noisyroom mix
    q_clean = filter_clean("quiet_neg42")
    rng.shuffle(q_clean)
    hard_q_raw: list[dict[str, Any]] = []
    for r in q_clean:
        if len(hard_q_raw) >= 5:
            break
        nt = norm_text(r["text"])
        if nt in used_norm_texts:
            continue
        used_norm_texts.add(nt)
        hard_q_raw.append(r)
    assert len(hard_q_raw) == 5

    # 5. Nonspeech: Easy (20) + Hard (10) = 30 distinct nonspeech_reject clips
    ns_clean = filter_clean("nonspeech_reject")
    ns_by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ns_clean:
        kind = "_".join(os.path.basename(r["path"]).split("_")[:2])
        r["_noise_kind"] = kind
        ns_by_kind[kind].append(r)
    for k in ns_by_kind:
        rng.shuffle(ns_by_kind[k])

    used_ns_paths: set[str] = set()

    def take_ns(quotas: dict[str, int]) -> list[dict[str, Any]]:
        out = []
        for k in sorted(quotas.keys()):
            need = quotas[k]
            picked = 0
            for r in ns_by_kind[k]:
                if picked >= need:
                    break
                if r["path"] in used_ns_paths:
                    continue
                used_ns_paths.add(r["path"])
                out.append(r)
                picked += 1
            assert picked == need, f"Shortfall for nonspeech {k}: needed {need}, got {picked}"
        return out

    easy_ns_raw = take_ns({"nz_pink-65": 5, "nz_pink-55": 5, "nz_hum-50": 5, "nz_clicks-55": 5})
    hard_ns_raw = take_ns({"nz_pink-45": 6, "nz_clicks-55": 2, "nz_hum-50": 2})
    assert len(easy_ns_raw) == 20 and len(hard_ns_raw) == 10
    assert len(used_ns_paths) == 30

    def to_speech_item(r: dict[str, Any], tier: str, eval_set: str) -> dict[str, Any]:
        spoken = verb_by_path.get(r["path"], r["text"]) if eval_set == "disfluency_clean" else r["text"]
        clean_hint = r["text"] if eval_set == "disfluency_clean" else None
        tags = [eval_set]
        if eval_set == "disfluency_clean":
            tags.extend(["disfluency", "spontaneous"])
        elif eval_set == "bluetooth_hfp_8k":
            tags.extend(["narrowband_8k", "codec_degradation", "medical_terms"])
        elif eval_set == "fast_speech_1p45x":
            tags.extend(["fast_speech", "medical_terms"])
        elif eval_set == "medical_en":
            tags.extend(["medical_terms", "clinical"])
        elif eval_set == "whisper_real":
            tags.extend(["whispered_speech", r.get("_whisper_group", "whisper")])
        elif eval_set == "quiet_neg42":
            tags.extend(["quiet_speech", "low_snr"])
        return {
            "tier": tier,
            "domain": OMNI_DOMAIN_MAP[eval_set],
            "source": f"omnidomain_{eval_set}",
            "source_id": r["id"],
            "source_wav": r["path"],
            "spoken_text": spoken,
            "intended_text": "",
            "needs_curation": True,
            "clean_hint": clean_hint,
            "is_nonspeech": False,
            "phenomena_tags": sorted(set(tags)),
            "provenance": {
                "real_human": True,
                "tts": False,
                "personal": False,
                "license": OMNI_LICENSE_MAP[eval_set],
                "source_manifest": OMNIDOMAIN_MANIFEST,
            },
            "_stopword_8g": [],
        }

    def to_ns_item(r: dict[str, Any], tier: str) -> dict[str, Any]:
        kind = r.get("_noise_kind", "noise")
        tags = ["nonspeech_trap", kind]
        if tier == "hard":
            tags.append("extreme_nonspeech")
        return {
            "tier": tier,
            "domain": "nonspeech",
            "source": "omnidomain_nonspeech_reject",
            "source_id": r["id"],
            "source_wav": r["path"],
            "spoken_text": "",
            "intended_text": "",
            "needs_curation": False,
            "clean_hint": None,
            "is_nonspeech": True,
            "phenomena_tags": sorted(set(tags)),
            "provenance": {
                "real_human": False,
                "tts": False,
                "personal": False,
                "license": OMNI_LICENSE_MAP["nonspeech_reject"],
                "source_manifest": OMNIDOMAIN_MANIFEST,
            },
            "_stopword_8g": [],
        }

    easy_items = [to_ns_item(r, "easy") for r in easy_ns_raw]
    med_items = [to_speech_item(r, "medium", "disfluency_clean") for r in med_disf_raw]
    hard_items = (
        [to_speech_item(r, "hard", "bluetooth_hfp_8k") for r in hard_bt_raw]
        + [to_speech_item(r, "hard", "whisper_real") for r in hard_wh_raw]
        + [to_speech_item(r, "hard", "quiet_neg42") for r in hard_q_raw]
        + [to_speech_item(r, "hard", "fast_speech_1p45x") for r in hard_fast_raw]
        + [to_speech_item(r, "hard", "medical_en") for r in hard_med_raw]
        + [to_ns_item(r, "hard") for r in hard_ns_raw]
    )
    return easy_items, med_items, hard_items


CURATION_SYSTEM_PROMPT = """You are a strict voice-dictation ground-truth curator building an evaluation benchmark.
Convert the raw spoken transcript into clean, faithful intended dictation text.

Rules:
1. Convert spoken formatting, casing (especially ALL-CAPS transcripts), punctuation, and inverse text normalization (ITN: numbers, dates, percentages, currency, acronyms, medical/technical spellings) into natural publication-grade written English.
2. Remove pure verbal fillers ("um", "uh", "er", "ah") and obvious broken false-start stutters (e.g., "Neil-,", "the the") ONLY when they carry no meaning.
3. Strip any transcript markup characters like markdown asterisks (*word*) around emphasized words. NEVER output markdown formatting (*italics*, **bold**), speaker labels (e.g., "Name:"), or newline paragraph breaks (output a single line of text).
4. Do NOT add quotation marks unless the speaker explicitly dictates them or they already exist in the spoken transcript.
5. NEVER add new information, NEVER drop substantive words or clauses, NEVER paraphrase, and NEVER summarize. Every factual word must trace directly to the spoken transcript.
6. Keep the word count close to the spoken transcript (ratio between 0.70 and 1.25).
7. Output ONLY the cleaned intended text as a single line. No explanations, no outer quotes wrapping the output, no preamble."""

META_PREFIX_RE = re.compile(
    r"^(here is|cleaned|intended|output|transcript|sure,|note:)",
    re.IGNORECASE,
)


def fallback_clean_text(spoken: str, clean_hint: str | None) -> str:
    txt = (clean_hint or spoken).strip()
    txt = re.sub(r"\*([^*]+)\*", r"\1", txt)
    if txt.isupper():
        txt = txt.lower()
        txt = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), txt)
        txt = re.sub(r"\bi\b", "I", txt)
        txt = re.sub(r"\bi'([a-z]+)\b", lambda m: "I'" + m.group(1), txt)
    # Fix missing capitalization after sentence period if clean_hint had lowercase start
    txt = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), txt)
    return " ".join(txt.split())


def validate_curated(spoken: str, curated: str) -> tuple[bool, str, float]:
    c = curated.strip()
    if not c:
        return False, "empty", 0.0
    if META_PREFIX_RE.search(c):
        return False, "meta_prefix", 0.0
    if "\n" in c or "\r" in c:
        return False, "contains_newline", 0.0
    if "*" in c and "*" not in spoken:
        return False, "invented_markdown_asterisk", 0.0
    if c.count('"') % 2 != 0:
        return False, "unbalanced_quotes", 0.0
    if '"' in c and '"' not in spoken:
        return False, "invented_quotes", 0.0
    if re.search(r"(?:^|\.\s+)[A-Z][a-z]+ [A-Z][a-z]+:\s", c) and ":" not in spoken:
        return False, "invented_speaker_label", 0.0
    sw = norm_text(spoken).split()
    cw = norm_text(c).split()
    if not sw:
        return True, "ok", 1.0
    ratio = len(cw) / len(sw)
    if not (0.70 <= ratio <= 1.25):
        return False, f"len_ratio_out_of_bounds:{ratio:.3f}", ratio
    # Sanity check against hallucinated content: at least 55% of curated non-numeric >=4-char words
    # (or 4-char prefixes for contractions/morphology) should appear in spoken text
    s_norm = norm_text(spoken)
    s_set = set(sw)
    c_long = [w for w in cw if len(w) >= 4 and not w.isdigit()]
    if len(c_long) >= 5:
        matched = sum(1 for w in c_long if (w in s_set or w[:4] in s_norm))
        overlap = matched / len(c_long)
        if overlap < 0.55:
            return False, f"low_lexical_overlap:{overlap:.2f}", ratio
    return True, "ok", ratio


def curate_single_item(
    item: dict[str, Any],
    api_key: str,
) -> dict[str, Any]:
    spoken = item["spoken_text"]
    clean_hint = item.get("clean_hint")
    domain = item["domain"]
    source = item["source"]

    user_parts = [
        f"Source: {source} | Domain: {domain}",
        f"Spoken transcript:\n{spoken}",
    ]
    if clean_hint:
        user_parts.append(
            f"Existing human disfluency-cleaned reference (preserve its disfluency removals while fixing any casing/punctuation glitches):\n{clean_hint}"
        )
    base_user_msg = "\n\n".join(user_parts)

    prompt_toks = 0
    comp_toks = 0
    reported_cost = 0.0
    attempts = 0
    last_err = ""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://phonon.local/phonon-bench-v1",
        "X-Title": "PhononBench v1 Curator",
    }

    for attempt in range(3):
        attempts += 1
        user_msg = base_user_msg
        if attempt > 0:
            user_msg += (
                f"\n\nIMPORTANT RETRY NOTE: Previous output failed validation ({last_err}). "
                "Return ONE SINGLE LINE with ZERO newline characters, ZERO quotation marks (unless in spoken text), "
                "ZERO speaker labels, ZERO markdown asterisks, and keep word-count ratio strictly within [0.70, 1.25]."
            )
        payload = {
            "model": OPENROUTER_MODEL,
            "temperature": 0.0 if attempt == 0 else 0.2,
            "max_tokens": max(256, min(2048, len(spoken.split()) * 3 + 128)),
            "messages": [
                {"role": "system", "content": CURATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"http_{resp.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            pt = int(usage.get("prompt_tokens", 0) or 0)
            ct = int(usage.get("completion_tokens", 0) or 0)
            prompt_toks += pt
            comp_toks += ct
            if "cost" in usage and usage["cost"] is not None:
                reported_cost += float(usage["cost"])
            else:
                reported_cost += pt * PRICE_PROMPT_PER_TOK + ct * PRICE_COMPLETION_PER_TOK

            content = (data["choices"][0]["message"]["content"] or "").strip()
            content = content.replace("\u00a0", " ")
            if not META_PREFIX_RE.search(content) and not re.search(
                r"(?:^|\n)[A-Z][a-z]+(?: [A-Z][a-z]+)?:\s", content
            ):
                content = " ".join(content.split())
            if (
                content.count('"') == 2
                and content.startswith('"')
                and content.endswith('"')
                and not spoken.strip().startswith('"')
            ):
                content = content[1:-1].strip()
            if '"' not in spoken and '"' in content and content.count('"') % 2 == 0:
                content = content.replace('"', "")
                content = " ".join(content.split())
            ok, reason, ratio = validate_curated(spoken, content)
            if ok:
                content = " ".join(content.split())
                return {
                    "id": item["id"],
                    "intended_text": content,
                    "fallback": False,
                    "reason": "ok",
                    "ratio": round(ratio, 4),
                    "attempts": attempts,
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "cost_usd": reported_cost,
                }
            last_err = reason
        except Exception as exc:
            last_err = f"exc:{type(exc).__name__}:{str(exc)[:80]}"
            time.sleep(1.5 * (attempt + 1))

    fb = fallback_clean_text(spoken, clean_hint)
    return {
        "id": item["id"],
        "intended_text": fb,
        "fallback": True,
        "reason": last_err,
        "ratio": round(len(norm_text(fb).split()) / max(1, len(norm_text(spoken).split())), 4),
        "attempts": attempts,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "cost_usd": reported_cost,
    }


def convert_and_hash_wav(item: dict[str, Any]) -> dict[str, Any]:
    src = item["source_wav"]
    dst = os.path.join(OUT_WAVS, f"{item['id']}.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        src,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        dst,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {item['id']} ({src}): {res.stderr}")
    assert os.path.exists(dst) and os.path.getsize(dst) > 44, f"Empty wav: {dst}"

    with wave.open(dst, "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        assert ch == 1 and sr == 16000 and sw == 2, f"Bad WAV format {dst}: ch={ch} sr={sr} sw={sw}"
        dur = round(nframes / float(sr), 3)
        assert 0.5 < dur <= 95.0, f"Duration out of bounds for {item['id']}: {dur}s"

    h = hashlib.sha256()
    with open(dst, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    sha = h.hexdigest()
    return {
        "id": item["id"],
        "wav_path": dst,
        "wav_sha256": sha,
        "duration_s": dur,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate PhononBench v1 audio clip pool.")
    parser.add_argument("--workers", type=int, default=16, help="Worker threads for curation & ffmpeg.")
    parser.add_argument("--dry-run", action="store_true", help="Run selection & leak audit without API/ffmpeg.")
    parser.add_argument(
        "--patch-libri-fallbacks",
        action="store_true",
        help="Re-curate only non-disfluency fallback items in existing raw_clips.jsonl & leak_audit.json.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not args.dry_run and not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set in environment.")

    if args.patch_libri_fallbacks:
        rows = [json.loads(l) for l in open(OUT_JSONL) if l.strip()]
        audit = json.load(open(OUT_AUDIT))
        by_id = {r["id"]: r for r in rows}
        new_fallbacks = []
        extra_pt = extra_ct = 0
        extra_cost = 0.0
        for fb in audit["curation"]["fallback_items"]:
            r = by_id[fb["id"]]
            if r["source"] == "omnidomain_disfluency_clean":
                new_fallbacks.append(fb)
                continue
            item = {
                "id": r["id"],
                "spoken_text": r["spoken_text"],
                "clean_hint": None,
                "domain": r["domain"],
                "source": r["source"],
            }
            res = curate_single_item(item, api_key)
            extra_pt += res["prompt_tokens"]
            extra_ct += res["completion_tokens"]
            extra_cost += res["cost_usd"]
            if not res["fallback"]:
                r["intended_text"] = res["intended_text"]
                print(f"[patch] fixed {r['id']}: {r['intended_text']}", flush=True)
            else:
                new_fallbacks.append(res)
                print(f"[patch] still fallback {r['id']}: {res['reason']}", flush=True)
        with open(OUT_JSONL, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        audit["curation"]["prompt_tokens"] += extra_pt
        audit["curation"]["completion_tokens"] += extra_ct
        audit["curation"]["total_tokens"] += extra_pt + extra_ct
        audit["curation"]["cost_usd"] = round(audit["curation"]["cost_usd"] + extra_cost, 6)
        audit["curation"]["fallback_count"] = len(new_fallbacks)
        audit["curation"]["fallback_items"] = new_fallbacks
        with open(OUT_AUDIT, "w") as f:
            json.dump(audit, f, indent=2, ensure_ascii=False)
        print(f"[patch] done; remaining fallbacks={len(new_fallbacks)}, total_cost=${audit['curation']['cost_usd']:.4f}", flush=True)
        return

    rng = random.Random(SEED)
    train_idx = build_train_index()
    dropped_log: list[dict[str, Any]] = []

    # 1. Select clips deterministically across all 3 sources
    va_easy, va_med, va_hard = select_voicearena(train_idx, dropped_log)
    used_norm_texts: set[str] = set()
    for it in va_easy + va_med + va_hard:
        used_norm_texts.add(norm_text(it["spoken_text"]))
        used_norm_texts.add(norm_text(it["intended_text"]))

    pe_easy, pe_med, pe_hard = select_pubeval(train_idx, rng, used_norm_texts, dropped_log)
    om_easy, om_med, om_hard = select_omnidomain(train_idx, rng, used_norm_texts, dropped_log)

    easy_all = va_easy + pe_easy + om_easy
    med_all = va_med + om_med + pe_med
    hard_all = va_hard + pe_hard + om_hard

    assert len(easy_all) == 120, f"Easy count {len(easy_all)} != 120"
    assert len(med_all) == 140, f"Medium count {len(med_all)} != 140"
    assert len(hard_all) == 120, f"Hard count {len(hard_all)} != 120"

    all_items: list[dict[str, Any]] = []
    for tier_name, bucket in (("easy", easy_all), ("medium", med_all), ("hard", hard_all)):
        for idx_in_tier, it in enumerate(bucket, start=1):
            it["id"] = f"pbv1_{tier_name}_{idx_in_tier:03d}"
            all_items.append(it)

    assert len(all_items) == 380
    n_speech = sum(1 for it in all_items if not it["is_nonspeech"])
    n_ns = sum(1 for it in all_items if it["is_nonspeech"])
    n_curate = sum(1 for it in all_items if it["needs_curation"])
    print(
        f"[select] total={len(all_items)} (speech={n_speech}, nonspeech={n_ns}, to_curate={n_curate}, "
        f"dropped_candidates={len(dropped_log)})",
        flush=True,
    )

    if args.dry_run:
        print("[dry-run] exiting before curation & ffmpeg.")
        return

    os.makedirs(OUT_WAVS, exist_ok=True)

    # 2. Curate intended_text for the 199 non-VoiceArena speech clips via OpenRouter
    t_cur = time.time()
    to_curate = [it for it in all_items if it["needs_curation"]]
    cur_results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(curate_single_item, it, api_key): it["id"] for it in to_curate}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            cur_results[res["id"]] = res
            done += 1
            if done % 50 == 0 or done == len(to_curate):
                print(f"[curate] {done}/{len(to_curate)} done ({time.time()-t_cur:.1f}s)", flush=True)

    total_pt = sum(r["prompt_tokens"] for r in cur_results.values())
    total_ct = sum(r["completion_tokens"] for r in cur_results.values())
    total_cost = sum(r["cost_usd"] for r in cur_results.values())
    fallbacks = [r for r in cur_results.values() if r["fallback"]]
    print(
        f"[curate] finished {len(to_curate)} items in {time.time()-t_cur:.1f}s | "
        f"prompt_toks={total_pt}, completion_toks={total_ct}, cost=${total_cost:.4f}, "
        f"fallbacks={len(fallbacks)}",
        flush=True,
    )
    for it in to_curate:
        it["intended_text"] = cur_results[it["id"]]["intended_text"]

    # 3. Convert all 380 clips to uniform 16kHz mono PCM16 WAVs + sha256 + exact duration
    t_wav = time.time()
    wav_results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(convert_and_hash_wav, it): it["id"] for it in all_items}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            wav_results[res["id"]] = res
    print(f"[audio] converted & hashed {len(wav_results)} WAVs in {time.time()-t_wav:.1f}s", flush=True)

    # Check unique sha256 across all 380 WAVs
    shas = [wav_results[it["id"]]["wav_sha256"] for it in all_items]
    assert len(set(shas)) == len(all_items), "Duplicate WAV sha256 detected!"

    # 4. Final zero-leak + zero-TTS + zero-personal verification on final rows
    final_rows: list[dict[str, Any]] = []
    train_overlap_rows: list[dict[str, Any]] = []
    stopword_coincidences: list[dict[str, Any]] = []
    tts_rows = 0
    personal_rows = 0

    for it in all_items:
        wr = wav_results[it["id"]]
        banned = check_banned(it["source_wav"], it["source"], it["source_id"])
        for b in banned:
            if b.startswith("banned_tts"):
                tts_rows += 1
            if b.startswith("banned_personal"):
                personal_rows += 1

        is_va = it["source"] == "voicearena_v0"
        chk_src = train_idx.check(
            it["source_wav"],
            it["spoken_text"],
            it["intended_text"],
            allow_stopword_only_8gram=is_va,
        )
        # Also check output wav path/stem just for completeness
        chk_dst = train_idx.check(wr["wav_path"])
        if chk_src["leaked"] or chk_dst["leaked"]:
            # If curated intended_text introduced a coincidental 8-gram on non-VA, check if spoken was clean
            if not is_va:
                chk_spoken = train_idx.check(it["source_wav"], it["spoken_text"], allow_stopword_only_8gram=False)
                chk_int_sw = train_idx.check(it["source_wav"], it["intended_text"], allow_stopword_only_8gram=True)
                if not chk_spoken["leaked"] and not chk_int_sw["leaked"]:
                    stopword_coincidences.append({
                        "id": it["id"],
                        "source": it["source"],
                        "source_id": it["source_id"],
                        "field": "intended_text",
                        "ngrams": chk_int_sw["stopword_8gram_coincidences"],
                    })
                else:
                    train_overlap_rows.append({
                        "id": it["id"],
                        "source": it["source"],
                        "source_id": it["source_id"],
                        "reasons": chk_src["reasons"] + chk_dst["reasons"],
                    })
            else:
                train_overlap_rows.append({
                    "id": it["id"],
                    "source": it["source"],
                    "source_id": it["source_id"],
                    "reasons": chk_src["reasons"] + chk_dst["reasons"],
                })
        elif chk_src["stopword_8gram_coincidences"]:
            stopword_coincidences.append({
                "id": it["id"],
                "source": it["source"],
                "source_id": it["source_id"],
                "field": "spoken_or_intended",
                "ngrams": chk_src["stopword_8gram_coincidences"],
            })

        row = {
            "id": it["id"],
            "tier": it["tier"],
            "domain": it["domain"],
            "source": it["source"],
            "source_id": it["source_id"],
            "wav_path": wr["wav_path"],
            "wav_sha256": wr["wav_sha256"],
            "duration_s": wr["duration_s"],
            "spoken_text": it["spoken_text"],
            "intended_text": it["intended_text"],
            "is_nonspeech": it["is_nonspeech"],
            "phenomena_tags": it["phenomena_tags"],
            "provenance": it["provenance"],
        }
        final_rows.append(row)

    assert len(train_overlap_rows) == 0, f"TRAIN LEAK DETECTED: {train_overlap_rows}"
    assert tts_rows == 0, f"TTS ROWS DETECTED: {tts_rows}"
    assert personal_rows == 0, f"PERSONAL ROWS DETECTED: {personal_rows}"

    # Write raw_clips.jsonl
    with open(OUT_JSONL, "w") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Build summary stats for leak_audit.json
    by_tier = Counter(r["tier"] for r in final_rows)
    by_tier_ns = {
        t: {
            "total": sum(1 for r in final_rows if r["tier"] == t),
            "real_speech": sum(1 for r in final_rows if r["tier"] == t and not r["is_nonspeech"]),
            "nonspeech": sum(1 for r in final_rows if r["tier"] == t and r["is_nonspeech"]),
        }
        for t in ("easy", "medium", "hard")
    }
    by_tier_source = {
        t: dict(sorted(Counter(r["source"] for r in final_rows if r["tier"] == t).items()))
        for t in ("easy", "medium", "hard")
    }
    by_source = dict(sorted(Counter(r["source"] for r in final_rows).items()))
    by_domain = dict(sorted(Counter(r["domain"] for r in final_rows).items()))
    durs = [r["duration_s"] for r in final_rows]

    audit = {
        "benchmark": "PhononBench v1",
        "seed": SEED,
        "built_at_epoch": int(time.time()),
        "total_clips": len(final_rows),
        "real_speech_clips": sum(1 for r in final_rows if not r["is_nonspeech"]),
        "nonspeech_clips": sum(1 for r in final_rows if r["is_nonspeech"]),
        "train_overlap": len(train_overlap_rows),
        "tts_rows": tts_rows,
        "personal_rows": personal_rows,
        "unique_wav_sha256": len(set(r["wav_sha256"] for r in final_rows)),
        "audio_format": "16kHz mono PCM16 WAV",
        "duration_stats_s": {
            "min": min(durs),
            "max": max(durs),
            "total_hours": round(sum(durs) / 3600.0, 3),
        },
        "train_index_checked": {
            "pools_v7_pkl": POOLS_V7_PKL,
            "pools_v7_rows": train_idx.pools_v7_rows,
            "light_v2c_clean_files": LIGHT_V2C_FILES,
            "light_v2c_clean_rows": train_idx.light_v2c_rows,
            "indexed_paths": len(train_idx.paths),
            "indexed_stems_ge12": len(train_idx.stems),
            "indexed_norm_texts_ge3words": len(train_idx.norm_texts),
            "indexed_8grams": len(train_idx.ngrams8),
        },
        "candidate_leaks_dropped_and_replaced": {
            "total_dropped": len(dropped_log),
            "by_source": dict(sorted(Counter(d["source"] for d in dropped_log).items())),
            "by_reason": dict(sorted(Counter(r for d in dropped_log for r in d["reasons"]).items())),
        },
        "verified_stopword_only_8gram_coincidences": stopword_coincidences,
        "tier_breakdown": by_tier_ns,
        "tier_source_breakdown": by_tier_source,
        "source_breakdown": by_source,
        "domain_breakdown": by_domain,
        "curation": {
            "model": OPENROUTER_MODEL,
            "curated_clips": len(to_curate),
            "voicearena_verbatim_clips": sum(1 for r in final_rows if r["source"] == "voicearena_v0"),
            "nonspeech_empty_clips": sum(1 for r in final_rows if r["is_nonspeech"]),
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "total_tokens": total_pt + total_ct,
            "cost_usd": round(total_cost, 6),
            "fallback_count": len(fallbacks),
            "fallback_items": fallbacks,
        },
        "audit_pass": (
            len(final_rows) == 380
            and len(train_overlap_rows) == 0
            and tts_rows == 0
            and personal_rows == 0
            and len(set(r["wav_sha256"] for r in final_rows)) == 380
        ),
    }

    with open(OUT_AUDIT, "w") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print(f"[done] wrote {OUT_JSONL} ({len(final_rows)} rows) and {OUT_AUDIT}", flush=True)
    print(f"[audit] pass={audit['audit_pass']} train_overlap={audit['train_overlap']} tts={tts_rows} personal={personal_rows}", flush=True)


if __name__ == "__main__":
    main()
