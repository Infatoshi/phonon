#!/usr/bin/env python3
# The engine runs this with `uv run --frozen --script`: these dependencies resolve only from
# polish_server.py.lock next to this file, every wheel sha256-checked (`uv lock --script` to
# update; tests/test_sidecar_locks.py checks the lock matches this block and the engine's pin).
# /// script
# requires-python = "==3.12.*"
# dependencies = ["mlx-lm==0.31.3"]
# ///
"""JSONL correction sidecar: load the pinned MLX correction model, polish transcripts.

Speaks the same line protocol the engine already used for the correction stage:
  stdin:  {"command":"warmup"} | {"command":"run","inputText":"…","context":{…}}
          {"command":"status"} | {"command":"shutdown"} | {"command":"prewarm"}
          {"command":"stream_commit","inputText":"…","context":{…}} | {"command":"stream_reset"}
          (`context.app_category` picks a refiner's writing mode; see WRITING_MODE_BY_CATEGORY)
  stdout: {"ok":true,"status":{"state":"ready","message":"…"}}
          {"ok":true,"outputText":"…","diagnostics":{…}}
          {"ok":true,"stream":{…}}   (after a stream_commit job; carries no outputText;
          with `context.draft_id` also draftId, draftSeq, draftText, draftComplete: live text)
          {"ok":false,"error":"…"}

Streaming refine (refiner mode only): while the speaker is still talking the engine sends
stream_commit with the envelope of the transcript so far (closed speech segments). The sidecar
refines that transcript in the background, keeping the prompt in a rollback-able model state and
the output as a draft. A newer commit replaces one that has not started; a run aborts a running
commit between forward passes. The run that follows is the greedy output of its own prompt
whatever the draft says (stream_decode.py), so the inserted text does not depend on streaming.
The state lives in this process (MLX, stream_refiner.Engine) or, with the native refiner engine,
in its per-dictation session (stream_decode.PeEngine).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from difflib import SequenceMatcher
from typing import NamedTuple

# The sidecar's own modules live inside the signed app bundle; a __pycache__
# written next to them invalidates the bundle's code signature.
sys.dont_write_bytecode = True

if __package__:  # imported as sidecar.polish_server
    from .asr_uncertainty import (
        format_acoustic_alternatives as _format_uncertainty_alternatives,
    )
    from .asr_uncertainty import (
        load_english_words,
        prepare_refiner_inputs,
        tokens_from_dicts,
        verify_and_ground_output,
    )
    from .coherence_guard import (
        apply_orthogonal_style_and_fidelity,
        clean_discourse_fillers,
        evaluate_coherence,
    )
    from .refiner_prompt import (
        INSTRUCTION,
        VOCAB_PREFIX,
        StylePlan,
        plan_orthogonal_style,
        system_prompt,
        user_turn,
    )
else:  # run as sidecar/polish_server.py (sidecar dir on sys.path)
    from asr_uncertainty import (
        format_acoustic_alternatives as _format_uncertainty_alternatives,
    )
    from asr_uncertainty import (
        load_english_words,
        prepare_refiner_inputs,
        tokens_from_dicts,
        verify_and_ground_output,
    )
    from coherence_guard import (
        apply_orthogonal_style_and_fidelity,
        clean_discourse_fillers,
        evaluate_coherence,
    )
    from refiner_prompt import (
        INSTRUCTION,
        VOCAB_PREFIX,
        StylePlan,
        plan_orthogonal_style,
        system_prompt,
        user_turn,
    )

# Gemma 4 opens a thought channel by default even when the template omits
# `<|think|>`. Prefilling a closed thought channel puts the model straight into
# the answer channel, which is what a formatter needs: short, literal output.
NO_THINK_PREFILL = "<|channel>thought\nNo thinking needed.\n<channel|>"

# Hard ceiling on generated tokens, so a runaway expansion cannot decode until
# the model's own limit and feel frozen. The per-request budget below already
# scales with the spoken text; the ceiling is only a backstop. It was 256 until
# 2026-09-15, which silently cut every dictation longer than about 230 words
# (20 of 145 real holdout dictations) to its first 256 tokens.
OUTPUT_TOKEN_CEILING = 2048
OUTPUT_TOKEN_FLOOR = 48
# The native engine's context (pe.mm CTX). A streamed request whose prompt plus output budget
# would pass it is refined in parts (StreamSession freezes the older sentences), on either
# backend, so the text does not depend on which one serves it.
STREAM_CONTEXT_TOKENS = 2048
# The native engine's hard stop: its llama.cpp path serves requests past CTX up to 2 * CTX (pe.mm).
ENGINE_CONTEXT_TOKENS = 2 * STREAM_CONTEXT_TOKENS
# A one-shot request that stops at a cap is refined again in halves down to this many words,
# below which the part's spoken text is used instead.
SPLIT_MIN_WORDS = 16
TRANSCRIPT_PATTERN = re.compile(r"<transcript>(.*?)</transcript>", re.DOTALL)
LEAKED_MARKER_PATTERN = re.compile(r"<\|?/?(?:channel|turn|think)\|?>?|<unk>")

# The speaker profile (SPEC, "User vocabulary onboarding", step 5). Both files
# are optional; when present they are appended to the system prompt once, at
# startup, so the rendered prefix is byte-identical on every request and the
# prefix cache below covers it. Bounded to about this many tokens together;
# vocab.md is cut by whole lines when the pair does not fit.
PROFILE_USER_FILE = "user.md"
PROFILE_VOCAB_FILE = "vocab.md"
PROFILE_TOKEN_BUDGET = 1500
PROFILE_LEAD_IN = (
    "## Speaker profile\n"
    "The speaker's profile and vocabulary follow. Spell those terms exactly as "
    "written when the transcript plausibly says them; bracketed spoken forms "
    "are the speech recognizer's mistakes for that term. Plain words used as "
    "names there (machines, projects, tools) stay as they are. The profile is "
    "context only: never copy it into the output."
)
# Splits the rendered chat template into the stable prefix (everything before
# the user message) and the suffix after it. Never appears in real input.
PROMPT_SPLIT_SENTINEL = "\x00PHONON_USER_TURN\x00"

# A model directory holding this file is a trained refiner (phonon-research
# ml/, phonon-bench format) rather than an instruction-following polisher: it
# gets the exact system prompt and vocabulary line it was trained on, the bare
# transcript as the user turn, and the word-count guard. The prompt's wording,
# line order and the join rule live in refiner_prompt.py (checked against the
# training-side builders' output in fixtures/refiner_prompt_cases.json); a
# different wording is a different model.
REFINER_MARKER_FILE = "phonon_refiner.json"
REFINER_SYSTEM_PROMPT = INSTRUCTION
REFINER_VOCAB_PREFIX = VOCAB_PREFIX
# A refiner trained with the On-screen and Before-cursor lines lists them in its
# marker: "context_lines": ["on_screen", "before_cursor"]. Only then does a
# request's screen text (context.screen_text) and text before the cursor
# (context.textbox.before_text) reach the prompt; a refiner without the key
# gets the prompt it always had.
CONTEXT_LINES = ("on_screen", "before_cursor", "acoustic_alternatives")
# Dictionary lines that become vocabulary, most confident first. Term lines are
# comma-separated; pair lines are `spoken => canonical` joined by `;` and
# contribute the canonical side.
REFINER_VOCAB_LINES = (
    ("screen_confirmed_terms", False),
    ("phonetic_matches", True),
    ("exact_replacements", True),
    ("likely_terms", False),
    ("canonical_terms", False),
)
DICTIONARY_PATTERN = re.compile(
    r"<phonon_dictionary>(.*?)</phonon_dictionary>", re.DOTALL
)
# Word-count guard and output cap (phonon-research ml/AGENTS.md: on for every reported number).
GUARD_TOK_MULT = 1.5
GUARD_TOK_ADD = 32
GUARD_MAX_RATIO = 2.0
GUARD_MIN_RATIO = 0.4
GUARD_MIN_WORDS = 8
# Writing modes (SPEC, "Intended text and writing modes"). A refiner trained
# with mode lines lists them in its marker as "writing_modes": {mode: line};
# its system prompt then carries the line of the target app's mode between the
# fixed instructions and the vocabulary line, as in training. A refiner without
# the key gets no mode line (its prompt is unchanged). The marker may override
# this category -> mode table with "writing_modes_by_app_category".
# MLX's cache of freed buffers (issue #27); see main().
POLISH_MLX_CACHE_LIMIT = 1 << 30
WRITING_MODE_BY_CATEGORY = {
    "chat": "casual",  # personal chat: Discord, iMessage, WhatsApp
    "work_chat": "casual",  # Slack, Teams, Google Chat: a chat message at work is still one
    "email": "formal",
    "ai_prompt": "prompt",
    "code": "prompt",  # terminals and editors: mostly prompts to a coding agent
    "docs": "minimal",
    "other": "minimal",
}
# A refiner directory holding this file runs on the native refiner engine (a
# Metal megakernel with a speculative drafter, `pe serve`) instead of MLX:
# {"binary": path, "target": GGUF path, "draft": GGUF path, "draft_kind": str},
# paths relative to the directory. The prompt, budget and guard are unchanged.
# "binary" is optional: a downloaded refiner has none and runs on the engine
# bundled with the app (`--engine-binary`, shaders in `--engine-shaders`).
REFINER_ENGINE_FILE = "phonon_engine.json"
DFLASH2_DRAFTER_MODEL = "LiquidAI/LFM3-1.7B-DFlash2-GGUF"
DFLASH2_DRAFTER_FILE = "LFM3-1.7B-DFlash2-Q4_0.gguf"
DFLASH2_VOCAB_FILE = "dflash2_vocab_48k.bin"
# The engine must turn this into real text before it serves anything;
# otherwise the MLX weights in the same directory take over. The rule matches
# the engine's own prime check (`llm_prime_passed`): no collapse, no runaway,
# and at least half of the words kept (a refiner may rewrite "fluid voice").
ENGINE_PROBE_TEXT = "hello fluid voice startup prime"
# A native engine that has not said it is ready within this long (it maps a
# GGUF of about 1 GB and builds its Metal pipelines; a cold disk at 50 MB/s
# reads that GGUF in about 20 s), or has not answered the probe within
# ENGINE_PROBE_TIMEOUT_S, counts as hung: it is killed and MLX takes over.
ENGINE_READY_TIMEOUT_S = 120.0
ENGINE_PROBE_TIMEOUT_S = 60.0


# The engine's JSON-lines channel. isolate_protocol() moves it off fds 0 and 1,
# so no library can read a request or print into a reply line.
PROTOCOL_IN = None
PROTOCOL_OUT = None


def stream_refine_enabled() -> bool:
    """Streaming refine: the engine sets PHONON_STREAM_REFINE (1/true/on) from settings.json
    `stream_refine` or its own environment."""
    value = os.environ.get("PHONON_STREAM_REFINE", "")
    return value.strip().lower() in ("1", "true", "on")


def emit(obj: dict) -> None:
    out = PROTOCOL_OUT or sys.stdout
    out.write(json.dumps(obj, ensure_ascii=False) + "\n")
    out.flush()


def isolate_protocol() -> None:
    """Keep private copies of the engine's stdin and stdout for the protocol,
    then point fd 0 at /dev/null and fd 1 at stderr. transformers asks on stdin
    whether to trust a repository's custom code and prints the question on
    stdout; on the protocol pipes that question swallowed the engine's warmup
    request and corrupted the next reply line, and startup hung."""
    global PROTOCOL_IN, PROTOCOL_OUT
    PROTOCOL_IN = os.fdopen(os.dup(0), "r", encoding="utf-8")
    PROTOCOL_OUT = os.fdopen(os.dup(1), "w", encoding="utf-8")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115 - open for the process's lifetime
    sys.stdout = sys.stderr


def transcript_payload(text: str) -> str:
    """The part of the prompt that bounds a reasonable output length."""
    match = TRANSCRIPT_PATTERN.search(text)
    return match.group(1).strip() if match else text.strip()


def with_transcript(text: str, words: list[str]) -> str:
    """The envelope `text` with its transcript replaced by `words` (dictionary kept)."""
    spoken = " ".join(words)
    if not TRANSCRIPT_PATTERN.search(text):
        return spoken
    return TRANSCRIPT_PATTERN.sub(
        lambda _: f"<transcript>\n{spoken}\n</transcript>", text, count=1
    )


def clean_output(text: str) -> str:
    return LEAKED_MARKER_PATTERN.sub("", text).strip()


def refiner_vocabulary(text: str) -> list[str]:
    """Distinct dictionary terms from the engine's envelope, most confident first,
    capped by the adaptive list budget min(80, max(30, 3 x words)) the refiner
    was evaluated with."""
    match = DICTIONARY_PATTERN.search(text)
    if not match:
        return []
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    terms: list[str] = []
    for key, pairs in REFINER_VOCAB_LINES:
        value = fields.get(key, "")
        if pairs:
            terms += [pair.partition("=>")[2] for pair in value.split(";")]
        else:
            terms += value.split(",")
    seen: set[str] = set()
    vocab = []
    for term in (t.strip() for t in terms):
        if term and term not in seen:
            seen.add(term)
            vocab.append(term)
    words = len(transcript_payload(text).split())
    return vocab[: min(80, max(30, 3 * words))]


TERM_SHAPE = re.compile(r"[A-Z].*[A-Z0-9]|.*\d.*|.+-.+")
WORD_PARTS = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)


def _norm(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())


def restore_terms(spoken: str, output: str, vocab: list[str]) -> str:
    """Put back a one-word dictionary term the speaker said where the refiner wrote another
    term in its place ("native mtp" -> "native MTK", "the mlp" -> "the MMLU-Pro"; MTP and
    MLP in the dictionary; owner dictation 2026-11-04 3:25 pm, a long one). Only a
    one-for-one swap whose new word reads as a term (two capitals, a digit or a hyphen) and
    was not said; everything else in the output is left as it is."""
    terms = {_norm(t): t.strip() for t in vocab if t.strip() and " " not in t.strip()}
    if not terms:
        return output
    said = [_norm(w) for w in spoken.split()]
    said_set = set(said)
    spans = [m.span() for m in re.finditer(r"\S+", output)]
    words = [output[a:b] for a, b in spans]
    normed = [_norm(w) for w in words]
    fixes: dict[int, str] = {}
    ops = SequenceMatcher(a=said, b=normed, autojunk=False).get_opcodes()
    for op, i1, i2, j1, j2 in ops:
        if op != "replace" or i2 - i1 != j2 - j1:
            continue
        for i, j in zip(range(i1, i2), range(j1, j2)):
            term = terms.get(said[i])
            lead, core, trail = WORD_PARTS.match(words[j]).groups()
            if (
                term
                and normed[j] not in said_set
                and normed[j] != _norm(term)
                and TERM_SHAPE.fullmatch(core)
            ):
                fixes[j] = lead + term + trail
    if not fixes:
        return output
    out, last = [], 0
    for j, (a, b) in enumerate(spans):
        if j in fixes:
            out += [output[last:a], fixes[j]]
            last = b
    return "".join(out) + output[last:]


def _context_screen_text(mode: tuple, context=None) -> str:
    """Active screen text from request context or RequestLines, for non-destructive coherence checks."""
    if isinstance(context, dict):
        raw = context.get("screen_text")
        if isinstance(raw, str) and raw:
            return raw
    if isinstance(mode, RequestLines) and mode.screen:
        return mode.screen
    return ""


def _with_grounded_envelope(
    text: str,
    grounded_spoken: str,
    grounded_vocab: tuple[str, ...] | list[str],
    *,
    update_vocab: bool,
) -> str:
    """Rebuild request envelope with grounded transcript and distractor-pruned vocabulary."""
    out = with_transcript(text, grounded_spoken.split()) if TRANSCRIPT_PATTERN.search(text) else grounded_spoken
    if not update_vocab:
        return out
    terms = [t.strip() for t in grounded_vocab if isinstance(t, str) and t.strip()]
    dict_block = f"<phonon_dictionary>\nlikely_terms: {', '.join(terms)}\n</phonon_dictionary>" if terms else ""
    if DICTIONARY_PATTERN.search(out):
        if dict_block:
            return DICTIONARY_PATTERN.sub(lambda _: dict_block, out, count=1)
        return re.sub(r"<phonon_dictionary>.*?</phonon_dictionary>\s*", "", out, count=1, flags=re.DOTALL)
    if dict_block:
        body = out if TRANSCRIPT_PATTERN.search(out) else f"<transcript>\n{out}\n</transcript>"
        return f"{dict_block}\n{body}"
    return out


def _opt_str_seq(context: dict, key: str) -> tuple[str, ...]:
    val = context.get(key)
    if isinstance(val, (list, tuple)):
        return tuple(v for v in val if isinstance(v, str) and v.strip())
    return ()


_SCREEN_REPO_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])"
    r"(?:\.[A-Za-z][A-Za-z0-9_-]{1,24}|"
    r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_-]+\."
    r"(?:py|rs|swift|mm|m|metal|cu|cuh|c|cc|cpp|h|hpp|ts|tsx|js|jsx|mjs|cjs|json|toml|yaml|yml|md|sh|zsh|bash|sql|css|html|go|java|kt|rb|txt|cfg|ini|lock|gguf|onnx|safetensors|plist|cmake))"
    r"(?![A-Za-z0-9_.-])"
)
_SCREEN_VAR_IDENT_RE = re.compile(
    r"\b(?:[a-z][a-z0-9]*_[a-z0-9_]+|[A-Z][A-Z0-9]*_[A-Z0-9_]+|[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b"
)


def harvest_screen_code_entities(screen_text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Harvest structured repo filenames and code variable names from screen text."""
    if not screen_text or not screen_text.strip():
        return (), ()
    files: list[str] = []
    seen_files: set[str] = set()
    for m in _SCREEN_REPO_FILE_RE.finditer(screen_text):
        tok = m.group(0).strip()
        key = tok.lower()
        if tok and key not in seen_files and len(tok) <= 64:
            seen_files.add(key)
            files.append(tok)
            if len(files) >= 32:
                break
    vars_: list[str] = []
    seen_vars: set[str] = set()
    for m in _SCREEN_VAR_IDENT_RE.finditer(screen_text):
        tok = m.group(0).strip()
        key = tok.lower()
        if tok and key not in seen_vars and key not in seen_files and len(tok) <= 48:
            seen_vars.add(key)
            vars_.append(tok)
            if len(vars_) >= 32:
                break
    return tuple(vars_), tuple(files)


def format_acoustic_alternatives(
    raw_alternatives,
    prepared: object | None = None,
    *,
    max_items: int = 8,
) -> tuple[str, ...]:
    """Format high-value uncertain acoustic alternatives as '"heard" (~"alt")' entries."""
    items: list[str] = []
    seen: set[str] = set()

    def push(entry: str) -> None:
        collapsed = " ".join(entry.split())
        if not collapsed:
            return
        key = collapsed.lower()
        if key in seen or len(items) >= max_items:
            return
        seen.add(key)
        items.append(collapsed)

    if isinstance(raw_alternatives, (list, tuple)):
        for alt in raw_alternatives:
            if isinstance(alt, str) and alt.strip():
                push(alt.strip())
            elif isinstance(alt, dict):
                heard = (
                    alt.get("heard")
                    or alt.get("text")
                    or alt.get("word")
                    or alt.get("token")
                    or ""
                )
                if not isinstance(heard, str) or not heard.strip():
                    continue
                heard = heard.strip()
                cand_list = alt.get("alternatives") or alt.get("candidates")
                if isinstance(alt.get("alt"), str) and alt["alt"].strip():
                    cand = alt["alt"].strip()
                    if cand.lower() != heard.lower():
                        push(f'"{heard}" (~"{cand}")')
                elif isinstance(cand_list, (list, tuple)):
                    cands = [
                        c.strip()
                        for c in cand_list
                        if isinstance(c, str) and c.strip() and c.strip().lower() != heard.lower()
                    ]
                    if cands:
                        joined = ", ".join(f'~"{c}"' for c in cands[:2])
                        push(f'"{heard}" ({joined})')

    if prepared is not None and len(items) < max_items:
        alignments = getattr(prepared, "alignments", ()) or ()
        for al in alignments:
            heard = getattr(al, "span_text", None) or getattr(al, "heard", None)
            cand = getattr(al, "canonical", None) or getattr(al, "candidate", None)
            score = getattr(al, "score", 0.0)
            if (
                isinstance(heard, str)
                and isinstance(cand, str)
                and heard.strip()
                and cand.strip()
                and heard.strip().lower() != cand.strip().lower()
                and (not isinstance(score, (int, float)) or score >= 0.65)
            ):
                push(f'"{heard.strip()}" (~"{cand.strip()}")')

    return tuple(items)


_EXPLICIT_VOICE_EDIT_RE = re.compile(
    r"^\s*(?:edit\s+selection|edit\s+this|rewrite\s+selection|rewrite\s+this)\s*[:,-]?\s*(.+)$",
    re.IGNORECASE,
)
_IMPLICIT_VOICE_EDIT_RE = re.compile(
    r"^\s*(?:"
    r"(?:make|keep)\s+(?:this|it)\s+(?:shorter|longer|more\s+formal|more\s+casual|more\s+concise|concise|brief|simpler|clearer|polite|friendlier|professional|punchier)|"
    r"(?:turn|convert|format)\s+(?:this|it)\s+into\s+(?:a\s+)?(?:bullet\s+points?|bullets?|a\s+list|numbered\s+list|a\s+paragraph|an?\s+email)|"
    r"fix\s+(?:the\s+)?(?:grammar|spelling|punctuation|typos?|casing|capitalization)|"
    r"(?:capitalize|lowercase|uppercase|title\s*case)\s+(?:this|it)|"
    r"spell\s+(?:it|this|that)\s+[A-Za-z](?:[\s-]+[A-Za-z0-9]){1,18}|"
    r"(?:remove|delete|drop)\s+the\s+(?:first|last)\s+(?:sentence|line|word|paragraph)|"
    r"(?:shorten|tighten|summarize|simplify|rephrase|polish|proofread)\s+(?:this|it)"
    r")[\s.!?]*$",
    re.IGNORECASE,
)


def detect_voice_edit_command(spoken: str, selected_text: str) -> str | None:
    """Return the edit instruction if `spoken` is an unambiguous Voice Edit command over
    non-empty `selected_text`, else None (normal replacement dictation)."""
    sel = (selected_text or "").strip()
    cmd = (spoken or "").strip()
    if not sel or not cmd:
        return None
    m_exp = _EXPLICIT_VOICE_EDIT_RE.match(cmd)
    if m_exp:
        inst = m_exp.group(1).strip()
        return inst if inst else None
    if len(cmd.split()) <= 12 and _IMPLICIT_VOICE_EDIT_RE.match(cmd):
        return cmd.rstrip(".!? ").strip()
    return None


VOICE_EDIT_INSTRUCTION = (
    "Apply the user's spoken edit instruction to the selected text and output ONLY the edited text. "
    "Do not add explanations, quotes, or commentary."
)


def build_voice_edit_user_turn(selected_text: str, instruction: str) -> str:
    return f"Selected text:\n{selected_text.strip()}\n\nEdit instruction: {instruction.strip()}"


def prepare_refiner_request(
    text: str,
    mode_lines: dict[str, str],
    mode_table: dict[str, str],
    context,
    context_lines: frozenset[str] = frozenset(),
    *,
    refiner: bool = True,
    lexicon: frozenset[str] | None = None,
) -> tuple[str, RequestLines, StylePlan, object | None, dict]:
    """Prepare ASR-grounded prompt inputs and orthogonal style plan for a refiner request."""
    raw_spoken = transcript_payload(text)
    orig_vocab = refiner_vocabulary(text)
    ctx = context if isinstance(context, dict) else {}
    screen_val = ctx.get("screen_text")
    raw_screen = screen_val if isinstance(screen_val, str) else ""
    textbox_val = ctx.get("textbox")
    raw_before = (
        textbox_val.get("before_text")
        if isinstance(textbox_val, dict) and isinstance(textbox_val.get("before_text"), str)
        else ""
    )
    raw_selected = (
        textbox_val.get("selected_text")
        if isinstance(textbox_val, dict) and isinstance(textbox_val.get("selected_text"), str)
        else ""
    )

    if not refiner:
        meta = {
            "raw_spoken": raw_spoken,
            "orig_vocab": orig_vocab,
            "raw_screen": raw_screen,
            "raw_before": raw_before,
            "raw_selected": raw_selected,
            "has_context": False,
        }
        return text, RequestLines(), StylePlan(), None, meta

    raw_mode, _ = writing_mode(mode_lines, mode_table, ctx)
    forced = ctx.get("writing_mode")
    forced_valid = forced if isinstance(forced, str) and forced in mode_lines else None
    app_category = ctx.get("app_category") if isinstance(ctx.get("app_category"), str) else None
    # User-picked Writing style in Settings wins over app category, matching writing_mode().
    plan = plan_orthogonal_style(
        None if forced_valid else app_category,
        requested_mode=forced_valid or raw_mode,
        use_prompt_decode=False,
    )
    decode_mode = plan.decode_mode if plan.decode_mode in mode_lines else raw_mode
    decode_line = mode_lines.get(decode_mode, "") if decode_mode else ""

    ctx_var_names = _opt_str_seq(ctx, "variable_names")
    ctx_repo_files = _opt_str_seq(ctx, "repo_files")
    harvested_vars, harvested_files = harvest_screen_code_entities(raw_screen)
    var_names = tuple(dict.fromkeys((*ctx_var_names, *harvested_vars)))
    repo_files = tuple(dict.fromkeys((*ctx_repo_files, *harvested_files)))

    raw_toks = ctx.get("asr_tokens")
    toks = tokens_from_dicts(raw_toks) if isinstance(raw_toks, list) else None
    raw_score = ctx.get("asr_score")
    utt_score = float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else None
    raw_alts = ctx.get("asr_alternatives")

    screen_for_prep = raw_screen if "on_screen" in context_lines else ""
    before_for_prep = raw_before if "before_cursor" in context_lines else ""
    has_context = bool(orig_vocab or screen_for_prep.strip() or before_for_prep.strip() or var_names or repo_files)

    prepared = prepare_refiner_inputs(
        raw_spoken,
        vocab=orig_vocab,
        on_screen=screen_for_prep,
        before_cursor=before_for_prep,
        variable_names=var_names,
        repo_files=repo_files,
        tokens=toks,
        utterance_score=utt_score,
        alternatives=raw_alts if isinstance(raw_alts, list) else None,
        lexicon=lexicon,
        pre_normalize_text=True,
        pre_ground_strong=has_context,
        filter_vocab=True,
        screen_mode="full" if ("on_screen" in context_lines) else "none",
    )
    env_alts_enabled = (
        os.environ.get("PHONON_ACOUSTIC_ALTERNATIVES", "").strip().lower()
        in ("1", "true", "on")
    )
    wants_alts = ("acoustic_alternatives" in context_lines) or env_alts_enabled
    if wants_alts:
        rendered_unc = _format_uncertainty_alternatives(prepared)
        unc_items = tuple(p.strip() for p in re.split(r"[;,]\s*(?=\")|;\s*", rendered_unc) if p.strip()) if rendered_unc else ()
        alternatives = unc_items or format_acoustic_alternatives(raw_alts, prepared)
    else:
        alternatives = ()
    grounded_text = _with_grounded_envelope(
        text,
        prepared.transcript,
        prepared.grounded_vocab,
        update_vocab=has_context,
    )
    lines = RequestLines(
        decode_mode,
        decode_line,
        prepared.grounded_screen if ("on_screen" in context_lines) else "",
        before_for_prep,
        prepared.transcript,
        alternatives,
    )
    voice_edit_inst = detect_voice_edit_command(raw_spoken, raw_selected)
    meta = {
        "raw_spoken": raw_spoken,
        "orig_vocab": orig_vocab,
        "raw_screen": raw_screen,
        "raw_before": raw_before,
        "raw_selected": raw_selected,
        "voice_edit_instruction": voice_edit_inst,
        "has_context": has_context,
        "variable_names": var_names,
        "repo_files": repo_files,
        "alternatives": alternatives,
    }
    return grounded_text, lines, plan, prepared, meta


def apply_refiner_postprocess(
    output: str,
    mode: str | None = None,
    screen_text: str = "",
    vocab: list[str] | None = None,
    *,
    raw_spoken: str | None = None,
    prepared: object | None = None,
    style_plan: StylePlan | None = None,
    before_cursor: str | None = None,
    has_context: bool = False,
    lexicon: frozenset[str] | None = None,
) -> tuple[str, dict]:
    """Run ASR entity verification, orthogonal style/fidelity layout, and coherence checks."""
    if prepared is None and style_plan is None and raw_spoken is None:
        if mode in ("casual", "prompt"):
            output = clean_discourse_fillers(output, mode=mode)
        coherence = evaluate_coherence(output, screen_text=screen_text, vocab=vocab)
        return output, coherence

    out = output
    if not (out or "").strip():
        return "", evaluate_coherence("", screen_text=screen_text, vocab=vocab)
    verifications: list[str] = []
    reverted: list[str] = []
    if prepared is not None:
        grounded = verify_and_ground_output(
            out,
            prepared,
            lexicon=lexicon,
            verify_strong_entities=has_context,
            guard_distractors=has_context,
        )
        out = grounded.text
        verifications = list(grounded.applied_verifications)
        reverted = list(grounded.reverted_distractors)

    plan = style_plan or StylePlan()
    raw_ref = raw_spoken if raw_spoken is not None else out
    out, fid_diag = apply_orthogonal_style_and_fidelity(
        raw_ref,
        out,
        style_plan=plan,
        before_cursor=before_cursor or None,
        vocab=vocab or (),
        on_screen=screen_text,
        minimal_fallback=out,
        enable_discourse_restore=True,
        enable_layout=True,
    )
    coherence = evaluate_coherence(out, screen_text=screen_text, vocab=vocab)
    if verifications or reverted:
        coherence["asrGrounding"] = {
            "verifications": verifications,
            "revertedDistractors": reverted,
        }
    coherence["fidelity"] = fid_diag.get("fidelity")
    if fid_diag.get("fallback_used") and fid_diag["fallback_used"] != "none":
        coherence["fallbackUsed"] = fid_diag["fallback_used"]
    return out, coherence


def refiner_system_prompt(
    vocab: list[str],
    mode_line: str = "",
    screen: str | None = None,
    before: str | None = None,
    alternatives: tuple[str, ...] | list[str] | None = None,
) -> str:
    return system_prompt(vocab, mode_line, screen, before, alternatives)


class RequestLines(NamedTuple):
    """What a request adds to the refiner's fixed instructions: the writing mode and its line,
    and (for a refiner trained with context lines) the screen text, text before the cursor, and
    optional acoustic alternatives. `spoken` is the request's whole transcript: a part of a long
    dictation that does not start it gets no Before-cursor line (that text is not before it).
    Indexes 0 and 1 are the (mode, line) pair writing_mode returns."""

    mode: str | None = None
    line: str = ""
    screen: str = ""
    before: str = ""
    spoken: str = ""
    alternatives: tuple[str, ...] = ()

    def for_part(self, part: str) -> RequestLines:
        if not self.before:
            return self
        words, spoken = part.split(), self.spoken.split()
        if words == spoken[: len(words)]:
            return self
        return self._replace(before="")


def read_context_lines(model_dir: str) -> frozenset[str]:
    """The context lines the refiner was trained with (marker "context_lines" and
    optional boolean "supports_acoustic_alternatives": true for v3 refiners)."""
    try:
        with open(os.path.join(model_dir, REFINER_MARKER_FILE)) as handle:
            marker = json.load(handle)
    except (OSError, ValueError):
        return frozenset()
    if not isinstance(marker, dict):
        return frozenset()
    names = marker.get("context_lines")
    lines = {n for n in names if n in CONTEXT_LINES} if isinstance(names, list) else set()
    if marker.get("supports_acoustic_alternatives") is True:
        lines.add("acoustic_alternatives")
    return frozenset(lines)


def request_lines(
    lines: dict[str, str],
    table: dict[str, str],
    context,
    context_lines: frozenset[str] = frozenset(),
    text: str = "",
) -> RequestLines:
    """writing_mode's (mode, line), plus the context lines this refiner reads from `context`:
    `screen_text` (the engine's screen text) and `textbox.before_text`."""
    mode, line = writing_mode(lines, table, context)
    context = context if isinstance(context, dict) else {}
    screen = context.get("screen_text") if "on_screen" in context_lines else None
    textbox = context.get("textbox") if "before_cursor" in context_lines else None
    before = textbox.get("before_text") if isinstance(textbox, dict) else None
    return RequestLines(
        mode,
        line,
        screen if isinstance(screen, str) else "",
        before if isinstance(before, str) else "",
        transcript_payload(text),
    )


def read_writing_modes(model_dir: str) -> tuple[dict[str, str], dict[str, str]]:
    """The refiner's mode lines and the app category -> mode table; ({}, {}) for a
    refiner trained without modes or an unreadable marker."""
    try:
        with open(os.path.join(model_dir, REFINER_MARKER_FILE)) as handle:
            marker = json.load(handle)
    except (OSError, ValueError):
        return {}, {}
    lines = marker.get("writing_modes") if isinstance(marker, dict) else None
    if not isinstance(lines, dict):
        return {}, {}
    lines = {k: v for k, v in lines.items() if isinstance(v, str) and v.strip()}
    table = dict(WRITING_MODE_BY_CATEGORY)
    override = marker.get("writing_modes_by_app_category")
    if isinstance(override, dict):
        table.update({k: v for k, v in override.items() if isinstance(v, str)})
    return lines, table


def writing_mode(
    lines: dict[str, str], table: dict[str, str], context
) -> tuple[str | None, str]:
    """(mode, line) for a request's `context`: the app category's mode, the
    "other" mode when the request names no app, no mode for a refiner without
    mode lines. A `writing_mode` the user picked (Settings > Advanced > Writing style)
    wins over the category when the refiner has that mode."""
    if not lines:
        return None, ""
    forced = context.get("writing_mode") if isinstance(context, dict) else None
    if isinstance(forced, str) and forced in lines:
        return forced, lines[forced]
    category = context.get("app_category") if isinstance(context, dict) else None
    mode = table.get(category or "other") or table.get("other")
    return (mode, lines[mode]) if mode in lines else (None, "")


def draft_request(context) -> dict | None:
    """Live text: a stream_commit whose context has `draft_id` (and the engine's `draft_seq`,
    the commit's place in the stream) wants the draft's text back, tagged with both. Absent,
    the reply carries no text and costs nothing extra."""
    if not isinstance(context, dict):
        return None
    wanted = context.get("draft_id")
    if not isinstance(wanted, str) or not wanted:
        return None
    tag = {"draftId": wanted}
    seq = context.get("draft_seq")
    if isinstance(seq, int) and not isinstance(seq, bool):
        tag["draftSeq"] = seq
    return tag


def draft_fields(
    wanted: dict | None,
    ids: list[int] | None,
    budget: int,
    decode,
    spoken: str,
    head: list[list[int]] = (),
    vocab: list[str] = (),
) -> dict:
    """Live-text keys for a stream_commit reply: the background draft cleaned and guarded
    exactly like a run's output (run_streamed), so the overlay and the paste share one path.
    `head`: outputs of a long dictation's frozen parts, which come before the draft.
    `vocab`: the request's dictionary terms (restore_terms).
    `draftComplete` is false when the draft stopped at the output budget instead of the end
    of its answer."""
    if wanted is None or ids is None:
        return {}
    text, _ = guard_output(spoken, decode_pieces(decode, [*head, ids]))
    text = restore_terms(spoken, text, list(vocab))
    return {**wanted, "draftText": text, "draftComplete": len(ids) < budget}


def decode_pieces(decode, pieces: list[list[int]]) -> str:
    """A streamed answer's parts (frozen heads, then the tail) as one text."""
    return " ".join(t for t in (clean_output(decode(p)) for p in pieces) if t)


def refiner_token_budget(input_tokens: int) -> int:
    return max(
        8, min(OUTPUT_TOKEN_CEILING, int(GUARD_TOK_MULT * input_tokens) + GUARD_TOK_ADD)
    )


def stopped_at_cap(
    generated: int, max_tokens: int, prompt_tokens: int = 0, context: int | None = None
) -> bool:
    """Generation ended at the output budget or the context instead of an end token. The
    engines drop the end token, so an answer that ended on one is shorter than either limit.
    A capped answer lost its tail, and the 0.4x length guard misses most such cuts (a 1,829
    word transcript came back as 1,451 words on 2026-11-08)."""
    if generated >= max_tokens:
        return True
    return context is not None and prompt_tokens + generated >= context


def split_point(words: list[str]) -> int:
    """Where to halve a part: the sentence end nearest the middle, else the middle."""
    mid = len(words) // 2
    ends = [i + 1 for i in range(len(words) - 1) if words[i][-1:] in ".?!"]
    return min(ends, key=lambda e: abs(e - mid)) if ends else mid


def guard_output(spoken: str, output: str) -> tuple[str, bool]:
    """The spoken text instead of a runaway or a collapsed output."""
    spoken_words = len(spoken.split())
    output_words = len(output.split())
    if spoken_words == 0:
        return output, False
    if output_words > GUARD_MAX_RATIO * spoken_words:
        return spoken, True
    if spoken_words > GUARD_MIN_WORDS and output_words < GUARD_MIN_RATIO * spoken_words:
        return spoken, True
    return output, False


def read_engine_config(model_dir: str) -> dict | None:
    path = os.path.join(model_dir, REFINER_ENGINE_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def engine_command(
    model_dir: str,
    config: dict,
    engine_binary: str | None = None,
    engine_shaders: str | None = None,
    draft_override: str | None = None,
) -> tuple[list[str], dict | None] | None:
    """The `pe serve` command and environment for this refiner, or None when no
    engine binary exists. A local directory that names its own binary keeps it
    (its shaders sit next to it); otherwise the app's bundled engine runs, with
    its shader directory passed as PE_DIR."""
    env = None
    if config.get("binary"):
        binary = os.path.join(model_dir, config["binary"])
    elif engine_binary:
        binary = engine_binary
        if engine_shaders:
            env = dict(os.environ, PE_DIR=engine_shaders)
    else:
        return None
    if not os.path.isfile(binary):
        return None
    command = [binary, os.path.join(model_dir, config["target"]), "serve"]
    if draft_override and not config.get("binary"):
        command += ["--draft", "dflash2n", draft_override]
    elif config.get("draft"):
        command += [
            "--draft",
            config.get("draft_kind", "dflash2n"),
            os.path.join(model_dir, config["draft"]),
        ]
    return command, env


def resolve_pinned_drafter(engine_shaders: str | None) -> str | None:
    """Resolve and sha256-verify the pinned LiquidAI LFM3-1.7B-DFlash2 Q4_0 drafter
    when running the bundled Phonon 1.8 engine (carrying dflash2_vocab_48k.bin).
    Returns None on opt-out (PHONON_LEGACY_DRAFTER=1) or any resolution failure so
    the caller falls back cleanly to the model directory's bundled drafter."""
    if os.environ.get("PHONON_LEGACY_DRAFTER") == "1":
        return None
    if not engine_shaders or not os.path.isfile(
        os.path.join(engine_shaders, DFLASH2_VOCAB_FILE)
    ):
        return None
    try:
        if __package__:
            from .model_pins import load_pins, verified_snapshot
        else:
            from model_pins import load_pins, verified_snapshot

        entry = load_pins().get(DFLASH2_DRAFTER_MODEL)
        if not entry:
            return None
        revision = entry["revision"]
        only = [DFLASH2_DRAFTER_FILE]

        def cached_or_download() -> str:
            cached = _cached_hf_snapshot(DFLASH2_DRAFTER_MODEL, revision, only)
            if cached is not None:
                return cached
            from huggingface_hub import snapshot_download

            try:
                cached = snapshot_download(
                    DFLASH2_DRAFTER_MODEL,
                    revision=revision,
                    local_files_only=True,
                    allow_patterns=only,
                )
                if snapshot_is_complete(cached, only=only):
                    return cached
            except Exception:  # noqa: BLE001, S110 - not cached yet
                pass
            return download_with_progress(
                DFLASH2_DRAFTER_MODEL, revision, allow_patterns=only
            )

        snap = verified_snapshot(
            DFLASH2_DRAFTER_MODEL,
            revision,
            cached_or_download,
            label="speculative drafter",
            refetch=lambda: download_with_progress(
                DFLASH2_DRAFTER_MODEL, revision, allow_patterns=only
            ),
            only=only,
        )
        path = os.path.join(snap, DFLASH2_DRAFTER_FILE)
        if os.path.isfile(path):
            print(
                f"drafter: {DFLASH2_DRAFTER_MODEL}@{revision[:7]}/{DFLASH2_DRAFTER_FILE}",
                file=sys.stderr,
            )
            return path
        return None
    except Exception as error:  # noqa: BLE001 - fall back to model_dir drafter
        print(
            f"pinned DFlash2 drafter unavailable, using model-dir drafter: {error}",
            file=sys.stderr,
        )
        return None


def engine_probe_passed(output: str) -> bool:
    spoken = re.findall(r"[a-z0-9]+", ENGINE_PROBE_TEXT)
    words = re.findall(r"[a-z0-9]+", output.lower())
    kept = sum(1 for word in spoken if word in words)
    return len(spoken) - 1 <= len(words) <= len(spoken) + 2 and 2 * kept >= len(spoken)


def _is_mlx_weight_file(name: str) -> bool:
    return name == "model.safetensors.index.json" or name.endswith(".safetensors")


def engine_only_files(
    model: str, revision: str, pins: dict | None = None
) -> list[str] | None:
    """Pinned files needed to run the native engine and its tokenizer, omitting MLX
    safetensors weights when the repository carries a native engine config. Returns
    None when the full snapshot must be fetched up front."""
    if __package__:
        from .model_pins import expected_files
    else:
        from model_pins import expected_files

    expected = expected_files(model, revision, pins)
    if REFINER_ENGINE_FILE not in expected:
        return None
    return [name for name in sorted(expected) if not _is_mlx_weight_file(name)]


def has_mlx_weights(model_dir: str) -> bool:
    """config.json plus every safetensors shard the index names (or one file)."""
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        return False
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            with open(index, encoding="utf-8") as handle:
                shards = set(json.load(handle).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False
        return bool(shards) and all(
            os.path.isfile(os.path.join(model_dir, shard)) for shard in shards
        )
    return any(
        name.endswith(".safetensors") and os.path.isfile(os.path.join(model_dir, name))
        for name in os.listdir(model_dir)
    )


def snapshot_is_complete(model_dir: str, only: list[str] | None = None) -> bool:
    """Every file this directory needs is on disk. An interrupted first download
    leaves a snapshot with some files missing; that one is downloaded again."""
    config = None
    try:
        config = read_engine_config(model_dir)
    except (OSError, ValueError):
        return False
    if config is not None:
        for key in ("target", "draft"):
            if config.get(key) and not os.path.isfile(
                os.path.join(model_dir, config[key])
            ):
                return False
    if only is not None:
        return all(os.path.isfile(os.path.join(model_dir, name)) for name in only)
    return has_mlx_weights(model_dir)


def _directory_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _gigabytes(size: int) -> str:
    return f"{size / 1e9:.1f} GB"


def _cached_hf_snapshot(
    model: str, revision: str, only: list[str] | None
) -> str | None:
    """Locate an already-cached HF snapshot on disk without importing huggingface_hub."""
    if "huggingface_hub" in sys.modules:
        return None
    hub = os.environ.get("HF_HUB_CACHE")
    if not hub:
        hf_home = os.environ.get("HF_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface"
        )
        hub = os.path.join(hf_home, "hub")
    snap = os.path.join(
        hub, "models--" + model.replace("/", "--"), "snapshots", revision
    )
    if os.path.isdir(snap) and snapshot_is_complete(snap, only=only):
        return snap
    return None


def resolve_model_dir(
    model: str, revision: str, *, engine_only: bool = False
) -> str:
    """A local directory as it is; otherwise the pinned snapshot (model_pins.json),
    from the cache when it is complete (no network at all), else downloaded with
    progress, and sha256-checked before it is used.

    With `engine_only`, repositories carrying `phonon_engine.json` fetch only the
    native engine and tokenizer files (omitting MLX safetensors weights) so first
    launch skips ~1.13 GB; a failing engine calls this again with `engine_only=False`
    to fetch and hash-check the MLX weights lazily."""
    if os.path.isdir(model):
        return model
    if __package__:
        from .model_pins import verified_snapshot
    else:
        from model_pins import verified_snapshot

    only = engine_only_files(model, revision) if engine_only else None
    local_kwargs = {"allow_patterns": only} if only is not None else {}

    def cached_or_download() -> str:
        cached = _cached_hf_snapshot(model, revision, only)
        if cached is not None:
            return cached
        from huggingface_hub import snapshot_download

        try:
            cached = snapshot_download(
                model, revision=revision, local_files_only=True, **local_kwargs
            )
            if snapshot_is_complete(cached, only=only):
                return cached
        except Exception:  # noqa: BLE001, S110 - not cached yet
            pass
        return download_with_progress(model, revision, allow_patterns=only)

    return verified_snapshot(
        model,
        revision,
        cached_or_download,
        label="correction model",
        refetch=lambda: download_with_progress(model, revision, allow_patterns=only),
        only=only,
    )


def download_with_progress(
    model: str, revision: str, allow_patterns: list[str] | None = None
) -> str:
    """snapshot_download, reporting bytes on disk once a second. Progress is the
    growth of the repository's blob directory in the Hugging Face cache, so it
    counts only bytes that actually arrived."""
    import threading

    from huggingface_hub import HfApi, constants, snapshot_download

    # Xet assembles each file outside the blob directory and moves it in at
    # the end, so byte progress would stall on the first large file; plain
    # HTTPS writes the blob as bytes arrive (and was faster in a 135 MB test).
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    constants.HF_HUB_DISABLE_XET = True
    snap_dir = os.path.join(
        constants.HF_HUB_CACHE,
        "models--" + model.replace("/", "--"),
        "snapshots",
        revision,
    )
    allowed = set(allow_patterns) if allow_patterns is not None else None
    total = 0
    try:
        info = HfApi().model_info(model, revision=revision, files_metadata=True)
        total = sum(
            sibling.size or 0
            for sibling in info.siblings or []
            if (allowed is None or sibling.rfilename in allowed)
            and not os.path.isfile(os.path.join(snap_dir, sibling.rfilename))
        )
    except Exception:  # noqa: BLE001, S110 - progress without a total is still progress
        pass
    blobs = os.path.join(
        constants.HF_HUB_CACHE, "models--" + model.replace("/", "--"), "blobs"
    )
    start = _directory_bytes(blobs)
    stop = threading.Event()

    def report() -> None:
        while not stop.wait(1.0):
            done = max(0, _directory_bytes(blobs) - start)
            status = {"state": "loading"}
            if total:
                status["message"] = (
                    f"Downloading the correction model (first launch only): "
                    f"{_gigabytes(min(done, total))} of {_gigabytes(total)}"
                )
                status["progress"] = min(1.0, done / total)
            else:
                status["message"] = (
                    f"Downloading the correction model (first launch only): "
                    f"{_gigabytes(done)}"
                )
            emit({"ok": True, "status": status})

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        kwargs = (
            {"allow_patterns": allow_patterns} if allow_patterns is not None else {}
        )
        return snapshot_download(model, revision=revision, **kwargs)
    finally:
        stop.set()
        reporter.join(timeout=2)


def think_prefill_for(tokenizer) -> str:
    # The prefill closes Gemma 4's thought channel. Any model whose chat
    # template has no channel mechanism would receive it as literal prompt
    # text, so only prefill when the template actually speaks that protocol.
    template = getattr(tokenizer, "chat_template", None) or ""
    return NO_THINK_PREFILL if "channel" in template else ""


def render_chat(tokenizer, system: str, user: str) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    kwargs = {}
    # Qwen3-style templates open a thinking block unless told not to; a
    # formatter wants the answer straight away.
    if "enable_thinking" in (getattr(tokenizer, "chat_template", None) or ""):
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, **kwargs
    )


PE_EAGER_METAL_LIBS = (
    "fa_aux,fa_f16,fa_vec_f16,mul_mv,mul_mv_mma,mul_mm,"
    "softmax,norm,unary,binbcast,reduce,rope,ssm,misc"
)


def _special_token_str(value) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


_PINNED_REFINER_CHAT_TEMPLATE_SHA256 = (
    "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
)


def _render_pinned_chatml(
    messages,
    *,
    bos_token: str,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str | None:
    """Pure-Python render for the pinned refiner chat_template.jinja (no jinja2 import)."""
    if not isinstance(messages, list):
        return None
    parts = [bos_token]
    idx = 0
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        content = messages[0].get("content")
        if content is not None and not isinstance(content, str):
            return None
        if content:
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        idx = 1
    for msg in messages[idx:]:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            return None
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            return None
        parts.append(f"<|im_start|>user\n{content or ''}<|im_end|>\n")
    if add_generation_prompt:
        think = "<think>" if enable_thinking else "<think></think>"
        parts.append(f"<|im_start|>assistant\n{think}")
    return "".join(parts)


def _compile_jinja_template(template: str):
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _GenerationTagExtension(Extension):
        # HF chat templates wrap assistant turns in {% generation %}...{% endgeneration %}.
        tags = frozenset({"generation"})

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", _GenerationTagExtension],
    )
    env.filters["tojson"] = (
        lambda v, ensure_ascii=False, indent=None, separators=None, sort_keys=False: (
            json.dumps(
                v,
                ensure_ascii=ensure_ascii,
                indent=indent,
                separators=separators,
                sort_keys=sort_keys,
            )
        )
    )

    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    return env.from_string(template)


class _EngineTokenizer:
    """Lightweight tokenizer backed by `pe` (`tokenize`/`detok` RPCs) + chat template.

    Avoids importing `mlx`, `mlx_lm`, `transformers`, `tokenizers`, and `numpy`, and avoids
    loading a duplicate 17+ MB `tokenizer.json` on the native `pe` path (~150-250 MiB saved).
    """

    def __init__(
        self,
        model_dir: str,
        engine: RefinerEngine,
        *,
        timeout: float | None = None,
    ):
        if not callable(getattr(engine, "call", None)):
            raise TypeError("engine does not support RPC tokenization")
        tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        if not os.path.isfile(tok_cfg_path):
            raise FileNotFoundError(tok_cfg_path)
        with open(tok_cfg_path, encoding="utf-8") as handle:
            tok_cfg = json.load(handle)
        template = None
        template_bytes = b""
        jinja_path = os.path.join(model_dir, "chat_template.jinja")
        if os.path.isfile(jinja_path):
            with open(jinja_path, "rb") as handle:
                template_bytes = handle.read()
            template = template_bytes.decode("utf-8")
        elif isinstance(tok_cfg.get("chat_template"), str):
            template = tok_cfg["chat_template"]
            template_bytes = template.encode("utf-8")
        if not template:
            raise ValueError("missing chat_template")
        self._pinned_chatml = (
            hashlib.sha256(template_bytes).hexdigest()
            == _PINNED_REFINER_CHAT_TEMPLATE_SHA256
        )
        self._template = None if self._pinned_chatml else _compile_jinja_template(template)
        self.chat_template = template
        self.bos_token = _special_token_str(tok_cfg.get("bos_token"))
        self.eos_token = _special_token_str(tok_cfg.get("eos_token"))
        self._engine = engine
        eos_ids: set[int] = set()
        for filename in ("generation_config.json", "config.json"):
            cfg_path = os.path.join(model_dir, filename)
            if os.path.isfile(cfg_path):
                try:
                    with open(cfg_path, encoding="utf-8") as handle:
                        raw_eos = json.load(handle).get("eos_token_id")
                    if isinstance(raw_eos, int):
                        eos_ids.add(raw_eos)
                    elif isinstance(raw_eos, list):
                        eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))
                except (OSError, ValueError):
                    pass
        if getattr(engine, "eos_id", None) is not None:
            eos_ids.add(int(engine.eos_id))
        if not eos_ids and self.eos_token:
            probe_eos = engine.call(
                {"op": "tokenize", "text": self.eos_token, "add_special": 0},
                timeout=timeout,
            )
            if probe_eos.get("ok") and probe_eos.get("ids"):
                eos_ids.add(int(probe_eos["ids"][-1]))
        if not eos_ids:
            raise ValueError("could not determine eos_token_id")
        self.eos_token_ids = eos_ids
        self.eos_token_id = min(eos_ids)
        self._bos_id = getattr(engine, "bos_id", None)
        probe = engine.call(
            {"op": "tokenize", "text": "hello", "add_special": 0},
            timeout=timeout,
        )
        if not probe.get("ok") or not isinstance(probe.get("ids"), list):
            raise RuntimeError(f"engine tokenize failed: {probe}")
        self._strip_bos = (
            self._bos_id is not None
            and bool(probe["ids"])
            and probe["ids"][0] == self._bos_id
        )
        # Verify template rendering works before committing to the lightweight path.
        self.apply_chat_template(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            add_generation_prompt=True,
            tokenize=False,
        )

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        **kwargs,
    ):
        rendered = None
        if self._pinned_chatml and not (set(kwargs) - {"enable_thinking", "preserve_thinking"}):
            rendered = _render_pinned_chatml(
                messages,
                bos_token=self.bos_token or "",
                add_generation_prompt=add_generation_prompt,
                enable_thinking=bool(kwargs.get("enable_thinking", True)),
            )
        if rendered is None:
            if self._template is None:
                self._template = _compile_jinja_template(self.chat_template)
            rendered = self._template.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                bos_token=self.bos_token or "",
                eos_token=self.eos_token or "",
                **kwargs,
            )
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        *,
        timeout: float | None = None,
    ) -> list[int]:
        if not text:
            return []
        effective_timeout = ENGINE_PROBE_TIMEOUT_S if timeout is None else timeout
        res = self._engine.call(
            {
                "op": "tokenize",
                "text": text,
                "add_special": 1 if add_special_tokens else 0,
            },
            timeout=effective_timeout,
        )
        if not res.get("ok"):
            raise RuntimeError(f"engine tokenize failed: {res}")
        ids = [int(i) for i in res.get("ids", [])]
        if not add_special_tokens and self._strip_bos and ids and ids[0] == self._bos_id:
            return ids[1:]
        return ids

    def decode(self, ids, *, timeout: float | None = None) -> str:
        id_list = [int(i) for i in ids]
        if not id_list:
            return ""
        effective_timeout = ENGINE_PROBE_TIMEOUT_S if timeout is None else timeout
        res = self._engine.call(
            {"op": "detok", "ids": id_list}, timeout=effective_timeout
        )
        if not res.get("ok"):
            raise RuntimeError(f"engine detok failed: {res}")
        return str(res.get("text", ""))


class RefinerEngine:
    """The native refiner engine as a child process: one JSON line per request
    on its stdin, one reply line on its stdout. It exits when stdin closes, so
    it never outlives this sidecar."""

    def __init__(
        self,
        model_dir: str,
        config: dict,
        command: list[str] | None = None,
        env: dict | None = None,
        ready_timeout: float | None = None,
    ):
        if ready_timeout is None:
            ready_timeout = ENGINE_READY_TIMEOUT_S
        if command is None:
            spec = engine_command(model_dir, config)
            if spec is None:
                raise RuntimeError("no refiner engine binary")
            command, env = spec
        proc_env = dict(os.environ if env is None else env)
        proc_env.setdefault("GGML_METAL_EAGER_LIBS", PE_EAGER_METAL_LIBS)
        proc_env.setdefault("GGML_METAL_RESIDENCY_KEEP_ALIVE_S", "10")
        self._command = list(command)
        self._env = proc_env
        self._ready_timeout = ready_timeout
        self._prefix_text: str | None = None
        self._supports_trim = True
        self._default_timeout: float | None = None
        self._start()

    def set_default_timeout(self, timeout: float | None) -> None:
        self._default_timeout = timeout

    def _start(self) -> None:
        import subprocess

        self.process = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self._env,
        )
        ready = self._reply(self._ready_timeout)
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(f"refiner engine did not start: {ready}")
        self.init_seconds = float(ready.get("init_s", 0.0))
        self.bos_id = ready.get("bos_id")
        self.eos_id = ready.get("eos_id")

    def restart(self) -> int | None:
        """Restart the engine child process and restore any cached prompt prefix."""
        self.close()
        self._start()
        self._supports_trim = True
        if self._prefix_text is not None:
            return self.set_prefix(
                self._prefix_text,
                timeout=self._ready_timeout,
                _allow_restart=False,
            )
        return None

    def close(self) -> None:
        try:
            self.process.kill()
            self.process.wait(timeout=5)
        except Exception:  # noqa: BLE001, S110 - already gone
            pass

    def _reply(self, timeout: float | None = None) -> dict:
        """The next reply line; with `timeout`, an engine silent for that long
        is killed and this raises (the caller falls back to MLX)."""
        if timeout is None:
            line = self.process.stdout.readline()
        else:
            import threading

            lines: list[str] = []
            reader = threading.Thread(
                target=lambda: lines.append(self.process.stdout.readline()),
                daemon=True,
            )
            reader.start()
            reader.join(timeout)
            if reader.is_alive():
                # killing the engine closes its stdout, which ends the reader
                self.close()
                reader.join(5)
                raise RuntimeError(
                    f"refiner engine did not answer within {timeout:g} s"
                )
            line = lines[0] if lines else ""
        if not line:
            raise RuntimeError(f"refiner engine exited (code {self.process.poll()})")
        return json.loads(line)

    def call(
        self,
        request: dict,
        timeout: float | None = None,
        *,
        _allow_restart: bool = True,
    ) -> dict:
        if _allow_restart and self.process.poll() is not None:
            self.restart()
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except OSError:
            if not _allow_restart:
                raise
            self.restart()
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        effective_timeout = self._default_timeout if timeout is None else timeout
        return self._reply(effective_timeout)

    def set_prefix(
        self,
        text: str,
        timeout: float | None = None,
        *,
        _allow_restart: bool = True,
    ) -> int:
        self._prefix_text = text
        return int(
            self.call(
                {"prefix": text},
                timeout=timeout,
                _allow_restart=_allow_restart,
            )["prefix_tokens"]
        )

    def generate(
        self, prompt: str, max_tokens: int, timeout: float | None = None
    ) -> dict:
        return self.call({"max_tokens": max_tokens, "prompt": prompt}, timeout)

    def prewarm(self, timeout: float = 5.0) -> bool:
        """Un-trim / touch native Metal buffers on key-down while the speaker talks."""
        if self.process.poll() is not None:
            self.restart()
        try:
            res = self.call({"op": "prewarm"}, timeout=timeout)
        except Exception:  # noqa: BLE001
            return False
        return bool(res.get("ok"))

    def trim(self, timeout: float = 2.0) -> bool:
        """Ask `pe` to release/mark volatile idle Metal buffers without unloading weights.

        If `pe` times out or exits during trim, restart it and restore the cached prefix
        so subsequent corrections and `_EngineTokenizer` calls stay functional.
        """
        if not self._supports_trim:
            return False
        if self.process.poll() is not None:
            print(
                "refiner engine exited before trim; restarting engine",
                file=sys.stderr,
                flush=True,
            )
            self.restart()
            return False
        try:
            res = self.call({"op": "trim"}, timeout=timeout)
        except Exception as err:  # noqa: BLE001
            print(
                f"refiner engine trim failed ({err}); restarting engine",
                file=sys.stderr,
                flush=True,
            )
            self.restart()
            return False
        if not res.get("ok"):
            self._supports_trim = False
            return False
        return True


def _trim_idle_state(
    engine,
    stream,
    stream_prefix: list[int],
    mx,
    *,
    trim_timeout: float = 2.0,
) -> None:
    """Release idle state in the refiner stream and backend under bounded timeouts.

    For the native engine, invalidate the Python session handle locally before calling
    the timed `trim` RPC (which closes any open session in `pe` itself) so an
    unresponsive `pe` cannot hang indefinitely in an untimed `op == "close"`.
    """
    open_sid = 0
    if stream is not None:
        stream.reset()
        if engine is not None:
            open_sid = int(getattr(stream.e, "session", 0) or 0)
            if hasattr(stream.e, "invalidate"):
                stream.e.invalidate()
        else:
            stream.e.rollback(len(stream_prefix))
            if hasattr(stream.e, "trim_idle"):
                stream.e.trim_idle()
    if engine is not None:
        proc_before = getattr(engine, "process", None)
        trimmed = False
        try:
            if hasattr(engine, "trim"):
                trimmed = bool(engine.trim(timeout=trim_timeout))
            if (
                open_sid
                and not trimmed
                and getattr(engine, "process", None) is proc_before
                and hasattr(engine, "call")
            ):
                try:
                    engine.call(
                        {"op": "close", "session": open_sid}, timeout=trim_timeout
                    )
                except Exception as err:  # noqa: BLE001
                    print(
                        f"refiner engine close failed ({err}); restarting engine",
                        file=sys.stderr,
                        flush=True,
                    )
                    if hasattr(engine, "restart"):
                        engine.restart()
        except Exception as err:  # noqa: BLE001
            # Never let an idle-trim restart failure kill the serve loop; the next
            # request will retry `restart()` via `RefinerEngine.call()`.
            print(
                f"refiner engine idle recovery failed ({err}); will retry on next request",
                file=sys.stderr,
                flush=True,
            )
        if stream is not None and hasattr(stream.e, "invalidate"):
            stream.e.invalidate()
    elif mx is not None and callable(getattr(mx, "clear_cache", None)):
        try:
            mx.clear_cache()
        except Exception:  # noqa: BLE001, S110 - best-effort cache trim
            pass
    gc.collect()


def register_vendored_models() -> None:
    """Make mlx-lm load architectures newer than the pinned release (models/)."""
    import importlib
    import importlib.util

    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    if not os.path.isdir(here):
        return
    # These files live inside the signed app bundle; a __pycache__ written next
    # to them breaks the bundle's code signature.
    sys.dont_write_bytecode = True
    for file in sorted(os.listdir(here)):
        if not file.endswith(".py"):
            continue
        name = f"mlx_lm.models.{file[:-3]}"
        try:
            importlib.import_module(name)
            continue
        except ModuleNotFoundError:
            pass
        spec = importlib.util.spec_from_file_location(name, os.path.join(here, file))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)


def read_profile_file(profile_dir: str | None, name: str) -> str | None:
    """The file's text, or None when the profile directory or file is absent."""
    if not profile_dir:
        return None
    path = os.path.join(profile_dir, name)
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except FileNotFoundError:
        return None
    except OSError as error:
        print(f"profile: {path} unreadable: {error}", file=sys.stderr)
        return None


def _cut_lines(lines: list[str], keep: int) -> list[str]:
    kept = lines[:keep]
    # A cut can strand a "## kind" heading or blank lines at the end.
    while kept and (not kept[-1].strip() or kept[-1].startswith("#")):
        kept.pop()
    return kept


def build_profile_block(
    user_md: str | None,
    vocab_md: str | None,
    budget: int,
    count_tokens,
) -> tuple[str, dict]:
    """Render the profile block for the system prompt, bounded to `budget` tokens.

    `count_tokens(text)` is the model tokenizer. user.md is kept whole when it
    fits; vocab.md is cut by whole lines, earlier lines first, until the pair
    fits. Returns the block (empty when there is no profile) and a report.
    """
    report = {
        "userTokens": 0,
        "vocabTokens": 0,
        "vocabLinesKept": 0,
        "vocabLinesTotal": 0,
        "blockTokens": 0,
        "budget": budget,
    }
    if user_md is None and vocab_md is None:
        return "", report
    user_lines = (user_md or "").strip().splitlines()
    vocab_lines = (vocab_md or "").strip().splitlines()
    report["vocabLinesTotal"] = len(vocab_lines)
    if user_md is not None:
        report["userTokens"] = count_tokens((user_md or "").strip())
    if vocab_md is not None:
        report["vocabTokens"] = count_tokens((vocab_md or "").strip())

    def render(user_keep: int, vocab_keep: int) -> str:
        parts = [PROFILE_LEAD_IN]
        if user_md is not None:
            body = "\n".join(_cut_lines(user_lines, user_keep)).strip()
            parts.append(f"<speaker_profile>\n{body}\n</speaker_profile>")
        if vocab_md is not None:
            body = "\n".join(_cut_lines(vocab_lines, vocab_keep)).strip()
            parts.append(f"<speaker_vocabulary>\n{body}\n</speaker_vocabulary>")
        return "\n".join(parts)

    def fits(user_keep: int, vocab_keep: int) -> bool:
        return count_tokens(render(user_keep, vocab_keep)) <= budget

    def largest(low: int, high: int, ok) -> int:
        # Largest n in [low, high] with ok(n); ok is monotone in n.
        while low < high:
            mid = (low + high + 1) // 2
            if ok(mid):
                low = mid
            else:
                high = mid - 1
        return low

    user_keep = len(user_lines)
    if not fits(user_keep, 0):
        user_keep = largest(0, len(user_lines), lambda n: fits(n, 0))
    vocab_keep = largest(0, len(vocab_lines), lambda n: fits(user_keep, n))
    block = render(user_keep, vocab_keep)
    report["userLinesKept"] = len(_cut_lines(user_lines, user_keep))
    report["userLinesTotal"] = len(user_lines)
    report["vocabLinesKept"] = len(_cut_lines(vocab_lines, vocab_keep))
    report["blockTokens"] = count_tokens(block)
    return block, report


def describe_profile(report: dict) -> str:
    text = (
        f"profile {report['blockTokens']} tokens "
        f"(user.md {report['userTokens']}, vocab.md {report['vocabTokens']}; "
        f"budget {report['budget']})"
    )
    if report["vocabLinesKept"] < report["vocabLinesTotal"]:
        text += (
            f"; vocab.md cut to {report['vocabLinesKept']}/"
            f"{report['vocabLinesTotal']} lines"
        )
    if report.get("userLinesKept", 0) < report.get("userLinesTotal", 0):
        text += (
            f"; user.md cut to {report['userLinesKept']}/"
            f"{report['userLinesTotal']} lines"
        )
    return text


def split_rendered_prompt(render, system_prompt: str) -> tuple[str, str]:
    """Prefix before the user message and suffix after it, from the template.

    `render(messages)` applies the chat template with the generation prompt.
    """
    rendered = render(system_prompt, PROMPT_SPLIT_SENTINEL)
    if rendered.count(PROMPT_SPLIT_SENTINEL) != 1:
        raise ValueError("chat template did not place the user message once")
    prefix, suffix = rendered.split(PROMPT_SPLIT_SENTINEL)
    return prefix, suffix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--system-prompt-file")
    # Directory holding user.md and vocab.md; absent files are simply skipped.
    parser.add_argument("--profile-dir")
    parser.add_argument(
        "--profile-token-budget", type=int, default=PROFILE_TOKEN_BUDGET
    )
    # Developer switch: prefill the whole prompt on every request, as before
    # the prefix cache. Output is identical; only latency differs.
    parser.add_argument("--no-prefix-cache", action="store_true")
    # Developer comparisons: send only the text inside <transcript> to a model
    # trained on bare transcripts. Shipped builds never pass this.
    parser.add_argument("--transcript-only", action="store_true")
    # The native refiner engine bundled with the app and its shader directory.
    # Used for a refiner whose phonon_engine.json names no binary of its own.
    parser.add_argument("--engine-binary")
    parser.add_argument("--engine-shaders")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    isolate_protocol()

    # Status messages are shown as they are in the startup window; the ready
    # message carries the developer detail (model, engine, prefix cache).
    emit(
        {
            "ok": True,
            "status": {"state": "loading", "message": "Loading the correction model"},
        }
    )
    mx = None
    load = None
    stream_generate = None
    make_prompt_cache = None
    make_sampler = None

    def init_mlx_runtime() -> bool:
        """Import MLX/mlx-lm and apply the cache limit only when the MLX fallback is needed."""
        nonlocal mx, load, stream_generate, make_prompt_cache, make_sampler
        if mx is not None:
            return True
        try:
            import huggingface_hub  # noqa: F401 - fail here, not mid-download
            import mlx.core as _mx
            from mlx_lm import load as _load
            from mlx_lm.generate import stream_generate as _stream_generate
            from mlx_lm.models.cache import make_prompt_cache as _make_prompt_cache
            from mlx_lm.sample_utils import make_sampler as _make_sampler

            register_vendored_models()
        except Exception as error:  # noqa: BLE001 - report to the engine, never crash silently
            emit({"ok": False, "error": f"correction runtime import failed: {error}"})
            return False
        mx = _mx
        load = _load
        stream_generate = _stream_generate
        make_prompt_cache = _make_prompt_cache
        make_sampler = _make_sampler
        # Issue #27 (fix from outside PR #33): MLX keeps freed GPU buffers in a cache
        # it only reuses for a request of nearly the same size, and its default limit
        # is effectively unbounded, so dictations of varying length grew this process
        # by about 1 GB each. The limit caps idle buffers only, not what a request
        # needs; asr_server.py sets the same one.
        mx.set_cache_limit(POLISH_MLX_CACHE_LIMIT)
        return True

    print(f"model: {args.model}@{args.revision[:7]}", file=sys.stderr)
    try:
        # A local directory (developer model comparisons, the user's own
        # refiner) is used as it is.
        local_dir = resolve_model_dir(
            args.model, args.revision, engine_only=bool(args.engine_binary)
        )
    except Exception as error:  # noqa: BLE001
        emit({"ok": False, "error": f"correction model download failed: {error}"})
        return
    if not os.path.isdir(args.model):
        # The pinned version is on disk: note it as Phonon's, and drop older versions of this
        # model that Phonon fetched (cache_gc's manifest) from the cache.
        try:
            from cache_gc import prune_in_background
        except ImportError:
            from sidecar.cache_gc import prune_in_background
        prune_in_background(args.model, args.revision, "correction model")
    refiner = os.path.isfile(os.path.join(local_dir, REFINER_MARKER_FILE))
    mode_lines, mode_table = read_writing_modes(local_dir) if refiner else ({}, {})
    context_lines = read_context_lines(local_dir) if refiner else frozenset()
    english_lexicon = load_english_words() if refiner else None
    engine_config = read_engine_config(local_dir) if refiner else None
    draft_override = None
    if (
        engine_config is not None
        and not engine_config.get("binary")
        and args.engine_binary
        and engine_config.get("draft_kind", "dflash2n") == "dflash2n"
    ):
        draft_override = resolve_pinned_drafter(args.engine_shaders)
    engine_spec = (
        engine_command(
            local_dir,
            engine_config,
            args.engine_binary,
            args.engine_shaders,
            draft_override=draft_override,
        )
        if engine_config is not None
        else None
    )

    started = time.perf_counter()
    engine = None
    engine_fallback = None
    model = None
    tokenizer = None
    if engine_spec is not None:
        emit(
            {
                "ok": True,
                "status": {
                    "state": "loading",
                    "message": "Starting the correction engine",
                },
            }
        )
        try:
            engine = RefinerEngine(local_dir, engine_config, *engine_spec)
            if hasattr(engine, "set_default_timeout"):
                engine.set_default_timeout(ENGINE_PROBE_TIMEOUT_S)
            try:
                tokenizer = _EngineTokenizer(
                    local_dir, engine, timeout=ENGINE_PROBE_TIMEOUT_S
                )
            except Exception as tok_err:
                proc = getattr(engine, "process", None)
                if proc is not None and proc.poll() is not None:
                    raise
                print(
                    f"engine tokenizer fallback ({tok_err}); loading HF tokenizer",
                    file=sys.stderr,
                )
                from mlx_lm.utils import load_tokenizer

                tokenizer = load_tokenizer(local_dir)
            # One literal request before anything else: a Mac whose GPU the
            # engine has never been tuned on must produce real text here, or
            # the MLX weights in the same directory take over.
            probe_prompt = render_chat(
                tokenizer, REFINER_SYSTEM_PROMPT, ENGINE_PROBE_TEXT
            ) + think_prefill_for(tokenizer)
            probe_tokens = (
                tokenizer.encode(
                    ENGINE_PROBE_TEXT,
                    add_special_tokens=False,
                    timeout=ENGINE_PROBE_TIMEOUT_S,
                )
                if isinstance(tokenizer, _EngineTokenizer)
                else tokenizer.encode(ENGINE_PROBE_TEXT, add_special_tokens=False)
            )
            probe = engine.generate(
                probe_prompt,
                refiner_token_budget(len(probe_tokens)),
                timeout=ENGINE_PROBE_TIMEOUT_S,
            )
            if not probe.get("ok") or not engine_probe_passed(probe.get("text", "")):
                raise RuntimeError(f"probe request failed: {probe}")
        except Exception as error:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            if engine is not None:
                engine.close()
                engine = None
            tokenizer = None
            if not has_mlx_weights(local_dir) and os.path.isdir(args.model):
                emit({"ok": False, "error": f"refiner engine start failed: {error}"})
                return
            engine_fallback = str(error)
    if engine_config is not None and engine_spec is None and engine_fallback is None:
        engine_fallback = "no engine binary"
    if engine is None:
        if not init_mlx_runtime():
            return
        if not has_mlx_weights(local_dir) and not os.path.isdir(args.model):
            emit(
                {
                    "ok": True,
                    "status": {
                        "state": "loading",
                        "message": (
                            "The native engine is unavailable on this Mac; "
                            "downloading the MLX correction model"
                        ),
                    },
                }
            )
            try:
                local_dir = resolve_model_dir(
                    args.model, args.revision, engine_only=False
                )
            except Exception as download_error:  # noqa: BLE001
                reason = (
                    f"refiner engine start failed ({engine_fallback}); "
                    if engine_fallback
                    else ""
                )
                emit(
                    {
                        "ok": False,
                        "error": f"{reason}MLX fallback download failed: {download_error}",
                    }
                )
                return
        if engine_fallback is not None:
            emit(
                {
                    "ok": True,
                    "status": {
                        "state": "loading",
                        "message": (
                            "The native engine is unavailable on this Mac; "
                            "loading the MLX correction model"
                        ),
                    },
                }
            )
        emit(
            {
                "ok": True,
                "status": {
                    "state": "loading",
                    "message": "Loading the correction model weights",
                },
            }
        )
        try:
            model, tokenizer = load(local_dir)
        except Exception as error:  # noqa: BLE001
            emit({"ok": False, "error": f"correction model load failed: {error}"})
            traceback.print_exc(file=sys.stderr)
            return
    load_seconds = time.perf_counter() - started

    system_prompt = ""
    if args.system_prompt_file and not refiner:
        try:
            with open(args.system_prompt_file, encoding="utf-8") as handle:
                system_prompt = handle.read().strip()
        except OSError as error:
            emit({"ok": False, "error": f"system prompt unreadable: {error}"})
            return

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    # Read once at startup: a profile edit takes effect on the next engine
    # start, and the rendered prefix stays byte-identical for this process.
    # A refiner was trained without the profile block; its per-request
    # vocabulary line carries the dictionary instead.
    profile_dir = None if refiner else args.profile_dir
    profile_block, profile_report = build_profile_block(
        read_profile_file(profile_dir, PROFILE_USER_FILE),
        read_profile_file(profile_dir, PROFILE_VOCAB_FILE),
        args.profile_token_budget,
        count_tokens,
    )
    if profile_block:
        system_prompt = (
            f"{system_prompt}\n\n{profile_block}" if system_prompt else profile_block
        )
        print(f"profile: {describe_profile(profile_report)}", file=sys.stderr)

    sampler = make_sampler(temp=0.0) if engine is None else None

    think_prefill = think_prefill_for(tokenizer)

    # mlx-lm's TokenizerWrapper.detokenizer is a property that builds a brand new
    # streaming detokenizer on every access, and building one walks this model's
    # 262144-entry vocabulary in Python. stream_generate reads it once per call,
    # so a resident sidecar was paying ~134 ms of table building on every
    # utterance, which was most of the correction stage's time to first token.
    # A detokenizer's reset() clears the whole of its mutable state (offset,
    # pending bytes, text, tokens) and the id-to-piece table it rebuilds is
    # immutable, so handing back one reset instance is indistinguishable from
    # handing back a fresh one.
    if engine is None:
        shared_detokenizer = tokenizer.detokenizer

        def detokenizer_property(_wrapper):
            shared_detokenizer.reset()
            return shared_detokenizer

        type(tokenizer).detokenizer = property(detokenizer_property)

    def render(system: str, user: str) -> str:
        return render_chat(tokenizer, system, user)

    # The prompt is prefix + user text + suffix. The prefix (system turn with
    # the polish instructions and the profile) is identical on every request.
    # A refiner's system turn ends in the per-request vocabulary line, so only
    # the template up to the end of its fixed instructions is shared.
    if refiner:
        prompt_prefix = split_rendered_prompt(
            lambda system, _user: render(system, "-"),
            REFINER_SYSTEM_PROMPT + PROMPT_SPLIT_SENTINEL,
        )[0]
    else:
        prompt_prefix, prompt_suffix = split_rendered_prompt(render, system_prompt)

    def build_prompt(text: str, lines: tuple = (None, "")) -> str:
        if refiner:
            spoken = transcript_payload(text)
            lines = RequestLines(*lines).for_part(spoken)
            system = refiner_system_prompt(
                refiner_vocabulary(text),
                lines.line,
                lines.screen,
                lines.before,
                lines.alternatives,
            )
            return render(system, user_turn(spoken, lines.before)) + think_prefill
        if args.transcript_only:
            text = transcript_payload(text)
        return prompt_prefix + text + prompt_suffix + think_prefill

    def encode_prompt(prompt: str) -> list[int]:
        # Same rule stream_generate applies to a string prompt: the rendered
        # template already starts with the BOS text, so no second one.
        add_special = tokenizer.bos_token is None or not prompt.startswith(
            tokenizer.bos_token
        )
        return tokenizer.encode(prompt, add_special_tokens=add_special)

    # Prefix cache. The KV state of the prefix is computed once here; every
    # request deep-copies it (arrays copy in well under a millisecond) and
    # prefills only its own tokens. Gemma 4's sliding-window layers cannot be
    # trimmed back once they have rotated, which the profile makes certain, so
    # a copied snapshot is used instead of mlx-lm's trim path. The last prefix
    # token is left out of the snapshot: the tokenizer may merge it with the
    # first user token, and the request's own tokens are always compared
    # against the snapshot before it is used.
    prefix_tokens: list[int] = []
    prefix_cache = None
    engine_prefix_tokens = 0
    if engine is not None:
        # The engine keeps its own prefix state (llama.cpp KV + conv, drafter
        # rows) and checks each request's tokens against it the same way.
        if not args.no_prefix_cache:
            try:
                try:
                    engine_prefix_tokens = engine.set_prefix(
                        prompt_prefix, timeout=ENGINE_PROBE_TIMEOUT_S
                    )
                except TypeError:
                    engine_prefix_tokens = engine.set_prefix(prompt_prefix)
            except Exception as error:  # noqa: BLE001
                engine.close()
                emit({"ok": False, "error": f"refiner engine init failed: {error}"})
                return
            print(
                f"prefix cache: {engine_prefix_tokens} tokens (engine)", file=sys.stderr
            )
    elif not args.no_prefix_cache:
        prefix_tokens = encode_prompt(prompt_prefix)[:-1]
        if prefix_tokens:
            prefix_cache = make_prompt_cache(model)
            model(mx.array(prefix_tokens)[None], cache=prefix_cache)
            mx.eval([layer.state for layer in prefix_cache])
            print(f"prefix cache: {len(prefix_tokens)} tokens", file=sys.stderr)

    def output_budget(text: str) -> int:
        spoken = transcript_payload(text)
        spoken_tokens = len(tokenizer.encode(spoken)) if spoken else 0
        if refiner:
            return refiner_token_budget(spoken_tokens)
        # A clean-up pass returns roughly the input again; allow headroom for
        # expanded orthography, then stop.
        budget = math.ceil(spoken_tokens * 1.8) + 24
        return max(OUTPUT_TOKEN_FLOOR, min(OUTPUT_TOKEN_CEILING, budget))

    def postprocess_refiner_output(
        text: str,
        raw_output: str,
        mode: tuple,
        context=None,
        *,
        style_plan: StylePlan | None = None,
        prepared: object | None = None,
        req_meta: dict | None = None,
    ) -> tuple[str, bool, dict]:
        meta = req_meta or {}
        raw_spoken = meta.get("raw_spoken") or transcript_payload(text)
        orig_vocab = (
            meta["orig_vocab"]
            if "orig_vocab" in meta
            else refiner_vocabulary(text)
        )
        screen = meta.get("raw_screen") or _context_screen_text(mode, context)
        before = RequestLines(*mode).for_part(transcript_payload(text)).before
        output, guard_fired = guard_output(raw_spoken, raw_output)
        output = restore_terms(raw_spoken, output, orig_vocab)
        output, coherence = apply_refiner_postprocess(
            output,
            mode=mode[0] if mode else None,
            screen_text=screen,
            vocab=orig_vocab,
            raw_spoken=raw_spoken,
            prepared=prepared,
            style_plan=style_plan,
            before_cursor=before,
            has_context=bool(meta.get("has_context")),
            lexicon=english_lexicon,
        )
        return output, guard_fired, coherence

    def run_voice_edit(
        selected_text: str,
        instruction: str,
        mode: tuple = (None, ""),
    ) -> dict:
        """Run a strictly gated Voice Edit transformation on `selected_text`."""
        prompt = render(
            VOICE_EDIT_INSTRUCTION,
            build_voice_edit_user_turn(selected_text, instruction),
        ) + think_prefill
        sel_tokens = len(tokenizer.encode(selected_text)) if selected_text else 0
        max_tokens = max(
            OUTPUT_TOKEN_FLOOR,
            min(OUTPUT_TOKEN_CEILING, int(sel_tokens * 2.0) + 64),
        )
        started_at = time.perf_counter()
        if engine is not None:
            reply = engine.generate(prompt, max_tokens)
            if stream is not None:
                stream.e.invalidate()
            if not reply.get("ok"):
                raise RuntimeError(f"refiner engine: {reply}")
            output = clean_output(reply["text"])
            generated = int(reply["tokens"])
            prompt_tokens = int(reply["prompt_tokens"])
            engine_name = "native"
        else:
            tokens = encode_prompt(prompt)
            pieces: list[str] = []
            generated = 0
            for chunk in stream_generate(
                model,
                tokenizer,
                mx.array(tokens),
                max_tokens=max_tokens,
                sampler=sampler,
            ):
                pieces.append(chunk.text)
                generated = chunk.generation_tokens
            output = clean_output("".join(pieces))
            prompt_tokens = len(tokens)
            engine_name = "mlx"
        latency_ms = (time.perf_counter() - started_at) * 1000
        if not output:
            output = selected_text
        return {
            "ok": True,
            "outputText": output,
            "diagnostics": {
                "stoppedAtCap": stopped_at_cap(generated, max_tokens),
                "latencyMilliseconds": latency_ms,
                "timeToFirstTokenMilliseconds": latency_ms,
                "tokensPerSecond": (
                    generated / (latency_ms / 1000) if latency_ms > 0 else 0.0
                ),
                "generatedTokenCount": generated,
                "inputCharacterCount": len(selected_text),
                "outputCharacterCount": len(output),
                "maxOutputTokenBudget": max_tokens,
                "promptTokenCount": prompt_tokens,
                "cachedPromptTokenCount": 0,
                "profileTokenCount": profile_report["blockTokens"],
                "refiner": refiner,
                "writingMode": mode[0],
                "guardFired": False,
                "voiceEdit": True,
                "engine": engine_name,
            },
        }

    def run_engine(
        text: str,
        mode: tuple = (None, ""),
        context=None,
        *,
        style_plan: StylePlan | None = None,
        prepared: object | None = None,
        req_meta: dict | None = None,
    ) -> dict:
        prompt = build_prompt(text, mode)
        max_tokens = output_budget(text)
        started_at = time.perf_counter()
        reply = engine.generate(prompt, max_tokens)
        latency_ms = (time.perf_counter() - started_at) * 1000
        if stream is not None:
            stream.e.invalidate()  # a one-shot request ends the engine's session
        if not reply.get("ok"):
            raise RuntimeError(f"refiner engine: {reply}")
        output, guard_fired, coherence = postprocess_refiner_output(
            text,
            clean_output(reply["text"]),
            mode,
            context=context,
            style_plan=style_plan,
            prepared=prepared,
            req_meta=req_meta,
        )
        generated = int(reply["tokens"])
        capped = stopped_at_cap(
            generated, max_tokens, int(reply["prompt_tokens"]), ENGINE_CONTEXT_TOKENS
        )
        return {
            "ok": True,
            "outputText": output,
            "diagnostics": {
                "stoppedAtCap": capped,
                "latencyMilliseconds": latency_ms,
                # the engine returns the whole output at once
                "timeToFirstTokenMilliseconds": latency_ms,
                "tokensPerSecond": (
                    generated / (latency_ms / 1000) if latency_ms > 0 else 0.0
                ),
                "generatedTokenCount": generated,
                "inputCharacterCount": len(text),
                "outputCharacterCount": len(output),
                "maxOutputTokenBudget": max_tokens,
                "promptTokenCount": int(reply["prompt_tokens"]),
                "cachedPromptTokenCount": (
                    engine_prefix_tokens if reply.get("prefix_hit") else 0
                ),
                "profileTokenCount": profile_report["blockTokens"],
                "refiner": refiner,
                "writingMode": mode[0],
                "guardFired": guard_fired,
                "coherence": coherence,
                "engine": "native",
                "draftedTokenCount": int(reply.get("drafted", 0)),
                "acceptedDraftTokenCount": int(reply.get("accepted", 0)),
            },
        }

    # Streaming refine (refiner mode): a rollback-able model state fed by stream_commit while
    # the speaker talks: a second cache over the MLX weights, or the native engine's session.
    # Only the refiner's prompt is streamed; a Gemma polisher ignores stream_commit. Set up
    # only when the engine turned streaming refine on (PHONON_STREAM_REFINE).
    stream = None
    stream_prefix: list[int] = []
    if refiner and stream_refine_enabled():
        try:  # run as sidecar/polish_server.py (sidecar dir on sys.path) or as a package
            from stream_decode import (
                PE_LADDER,
                Aborted,
                EngineError,
                PeEngine,
                StreamSession,
            )
        except ImportError:
            from .stream_decode import (
                PE_LADDER,
                Aborted,
                EngineError,
                PeEngine,
                StreamSession,
            )

        class EnvelopePrompter:
            """Refiner prompt pieces for an engine envelope (vocabulary + transcript), with
            the writing-mode and context lines of the request being served (set before each
            job)."""

            lines = RequestLines()

            def prompt_tokens(self, text: str) -> list[int]:
                return encode_prompt(build_prompt(text, self.lines))

            def open_prompt_tokens(self, text: str) -> list[int]:
                lines = self.lines.for_part(transcript_payload(text))
                system = refiner_system_prompt(
                    refiner_vocabulary(text),
                    lines.line,
                    lines.screen,
                    lines.before,
                    lines.alternatives,
                )
                rendered = render(
                    system, transcript_payload(text) + PROMPT_SPLIT_SENTINEL
                )
                return encode_prompt(rendered.split(PROMPT_SPLIT_SENTINEL)[0])

            def system_prefill_tokens(self, text: str) -> list[int]:
                """Tokens up to the start of the user turn (system prompt + mode + vocab +
                On screen + Before cursor) for background prefill before speech commits."""
                lines = self.lines.for_part(transcript_payload(text))
                system = refiner_system_prompt(
                    refiner_vocabulary(text),
                    lines.line,
                    lines.screen,
                    lines.before,
                    lines.alternatives,
                )
                rendered = render(system, PROMPT_SPLIT_SENTINEL)
                return encode_prompt(rendered.split(PROMPT_SPLIT_SENTINEL)[0])

            def budget(self, text: str) -> int:
                return output_budget(text)

            def text_tokens(self, text: str) -> list[int]:
                return tokenizer.encode(
                    " " + transcript_payload(text), add_special_tokens=False
                )

            # Long dictations (StreamSession freezes a head when a request stops fitting).
            def fits(self, text: str) -> bool:
                return (
                    len(self.prompt_tokens(text)) + self.budget(text)
                    <= STREAM_CONTEXT_TOKENS
                )

            def words(self, text: str) -> list[str]:
                return transcript_payload(text).split()

            def with_words(self, text: str, words: list[str]) -> str:
                return with_transcript(text, words)

        try:
            stream_prefix = encode_prompt(prompt_prefix)[:-1]
        except Exception as error:  # noqa: BLE001
            if engine is not None:
                engine.close()
            emit({"ok": False, "error": f"refiner engine init failed: {error}"})
            return
        eos = getattr(tokenizer, "eos_token_ids", None) or {tokenizer.eos_token_id}
        if engine is not None:
            # The session opens from the same prefix tokens the engine's one-shot prefix cache
            # holds, so an open restores that state instead of prefilling it.
            stream_engine = PeEngine(engine.call, stream_prefix, set(eos))
        else:
            try:
                from stream_refiner import Engine
            except ImportError:
                from .stream_refiner import Engine

            stream_engine = Engine(model, tokenizer)
            stream_engine.extend(stream_prefix)
        # Draft sizes per backend: the native engine verifies up to 8 rows for the price of 2
        # (real-time replay, 40 held-out dictations, 2 runs each: >= 5 s p90 118-126 ms with
        # the MLX ladder, 99.5-100.7 ms with PE_LADDER).
        stream = StreamSession(
            stream_engine,
            EnvelopePrompter(),
            ladder=PE_LADDER if engine is not None else None,
        )

    stream_vocab_cache: list[str] = []

    def stabilize_stream_vocab(text: str) -> str:
        """Keep `Vocabulary:` monotonic across `stream_commit` rounds within one dictation so
        adding a newly-matched word mid-sentence does not churn/reorder earlier terms and
        invalidate the On-screen + Before-cursor KV cache."""
        nonlocal stream_vocab_cache
        current = refiner_vocabulary(text)
        if not stream_vocab_cache:
            stream_vocab_cache = list(current)
            return text
        seen = {t.lower() for t in stream_vocab_cache}
        changed = False
        for term in current:
            if term.lower() not in seen and len(stream_vocab_cache) < 64:
                stream_vocab_cache.append(term)
                seen.add(term.lower())
                changed = True
        if not changed and current == stream_vocab_cache:
            return text
        return _with_grounded_envelope(
            text,
            transcript_payload(text),
            stream_vocab_cache,
            update_vocab=True,
        )

    def stream_reset(lost: bool = False) -> None:
        """Forget the dictation's draft; keep the prefix state. `lost`: the state may no
        longer match the bookkeeping (an error mid-request), so drop it."""
        nonlocal stream_vocab_cache
        stream_vocab_cache = []
        if stream is None:
            return
        stream.reset()
        if lost and engine is not None:
            stream.e.invalidate()  # the next forward opens a fresh session
        elif lost:
            stream.e.rollback(0)
            stream.e.extend(stream_prefix)
        else:
            stream.e.rollback(len(stream_prefix))

    def stream_prefill_context(text: str, mode: tuple = (None, "")) -> dict:
        """Prefill the system prompt (INSTRUCTION + mode + vocab + On screen + Before cursor)
        into the streaming engine while the user is still talking, so key-up pays 0 ms for
        system-prompt prefill."""
        if stream is None:
            return {"ok": True, "stream": {"prefilled": 0}}
        started_at = time.perf_counter()
        stream.p.lines = RequestLines(*mode)
        stabilized = stabilize_stream_vocab(text)
        toks = stream.p.system_prefill_tokens(stabilized)
        if len(toks) + OUTPUT_TOKEN_FLOOR <= STREAM_CONTEXT_TOKENS:
            n = stream.e.extend(toks)
        else:
            n = 0
        return {
            "ok": True,
            "stream": {
                "prefilled": n,
                "milliseconds": (time.perf_counter() - started_at) * 1000,
            },
        }

    def stream_commit(
        text: str, should_abort, mode: tuple = (None, ""), wanted: dict | None = None
    ) -> dict:
        started_at = time.perf_counter()
        aborted = False
        info: dict = {}
        stream.p.lines = RequestLines(*mode)
        try:
            info = stream.commit(text, should_abort=should_abort)
        except Aborted:
            aborted = True
            # Keep only the part of the state that matches this commit's prompt prefix.
            stream.e.rollback(stream.e.common_prefix(stream.p.open_prompt_tokens(text)))
        reply = {
            "commits": stream.commits,
            "aborted": aborted,
            "milliseconds": (time.perf_counter() - started_at) * 1000,
            "draftTokenCount": len(stream.draft or []),
            "forwardPasses": info.get("passes", []),
        }
        # Live text: an aborted pass left the previous draft, which the engine already has.
        if not aborted:
            reply.update(
                draft_fields(
                    wanted,
                    stream.draft,
                    output_budget(stream.draft_text or text),
                    tokenizer.decode,
                    transcript_payload(text),
                    head=stream.head_out,
                    vocab=refiner_vocabulary(text),
                )
            )
        return {"ok": True, "stream": reply}

    def run_streamed(
        text: str,
        mode: tuple = (None, ""),
        context=None,
        *,
        style_plan: StylePlan | None = None,
        prepared: object | None = None,
        req_meta: dict | None = None,
    ) -> dict:
        max_tokens = output_budget(text)
        started_at = time.perf_counter()
        commits, draft_tokens = stream.commits, len(stream.draft or [])
        cached = len(stream.e.tokens)
        # A draft made under other mode or context lines still drafts; the answer is this
        # prompt's.
        stream.p.lines = RequestLines(*mode)
        try:
            ids, info = stream.final(text)
        except EngineError as error:
            # e.g. the session's context cap: the one-shot path (split to fit) answers instead
            print(f"stream: {error}; one-shot refine", file=sys.stderr)
            stream_reset(lost=True)
            return run(
                text,
                streamed=False,
                mode=mode,
                context=context,
                style_plan=style_plan,
                prepared=prepared,
                req_meta=req_meta,
            )
        if info.get("capped"):
            print(
                f"refine: a streamed part stopped at its token budget "
                f"({len(transcript_payload(text).split())} words); one-shot refine in parts",
                file=sys.stderr,
            )
            stream_reset(lost=True)
            return run(
                text,
                streamed=False,
                mode=mode,
                context=context,
                style_plan=style_plan,
                prepared=prepared,
                req_meta=req_meta,
            )
        latency_ms = (time.perf_counter() - started_at) * 1000
        prompt_tokens = len(stream.p.prompt_tokens(text))
        pieces = stream.pieces(ids)
        stream_reset()
        raw_output = decode_pieces(tokenizer.decode, pieces)
        output, guard_fired, coherence = postprocess_refiner_output(
            text,
            raw_output,
            mode,
            context=context,
            style_plan=style_plan,
            prepared=prepared,
            req_meta=req_meta,
        )
        return {
            "ok": True,
            "outputText": output,
            "diagnostics": {
                "latencyMilliseconds": latency_ms,
                "timeToFirstTokenMilliseconds": latency_ms,
                "tokensPerSecond": (
                    len(ids) / (latency_ms / 1000) if latency_ms > 0 else 0.0
                ),
                "generatedTokenCount": len(ids),
                "inputCharacterCount": len(text),
                "outputCharacterCount": len(output),
                "maxOutputTokenBudget": max_tokens,
                "promptTokenCount": prompt_tokens,
                "cachedPromptTokenCount": min(cached, prompt_tokens),
                "profileTokenCount": profile_report["blockTokens"],
                "refiner": refiner,
                "writingMode": mode[0],
                "guardFired": guard_fired,
                "coherence": coherence,
                "engine": "native session" if engine is not None else "mlx",
                "streamCommits": commits,
                "streamDraftTokenCount": draft_tokens,
                "releaseForwardPasses": info.get("passes", []),
                # tokens of background work thrown away because the transcript was revised
                "streamWaste": info.get("waste"),
                # parts of a long dictation refined before the last one (0: one request)
                "streamFrozenParts": len(pieces) - 1,
            },
        }

    def run(
        text: str,
        streamed: bool = True,
        mode: tuple = (None, ""),
        context=None,
        *,
        style_plan: StylePlan | None = None,
        prepared: object | None = None,
        req_meta: dict | None = None,
    ) -> dict:
        if streamed and stream is not None and stream.commits:
            return run_streamed(
                text,
                mode,
                context=context,
                style_plan=style_plan,
                prepared=prepared,
                req_meta=req_meta,
            )
        if refiner:
            return run_parts(
                text,
                mode,
                context=context,
                style_plan=style_plan,
                prepared=prepared,
                req_meta=req_meta,
            )
        return run_one(
            text,
            mode,
            context=context,
            style_plan=style_plan,
            prepared=prepared,
            req_meta=req_meta,
        )

    # Long one-shot requests (no streamed commits: under 16 GB streaming is off by default, or a
    # streamed release fell back). An answer that stops at a cap loses its tail, so a request
    # whose prompt plus output budget would not fit the engine's fast context is refined in
    # groups of whole sentences that do, and any part that still stops at a cap is refined
    # again in halves, or left as spoken below SPLIT_MIN_WORDS. Parts are joined in order.
    def fits_one_request(text: str, lines: tuple) -> bool:
        prompt = encode_prompt(build_prompt(text, lines))
        return len(prompt) + output_budget(text) <= STREAM_CONTEXT_TOKENS

    def sentence_groups(text: str, lines: tuple) -> list[list[str]]:
        words = transcript_payload(text).split()
        if fits_one_request(text, lines):
            return [words]
        groups: list[list[str]] = []
        start = 0
        while start < len(words):
            ends = [i + 1 for i in range(start, len(words)) if words[i][-1:] in ".?!"]
            if not ends or ends[-1] != len(words):
                ends.append(len(words))
            end = 0
            for e in ends:  # the most whole sentences that still fit
                if not fits_one_request(with_transcript(text, words[start:e]), lines):
                    break
                end = e
            if end == 0:  # one sentence too long for a request: cut it by words
                end = ends[0]
                while end - start > 1 and not fits_one_request(
                    with_transcript(text, words[start:end]), lines
                ):
                    end = start + (end - start) // 2
            groups.append(words[start:end])
            start = end
        return groups

    def refine_part(
        text: str,
        mode: tuple,
        depth: int = 0,
        context=None,
        *,
        style_plan: StylePlan | None = None,
        prepared: object | None = None,
        req_meta: dict | None = None,
    ) -> list[dict]:
        reply = run_one(
            text,
            mode,
            context=context,
            style_plan=style_plan,
            prepared=prepared,
            req_meta=req_meta,
        )
        d = reply["diagnostics"]
        if not d.get("stoppedAtCap"):
            return [reply]
        words = transcript_payload(text).split()
        cap = f"{d['generatedTokenCount']} of {d['maxOutputTokenBudget']} tokens, prompt {d['promptTokenCount']}"
        if len(words) < 2 * SPLIT_MIN_WORDS or depth >= 6:
            print(
                f"refine: stopped at the token cap ({cap}, {len(words)} words); "
                "keeping this part as spoken",
                file=sys.stderr,
            )
            reply["outputText"] = transcript_payload(text)
            d["guardFired"] = True
            return [reply]
        print(
            f"refine: stopped at the token cap ({cap}, {len(words)} words); "
            "refining it again in halves",
            file=sys.stderr,
        )
        k = split_point(words)
        left_text = with_transcript(text, words[:k])
        right_text = with_transcript(text, words[k:])
        left_meta = dict(req_meta, raw_spoken=transcript_payload(left_text)) if req_meta else None
        right_meta = dict(req_meta, raw_spoken=transcript_payload(right_text)) if req_meta else None
        return refine_part(
            left_text,
            mode,
            depth + 1,
            context=context,
            style_plan=style_plan,
            prepared=prepared,
            req_meta=left_meta,
        ) + refine_part(
            right_text,
            mode,
            depth + 1,
            context=context,
            style_plan=style_plan,
            prepared=prepared,
            req_meta=right_meta,
        )

    def run_parts(
        text: str,
        mode: tuple,
        context=None,
        *,
        style_plan: StylePlan | None = None,
        prepared: object | None = None,
        req_meta: dict | None = None,
    ) -> dict:
        groups = sentence_groups(text, mode)
        if len(groups) > 1:
            print(
                f"refine: {sum(map(len, groups))} words do not fit one request; "
                f"refining {len(groups)} sentence groups",
                file=sys.stderr,
            )
        replies = []
        for g in groups:
            part_text = text if len(groups) == 1 else with_transcript(text, g)
            part_meta = (
                req_meta
                if len(groups) == 1
                else (dict(req_meta, raw_spoken=transcript_payload(part_text)) if req_meta else None)
            )
            replies.extend(
                refine_part(
                    part_text,
                    mode,
                    context=context,
                    style_plan=style_plan,
                    prepared=prepared,
                    req_meta=part_meta,
                )
            )
        if len(replies) == 1:
            return replies[0]
        ds = [r["diagnostics"] for r in replies]
        output = " ".join(o for o in (r["outputText"].strip() for r in replies) if o)
        vocab = req_meta["orig_vocab"] if (req_meta and "orig_vocab" in req_meta) else refiner_vocabulary(text)
        screen = (req_meta.get("raw_screen") if req_meta else None) or _context_screen_text(mode, context)
        coherence = evaluate_coherence(output, screen_text=screen, vocab=vocab)
        latency_ms = sum(d["latencyMilliseconds"] for d in ds)
        generated = sum(d["generatedTokenCount"] for d in ds)
        return {
            "ok": True,
            "outputText": output,
            "diagnostics": {
                **ds[0],
                "latencyMilliseconds": latency_ms,
                # the parts run one after another and the answer is sent once, whole
                "timeToFirstTokenMilliseconds": latency_ms,
                "tokensPerSecond": (
                    generated / (latency_ms / 1000) if latency_ms > 0 else 0.0
                ),
                "generatedTokenCount": generated,
                "inputCharacterCount": len(text),
                "outputCharacterCount": len(output),
                "maxOutputTokenBudget": sum(d["maxOutputTokenBudget"] for d in ds),
                "promptTokenCount": sum(d["promptTokenCount"] for d in ds),
                "cachedPromptTokenCount": sum(d["cachedPromptTokenCount"] for d in ds),
                "guardFired": any(d["guardFired"] for d in ds),
                "stoppedAtCap": any(d.get("stoppedAtCap") for d in ds),
                "coherence": coherence,
                "oneShotParts": len(replies),
            },
        }

    def run_one(
        text: str,
        mode: tuple = (None, ""),
        context=None,
        *,
        style_plan: StylePlan | None = None,
        prepared: object | None = None,
        req_meta: dict | None = None,
    ) -> dict:
        if engine is not None:
            return run_engine(
                text,
                mode,
                context=context,
                style_plan=style_plan,
                prepared=prepared,
                req_meta=req_meta,
            )
        prompt = build_prompt(text, mode)
        max_tokens = output_budget(text)
        started_at = time.perf_counter()
        tokens = encode_prompt(prompt)
        cached = 0
        generate_kwargs = {}
        if prefix_cache is not None:
            if tokens[: len(prefix_tokens)] == prefix_tokens:
                cached = len(prefix_tokens)
                generate_kwargs["prompt_cache"] = copy.deepcopy(prefix_cache)
                tokens = tokens[cached:]
            else:
                print(
                    "prefix cache: miss, prefilling the whole prompt", file=sys.stderr
                )
        ttft_ms = None
        pieces: list[str] = []
        generated = 0
        for chunk in stream_generate(
            model,
            tokenizer,
            mx.array(tokens),
            max_tokens=max_tokens,
            sampler=sampler,
            **generate_kwargs,
        ):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - started_at) * 1000
            pieces.append(chunk.text)
            generated = chunk.generation_tokens
        latency_ms = (time.perf_counter() - started_at) * 1000
        output = clean_output("".join(pieces))
        guard_fired = False
        vocab = (
            req_meta["orig_vocab"]
            if (req_meta and "orig_vocab" in req_meta)
            else refiner_vocabulary(text)
        )
        screen = (
            (req_meta.get("raw_screen") if req_meta else None)
            or _context_screen_text(mode, context)
        )
        if refiner:
            output, guard_fired, coherence = postprocess_refiner_output(
                text,
                output,
                mode,
                context=context,
                style_plan=style_plan,
                prepared=prepared,
                req_meta=req_meta,
            )
        else:
            coherence = evaluate_coherence(output, screen_text=screen, vocab=vocab)
        return {
            "ok": True,
            "outputText": output,
            "diagnostics": {
                # MLX has no fixed context; the output budget is its only cap
                "stoppedAtCap": stopped_at_cap(generated, max_tokens),
                "latencyMilliseconds": latency_ms,
                "timeToFirstTokenMilliseconds": ttft_ms or 0.0,
                "tokensPerSecond": (
                    generated / (latency_ms / 1000) if latency_ms > 0 else 0.0
                ),
                "generatedTokenCount": generated,
                "inputCharacterCount": len(text),
                "outputCharacterCount": len(output),
                "maxOutputTokenBudget": max_tokens,
                "promptTokenCount": cached + len(tokens),
                "cachedPromptTokenCount": cached,
                "profileTokenCount": profile_report["blockTokens"],
                "refiner": refiner,
                "writingMode": mode[0],
                "guardFired": guard_fired,
                "coherence": coherence,
            },
        }

    ready_message = f"{args.model} loaded in {load_seconds:.1f}s"
    if refiner:
        ready_message += "; refiner prompt and word-count guard"
    if mode_lines:
        ready_message += "; writing modes " + ", ".join(sorted(mode_lines))
    if context_lines:
        ready_message += "; context lines " + ", ".join(sorted(context_lines))
    if engine is not None:
        ready_message += "; native refiner engine"
        if engine_config.get("draft"):
            ready_message += (
                f" with {engine_config.get('draft_kind', 'dflash2n')} drafter"
            )
        if engine_prefix_tokens:
            ready_message += f"; prefix cache {engine_prefix_tokens} tokens"
    elif engine_fallback is not None:
        ready_message += f"; MLX refiner (native engine unavailable: {engine_fallback})"
    if profile_block:
        ready_message += f"; {describe_profile(profile_report)}"
    if prefix_cache is not None:
        ready_message += f"; prefix cache {len(prefix_tokens)} tokens"
    if stream is not None:
        ready_message += "; streaming refine"

    def handle(request) -> bool:
        """One command; False ends the loop."""
        if isinstance(request, str):
            emit({"ok": False, "error": f"bad json: {request[:80]}"})
            return True
        command = request.get("command")
        if command == "shutdown":
            return False
        if command == "status":
            emit({"ok": True, "status": {"state": "ready", "message": ready_message}})
            return True
        if command == "warmup":
            try:
                run("warmup pass", streamed=False)
            except Exception as error:  # noqa: BLE001
                emit({"ok": False, "error": f"warmup failed: {error}"})
                traceback.print_exc(file=sys.stderr)
                return True
            emit({"ok": True, "status": {"state": "ready", "message": ready_message}})
            return True
        if command == "prewarm":
            # Dictation started. After idle trim (PHONON_IDLE_TRIM_S=30), immediately
            # un-trim / touch Metal buffers while the speaker talks so there is zero
            # swap/purgeable stall at key-up. Also open the streaming session if enabled.
            if engine is not None:
                try:
                    if not engine.prewarm():
                        run("warmup pass", streamed=False)
                    elif stream is not None and not stream.e.session:
                        stream.e.open()
                except Exception as error:  # noqa: BLE001
                    print(f"prewarm failed: {error}", file=sys.stderr)
            emit({"ok": True, "status": {"state": "warm"}})
            return True
        if command == "stream_prefill":
            req_context = request.get("context")
            text = request.get("inputText") or ""
            grounded_text, mode, _style_plan, _prepared, _req_meta = prepare_refiner_request(
                text,
                mode_lines,
                mode_table,
                req_context,
                context_lines,
                refiner=refiner,
                lexicon=english_lexicon,
            )
            try:
                emit(stream_prefill_context(grounded_text, mode))
            except Exception as error:  # noqa: BLE001
                stream_reset(lost=True)
                emit({"ok": True, "stream": {"error": str(error)}})
            return True
        if command == "stream_reset":
            stream_reset()
            return True
        if command == "trim":
            trim_idle()
            return True
        if command == "run":
            if engine is not None and hasattr(engine, "set_default_timeout"):
                engine.set_default_timeout(
                    ENGINE_PROBE_TIMEOUT_S if request.get("startup") else None
                )
            text = request.get("inputText") or ""
            if not text.strip():
                stream_reset()
                emit({"ok": False, "error": "empty inputText"})
                return True
            try:
                import remote_asr as _remote_asr
            except Exception:  # noqa: BLE001
                _remote_asr = None
            if _remote_asr is not None:
                matched = _remote_asr.consume_remote_result(transcript_payload(text))
                if matched is not None:
                    remote_text, rmeta = matched
                    stream_reset()
                    emit(
                        {
                            "ok": True,
                            "outputText": remote_text,
                            "diagnostics": {
                                "latencyMilliseconds": float(rmeta.get("ms") or 0.1),
                                "timeToFirstTokenMilliseconds": float(rmeta.get("ms") or 0.1),
                                "tokensPerSecond": 0.0,
                                "generatedTokenCount": int(rmeta.get("tokens") or 0),
                                "inputCharacterCount": len(text),
                                "outputCharacterCount": len(remote_text),
                                "maxOutputTokenBudget": 0,
                                "promptTokenCount": 0,
                                "cachedPromptTokenCount": 0,
                                "profileTokenCount": 0,
                                "refiner": False,
                                "writingMode": None,
                                "guardFired": False,
                                "engine": "remote-asr",
                                "streamCommits": 0,
                                "streamDraftTokenCount": 0,
                                "releaseForwardPasses": [],
                                "streamWaste": 0,
                                "streamFrozenParts": 0,
                            },
                        }
                    )
                    return True
            req_context = request.get("context")
            grounded_text, mode, style_plan, prepared, req_meta = prepare_refiner_request(
                text,
                mode_lines,
                mode_table,
                req_context,
                context_lines,
                refiner=refiner,
                lexicon=english_lexicon,
            )
            try:
                if refiner and req_meta.get("voice_edit_instruction"):
                    stream_reset()
                    emit(
                        run_voice_edit(
                            req_meta["raw_selected"],
                            req_meta["voice_edit_instruction"],
                            mode=mode,
                        )
                    )
                else:
                    emit(
                        run(
                            grounded_text,
                            mode=mode,
                            context=req_context,
                            style_plan=style_plan,
                            prepared=prepared,
                            req_meta=req_meta,
                        )
                    )
            except Exception as error:  # noqa: BLE001
                stream_reset(lost=True)
                emit({"ok": False, "error": f"correction failed: {error}"})
                traceback.print_exc(file=sys.stderr)
            return True
        emit({"ok": False, "error": f"unknown command: {command}"})
        return True

    def trim_idle() -> None:
        _trim_idle_state(engine, stream, stream_prefix, mx)

    try:  # run as sidecar/polish_server.py (sidecar dir on sys.path) or imported as a package
        from linereader import LineReader
    except ImportError:
        from .linereader import LineReader

    # The protocol channel (isolate_protocol moved it off fd 0), read unbuffered so a
    # running background commit can see a newer command between forward passes.
    reader = LineReader((PROTOCOL_IN or sys.stdin).fileno())
    queue: list = []
    pending_commit = None
    try:
        idle_trim_s = float(os.environ.get("PHONON_IDLE_TRIM_S", "30"))
    except ValueError:
        idle_trim_s = 30.0
    trimmed_idle = False

    def is_commit(request) -> bool:
        return isinstance(request, dict) and request.get("command") == "stream_commit"

    def take(messages) -> None:
        """Queue messages; commits are coalesced to the newest, and any other command
        (a run above all) supersedes commits that have not started."""
        nonlocal pending_commit
        for message in messages:
            if is_commit(message):
                pending_commit = message if stream is not None else None
            else:
                if isinstance(message, dict) and message.get("command") in (
                    "run",
                    "stream_reset",
                ):
                    pending_commit = None
                queue.append(message)

    try:
        while True:
            if not queue:
                if pending_commit is not None:
                    poll_timeout = 0.0
                elif idle_trim_s > 0 and not trimmed_idle:
                    poll_timeout = idle_trim_s
                else:
                    poll_timeout = None
                polled = reader.poll(poll_timeout)
                take(polled)
                if reader.eof and not queue and pending_commit is None:
                    break
                if not polled and not queue and pending_commit is None and poll_timeout is not None:
                    trim_idle()
                    trimmed_idle = True
                    continue
            if queue:
                req = queue.pop(0)
                cmd_name = req.get("command") if isinstance(req, dict) else None
                if cmd_name == "trim":
                    trim_idle()
                    trimmed_idle = True
                    continue
                if cmd_name not in ("status", "shutdown"):
                    trimmed_idle = False
                if not handle(req):
                    break
                continue
            if pending_commit is None:
                continue
            trimmed_idle = False
            request, pending_commit = pending_commit, None
            text = request.get("inputText") or ""
            if not text.strip():
                continue

            def should_abort() -> bool:
                take(reader.poll(0.0))
                return bool(queue)

            context = request.get("context")
            grounded_text, mode, _style_plan, _prepared, _req_meta = prepare_refiner_request(
                text,
                mode_lines,
                mode_table,
                context,
                context_lines,
                refiner=refiner,
                lexicon=english_lexicon,
            )
            stabilized_text = stabilize_stream_vocab(grounded_text)
            try:
                emit(stream_commit(stabilized_text, should_abort, mode, draft_request(context)))
            except Exception as error:  # noqa: BLE001
                # A failed background commit must not surface as a correction error.
                stream_reset(lost=True)
                emit({"ok": True, "stream": {"error": str(error)}})
                traceback.print_exc(file=sys.stderr)
    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    main()
