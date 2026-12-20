"""Dictionary boosting for Metal Parakeet: the user's terms as the flat trie pa's TDT decode walks (PA_TRIE layout).

A port of asr_bias_v0's tdt_decode.build_trie (case variants), Pieces and night/asr bias/make_trie.flatten with the
cb446 settings (s_start 4, s_cont 4, budget 6, no blank start). Parakeet's tokenizer is a sentencepiece BPE model
whose piece scores fall with the piece id, so the encode runs here from the model's vocabulary and the sidecar needs
no tokenizer package; it matches sentencepiece token for token on every dictionary term and case variant checked.

Flat layout (uint32 words): header [nodes, edges, s_start, s_cont, budget (float bits), blank_start, 0 x 10]; nodes
{edge offset, edge count, terminal, canonical index (~0: none)}; edges {token, child, boostable} sorted by token
within a node; root[1025] (child of the root on that first piece | 1 << 31 if boostable, ~0: none); word_start[1032];
boundary[1032].
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

S_START, S_CONT, BUDGET = 4.0, 4.0, 6.0  # cb446
NONE = 0xFFFFFFFF


def bpe_encoder(vocabulary):
    """vocabulary (piece by id) -> encode(text) -> token ids, as the sentencepiece BPE model: nmt_nfkc, a dummy
    prefix, spaces as ▁, then the adjacent merge whose piece has the lowest id first (leftmost on ties); characters
    outside the vocabulary are <unk>."""
    rank = {p: i for i, p in enumerate(vocabulary)}
    unk = rank.get("<unk>", 0)

    def encode(text):
        sym = list("▁" + unicodedata.normalize("NFKC", text).replace(" ", "▁"))
        while len(sym) > 1:
            best, at = None, -1
            for i in range(len(sym) - 1):
                r = rank.get(sym[i] + sym[i + 1])
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            sym[at : at + 2] = [sym[at] + sym[at + 1]]
        return [rank.get(p, unk) for p in sym]

    return encode, unk


def variants(term):
    """The surface forms the recognizer may write for a term: as written, lower, Capitalized, UPPER."""
    out = []
    for v in (term, term.lower(), term[:1].upper() + term[1:].lower(), term.upper()):
        if v.strip() and v not in out:
            out.append(v)
    return out


def flat_trie(vocabulary, terms, guard=True):
    """The flat trie (np.uint32) for terms (canonical spellings; a committed span's canonical index is the term's
    position here), or None when no term encodes without <unk>. guard: leave out ordinary lowercase English words
    (common_word_collision), which would otherwise hijack ordinary speech; their positions stay reserved."""
    encode, unk = bpe_encoder(vocabulary)
    children, terminal, canon, bnode = [{}], [False], [-1], [True]
    for ci, term in enumerate(terms):
        if guard and common_word_collision(term):
            continue
        for v in variants(term):
            seq = encode(v)
            if not seq or unk in seq:
                continue
            n = 0
            for tok in seq:
                if tok not in children[n]:
                    children.append({})
                    terminal.append(False)
                    canon.append(-1)
                    bnode.append(False)
                    children[n][tok] = len(children) - 1
                n = children[n][tok]
                bnode[n] = True  # every case variant is boostable
            terminal[n] = True
            if canon[n] < 0:
                canon[n] = ci
    if len(children) == 1:
        return None
    nodes, edges = [], []
    for i, ch in enumerate(children):
        ch = sorted(ch.items())
        nodes.append(
            (len(edges), len(ch), int(terminal[i]), canon[i] if canon[i] >= 0 else NONE)
        )
        edges += [(t, c, int(bnode[c])) for t, c in ch]
    root = np.full(1025, NONE, dtype=np.uint32)
    for t, c in children[0].items():
        root[t] = c | (0x80000000 if bnode[c] else 0)
    word_start = np.array(
        [p.startswith("▁") for p in vocabulary] + [False] * 8, dtype=np.uint32
    )
    boundary = np.array(
        [
            p.startswith(("▁", "'")) or not any(c.isalnum() for c in p)
            for p in vocabulary
        ]
        + [True] * 8,
        dtype=np.uint32,
    )
    if len(word_start) != 1032:
        raise ValueError(
            f"vocabulary of {len(vocabulary)} pieces; the decode expects 1024"
        )
    head = np.zeros(16, dtype=np.uint32)
    head[0], head[1] = len(children), len(edges)
    head[2:5] = np.array([S_START, S_CONT, BUDGET], dtype=np.float32).view(np.uint32)
    return np.concatenate(
        [
            head,
            np.array(nodes, dtype=np.uint32).ravel(),
            np.array(edges, dtype=np.uint32).ravel(),
            root,
            word_start,
            boundary,
        ]
    )


# ---- acoustic span rescoring (Hex-style): the greedy decode runs unboosted; afterwards, spans of the transcript that
# look like a dictionary term are rescored against the window's audio (pa request 0xFFFFFFFE) and take the term only
# when its transducer log-probability, plus a per-piece bonus, reaches the heard words'. Exact spoken_forms matches
# are replaced without the audio. Ordinary English never turns into a term on spelling alone.

ASR_TERM_BUDGET = 64
URLISH = set("./@:\\_")
INFLECTIONS = ("s", "es", "ed", "ing")
BOOST_LEVELS = {"off": 0.0, "light": 2.0, "normal": 2.5, "strong": 4.0}
_ENGLISH = None


def _english_paths():
    here = Path(__file__).resolve().parent
    # the repo (sidecar/ next to assets/) and the app bundle (Resources/sidecar next to Resources/assets)
    paths = [here.parent / "assets" / "english_words.txt"]
    root = os.environ.get("PHONON_ROOT")
    if root:
        paths.insert(0, Path(root) / "assets" / "english_words.txt")
    paths += [here / "english_words.txt", here.parent / "english_words.txt"]
    return paths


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
    return None


def english_words():
    """The app's English word list (assets/english_words.txt, lowercase, one per line), backed by a read-only
    mmap when large; empty when the file is missing (the guard then lets every term through)."""
    global _ENGLISH
    if _ENGLISH is None:
        open_word_set = _load_open_word_set()
        words = frozenset()
        for p in _english_paths():
            if open_word_set is not None:
                loaded = open_word_set(p)
                if loaded is not None:
                    words = loaded
                    break
            else:
                try:
                    with open(p, encoding="utf-8") as f:
                        words = frozenset(w.strip() for w in f if w.strip())
                    break
                except OSError:
                    continue
        _ENGLISH = words
    return _ENGLISH


def common_word_collision(term):
    """An ordinary single lowercase English word ("feed", "cursor"): never a boost or rescore target by spelling
    alone (it would rewrite ordinary speech); a capitalized or mixed-case spelling signals a name and passes."""
    t = term.strip()
    return bool(t) and t.isalpha() and t == t.lower() and t in english_words()


@dataclass(frozen=True)
class VocabEntry:
    term: str
    spoken_forms: tuple[str, ...] = ()
    temporary: bool = False  # a screen term: this dictation only


@dataclass(frozen=True)
class AlignedWord:
    """One word of the greedy decode: its text (with any trailing punctuation), the row indices of its tokens
    [t_start, t_end) without trailing punctuation, those core tokens, all its tokens, and its encoder frames."""

    text: str
    t_start: int = 0
    t_end: int = 0
    f_start: int = 0
    f_end: int = 0
    tokens: tuple[int, ...] = ()
    all_tokens: tuple[int, ...] = ()


@dataclass(frozen=True)
class Replacement:
    w_start: int
    w_end: int
    text: str


@dataclass(frozen=True)
class RescoreCandidate:
    w_start: int
    w_end: int
    t_start: int
    t_end: int
    f_start: int
    f_end: int
    heard: tuple[int, ...]
    cand: tuple[int, ...]
    text: str  # canonical replacement
    form: str  # the spelling the candidate tokens encode (the term or one of its spoken forms)


def _alnum(s):
    return "".join(c for c in s.lower() if c.isalnum())


def _core(word):
    """A word without leading / trailing punctuation."""
    a, b = 0, len(word)
    while a < b and not word[a].isalnum():
        a += 1
    while b > a and not word[b - 1].isalnum():
        b -= 1
    return word[a:b]


def _urlish(word):
    return any(c in URLISH for c in _core(word))


def _entry(e):
    if isinstance(e, VocabEntry):
        return e
    if isinstance(e, str):
        return VocabEntry(e.strip())
    if isinstance(e, dict):
        forms = e.get("spoken_forms") or ()
        if isinstance(forms, str):
            forms = (forms,)
        return VocabEntry(
            str(e.get("term") or "").strip(),
            tuple(str(f).strip() for f in forms if str(f).strip()),
            bool(e.get("temporary", False)),
        )
    raise TypeError(f"vocabulary entry {e!r}")


_MUSIC_FOLLOWERS = frozenset(
    {"minor", "major", "note", "notes", "chord", "chords", "key", "scale", "flat"}
)

_SQL_CONTEXT_TOKENS = frozenset(
    {
        "select", "where", "from", "sql", "postgres", "postgresql", "sqlite",
        "mysql", "query", "table", "column", "columns", "clause", "operator",
        "insensitive", "case", "match", "filter", "database", "db", "index",
    }
)

_CODE_ABBREV_EXPANSIONS = {
    "idx": ("index",),
    "ctl": ("control",),
    "cfg": ("config",),
    "ctx": ("context",),
    "buf": ("buffer",),
    "len": ("length",),
    "str": ("string",),
    "int": ("integer",),
    "ptr": ("pointer",),
    "src": ("source",),
    "dst": ("dest", "destination"),
    "arg": ("argument",),
    "args": ("arguments",),
    "err": ("error",),
    "msg": ("message",),
    "env": ("environment",),
    "dir": ("directory",),
    "pkg": ("package",),
    "repo": ("repository",),
}

_LETTER_HOMOPHONES = {
    "b": ("b", "be", "bee"),
    "c": ("c", "see", "sea"),
    "g": ("g", "gee"),
    "k": ("k", "kay"),
    "p": ("p", "pee"),
    "t": ("t", "tea", "tee"),
    "v": ("v", "vee"),
    "z": ("z", "zee"),
}

_DIGIT_WORDS = {
    "0": ("oh", "zero"),
    "1": ("one",),
    "2": ("two",),
    "3": ("three",),
    "4": ("four",),
    "5": ("five",),
    "6": ("six",),
    "7": ("seven",),
    "8": ("eight",),
    "9": ("nine",),
    "20": ("twenty",),
    "100": ("one hundred", "hundred"),
    "200": ("two hundred",),
    "300": ("three hundred",),
}

_TECH_EXT_SPOKEN = {
    "py": ("py", "pie"),
    "rs": ("rs", "r s"),
    "ts": ("ts", "t s"),
    "js": ("js", "j s"),
    "mm": ("mm", "m m"),
    "cc": ("cc", "c c"),
    "sh": ("sh", "s h"),
    "md": ("md", "m d"),
}

_COMMON_STOPWORDS_SMALL = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
        "of", "by", "with", "from", "as", "is", "are", "was", "were", "be", "it",
        "i", "me", "my", "we", "you", "he", "she", "they", "this", "that", "not",
        "no", "so", "do", "up", "out", "use", "like", "can", "all", "one", "two",
    }
)


def _has_valid_term_len(term: str) -> bool:
    t = term.strip()
    if len(_alnum(t)) >= 2:
        return True
    return bool(re.fullmatch(r"[A-Za-z](?:\+\+|#)", t))


def is_short_technical_term(term: str) -> bool:
    """True for 2-4 char non-common-English technical terms (C++, cmux, brrr, MLX, JAX, LoRA,
    RoPE, CUDA, gRPC, vLLM, NVMe, FP8, INT8, B200, B300, tmux) that should enter acoustic
    rescoring while keeping ordinary English words ("for", "For", "FOR", "the") out."""
    t = term.strip()
    al = _alnum(t)
    if not (1 <= len(al) <= 4):
        return False
    if len(al) <= 2:
        return bool(re.fullmatch(r"[A-Za-z](?:\+\+|#)|\.(?:py|rs|ts|js|sh|md|mm|go|cc)", t))
    if common_word_collision(t):
        return False
    eng = english_words()
    # Reject ALL-CAPS ordinary English words ("FOR", "AND", "USE", "SCAN")
    if t.isupper() and t.isalpha() and t.lower() in eng:
        return False
    if any(ch in t for ch in "+#._-:/"):
        return True
    if any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t):
        return True
    if any(ch.isupper() for ch in t[1:]) and any(ch.islower() for ch in t):
        return True  # mixed case: vLLM, gRPC, LoRA, RoPE, NVMe
    if t.isupper() and t.isalpha():
        return True  # ALL-CAPS non-English acronym: MLX, JAX, CUDA, TDT, ASR
    # OOV lowercase/capitalized tech identifier (cmux, tmux, brrr, gguf, onnx)
    return bool(t.isalpha() and t.lower() not in eng)


def _split_identifier_parts(term: str) -> list[str]:
    """Split CamelCase, PascalCase, snake_case, and kebab-case identifiers into lowercase tokens."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", term)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    parts = [p.lower() for p in re.split(r"[\s_\-]+", s) if p]
    return parts


def _expand_digit_tokens(parts: list[str]) -> list[str]:
    """Expand letter+digit transitions into spoken variants (e.g. 'GPT-4o' -> 'gpt 4 o', 'gpt four oh')."""
    out: list[str] = []
    # Split alpha/digit/decimal boundaries inside each part.
    raw_toks: list[str] = []
    for p in parts:
        raw_toks.extend(re.findall(r"\d+\.\d+|\d+|[a-z]+", p.lower()))
    if not raw_toks or not any(any(c.isdigit() for c in t) for t in raw_toks):
        return out
    spaced = " ".join(raw_toks)
    if spaced not in out:
        out.append(spaced)
    # Replace decimals like 1.7 -> 1 point 7
    if any("." in t for t in raw_toks):
        pt_toks = []
        for t in raw_toks:
            if "." in t:
                a, b = t.split(".", 1)
                pt_toks.extend([a, "point", b])
            else:
                pt_toks.append(t)
        s_pt = " ".join(pt_toks)
        if s_pt not in out:
            out.append(s_pt)
        spoken_pt = []
        for t in pt_toks:
            if t in _DIGIT_WORDS:
                spoken_pt.append(_DIGIT_WORDS[t][0])
            else:
                spoken_pt.append(t)
        s_sp = " ".join(spoken_pt)
        if s_sp not in out:
            out.append(s_sp)
    # Spoken digit words + trailing 'o' -> 'oh' (e.g. GPT-4o -> 'gpt four oh', 'gpt four o')
    word_variants = [[]]
    for idx, t in enumerate(raw_toks):
        if t in _DIGIT_WORDS:
            choices = _DIGIT_WORDS[t]
        elif t == "o" and idx > 0 and raw_toks[idx - 1].isdigit():
            choices = ("oh", "o")
        else:
            choices = (t,)
        next_v = []
        for prefix in word_variants[:4]:
            for ch in choices[:2]:
                next_v.append(prefix + [ch])
        word_variants = next_v
    for v in word_variants:
        s_v = " ".join(v)
        if s_v not in out:
            out.append(s_v)
    return out


def _synthesize_forms(term: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Synthesize (exact_spoken_forms, rescore_only_forms, context_gated_forms) for a code/tech term."""
    t = term.strip()
    if not t:
        return (), (), ()
    eng = english_words()
    exact: list[str] = []
    rescore: list[str] = []
    gated: list[str] = []

    def _add(bucket: list[str], form: str) -> None:
        f = " ".join(form.strip().lower().split())
        if len(_alnum(f)) >= 2 and f != t.lower() and f not in bucket:
            bucket.append(f)

    # 1. Explicit symbol-to-spoken-form bidirectional mappings
    # ++ -> plus plus (C++, g++)
    m_pp = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*)\+\+", t)
    if m_pp:
        stem = m_pp.group(1).lower()
        _add(exact, f"{stem} plus plus")
        if stem in _LETTER_HOMOPHONES:
            for h in _LETTER_HOMOPHONES[stem]:
                _add(exact, f"{h} plus plus")

    # # -> sharp (C#, F#)
    m_sharp = re.fullmatch(r"([A-Za-z])#", t)
    if m_sharp:
        stem = m_sharp.group(1).lower()
        _add(exact, f"{stem} sharp")
        if stem in _LETTER_HOMOPHONES:
            for h in _LETTER_HOMOPHONES[stem]:
                _add(rescore, f"{h} sharp")

    # Leading dotfile or extension (.zshrc, .py, .rs, .swift, .toml)
    if t.startswith(".") and len(t) >= 2 and re.fullmatch(r"\.[A-Za-z0-9_-]+", t):
        ext = t[1:].lower()
        _add(exact, f"dot {ext}")
        for alt_ext in _TECH_EXT_SPOKEN.get(ext, ()):
            _add(exact, f"dot {alt_ext}")
        if 2 <= len(ext) <= 5 and ext.isalpha() and ext not in eng:
            _add(rescore, "dot " + " ".join(ext))

    # Dotted filenames / qualified identifiers (lapis.rs, Cargo.toml, biome.json, decimal.Decimal)
    if "." in t and not t.startswith(".") and not t.endswith("."):
        dot_parts = [p for p in t.split(".") if p]
        if len(dot_parts) == 2 and all(re.fullmatch(r"[A-Za-z0-9_-]+", p) for p in dot_parts):
            left_words = " ".join(_split_identifier_parts(dot_parts[0]))
            right_raw = dot_parts[1].lower()
            right_words = " ".join(_split_identifier_parts(dot_parts[1]))
            if left_words and right_words:
                _add(exact, f"{left_words} dot {right_words}")
                for alt_ext in _TECH_EXT_SPOKEN.get(right_raw, ()):
                    _add(exact, f"{left_words} dot {alt_ext}")

    # Leading CLI flags (--no-cache, --dry-run)
    if t.startswith("--") and len(t) >= 4:
        body = " ".join(_split_identifier_parts(t[2:]))
        if body:
            _add(exact, f"dash dash {body}")
            _add(exact, f"double dash {body}")
            _add(rescore, body)

    # Colon-qualified image/package tags (node:20-alpine)
    if ":" in t and not t.startswith(":") and not t.endswith(":"):
        c_parts = [p for p in t.split(":") if p]
        if len(c_parts) == 2:
            left_w = " ".join(_split_identifier_parts(c_parts[0]))
            right_parts = _split_identifier_parts(c_parts[1])
            right_w = " ".join(right_parts)
            if left_w and right_w:
                _add(exact, f"{left_w} colon {right_w}")
                _add(rescore, f"{left_w} {right_w}")
                for dv in _expand_digit_tokens(right_parts):
                    _add(exact, f"{left_w} colon {dv}")
                    _add(rescore, f"{left_w} {dv}")

    # 2. Digit-bearing model / quant / hardware compounds (GPT-4o, LFM3-1.7B, Q4_K_S, FP8, INT8, B200, B300)
    if any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t) and ":" not in t and not t.startswith("."):
        parts = _split_identifier_parts(t)
        d_variants = _expand_digit_tokens(parts)
        has_struct = any(ch in t for ch in "-_.")
        for dv in d_variants:
            toks = dv.split()
            # Explicit multi-token model/quant forms with structure (GPT-4o, LFM3-1.7B, Q4_K_S) are exact-safe
            if has_struct and len(toks) >= 3:
                _add(exact, dv)
            else:
                _add(rescore, dv)
        # Single-letter prefix + number (B200 -> "be 200", "b two hundred")
        m_ln = re.fullmatch(r"([A-Za-z])(\d+)", t)
        if m_ln:
            ltr, num = m_ln.group(1).lower(), m_ln.group(2)
            for h in _LETTER_HOMOPHONES.get(ltr, (ltr,)):
                _add(rescore, f"{h} {num}")
                for nw in _DIGIT_WORDS.get(num, ()):
                    _add(rescore, f"{h} {nw}")
        # 2-letter acronym + digit (FP8 -> "f p 8", "f p eight")
        m_an = re.fullmatch(r"([A-Za-z]{2})(\d+)", t)
        if m_an:
            a2, num = m_an.group(1).lower(), m_an.group(2)
            _add(rescore, f"{a2[0]} {a2[1]} {num}")
            for nw in _DIGIT_WORDS.get(num, ()):
                _add(rescore, f"{a2[0]} {a2[1]} {nw}")

    # 3. CamelCase / PascalCase / snake_case / kebab-case spoken splits & abbreviation expansion
    if not t.startswith((".", "-")) and ":" not in t and "+" not in t and "#" not in t:
        parts = _split_identifier_parts(t)
        if len(parts) >= 2:
            joined = " ".join(parts)
            # Determine if unambiguous enough for exact spoken form vs acoustic rescore only
            has_oov_part = any(p.isalpha() and len(p) >= 3 and p not in eng for p in parts)
            all_common = all(p in eng or p in _COMMON_STOPWORDS_SMALL for p in parts)
            if (len(parts) >= 3 and not all(p in _COMMON_STOPWORDS_SMALL for p in parts)) or (
                has_oov_part and not all_common and len(parts) == 2 and all(len(p) >= 3 for p in parts)
            ):
                _add(exact, joined)
            else:
                _add(rescore, joined)

            # Abbreviation expansions (blockIdx -> "block index", threadIdx -> "thread index")
            for idx_p, p in enumerate(parts):
                for exp in _CODE_ABBREV_EXPANSIONS.get(p, ()):
                    alt_parts = list(parts)
                    alt_parts[idx_p] = exp
                    _add(rescore, " ".join(alt_parts))

            # Single-letter prefix homophones (vLLM -> "v llm", "vee llm"; gRPC -> "g rpc", "gee rpc")
            if len(parts[0]) == 1 and parts[0] in _LETTER_HOMOPHONES:
                rest = " ".join(parts[1:])
                for h in _LETTER_HOMOPHONES[parts[0]]:
                    _add(rescore, f"{h} {rest}")
                if len(parts) == 2 and parts[1].isalpha() and 2 <= len(parts[1]) <= 4 and parts[1] not in eng:
                    _add(rescore, parts[0] + " " + " ".join(parts[1]))

            # Known technical prefixes (cuBLAS -> "cue blas", "q blas", "kublass"; WisprFlow -> "whisper flow")
            if parts[0] == "cu" and len(parts) == 2:
                stem = parts[1]
                for pref in ("cue", "q", "coo", "ku"):
                    _add(rescore, f"{pref} {stem}")
                _add(rescore, f"ku{stem}")
                if stem.endswith("s"):
                    _add(rescore, f"ku{stem}s")  # kublass
            if parts[0] == "wispr":
                _add(rescore, "whisper " + " ".join(parts[1:]))
            if parts[0] == "py" and len(parts) == 2:
                _add(rescore, f"pie {parts[1]}")
            if parts[0] == "nv" and len(parts) == 2:
                _add(rescore, "n v " + " ".join(parts[1]))

    # 4. Single-token technical compounds without CamelCase/underscore (cmux, tmux, kubectl, Pydantic, ILIKE, MLX, LoRA)
    tl = t.lower()
    if t.isalpha() and len(t) >= 3:
        # Context-gated SQL operator ILIKE -> "i like"
        if t == "ILIKE":
            _add(gated, "i like")
        # Single-letter prefix + short tech root (cmux, tmux, curl, etc.)
        if len(t) in (4, 5) and tl not in eng and tl[0] in _LETTER_HOMOPHONES and tl[1:] in ("mux", "url", "make", "sync"):
            root = tl[1:]
            for h in _LETTER_HOMOPHONES[tl[0]]:
                _add(rescore, f"{h} {root}")
        # *ctl suffix (kubectl, systemctl, launchctl) -> "<stem> ctl", "<stem> control", "<stem> cuddle"
        if tl.endswith("ctl") and len(tl) >= 5 and tl not in eng:
            stem = tl[:-3]
            _add(rescore, f"{stem} ctl")
            _add(rescore, f"{stem} control")
            _add(rescore, f"{stem} cuddle")
        # py* tech libraries (Pydantic, PyTorch, pytest)
        if tl.startswith("py") and len(tl) >= 5 and tl not in eng:
            rest = tl[2:]
            _add(rescore, f"py {rest}")
            _add(rescore, f"pie {rest}")
        # Mixed-case LoRA -> "lo ra", "low ra"
        if t == "LoRA":
            _add(rescore, "lo ra")
            _add(rescore, "low ra")
        # Short ALL-CAPS non-English acronyms (MLX, JAX, GPU, TDT, ASR, WER) -> letter-by-letter spacing
        if t.isupper() and 2 <= len(t) <= 4 and tl not in eng:
            _add(rescore, " ".join(tl))

    # Deduplicate rescore against exact
    exact_set = set(exact)
    rescore = [f for f in rescore if f not in exact_set]
    return tuple(exact), tuple(rescore), tuple(gated)


def auto_spoken_forms(term: str) -> tuple[str, ...]:
    """Unambiguous spoken forms automatically synthesized for code/symbol/tech terms."""
    return _synthesize_forms(term)[0]


def auto_rescore_forms(term: str) -> tuple[str, ...]:
    """All spoken aliases (exact + acoustic-rescore-only) synthesized for a code/tech term."""
    exact, rescore, _gated = _synthesize_forms(term)
    return tuple(dict.fromkeys(exact + rescore))


def merge_vocabulary(entries, screen_terms=(), max_terms=ASR_TERM_BUDGET):
    """User entries (VocabEntry, str or {"term", "spoken_forms"}) and this dictation's screen terms -> one deduplicated
    list (case-insensitive on the term; a user entry wins over a screen term and merges its duplicates' spoken
    forms) within the ASR budget: screen terms first up to half the budget, then user entries, then the remaining
    screen terms. Terms with fewer than 2 letters or digits (except symbol-suffixed languages like C++/C#), and
    screen terms that are ordinary English words, are left out."""
    user, order = {}, []
    for e in entries or ():
        e = _entry(e)
        if not _has_valid_term_len(e.term):
            continue
        k = e.term.lower()
        if k in user:
            old = user[k]
            forms = tuple(dict.fromkeys(old.spoken_forms + e.spoken_forms))
            user[k] = VocabEntry(old.term, forms, old.temporary)
        else:
            user[k] = VocabEntry(e.term, e.spoken_forms, False)
            order.append(k)
    screen, seen = [], set(user)
    for t in screen_terms or ():
        t = (t.term if isinstance(t, VocabEntry) else str(t)).strip()
        k = t.lower()
        if not _has_valid_term_len(t) or k in seen or common_word_collision(t):
            continue
        seen.add(k)
        screen.append(VocabEntry(t, (), True))
    if max_terms is None:
        return screen + [user[k] for k in order]
    half = max_terms // 2
    out = screen[:half] + [user[k] for k in order] + screen[half:]
    return out[:max_terms]


def apply_spoken_forms(words, entries):
    """Exact spoken_forms matches (plus unambiguous synthesized symbol/code spoken forms) on the transcript's
    words (str or AlignedWord): the replacements, longest span first, then earliest; a shorter form never splits
    a longer match. Case and edge punctuation are ignored; forms with fewer than 2 letters or digits and words
    that look like URLs, paths or emails never match."""
    texts = [w.text if isinstance(w, AlignedWord) else str(w) for w in words]
    cores = [None if _urlish(t) else _core(t).lower() for t in texts]
    forms = []
    for e in entries or ():
        e = _entry(e)
        all_sf = list(e.spoken_forms) + [
            sf for sf in auto_spoken_forms(e.term) if sf not in {x.lower() for x in e.spoken_forms}
        ]
        is_sharp = bool(re.fullmatch(r"[A-Za-z]#", e.term.strip()))
        for sf in all_sf:
            toks = [_core(x).lower() for x in sf.split()]
            if len(_alnum(sf)) < 2 or not toks or not all(toks):
                continue
            forms.append((toks, e.term, is_sharp))
    hits = []
    for toks, term, is_sharp in forms:
        n = len(toks)
        for i in range(len(texts) - n + 1):
            if cores[i : i + n] == toks:
                if is_sharp and i + n < len(cores) and cores[i + n] in _MUSIC_FOLLOWERS:
                    continue
                hits.append((-n, i, term))
    hits.sort(key=lambda h: (h[0], h[1]))
    used, out = set(), []
    for neg, i, term in hits:
        span = range(i, i - neg)
        if any(j in used for j in span):
            continue
        used.update(span)
        out.append(Replacement(i, i - neg, term))
    return sorted(out, key=lambda r: r.w_start)


def apply_replacements(words, reps):
    """words (str) with each replacement's span as one word: the first word's leading and the last word's trailing
    punctuation around the replacement text."""
    out, prev = [], 0
    for r in sorted(reps, key=lambda r: r.w_start):
        out += words[prev : r.w_start]
        first, last = words[r.w_start], words[r.w_end - 1]
        a = next((i for i, c in enumerate(first) if c.isalnum()), len(first))
        b = next(
            (i for i in range(len(last), 0, -1) if last[i - 1].isalnum()), len(last)
        )
        lead, trail = first[:a], last[b:]
        out.append(lead + r.text + trail)
        prev = r.w_end
    return out + words[prev:]


_DIGRAPHS = (
    ("ph", "f"),
    ("gh", "g"),
    ("ck", "k"),
    ("sh", "S"),
    ("ch", "C"),
    ("th", "T"),
    ("qu", "kw"),
    ("wh", "w"),
)


def consonant_skeleton(s):
    """A rough phonetic key: lowercase letters and digits, common digraphs folded (ph f, ck k, sh, ch, th), c / q k
    (c before e, i, y: s), z s, x ks, then vowels, y, h and w dropped and repeats collapsed."""
    s = "".join(c for c in s.lower() if c.isalnum())
    for a, b in _DIGRAPHS:
        s = s.replace(a, b)
    out = []
    for i, c in enumerate(s):
        if c == "c":
            c = "s" if i + 1 < len(s) and s[i + 1] in "eiy" else "k"
        elif c == "q":
            c = "k"
        elif c == "z":
            c = "s"
        elif c == "x":
            out += ["k", "s"]
            continue
        if c in "aeiouyhw":
            continue
        out.append(c)
    return "".join(c for i, c in enumerate(out) if i == 0 or c != out[i - 1])


def levenshtein(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _match_rank(span_text, span_norm, span_skel, form, form_norm, form_skel):
    """(rank, edits): rank 0, the same letters ignoring spaces / hyphens; 1, within 2 edits (forms of 6+ letters);
    2, consonant skeletons within 1 edit (forms of 5+ consonant sounds). None: no match, a case-only difference
    or an inflection of the form."""
    if span_text.lower() == form.lower():
        return None  # case-only (or already the form): not an acoustic question
    for suf in INFLECTIONS:
        if span_norm.endswith(suf) and span_norm[: -len(suf)] == form_norm:
            return None
    if span_norm == form_norm:
        return 0, 0
    if len(form_norm) >= 6 and abs(len(span_norm) - len(form_norm)) <= 2:
        d = levenshtein(span_norm, form_norm)
        if d <= 2:
            return 1, d
    if len(form_skel) >= 5 and abs(len(span_skel) - len(form_skel)) <= 1:
        d = levenshtein(span_skel, form_skel)
        if d <= 1:
            return 2, d
    return None


_CANDIDATE_INDEX_CACHE = (None, None)


def _candidate_index(entries):
    """Build (or reuse) length-bucketed lookup tables for find_rescore_candidates."""
    global _CANDIDATE_INDEX_CACHE
    norm_entries = tuple(_entry(e) for e in (entries or ()))
    if _CANDIDATE_INDEX_CACHE[0] == norm_entries:
        return _CANDIDATE_INDEX_CACHE[1]
    forms = []
    by_norm = {}
    by_norm_len = {}
    by_skel_len = {}
    by_exact_skel = {}
    for e in norm_entries:
        al_term = _alnum(e.term)
        short_tech = is_short_technical_term(e.term)
        if not e.spoken_forms and not short_tech and (
            len(al_term) < 5 or common_word_collision(e.term)
        ):
            continue
        term_lower = e.term.lower()
        exact_sf, rescore_sf, gated_sf = _synthesize_forms(e.term)
        # (form_text, is_auto_alias, is_context_gated)
        cand_forms = [(e.term, False, False)]
        seen_fl = {term_lower}
        for f in e.spoken_forms:
            fl = f.lower()
            if fl not in seen_fl:
                seen_fl.add(fl)
                cand_forms.append((f, False, False))
        for f in exact_sf + rescore_sf:
            fl = f.lower()
            if fl not in seen_fl:
                seen_fl.add(fl)
                cand_forms.append((f, True, False))
        for f in gated_sf:
            fl = f.lower()
            if fl not in seen_fl:
                seen_fl.add(fl)
                cand_forms.append((f, True, True))
        for f, is_alias, is_gated in cand_forms:
            fn = _alnum(f)
            if len(fn) < 2:
                continue
            fk = consonant_skeleton(f)
            fi = len(forms)
            fn_set = frozenset(fn)
            fk_set = frozenset(fk)
            rec = (
                fi,
                f,
                f.lower(),
                fn,
                fn_set,
                fk,
                fk_set,
                e.term,
                term_lower,
                is_alias,
                is_gated,
                short_tech,
            )
            forms.append(rec)
            by_norm.setdefault(fn, []).append(rec)
            if len(fn) >= 6:
                by_norm_len.setdefault(len(fn), []).append(rec)
            if len(fk) >= 5:
                by_skel_len.setdefault(len(fk), []).append(rec)
            if len(fk) >= 2 and not is_gated:
                by_exact_skel.setdefault(fk, []).append(rec)
    index = (forms, by_norm, by_norm_len, by_skel_len, by_exact_skel)
    _CANDIDATE_INDEX_CACHE = (norm_entries, index)
    return index


def _same_onset(a: str, b: str) -> bool:
    if not a or not b:
        return False
    ca, cb = a[0], b[0]
    if ca == cb:
        return True
    pairs = {("c", "k"), ("k", "c"), ("c", "s"), ("s", "c"), ("f", "p"), ("p", "f"), ("q", "k"), ("k", "q"), ("z", "s"), ("s", "z"), ("j", "g"), ("g", "j")}
    return (ca, cb) in pairs


def find_rescore_candidates(words, entries, max_candidates=16, encode=None, skip=()):
    """Spans of 1-4 words (str or AlignedWord) that sound or spell close to a term or one of its spoken forms ->
    up to max_candidates non-overlapping RescoreCandidate (best match rank, then fewest edits, then longer span,
    then earlier first). A span already spelled as the term (in any case), or holding a word that is, is never a
    candidate.
    encode (text -> token ids) gives the candidate tokens; skip: word indices already replaced. Supports 3-4 char
    non-common-English technical terms (cmux, MLX, CUDA, vLLM, gRPC, LoRA, FP8, B200, etc.) and synthesized
    spoken-form code aliases with common-word collision protection."""
    words = [w if isinstance(w, AlignedWord) else AlignedWord(str(w)) for w in words]
    forms, by_norm, by_norm_len, by_skel_len, by_exact_skel = _candidate_index(entries)
    if not forms:
        return []
    eng = english_words()
    all_cores_lower = {_core(w.text).lower() for w in words if _core(w.text)}
    has_sql_context = bool(all_cores_lower & _SQL_CONTEXT_TOKENS)
    skip = set(skip)
    hits = []
    for i in range(len(words)):
        for n in range(1, 5):
            if i + n > len(words):
                break
            span = words[i : i + n]
            if any(j in skip for j in range(i, i + n)) or any(
                _urlish(w.text) or not _core(w.text) for w in span
            ):
                break
            cores = [_core(w.text).lower() for w in span]
            text = " ".join(_core(w.text) for w in span)
            text_lower = text.lower()
            sn = _alnum(text)
            sn_len = len(sn)
            sn_set = frozenset(sn)
            sk = consonant_skeleton(text)
            sk_len = len(sk)
            sk_set = frozenset(sk)
            span_single_common = n == 1 and (
                cores[0] in _COMMON_STOPWORDS_SMALL or (cores[0].isalpha() and cores[0] in eng)
            )
            span_all_stop = n > 1 and all(c in _COMMON_STOPWORDS_SMALL for c in cores)
            span_has_oov = any(c.isalpha() and c not in eng and c not in _COMMON_STOPWORDS_SMALL for c in cores)
            seen_fi = set()
            # Rank 0: exact _alnum match (including auto-synthesized spoken aliases)
            for rec in by_norm.get(sn, ()):
                (
                    fi, f, f_lower, fn, _fn_set, fk, _fk_set, term, term_lower,
                    is_alias, is_gated, _short_tech,
                ) = rec
                if is_gated and not has_sql_context:
                    continue
                if span_all_stop and not has_sql_context and not any(ch in term for ch in "-_./:"):
                    continue
                if text_lower == term_lower or (n > 1 and term_lower in cores):
                    continue
                # Skip case-only matches for the term itself; allow exact matches against synthesized aliases
                if text_lower == f_lower and not is_alias:
                    continue
                # Never hijack a single common English word via a synthesized alias alone
                if is_alias and span_single_common:
                    continue
                seen_fi.add(fi)
                hits.append((0, 0, -n, i, fi))
            # Rank 1: edit distance <= 2 for forms with len >= 6
            if sn_len >= 4:
                for flen in range(max(6, sn_len - 2), sn_len + 3):
                    for rec in by_norm_len.get(flen, ()):
                        (
                            fi, f, f_lower, fn, fn_set, fk, _fk_set, _term, term_lower,
                            is_alias, is_gated, _short_tech,
                        ) = rec
                        if fi in seen_fi or (is_gated and not has_sql_context):
                            continue
                        if len(sn_set - fn_set) > 2 or len(fn_set - sn_set) > 2:
                            continue
                        if text_lower == term_lower or (n > 1 and term_lower in cores):
                            continue
                        if text_lower == f_lower and not is_alias:
                            continue
                        if any(
                            sn.endswith(suf) and sn[: -len(suf)] == fn
                            for suf in INFLECTIONS
                        ):
                            continue
                        d = levenshtein(sn, fn)
                        if d <= 2:
                            seen_fi.add(fi)
                            hits.append((1, d, -n, i, fi))
            # Rank 2a: exact consonant skeleton match for OOV/fused melds & short tech terms
            # (e.g. "O'Coffer" -> "Okafor", "Rojay" -> "row J", "kooda" -> "CUDA")
            if sk_len >= 2 and n <= 2 and not span_single_common:
                for rec in by_exact_skel.get(sk, ()):
                    (
                        fi, f, f_lower, fn, _fn_set, fk, _fk_set, term, term_lower,
                        is_alias, is_gated, short_tech,
                    ) = rec
                    if fi in seen_fi or is_gated:
                        continue
                    if text_lower == term_lower or (n > 1 and term_lower in cores):
                        continue
                    if text_lower == f_lower and not is_alias:
                        continue
                    if any(sn.endswith(suf) and sn[: -len(suf)] == fn for suf in INFLECTIONS):
                        continue
                    if not _same_onset(sn, fn):
                        continue
                    if abs(sn_len - len(fn)) > max(2, len(fn) // 2):
                        continue
                    # Tight guard: short skeletons (len 2) require OOV span + short tech/multi-word target;
                    # len >= 3 requires OOV span or len(fn) >= 5.
                    if sk_len == 2:
                        if not span_has_oov:
                            continue
                        if not (short_tech or " " in term):
                            continue
                    else:
                        if not span_has_oov and len(fn) < 5:
                            continue
                    seen_fi.add(fi)
                    hits.append((2, 0, -n, i, fi))
            # Rank 2b: consonant skeleton edit distance <= 1 for forms with skeleton len >= 5
            if sk_len >= 4:
                for klen in range(max(5, sk_len - 1), sk_len + 2):
                    for rec in by_skel_len.get(klen, ()):
                        (
                            fi, f, f_lower, fn, _fn_set, fk, fk_set, _term, term_lower,
                            is_alias, is_gated, _short_tech,
                        ) = rec
                        if fi in seen_fi or (is_gated and not has_sql_context):
                            continue
                        if len(sk_set - fk_set) > 1 or len(fk_set - sk_set) > 1:
                            continue
                        if text_lower == term_lower or (n > 1 and term_lower in cores):
                            continue
                        if text_lower == f_lower and not is_alias:
                            continue
                        if any(
                            sn.endswith(suf) and sn[: -len(suf)] == fn
                            for suf in INFLECTIONS
                        ):
                            continue
                        d = levenshtein(sk, fk)
                        if d <= 1:
                            seen_fi.add(fi)
                            hits.append((2, d, -n, i, fi))
    hits.sort()
    used, out = set(), []
    cache = {}
    for _r, _d, neg, i, fi in hits:
        if len(out) >= max_candidates:
            break
        span = range(i, i - neg)
        if any(j in used for j in span):
            continue
        f, f_lower, term = forms[fi][1], forms[fi][2], forms[fi][7]
        first, last = words[i], words[i - neg - 1]
        heard = (
            tuple(t for w in words[i : i - neg - 1] for t in w.all_tokens) + last.tokens
        )
        span_text_lower = " ".join(_core(w.text) for w in words[i : i - neg]).lower()
        # When an auto-synthesized alias matched the heard text verbatim (e.g. "see mux" for "cmux"),
        # prefer scoring the canonical term tokens if the vocabulary can encode them cleanly.
        score_form = f
        if encode is not None:
            if span_text_lower == f_lower and f_lower != term.lower():
                if term not in cache:
                    cache[term] = tuple(encode(term))
                if cache[term]:
                    score_form = term
            if score_form not in cache:
                cache[score_form] = tuple(encode(score_form))
        used.update(span)
        out.append(
            RescoreCandidate(
                i,
                i - neg,
                first.t_start,
                last.t_end,
                first.f_start,
                last.f_end,
                heard,
                cache.get(score_form, ()),
                term,
                score_form,
            )
        )
    return sorted(out, key=lambda c: c.w_start)


def align_words(rows, vocabulary, n_frames, durations=(0, 1, 2, 3, 4), tail_frames=16):
    """The greedy decode's rows (token, duration index, frame, confidence) -> AlignedWord list: a word starts at a
    ▁ piece; its core ends before trailing punctuation pieces; its frames run from its first token to the next
    token after its core (at least one past its last core token; the window's last word: up to tail_frames past
    its last token, within n_frames)."""
    out, starts = (
        [],
        [i for i, r in enumerate(rows) if i == 0 or vocabulary[r[0]].startswith("▁")],
    )
    for k, a in enumerate(starts):
        b = starts[k + 1] if k + 1 < len(starts) else len(rows)
        c = b
        while c > a and not any(ch.isalnum() for ch in vocabulary[rows[c - 1][0]]):
            c -= 1
        text = "".join(vocabulary[r[0]] for r in rows[a:b]).replace("▁", " ").strip()
        if c > a:
            last = rows[c - 1]
            if c < len(rows):
                f_end = rows[c][2]
            else:
                f_end = min(
                    n_frames, last[2] + max(durations[last[1]], 1) + tail_frames
                )
            f_end = max(f_end, last[2] + 1)
        else:
            f_end = rows[a][2]
        out.append(
            AlignedWord(
                text,
                a,
                c,
                rows[a][2],
                f_end,
                tuple(r[0] for r in rows[a:c]),
                tuple(r[0] for r in rows[a:b]),
            )
        )
    return out


def boost_nats(level=None):
    """The per-piece bonus a candidate gets in should_replace: PHONON_VOCAB_BOOST off 0, light 2, normal 2.5
    (default), strong 4; an unknown level is normal."""
    if level is None:
        level = os.environ.get("PHONON_VOCAB_BOOST", "normal")
    return BOOST_LEVELS.get(str(level).strip().lower(), BOOST_LEVELS["normal"])


def rescore_margin(
    score_heard, score_cand, n_pieces, boost_per_piece=2.5, *, short_term=False
):
    """Signed margin in nats above the replacement threshold: (log P(cand) + bonus) - log P(heard).
    Returns None when either score is non-finite. Short 3-4 char technical terms use a stricter
    per-piece bonus cap so acoustic evidence must genuinely support them."""
    if not (math.isfinite(score_heard) and math.isfinite(score_cand)):
        return None
    if short_term:
        eff_boost = min(boost_per_piece, 1.5) * min(max(1, n_pieces), 2)
    else:
        eff_boost = boost_per_piece * n_pieces
    return (score_cand + eff_boost) - score_heard


def should_replace(score_heard, score_cand, n_pieces, boost_per_piece=2.5, *, short_term=False):
    """Take the term when both scores are finite and log P(cand) + bonus >= log P(heard)."""
    diff = rescore_margin(
        score_heard, score_cand, n_pieces, boost_per_piece, short_term=short_term
    )
    return diff is not None and diff >= 0.0
