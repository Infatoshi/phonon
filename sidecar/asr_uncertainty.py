"""Acoustic uncertainty extraction and phonetic candidate grounding between Parakeet ASR and Light refiner.

Pure standard-library Python implementation (zero external runtime dependencies) designed for
Phonon's real-time desktop/mobile dictation pipeline:

1. Parakeet token/word uncertainty extractor (`extract_asr_uncertainty`):
   - Ingests optional token-level acoustic telemetry (entropy confidence, log-probability,
     blank/top-2 margin, timestamps) from parakeet-mlx (`fast_tdt.py`), Metal Parakeet
     (`pa_client.py`), or NeMo TDT hypotheses.
   - Complements acoustic scores with an acoustic-agnostic linguistic anomaly detector
     (general English lexicon + regular inflectional/derivational morphology, truncated OOV
     stutter fragments, bound compound splits, and spoken-symbol anomalies).

2. Typed context harvester & sound-alike phonetic span aligner (`align_phonetic_candidates`):
   - Harvests typed candidates from active vocabulary, variable names, repository filenames,
     and screen text with strict provenance weighting.
   - Aligns 1 to 4 contiguous ASR tokens (never crossing clause boundaries) via general
     English grapheme-to-phoneme normalization, consonant-skeleton alignment, articulatory
     feature edit distance, syllable compatibility, and structural spoken-form equivalences
     (versioned symbols, ordinals, magnitude shorthands, honorifics).
   - Enforces strict digit preservation, common-English-word protection, and sentence-initial
     capitalization guards so near-miss distractors never overwrite ordinary spoken English.

3. Pre-refiner prompt grounding & post-refiner entity verification (`prepare_refiner_inputs`,
   `verify_and_ground_output`):
   - Focuses the refiner's `Vocabulary` line onto acoustically/phonetically grounded
     candidates (pruning zero-match distractors that dilute small-refiner attention) and
     prunes unrelated `On screen` lines while leaving `Before cursor` untouched.
   - Applies unambiguous orthographic/OOV/structural grounding and verifies high-precision
     entity fidelity after refinement, with a post-refiner distractor guard.
"""

from __future__ import annotations

import math
import mmap
import os
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# General English lexicon + morphological recognition (pure stdlib)
# ---------------------------------------------------------------------------

# High-frequency function words, short words (len 1-2 omitted from assets/english_words.txt),
# pronouns, auxiliaries, and common discourse words that are ALWAYS known English and must
# never be flagged as OOV or overwritten by phonetically similar proper-noun distractors.
_CORE_ENGLISH_WORDS: frozenset[str] = frozenset(
    {
        "a", "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "i", "if", "in",
        "is", "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "uh", "um",
        "up", "us", "we",
        "about", "above", "after", "again", "against", "all", "also", "always", "and", "any",
        "app", "apps", "are", "around", "back", "because", "been", "before", "being", "below", "between",
        "both", "but", "call", "came", "can", "come", "could", "day", "days", "did", "does",
        "doing", "done", "down", "during", "each", "either", "else", "end", "even", "ever",
        "every", "few", "find", "first", "for", "four", "from", "get", "give", "going", "good",
        "got", "great", "had", "has", "have", "her", "here", "hers", "him", "his", "how",
        "into", "its", "just", "keep", "know", "last", "less", "let", "like", "line", "little",
        "long", "look", "made", "make", "many", "may", "maybe", "might", "more", "most",
        "much", "must", "near", "need", "never", "new", "next", "not", "now", "off", "okay",
        "old", "once", "one", "only", "open", "other", "our", "ours", "out", "over", "own",
        "part", "people", "place", "please", "put", "quite", "rather", "really", "right",
        "run", "said", "same", "say", "see", "seem", "set", "several", "shall", "she",
        "should", "show", "since", "six", "small", "some", "something", "sometimes", "soon",
        "still", "such", "sure", "take", "tell", "ten", "than", "thank", "thanks", "that",
        "the", "their", "theirs", "them", "then", "there", "these", "they", "thing", "things",
        "think", "third", "this", "those", "though", "three", "through", "time", "today",
        "together", "tomorrow", "too", "two", "under", "until", "use", "used", "using", "very",
        "want", "was", "way", "well", "went", "were", "what", "when", "where", "whether",
        "which", "while", "who", "whole", "whom", "whose", "why", "will", "with", "within",
        "without", "work", "would", "yeah", "year", "years", "yes", "yet", "you", "your",
        "yours", "five", "seven", "eight", "nine", "zero",
        # Ubiquitous consumer/tech words absent from standard word lists that must never be
        # flagged as OOV or overwritten by phonetically similar dictionary terms (e.g. iPhone -> Phonon).
        "iphone", "ipad", "ipod", "imac", "macbook", "airpods", "macos", "ios", "youtube",
        "github", "gmail", "google", "apple", "brita", "wifi", "bluetooth", "emoji", "podcast",
        "slack", "zoom", "figma", "notion", "stripe", "docker", "linux", "ubuntu", "xcode",
        "chrome", "safari", "firefox", "spotify", "netflix", "uber", "reddit", "discord",
        "whatsapp", "instagram", "linkedin", "tiktok",
    }
)

# Function / ultra-common words never matched as phonetic near-miss spans.
_PHONETIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "by",
        "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must",
        "can", "not", "no", "so", "that", "this", "these", "those", "it", "its", "he", "she",
        "we", "they", "you", "i", "me", "my", "our", "your", "his", "her", "their", "them",
        "us", "him", "who", "what", "when", "where", "why", "how", "all", "some", "any",
        "more", "most", "other", "into", "out", "up", "down", "over", "under", "again", "then",
        "once", "here", "there", "just", "now", "only", "very", "too", "also", "about",
        "after", "before", "going", "good", "well", "like", "know", "think", "want", "need",
        "make", "take", "get", "got", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "every", "never", "still", "even", "much", "many", "such",
        "both", "each", "few", "same", "than", "because", "while", "until", "since",
        "really", "actually", "basically", "okay", "yeah", "yes", "hello", "hey", "thanks",
    }
)

# Archaic/bound fragments that modern English never emits standalone after a preposition/prefix
# (e.g. ASR BPE splits like "to morrow" -> "tomorrow", "to gether" -> "together").
_BOUND_SPLIT_FRAGMENTS: frozenset[str] = frozenset({"morrow", "gether", "neath", "tween"})

_DERIVATIONAL_PREFIXES: tuple[str, ...] = (
    "under", "inter", "intra", "super", "multi", "micro", "macro", "hyper", "ultra",
    "over", "anti", "auto", "semi", "post", "meta", "tele", "non", "pre", "sub", "mis",
    "dis", "out", "un", "re", "co", "de", "bi", "tri",
)

_CONTRACTION_SUFFIXES: tuple[str, ...] = (
    "n't", "'re", "'ve", "'ll", "'d", "'m", "'s",
)

_MONTH_WORDS: frozenset[str] = frozenset(
    {
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    }
)

_HONORIFIC_TO_ABBREV: dict[str, str] = {
    "mister": "Mr.",
    "missus": "Mrs.",
    "misses": "Mrs.",
    "doctor": "Dr.",
}

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}

_ORDINAL_WORDS: dict[str, str] = {
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th",
    "sixth": "6th", "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th",
    "eleventh": "11th", "twelfth": "12th", "thirteenth": "13th", "fourteenth": "14th",
    "fifteenth": "15th", "sixteenth": "16th", "seventeenth": "17th", "eighteenth": "18th",
    "nineteenth": "19th", "twentieth": "20th", "twenty-first": "21st", "twenty-second": "22nd",
    "twenty-third": "23rd", "twenty-fourth": "24th", "twenty-fifth": "25th",
    "twenty-sixth": "26th", "twenty-seventh": "27th", "twenty-eighth": "28th",
    "twenty-ninth": "29th", "thirtieth": "30th", "thirty-first": "31st",
}

_PROGRAMMING_FOLLOWERS: frozenset[str] = frozenset(
    {
        "source", "code", "compiler", "compilers", "library", "libraries", "bindings",
        "binding", "header", "headers", "runtime", "extension", "extensions", "program",
        "project", "module", "kernel", "backend", "api", "sdk", "template", "templates",
        "class", "classes", "struct", "syntax", "standard", "abi",
    }
)

_MMAP_WORD_SET_MIN_BYTES = 256 * 1024


class MmapWordSet(AbstractSet[str]):
    """Read-only mmap + binary-search set over a sorted lowercase ASCII word file.

    Avoids materializing ~197k Python str objects (~18.7 MiB dirty heap per process) while
    sharing one clean OS page-cache mapping across sidecars.
    """

    __slots__ = ("_extra", "_len", "_mm", "_size")

    def __init__(self, mm: mmap.mmap, size: int, extra: frozenset[str] = frozenset()) -> None:
        self._mm: mmap.mmap | None = mm
        self._size = size
        self._extra = extra
        self._len: int | None = None

    def close(self) -> None:
        mm = self._mm
        if mm is not None:
            self._mm = None
            mm.close()

    def __del__(self) -> None:
        self.close()

    def _bisect(self, target: bytes) -> bool:
        mm = self._mm
        if mm is None or self._size <= 0:
            return False
        lo, hi = 0, self._size
        while lo < hi:
            mid = (lo + hi) // 2
            prev_nl = mm.rfind(b"\n", lo, mid)
            line_start = lo if prev_nl == -1 else prev_nl + 1
            line_end = mm.find(b"\n", line_start, hi)
            if line_end == -1:
                line_end = hi
            word = mm[line_start:line_end].rstrip(b"\r")
            if word == target:
                return True
            if word < target:
                lo = line_end + 1
            else:
                hi = line_start
        return False

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, str) or not item:
            return False
        if item in self._extra:
            return True
        try:
            target = item.encode("ascii")
        except UnicodeEncodeError:
            return False
        return self._bisect(target)

    def __bool__(self) -> bool:
        return bool(self._extra) or self._size > 0

    def __iter__(self) -> Iterator[str]:
        mm = self._mm
        if mm is not None and self._size > 0:
            pos = 0
            while pos < self._size:
                end = mm.find(b"\n", pos, self._size)
                if end == -1:
                    end = self._size
                raw = mm[pos:end].rstrip(b"\r")
                if raw:
                    yield raw.decode("ascii")
                pos = end + 1
        for word in self._extra:
            if not self._bisect(word.encode("ascii")):
                yield word

    def __len__(self) -> int:
        if self._len is None:
            self._len = sum(1 for _ in self)
        return self._len


def _file_is_sorted_ascii(path: Path) -> bool:
    # Verify every line is non-empty, lowercase, stripped ASCII in non-decreasing byte order
    # before exposing the file through binary search in MmapWordSet (blank lines would look
    # like empty keys to bisection and could hide earlier words).
    prev = b""
    count = 0
    with open(path, "rb") as fh:
        for line in fh:
            word = line.rstrip(b"\r\n")
            if not word:
                return False
            if not word.isascii() or word != word.lower() or word != word.strip() or word < prev:
                return False
            prev = word
            count += 1
    return count > 0


def open_word_set(
    path: str | Path, *, extra: frozenset[str] = frozenset()
) -> AbstractSet[str] | None:
    """Open a lowercase word file as an mmap-backed set when large, or a frozenset when small."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    if not p.is_file():
        return None
    if st.st_size == 0:
        return extra
    if st.st_size >= _MMAP_WORD_SET_MIN_BYTES:
        try:
            if _file_is_sorted_ascii(p):
                with open(p, "rb") as fh:
                    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                return MmapWordSet(mm, st.st_size, extra=extra)
        except OSError:
            pass
    try:
        with open(p, encoding="utf-8") as fh:
            loaded = frozenset(w.strip().lower() for w in fh if w.strip())
        return extra | loaded if extra else loaded
    except OSError:
        return None


_ENGLISH_CACHE: AbstractSet[str] | None = None


def _english_lexicon_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    paths: list[Path] = []
    env_file = os.environ.get("PHONON_ENGLISH_WORDS")
    if env_file:
        paths.append(Path(env_file))
    root = os.environ.get("PHONON_ROOT")
    if root:
        paths.append(Path(root) / "assets" / "english_words.txt")
    paths.extend(
        [
            here.parent / "assets" / "english_words.txt",
            here / "english_words.txt",
            here.parent / "english_words.txt",
        ]
    )
    return paths


def load_english_words(path: str | Path | None = None) -> AbstractSet[str]:
    """Load Phonon's general English word list (lowercase) combined with core function words."""
    global _ENGLISH_CACHE
    if path is not None:
        loaded = open_word_set(path, extra=_CORE_ENGLISH_WORDS)
        return _CORE_ENGLISH_WORDS if loaded is None else loaded

    if _ENGLISH_CACHE is None:
        loaded: AbstractSet[str] = _CORE_ENGLISH_WORDS
        for candidate in _english_lexicon_paths():
            found = open_word_set(candidate, extra=_CORE_ENGLISH_WORDS)
            if found is not None:
                loaded = found
                break
        _ENGLISH_CACHE = loaded
    return _ENGLISH_CACHE


def strip_diacritics(text: str) -> str:
    """Fold Unicode diacritics and smart punctuation to ASCII-compatible characters."""
    if not text:
        return ""
    s = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def is_known_english_word(word: str, lexicon: frozenset[str] | None = None) -> bool:
    """True when `word` is an ordinary English word, contraction, or standard inflection."""
    if not word:
        return False
    lex = load_english_words() if lexicon is None else lexicon
    w = strip_diacritics(word).strip().lower()
    if not w:
        return False
    if w in lex or w in _CORE_ENGLISH_WORDS:
        return True

    # Standard English contractions (e.g., I'll, don't, they're, we've, it's, hasn't).
    for csuf in _CONTRACTION_SUFFIXES:
        if w.endswith(csuf):
            base = w[: -len(csuf)]
            if base in lex or base in _CORE_ENGLISH_WORDS:
                return True
            if csuf == "n't" and base in {"ca", "wo", "sha", "ai", "do", "does", "did", "is", "are", "was", "were", "has", "have", "had", "would", "could", "should", "must", "might", "need", "dare"}:
                return True

    w = w.strip("'")
    if not w or not w.isalpha():
        return False
    if w in lex:
        return True

    # Regular English inflectional morphology (-s, -es, -ies, -ves, -ed, -d, -ied, -ing, -er, -est, -ly).
    def _base_in_lex(stem: str) -> bool:
        if len(stem) < 2:
            return False
        if stem in lex:
            return True
        if (stem + "e") in lex:
            return True
        return bool(len(stem) >= 3 and stem[-1] == stem[-2] and stem[:-1] in lex)

    for suf in ("es", "ed", "ing", "er", "est", "ly", "s", "d"):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and _base_in_lex(w[: -len(suf)]):
            return True

    if w.endswith("ies") and len(w) > 4 and (w[:-3] + "y") in lex:
        return True
    if w.endswith("ied") and len(w) > 4 and (w[:-3] + "y") in lex:
        return True
    if w.endswith("ily") and len(w) > 4 and (w[:-3] + "y") in lex:
        return True
    if w.endswith("ves") and len(w) > 4 and ((w[:-3] + "f") in lex or (w[:-3] + "fe") in lex):
        return True

    # Common productive English prefixes on a valid root (e.g. coordinate, unadapted, multi-).
    for pref in _DERIVATIONAL_PREFIXES:
        if w.startswith(pref) and len(w) - len(pref) >= 4:
            rest = w[len(pref) :]
            if rest in lex:
                return True
            for suf in ("s", "ed", "ing", "er", "ly"):
                if rest.endswith(suf) and len(rest) - len(suf) >= 4 and _base_in_lex(rest[: -len(suf)]):
                    return True

    return False


def common_word_collision(term: str, lexicon: frozenset[str] | None = None) -> bool:
    """True for an ordinary single lowercase English word that must not hijack speech."""
    t = term.strip()
    return bool(t) and t.isalpha() and t.islower() and is_known_english_word(t, lexicon)


# ---------------------------------------------------------------------------
# General English G2P normalization & articulatory phonetic similarity
# ---------------------------------------------------------------------------

_VOWELS = frozenset("aeiou")

_ARTICULATORY_PAIRS: tuple[tuple[str, str, float], ...] = (
    ("T", "t", 0.15),  # th / t (e.g. Thomas/Tomas, Theresa/Teresa)
    ("s", "z", 0.20),
    ("S", "Z", 0.20),
    ("S", "s", 0.25),
    ("S", "C", 0.25),
    ("Z", "z", 0.25),
    ("p", "b", 0.30),
    ("t", "d", 0.30),
    ("k", "g", 0.30),
    ("f", "v", 0.30),
    ("C", "j", 0.30),
    ("g", "j", 0.30),
    ("j", "Z", 0.30),
    ("v", "w", 0.30),
    ("d", "T", 0.30),
    ("m", "n", 0.35),
    ("l", "r", 0.35),
    ("f", "T", 0.35),
    ("k", "C", 0.40),
)

_SUB_COST: dict[tuple[str, str], float] = {}
for _a, _b, _cost in _ARTICULATORY_PAIRS:
    _SUB_COST[(_a, _b)] = _cost
    _SUB_COST[(_b, _a)] = _cost
for _va in "aeiou":
    for _vb in "aeiou":
        if _va != _vb:
            _SUB_COST[(_va, _vb)] = 0.25


def _digits_of(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _alnum_lower(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", strip_diacritics(text).lower())


def phonetic_normalize(text: str) -> str:
    """General English + loanword grapheme-to-phoneme normalization preserving digits."""
    w = _alnum_lower(text)
    if not w:
        return ""
    for prefix, repl in (
        ("kn", "n"),
        ("gn", "n"),
        ("pn", "n"),
        ("wr", "r"),
        ("ps", "s"),
        ("pt", "t"),
        ("wh", "w"),
        ("rh", "r"),
        ("sj", "S"),  # Nordic/Dutch palatalized sj -> /sh/
    ):
        if w.startswith(prefix):
            w = repl + w[len(prefix) :]
            break

    w = w.replace("sch", "S").replace("tch", "C").replace("dge", "j").replace("dg", "j")
    w = re.sub(r"tion", "Sn", w)
    w = re.sub(r"sion", "Zn", w)
    w = re.sub(r"cian", "Sn", w)
    w = re.sub(r"cial", "Sl", w)
    w = re.sub(r"tial", "Sl", w)
    w = re.sub(r"cious", "Ss", w)
    w = re.sub(r"tious", "Ss", w)
    w = w.replace("eigh", "e").replace("igh", "i").replace("augh", "o")
    w = w.replace("ph", "f").replace("sh", "S").replace("ch", "C").replace("th", "T")
    w = w.replace("ck", "k").replace("qu", "kw").replace("x", "ks")
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k").replace("q", "k")
    w = re.sub(r"g(?=[eiy])", "j", w)
    w = re.sub(r"gh(?![aeiou])", "", w)
    w = w.replace("gh", "g")

    # Silent non-initial h (already folded sh/ch/th/ph/gh/sch above).
    if len(w) > 1:
        w = w[0] + w[1:].replace("h", "")
    # Medial/final y behaves phonetically as /i/.
    if len(w) > 1:
        w = w[0] + w[1:].replace("y", "i")

    # General English vowel-digraph folding (ou/ow share the /aU/ diphthong: house/how, out/town).
    for dig, repl in (
        ("oo", "u"), ("ou", "u"), ("ow", "u"), ("ee", "i"), ("ea", "i"),
        ("ie", "i"), ("ei", "i"), ("ai", "e"), ("ay", "e"), ("au", "o"),
        ("aw", "o"), ("oi", "o"), ("oy", "o"), ("ue", "u"), ("ew", "u"), ("oa", "o"),
    ):
        w = w.replace(dig, repl)

    w = re.sub(r"(.)\1+", r"\1", w)
    if len(w) > 3 and w.endswith("e") and w[-2] not in _VOWELS:
        w = w[:-1]
    return w


def consonant_skeleton(text: str) -> str:
    """Initial phoneme plus non-vowel consonants and digits, with repeats collapsed."""
    p = phonetic_normalize(text)
    if not p:
        return ""
    out = [p[0]]
    for ch in p[1:]:
        if ch not in _VOWELS and ch != out[-1]:
            out.append(ch)
    return "".join(out)


def syllable_estimate(text: str) -> int:
    """Rough English syllable count from vowel clusters (minimum 1 for non-empty words)."""
    p = phonetic_normalize(text)
    if not p:
        return 0
    clusters = re.findall(r"[aeiou]+", p)
    return max(1, len(clusters))


def articulatory_distance(a: str, b: str) -> float:
    """Weighted Damerau-Levenshtein distance with articulatory substitution, vowel ins/del, and transposition costs."""
    m, n = len(a), len(b)
    if m == 0:
        return sum(0.45 if ch in _VOWELS else 1.0 for ch in b)
    if n == 0:
        return sum(0.45 if ch in _VOWELS else 1.0 for ch in a)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] + (0.45 if a[i - 1] in _VOWELS else 1.0)
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] + (0.45 if b[j - 1] in _VOWELS else 1.0)
    for i in range(1, m + 1):
        ca = a[i - 1]
        del_cost = 0.45 if ca in _VOWELS else 1.0
        for j in range(1, n + 1):
            cb = b[j - 1]
            ins_cost = 0.45 if cb in _VOWELS else 1.0
            sub = 0.0 if ca == cb else _SUB_COST.get((ca, cb), 1.0)
            best = min(dp[i - 1][j] + del_cost, dp[i][j - 1] + ins_cost, dp[i - 1][j - 1] + sub)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb and ca != cb:
                best = min(best, dp[i - 2][j - 2] + 0.75)
            dp[i][j] = best
    return dp[m][n]


@dataclass(frozen=True)
class PhoneticScore:
    """Decomposed phonetic similarity between an ASR span and a candidate term."""

    score: float
    phonetic_sim: float
    skeleton_sim: float
    onset_match: bool
    digit_match: bool
    syllable_diff: int


def phonetic_similarity(span: str, candidate: str) -> PhoneticScore:
    """Compute articulatory + consonant-skeleton similarity with strict digit preservation."""
    da, db = _digits_of(span), _digits_of(candidate)
    if da != db:
        return PhoneticScore(0.0, 0.0, 0.0, False, False, 99)

    pa, pb = phonetic_normalize(span), phonetic_normalize(candidate)
    sa, sb = consonant_skeleton(span), consonant_skeleton(candidate)
    if not pa or not pb or not sa or not sb:
        return PhoneticScore(0.0, 0.0, 0.0, False, True, 99)

    onset_match = (
        (pa[0] == pb[0])
        or ((pa[0], pb[0]) in _SUB_COST)
        # Palatal glide onset y + vowel vs bare vowel (e.g. Yekaterina / Ekaterina).
        or (pa[0] == "y" and len(pa) > 1 and pa[1] in _VOWELS and pb[0] in _VOWELS)
        or (pb[0] == "y" and len(pb) > 1 and pb[1] in _VOWELS and pa[0] in _VOWELS)
    )
    pdist = articulatory_distance(pa, pb)
    sdist = articulatory_distance(sa, sb)
    psim = max(0.0, 1.0 - pdist / max(len(pa), len(pb)))
    ssim = max(0.0, 1.0 - sdist / max(len(sa), len(sb)))
    syl_diff = abs(syllable_estimate(span) - syllable_estimate(candidate))
    # Light penalty when syllable counts diverge by >= 2 syllables.
    syl_pen = 0.04 * max(0, syl_diff - 1)
    combined = max(0.0, 0.55 * psim + 0.45 * ssim - syl_pen)
    return PhoneticScore(
        score=round(combined, 6),
        phonetic_sim=round(psim, 6),
        skeleton_sim=round(ssim, 6),
        onset_match=onset_match,
        digit_match=True,
        syllable_diff=syl_diff,
    )


# ---------------------------------------------------------------------------
# 1. Parakeet token/word uncertainty extractor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenScore:
    """Per-token or per-word ASR acoustic metadata from MLX, Metal `pa`, or NeMo TDT decoding."""

    text: str
    confidence: float | None = None
    log_prob: float | None = None
    blank_margin: float | None = None
    start_s: float | None = None
    duration_s: float | None = None
    token_id: int | None = None
    alt: str | None = None
    pause_before_ms: int | None = None


@dataclass(frozen=True)
class WordUncertainty:
    """Word-level span carrying combined acoustic and linguistic uncertainty signals."""

    index: int
    raw: str
    core: str
    lead_punct: str
    trail_punct: str
    start_char: int
    end_char: int
    sent_initial: bool
    clause_end: bool
    sent_end: bool
    is_oov: bool
    is_capitalized: bool
    is_all_caps: bool
    has_digit: bool
    has_symbol: bool
    acoustic_confidence: float | None = None
    acoustic_log_prob: float | None = None
    blank_margin: float | None = None
    uncertainty: float = 0.0
    reasons: tuple[str, ...] = ()
    alt: str | None = None
    pause_before_ms: int = 0


@dataclass(frozen=True)
class UtteranceUncertainty:
    """Utterance-level uncertainty profile over aligned words."""

    text: str
    words: tuple[WordUncertainty, ...]
    utterance_score: float | None = None
    score_per_word: float | None = None
    low_confidence_indices: tuple[int, ...] = ()
    compound_split_spans: tuple[tuple[int, int, str], ...] = ()
    stutter_prefix_indices: tuple[int, ...] = ()


def tokens_from_mlx_result(result: Any) -> list[TokenScore]:
    """Extract TokenScore list from a parakeet-mlx AlignedResult or sequence of AlignedToken."""
    raw_tokens: list[Any] = []
    sentences = getattr(result, "sentences", None)
    if sentences is not None:
        for sent in sentences:
            raw_tokens.extend(getattr(sent, "tokens", None) or [])
    elif hasattr(result, "tokens"):
        raw_tokens = list(result.tokens or [])
    elif isinstance(result, Sequence):
        raw_tokens = list(result)

    out: list[TokenScore] = []
    for tok in raw_tokens:
        txt = str(getattr(tok, "text", "") or "")
        conf = getattr(tok, "confidence", None)
        lp = getattr(tok, "log_prob", None)
        bm = getattr(tok, "blank_margin", None)
        if bm is None:
            bm = getattr(tok, "margin", None)
        start = getattr(tok, "start", None)
        dur = getattr(tok, "duration", None)
        tid = getattr(tok, "id", None)
        alt = getattr(tok, "alt", None)
        out.append(
            TokenScore(
                text=txt,
                confidence=float(conf) if conf is not None and math.isfinite(float(conf)) else None,
                log_prob=float(lp) if lp is not None and math.isfinite(float(lp)) else None,
                blank_margin=float(bm) if bm is not None and math.isfinite(float(bm)) else None,
                start_s=float(start) if start is not None else None,
                duration_s=float(dur) if dur is not None else None,
                token_id=int(tid) if tid is not None else None,
                alt=str(alt) if isinstance(alt, str) and alt.strip() else None,
            )
        )
    return out


def tokens_from_pa_rows(
    rows: Sequence[Sequence[Any]],
    vocabulary: Sequence[str],
    *,
    time_ratio: float = 0.08,
    durations: Sequence[int] = (0, 1, 2, 3, 4),
) -> list[TokenScore]:
    """Extract TokenScore list from Metal Parakeet (`pa_client.py`) v1 (4-tuple) or v2 (6-tuple) decode rows."""
    out: list[TokenScore] = []
    n_voc = len(vocabulary)
    for row in rows:
        tid, didx, frame, conf = int(row[0]), int(row[1]), int(row[2]), float(row[3])
        if tid < 0 or tid >= n_voc:
            continue
        piece = vocabulary[tid]
        if piece == "<unk>":
            continue
        txt = piece.replace("\u2581", " ")
        dur_frames = durations[didx] if 0 <= didx < len(durations) else 1
        mg = float(row[4]) if len(row) > 4 and row[4] is not None and math.isfinite(float(row[4])) else None
        alt_txt = None
        if len(row) > 5 and row[5] is not None and (mg is None or mg < 2.2):
            r2 = int(row[5])
            if 0 <= r2 < n_voc and vocabulary[r2] != "<unk>":
                alt_txt = vocabulary[r2].replace("\u2581", " ")
        out.append(
            TokenScore(
                text=txt,
                confidence=conf if math.isfinite(conf) else None,
                blank_margin=mg,
                start_s=round(frame * time_ratio, 4),
                duration_s=round(dur_frames * time_ratio, 4),
                token_id=tid,
                alt=alt_txt,
            )
        )
    return out


def tokens_from_nemo_hypothesis(
    hyp: Any,
    vocabulary: Sequence[str] | None = None,
) -> list[TokenScore]:
    """Extract TokenScore list from a NeMo TDT/RNNT Hypothesis when token scores are present."""
    confs = getattr(hyp, "token_confidence", None)
    word_confs = getattr(hyp, "word_confidence", None)
    y_seq = getattr(hyp, "y_sequence", None)
    text = str(getattr(hyp, "text", "") or "").strip()

    if y_seq is not None and vocabulary is not None:
        ids = [int(x) for x in y_seq]
        conf_list = [float(c) for c in confs] if confs is not None else [None] * len(ids)
        out: list[TokenScore] = []
        for idx, tid in enumerate(ids):
            if 0 <= tid < len(vocabulary):
                piece = vocabulary[tid]
                if piece == "<unk>":
                    continue
                c_val = conf_list[idx] if idx < len(conf_list) else None
                out.append(
                    TokenScore(
                        text=piece.replace("\u2581", " "),
                        confidence=c_val if (c_val is not None and math.isfinite(c_val)) else None,
                        token_id=tid,
                    )
                )
        return out

    if word_confs is not None and text:
        words = text.split()
        w_list = [float(c) for c in word_confs]
        return [
            TokenScore(
                text=(" " + w if i > 0 else w),
                confidence=w_list[i] if i < len(w_list) and math.isfinite(w_list[i]) else None,
            )
            for i, w in enumerate(words)
        ]

    return []


def _opt_float_field(item: Mapping[str, Any], key: str) -> float | None:
    v = item.get(key)
    if v is None:
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def tokens_from_dicts(items: Sequence[Mapping[str, Any]]) -> list[TokenScore]:
    """Parse both legacy subword dicts (`text`, `confidence`, `blank_margin`) and word-level
    ASR telemetry dicts (`word`, `start_s`, `end_s`, `pause_before_ms`, `conf`, `margin`, `alt`)."""
    out: list[TokenScore] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            continue
        raw_text = item.get("text")
        if raw_text is not None and str(raw_text):
            txt = str(raw_text)
        else:
            word = str(item.get("word") or "").strip()
            if not word:
                continue
            txt = (" " + word) if idx > 0 else word
        conf = _opt_float_field(item, "confidence")
        if conf is None:
            conf = _opt_float_field(item, "conf")
        bm = _opt_float_field(item, "blank_margin")
        if bm is None:
            bm = _opt_float_field(item, "margin")
        start_s = _opt_float_field(item, "start_s")
        dur_s = _opt_float_field(item, "duration_s")
        if dur_s is None and start_s is not None:
            end_s = _opt_float_field(item, "end_s")
            if end_s is not None:
                dur_s = max(0.0, end_s - start_s)
        alt_raw = item.get("alt")
        alt = str(alt_raw).strip() if isinstance(alt_raw, str) and alt_raw.strip() else None
        pause_raw = item.get("pause_before_ms")
        pause_ms = int(pause_raw) if isinstance(pause_raw, (int, float)) and not isinstance(pause_raw, bool) else None
        out.append(
            TokenScore(
                text=txt,
                confidence=conf,
                log_prob=_opt_float_field(item, "log_prob"),
                blank_margin=bm,
                start_s=start_s,
                duration_s=dur_s,
                token_id=int(item["token_id"]) if item.get("token_id") is not None else None,
                alt=alt,
                pause_before_ms=pause_ms,
            )
        )
    return out


def _align_token_scores_to_words(
    n_words: int,
    words_raw: Sequence[str],
    tokens: Sequence[TokenScore] | None,
) -> list[tuple[float | None, float | None, float | None, str | None, int]]:
    """Group BPE/word TokenScore items onto whitespace words -> (min_conf, min_lp, min_margin, alt, pause_ms)."""
    empty: list[tuple[float | None, float | None, float | None, str | None, int]] = [
        (None, None, None, None, 0)
    ] * n_words
    if not tokens or n_words == 0:
        return empty

    # Group tokens into words at leading whitespace (SentencePiece ▁ -> ' ').
    grouped: list[list[TokenScore]] = []
    for tok in tokens:
        if not tok.text:
            continue
        if not grouped or tok.text[0].isspace():
            grouped.append([tok])
        else:
            grouped[-1].append(tok)

    # Filter empty whitespace-only groups.
    grouped = [g for g in grouped if "".join(t.text for t in g).strip()]
    if not grouped:
        return empty

    def _agg(group: Sequence[TokenScore]) -> tuple[float | None, float | None, float | None, str | None, int]:
        cs = [t.confidence for t in group if t.confidence is not None]
        lps = [t.log_prob for t in group if t.log_prob is not None]
        bms = [t.blank_margin for t in group if t.blank_margin is not None]
        alts = [t.alt for t in group if t.alt]
        pause_ms = int(group[0].pause_before_ms or 0)
        return (
            min(cs) if cs else None,
            min(lps) if lps else None,
            min(bms) if bms else None,
            alts[0] if alts else None,
            pause_ms,
        )

    if len(grouped) == n_words:
        return [_agg(g) for g in grouped]

    # Greedy text-aligned fallback when token grouping differs slightly from whitespace splitting.
    result = list(empty)
    gi = 0
    for wi, raw in enumerate(words_raw):
        w_al = _alnum_lower(raw)
        if not w_al:
            continue
        best_gi = None
        for probe in range(gi, min(len(grouped), gi + 4)):
            g_al = _alnum_lower("".join(t.text for t in grouped[probe]))
            if g_al == w_al or (g_al and (g_al in w_al or w_al in g_al)):
                best_gi = probe
                break
        if best_gi is not None:
            result[wi] = _agg(grouped[best_gi])
            gi = best_gi + 1
    return result


_LEAD_PUNCT_RE = re.compile(r'^[^\w$£€¥@#]*')
_TRAIL_PUNCT_RE = re.compile(r'[^\w+%#]*$')


def _split_word_parts(raw: str) -> tuple[str, str, str]:
    """Split a raw whitespace token into (lead_punct, core, trail_punct)."""
    if not raw:
        return "", "", ""
    lm = _LEAD_PUNCT_RE.match(raw)
    lead = lm.group(0) if lm else ""
    rest = raw[len(lead) :]
    if not rest:
        return raw, "", ""
    tm = _TRAIL_PUNCT_RE.search(rest)
    trail = tm.group(0) if tm else ""
    core = rest[: len(rest) - len(trail)] if trail else rest
    return lead, core, trail


def extract_asr_uncertainty(
    text: str,
    *,
    tokens: Sequence[TokenScore] | None = None,
    utterance_score: float | None = None,
    lexicon: frozenset[str] | None = None,
    low_conf_threshold: float = 0.72,
    low_margin_threshold: float = 1.5,
) -> UtteranceUncertainty:
    """Build a word-level acoustic + linguistic uncertainty profile for an ASR transcript."""
    if not text or not text.strip():
        return UtteranceUncertainty(
            text=text or "",
            words=(),
            utterance_score=utterance_score,
            score_per_word=None,
        )

    lex = load_english_words() if lexicon is None else lexicon
    matches = list(re.finditer(r"\S+", text))
    raws = [m.group(0) for m in matches]
    aligned_ac = _align_token_scores_to_words(len(raws), raws, tokens)

    # First pass: parse lexical properties.
    parsed: list[dict[str, Any]] = []
    prev_sent_end = True
    for idx, m in enumerate(matches):
        raw = m.group(0)
        lead, core, trail = _split_word_parts(raw)
        clause_end = any(ch in trail for ch in ".?!,;:")
        sent_end = any(ch in trail for ch in ".?!")
        alpha_only = re.sub(r"[^A-Za-z']", "", core)
        has_digit = any(ch.isdigit() for ch in core)
        has_symbol = any(ch in core for ch in "._/-+@:")
        is_cap = bool(core) and core[0].isupper()
        alpha_chars = [ch for ch in core if ch.isalpha()]
        is_all_caps = len(alpha_chars) >= 2 and all(ch.isupper() for ch in alpha_chars)

        if alpha_only and not has_digit and not has_symbol:
            oov = not is_known_english_word(alpha_only, lex)
        else:
            oov = False

        parsed.append(
            {
                "index": idx,
                "raw": raw,
                "core": core,
                "lead": lead,
                "trail": trail,
                "start": m.start(),
                "end": m.end(),
                "sent_initial": prev_sent_end,
                "clause_end": clause_end,
                "sent_end": sent_end,
                "is_oov": oov,
                "is_cap": is_cap,
                "is_all_caps": is_all_caps,
                "has_digit": has_digit,
                "has_symbol": has_symbol,
                "ac_conf": aligned_ac[idx][0],
                "ac_lp": aligned_ac[idx][1],
                "ac_bm": aligned_ac[idx][2],
                "ac_alt": aligned_ac[idx][3],
                "pause_ms": aligned_ac[idx][4],
            }
        )
        prev_sent_end = sent_end

    # Compute acoustic confidence baseline across utterance for relative drops.
    valid_confs = [p["ac_conf"] for p in parsed if p["ac_conf"] is not None]
    median_conf: float | None = None
    if valid_confs:
        s_confs = sorted(valid_confs)
        median_conf = s_confs[len(s_confs) // 2]

    # Detect truncated OOV stutter prefixes (e.g., "Indepe Independent") & bound compound splits ("to morrow").
    stutter_indices: list[int] = []
    compound_splits: list[tuple[int, int, str]] = []
    split_word_idxs: set[int] = set()

    for i in range(len(parsed) - 1):
        a = parsed[i]
        b = parsed[i + 1]
        if a["clause_end"]:
            continue
        ca, cb = a["core"], b["core"]
        if not (ca.isalpha() and cb.isalpha()):
            continue
        la, lb = ca.lower(), cb.lower()

        # Truncated OOV stutter prefix: OOV alpha token (len >= 3) that is a strict prefix of next word.
        if (
            a["is_oov"]
            and not a["is_all_caps"]
            and len(la) >= 3
            and len(lb) >= len(la) + 2
            and lb.startswith(la)
        ):
            stutter_indices.append(i)
            continue

        # Unambiguous bound/archaic split: w1 + w2 is known English AND w2 is a non-standalone bound fragment
        # (or one half is OOV lowercase alpha and joined word is in the core lexicon).
        joined = la + lb
        if lb in _BOUND_SPLIT_FRAGMENTS and la in {"to", "be", "al", "in", "un"} and joined in lex:
            merged = (ca[0] + joined[1:]) if ca[0].isupper() else joined
            compound_splits.append((i, i + 2, merged))
            split_word_idxs.update((i, i + 1))
        elif (
            len(la) >= 2
            and len(lb) >= 3
            and not a["is_cap"]
            and not b["is_cap"]
            and (a["is_oov"] or b["is_oov"])
            and joined in lex
        ):
            compound_splits.append((i, i + 2, joined))
            split_word_idxs.update((i, i + 1))

    # Build final WordUncertainty objects with combined [0, 1] uncertainty score.
    word_objs: list[WordUncertainty] = []
    low_conf_indices: list[int] = []
    stutter_set = set(stutter_indices)

    for p in parsed:
        score = 0.0
        reasons: list[str] = []
        conf = p["ac_conf"]
        bm = p["ac_bm"]
        lp = p["ac_lp"]

        if conf is not None:
            if conf < low_conf_threshold:
                score = max(score, min(1.0, 1.0 - conf))
                reasons.append("low_acoustic_conf")
            elif median_conf is not None and conf < median_conf - 0.15:
                score = max(score, min(1.0, 0.55 + (median_conf - conf)))
                reasons.append("relative_conf_drop")

        if bm is not None and bm < low_margin_threshold:
            score = max(score, min(1.0, 0.55 + 0.30 * max(0.0, 1.0 - bm / low_margin_threshold)))
            reasons.append("low_blank_margin")

        if lp is not None and lp < -1.5:
            score = max(score, min(1.0, 0.45 + min(0.45, (-lp - 1.5) / 5.0)))
            reasons.append("low_token_logprob")

        if p["is_oov"]:
            score = max(score, 0.65)
            reasons.append("oov")

        if p["index"] in stutter_set:
            score = max(score, 0.90)
            reasons.append("stutter_prefix")

        if p["index"] in split_word_idxs:
            score = max(score, 0.80)
            reasons.append("bound_compound_split")

        if p["is_cap"] and not p["sent_initial"] and not p["is_oov"]:
            # Mid-sentence capitalized words carry elevated entity-grounding relevance (not high error alone).
            score = max(score, 0.25)

        if score >= 0.50:
            low_conf_indices.append(p["index"])

        word_objs.append(
            WordUncertainty(
                index=p["index"],
                raw=p["raw"],
                core=p["core"],
                lead_punct=p["lead"],
                trail_punct=p["trail"],
                start_char=p["start"],
                end_char=p["end"],
                sent_initial=p["sent_initial"],
                clause_end=p["clause_end"],
                sent_end=p["sent_end"],
                is_oov=p["is_oov"],
                is_capitalized=p["is_cap"],
                is_all_caps=p["is_all_caps"],
                has_digit=p["has_digit"],
                has_symbol=p["has_symbol"],
                acoustic_confidence=conf,
                acoustic_log_prob=lp,
                blank_margin=bm,
                uncertainty=round(score, 4),
                reasons=tuple(reasons),
                alt=p["ac_alt"],
                pause_before_ms=p["pause_ms"],
            )
        )

    spw: float | None = None
    if utterance_score is not None and word_objs:
        spw = round(float(utterance_score) / max(1, len(word_objs)), 4)

    return UtteranceUncertainty(
        text=text,
        words=tuple(word_objs),
        utterance_score=utterance_score,
        score_per_word=spw,
        low_confidence_indices=tuple(low_conf_indices),
        compound_split_spans=tuple(compound_splits),
        stutter_prefix_indices=tuple(stutter_indices),
    )


# ---------------------------------------------------------------------------
# 2. Typed context candidate harvesting & phonetic span alignment
# ---------------------------------------------------------------------------

_SOURCE_PRIORITY: dict[str, int] = {
    "vocab": 4,
    "variable_name": 3,
    "repo_file": 2,
    "on_screen": 1,
}


@dataclass(frozen=True)
class ContextCandidate:
    """Typed context term harvested from vocabulary, IDE symbols, files, or screen text."""

    text: str
    source: str  # "vocab" | "variable_name" | "repo_file" | "on_screen"
    kind: str  # "code_identifier" | "acronym" | "hyphenated" | "ordinal_numeric" | "proper_noun" | "common_word"
    source_priority: int = 1


def _classify_candidate_kind(term: str, lexicon: frozenset[str]) -> str:
    t = term.strip()
    if not t:
        return "common_word"
    if re.fullmatch(r"\d+(?:st|nd|rd|th)|\d+[kKmM]|v\d+(?:\.\d+)*", t):
        return "ordinal_numeric"
    if any(ch in t for ch in "_./+:@"):
        return "code_identifier"
    if any(ch.isupper() for ch in t[1:]) and any(ch.islower() for ch in t):
        return "code_identifier"
    if "-" in t:
        return "hyphenated"
    alpha_chars = [ch for ch in t if ch.isalpha()]
    if len(alpha_chars) >= 2 and all(ch.isupper() for ch in alpha_chars):
        return "acronym"
    if any(ch.isdigit() for ch in t):
        return "code_identifier"
    if t[0].isupper():
        return "proper_noun"
    if common_word_collision(t, lexicon):
        return "common_word"
    return "proper_noun"


def _is_salient_screen_token(tok: str, lexicon: frozenset[str]) -> bool:
    """Only harvest genuinely technical/code/OOV identifiers from uncurated screen/var/file text."""
    t = tok.strip()
    if len(t) < 3:
        return False
    # Reject regex/punctuation artifacts (e.g. 'language.+', 'foo.*', 'a..b') while keeping 'C++' / 'C#'.
    if re.search(r"[.+/*-]{2,}$", t) and not re.fullmatch(r"[A-Za-z]\+\+", t):
        return False
    if t.endswith(("+", "-", "/", ".", "_")) and not re.fullmatch(r"[A-Za-z]\+\+", t):
        return False
    if common_word_collision(t, lexicon):
        return False
    # Reject ALL-CAPS ordinary English words (e.g. SQL keywords 'FOR', 'AND', 'USE', 'SCAN', 'GROUP', 'MISSING').
    if t.isupper() and t.isalpha() and is_known_english_word(t.lower(), lexicon):
        return False
    # Code identifiers: snake_case, camelCase, dotted filename, hyphenated tech term, or digits+letters.
    if "_" in t or "/" in t or "+" in t or "#" in t:
        return True
    if "." in t and re.search(r"[A-Za-z]\.[A-Za-z]", t):
        return True
    if any(ch.isupper() for ch in t[1:]) and any(ch.islower() for ch in t):
        return True
    if len(t) >= 3 and t.isupper() and t.isalpha():
        return True
    if any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t):
        return True
    if "-" in t and len(t) >= 5 and all(p for p in t.split("-")):
        return True
    # Non-English OOV capitalized proper name (len >= 5).
    return bool(len(t) >= 5 and t[0].isupper() and t.isalpha() and not is_known_english_word(t, lexicon))


def harvest_context_candidates(
    *,
    vocab: Sequence[str] = (),
    variable_names: Sequence[str] = (),
    repo_files: Sequence[str] = (),
    on_screen: str = "",
    lexicon: frozenset[str] | None = None,
) -> list[ContextCandidate]:
    """Build a deduplicated typed candidate pool ordered by provenance priority."""
    lex = load_english_words() if lexicon is None else lexicon
    by_key: dict[str, ContextCandidate] = {}

    def _register(raw_term: str, source: str, *, require_salient: bool) -> None:
        t = raw_term.strip()
        if not t:
            return
        if require_salient and not _is_salient_screen_token(t, lex):
            return
        key = t.lower()
        prio = _SOURCE_PRIORITY.get(source, 1)
        kind = _classify_candidate_kind(t, lex)
        existing = by_key.get(key)
        if existing is None or prio > existing.source_priority:
            by_key[key] = ContextCandidate(text=t, source=source, kind=kind, source_priority=prio)

    for term in vocab or ():
        if isinstance(term, str):
            _register(term, "vocab", require_salient=False)

    for var in variable_names or ():
        if isinstance(var, str):
            _register(var, "variable_name", require_salient=True)

    for fpath in repo_files or ():
        if isinstance(fpath, str) and fpath.strip():
            cleaned = fpath.strip()
            base = cleaned.rsplit("/", 1)[-1]
            _register(base, "repo_file", require_salient=True)
            if "/" in cleaned:
                _register(cleaned, "repo_file", require_salient=True)

    if on_screen:
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_./+-]*", on_screen):
            tok_clean = tok.strip(".-_/")
            if tok_clean:
                _register(tok_clean, "on_screen", require_salient=True)

    return sorted(by_key.values(), key=lambda c: (-c.source_priority, c.text.lower()))


@dataclass(frozen=True)
class SpanAlignment:
    """Alignment of an ASR word span [w_start, w_end) to a typed context candidate."""

    w_start: int
    w_end: int
    heard_text: str
    candidate: ContextCandidate
    tier: str  # "strong" | "hint"
    match_kind: str
    score: float
    replacement_text: str  # Canonical replacement preserving structural context (e.g., "$3K", "Mrs.")


def _strip_possessive_core(core: str) -> tuple[str, str]:
    """Return (base, possessive_suffix) e.g. ("mom", "'s") or ("O'Coffer", "")."""
    c = strip_diacritics(core)
    if len(c) > 2 and c.lower().endswith("'s"):
        return core[:-2], core[-2:]
    return core, ""


def _hyphen_part_phonetic_match(span_cores: Sequence[str], cand_text: str) -> float:
    """Part-by-part phonetic match for 2-word spans against 2-part hyphenated candidates (e.g. 'house two' -> 'how-to')."""
    parts = [p for p in cand_text.split("-") if p]
    if len(parts) != 2 or len(span_cores) != 2:
        return 0.0

    def _norm_homophone(w: str) -> str:
        low = w.lower()
        if low in ("two", "too", "to"):
            return "tu"
        if low in ("four", "for", "fore"):
            return "for"
        if low in ("won", "one"):
            return "wun"
        return phonetic_normalize(w)

    scores: list[float] = []
    for sw, cp in zip(span_cores, parts):
        if _digits_of(sw) != _digits_of(cp):
            return 0.0
        pa, pb = _norm_homophone(sw), _norm_homophone(cp)
        if not pa or not pb:
            return 0.0
        if not (pa[0] == pb[0] or (pa[0], pb[0]) in _SUB_COST):
            return 0.0
        dist = articulatory_distance(pa, pb)
        sim = max(0.0, 1.0 - dist / max(len(pa), len(pb)))
        scores.append(sim)

    # Require one part to be near-exact (>= 0.90) and the other close (>= 0.65).
    lo, hi = min(scores), max(scores)
    if hi >= 0.90 and lo >= 0.65:
        return round(0.5 * (lo + hi), 6)
    return 0.0


def _match_single_candidate(
    cand: ContextCandidate,
    words: Sequence[WordUncertainty],
    lexicon: frozenset[str],
    all_vocab_lowers: frozenset[str],
) -> list[SpanAlignment]:
    """Find all non-overlapping span alignments for one candidate against the utterance words."""
    c_text = cand.text.strip()
    if not c_text or not words:
        return []

    c_al = _alnum_lower(c_text)
    c_low = c_text.lower()
    c_digits = _digits_of(c_text)
    c_has_special_sym = any(ch in c_text for ch in "+#")
    cand_common_lower = common_word_collision(c_text, lexicon)
    # Candidates only from uncurated screen/var/file never override via fuzzy phonetics alone unless strong OOV.
    from_vocab = cand.source == "vocab"

    n_words = len(words)
    hits: list[tuple[int, float, int, int, str, str]] = []  # (prio, score, i, j, kind, repl)

    m_ver = re.fullmatch(r"v(\d+(?:\.\d+)*)", c_text, re.IGNORECASE)
    m_ord = re.fullmatch(r"(\d+)(st|nd|rd|th)", c_low)
    m_mag = re.fullmatch(r"(\d+)([kKmM])", c_text)
    m_lang_sym = re.fullmatch(r"([A-Za-z])(\+\+|#)", c_text)

    for i in range(n_words):
        w0 = words[i]
        c0 = w0.core
        if not c0:
            continue
        c0_low = c0.lower()

        # --- Structural spoken-form equivalences (vocab-grounded) ---
        if from_vocab:
            # 1. Version shorthand: "version 5" / "version five" / "ver 5" -> "v5"
            if m_ver and c0_low in ("version", "ver", "v") and i + 1 < n_words and not w0.clause_end:
                nxt_low = words[i + 1].core.lower()
                nxt_num = _NUMBER_WORDS.get(nxt_low, nxt_low)
                if nxt_num == m_ver.group(1):
                    hits.append((10, 0.99, i, i + 2, "strong_version", c_text))

            # 2. Spoken ordinal / date ordinal: "twelfth" -> "12th", "November 14" -> "November 14th"
            if m_ord:
                num_part = m_ord.group(1)
                if _ORDINAL_WORDS.get(c0_low) == c_low:
                    hits.append((10, 0.99, i, i + 1, "strong_ordinal_word", c_text))
                elif c0_low == num_part and i > 0 and not words[i - 1].clause_end:
                    prev_low = words[i - 1].core.lower()
                    if prev_low in _MONTH_WORDS or prev_low in ("the", "on"):
                        hits.append((10, 0.98, i, i + 1, "strong_ordinal_date", c_text))

            # 3. Magnitude shorthand: "$3,000" / "3000" -> "$3K" / "3K"
            if m_mag:
                mult = 1000 if m_mag.group(2).lower() == "k" else 1_000_000
                target_val = str(int(m_mag.group(1)) * mult)
                currency_prefix = c0[0] if c0[:1] in "$£€¥" else ""
                c0_num = re.sub(r"[,$£€¥]", "", c0)
                if c0_num == target_val:
                    hits.append((10, 0.98, i, i + 1, "strong_magnitude", currency_prefix + c_text))

            # 4. Spoken English honorific before capitalized surname: "missus Okefor" -> "Mrs."
            if c0_low in _HONORIFIC_TO_ABBREV:
                abbrev = _HONORIFIC_TO_ABBREV[c0_low]
                if (
                    abbrev.rstrip(".").lower() == c_low.rstrip(".")
                    and i + 1 < n_words
                    and not w0.clause_end
                    and words[i + 1].is_capitalized
                ):
                    # Respect whether candidate carries trailing dot (standard English uses "Mr."/"Mrs."/"Dr.").
                    hits.append((10, 0.99, i, i + 1, "strong_honorific", abbrev))

            # 5. Symbol-suffixed programming language: "C source" -> "C++ source" when "C++" in vocab & "C" not in vocab.
            if (
                m_lang_sym
                and c0 == m_lang_sym.group(1)
                and m_lang_sym.group(1).lower() not in all_vocab_lowers
                and i + 1 < n_words
                and not w0.clause_end
                and words[i + 1].core.lower() in _PROGRAMMING_FOLLOWERS
            ):
                hits.append((9, 0.96, i, i + 1, "strong_lang_symbol", c_text))

        # 6. Letter-digit glued acronym prefix: "PR4821" -> "PR 4821" (when acronym in vocab & glued form is not).
        if cand.kind == "acronym" and len(c_text) >= 2 and c_text.isalpha():
            m_glue = re.fullmatch(r"([A-Za-z]{2,6})(\d+)", c0)
            if m_glue and m_glue.group(1).upper() == c_text.upper() and c0_low not in all_vocab_lowers:
                if from_vocab and len(m_glue.group(2)) >= 3 and m_glue.group(1).isupper():
                    hits.append((9, 0.97, i, i + 1, "strong_glued_acronym", f"{c_text} {m_glue.group(2)}"))
                else:
                    hits.append((6, 0.94, i, i + 1, "hint_glued_acronym", c_text))

        # 7. Pluralized acronym: "BMIs" -> hint "BMI"
        if (
            cand.kind == "acronym"
            and len(c_text) >= 2
            and c_text.isalpha()
            and c0.endswith("s")
            and len(c0) == len(c_text) + 1
            and c0[:-1].upper() == c_text.upper()
        ):
            hits.append((6, 0.95, i, i + 1, "hint_acronym_plural", c_text))

        # --- Multi-token span matching (1 to 4 contiguous tokens within a clause) ---
        for span_len in range(1, 5):
            j = i + span_len
            if j > n_words:
                break
            if span_len > 1 and words[j - 2].clause_end:
                break

            span_words = words[i:j]
            if not all(w.core for w in span_words):
                break

            # Check full raw cores first (so dotted extensions like "billing.t's" match "billing.ts"
            # before possessive stripping), then possessive-stripped cores (so "mom's" matches "Mom").
            span_cores = [w.core for w in span_words]
            raw_span_text = " ".join(span_cores)
            raw_span_al = _alnum_lower(raw_span_text)
            if (
                raw_span_al == c_al
                and raw_span_text != c_text
                and not (c_has_special_sym and len(c_al) <= 2 and c_text.lower() not in raw_span_text.lower())
                and ("." in c_text or "/" in c_text)
                and re.fullmatch(r"[A-Za-z0-9]+(?:[./_-][A-Za-z0-9]+)+", c_text)
            ):
                hits.append((10, 0.99, i, j, "strong_alnum_fold", c_text))
                continue

            # Strip trailing possessive 's on final token for matching (preserved on replacement).
            last_base, poss_suf = _strip_possessive_core(span_cores[-1])
            eff_cores = span_cores[:-1] + [last_base]
            if not last_base:
                continue

            span_text = " ".join(eff_cores)
            span_al = _alnum_lower(span_text)
            if not span_al:
                continue

            # Exact / case-variant / alnum-folded match (guard 1-char '+'/'#' terms like "C++" vs "C").
            if span_al == c_al and not (c_has_special_sym and len(c_al) <= 2 and c_text.lower() not in span_text.lower()):
                if span_text == c_text:
                    hits.append((11, 1.00, i, j, "exact", c_text + poss_suf))
                elif span_text.lower() == c_low:
                    # Single ordinary English word matching TitleCase or ALL-CAPS term (e.g. "starting"->"Starting",
                    # "app"->"App", "for"->"FOR") stays hint-tier so the refiner uses grammar/context;
                    # non-English acronyms, CamelCase, and OOV proper names are strong!
                    is_plain_eng = (
                        span_len == 1
                        and not (any(ch.isupper() for ch in c_text[1:]) and any(ch.islower() for ch in c_text))
                        and not any(ch in c_text for ch in "-_./+:")
                        and is_known_english_word(eff_cores[0], lexicon)
                    )
                    if is_plain_eng:
                        hits.append((6, 0.96, i, j, "hint_case_common", c_text + poss_suf))
                    else:
                        hits.append((10, 0.99, i, j, "strong_case_variant", c_text + poss_suf))
                else:
                    # Multi-token or internal-separator-folded match (e.g. "short staffed" -> "short-staffed",
                    # "calculate prorated amount" -> "calculateProratedAmount", "MECFS" -> "ME/CFS").
                    # Anti-snap guard: a multi-word span of pure stopwords ("I like") must NOT deterministically
                    # fold into a separator-free ALL-CAPS term ("ILIKE"); demote to hint so LFM3 uses context.
                    all_stop_fold = (
                        span_len > 1
                        and all(ec.lower() in _PHONETIC_STOPWORDS for ec in eff_cores)
                        and not any(ch in c_text for ch in "-_./:")
                    )
                    valid_single_fold = (
                        span_len == 1
                        and (
                            re.fullmatch(r"[A-Za-z0-9]+(?:[./_-][A-Za-z0-9]+)+", c_text) is not None
                            or (any(ch.isupper() for ch in c_text[1:]) and any(ch.islower() for ch in c_text))
                        )
                    )
                    if all_stop_fold:
                        hits.append((4, 0.90, i, j, "hint_alnum_fold", c_text + poss_suf))
                    elif span_len > 1 or valid_single_fold:
                        hits.append((10, 0.99, i, j, "strong_alnum_fold", c_text + poss_suf))
                continue

            # Spoken symbol & dotted-filename folding (e.g. "dot zshrc" -> ".zshrc", "cargo dot toml" -> "Cargo.toml",
            # "dash dash no cache" -> "--no-cache", "c plus plus" -> "C++", "node colon 20 alpine" -> "node:20-alpine").
            if span_len >= 2 and any(ch in c_text for ch in "+#.-:"):
                sym_parts = [ec.lower() for ec in eff_cores]
                if c_text.startswith(".") and sym_parts[0] == "dot":
                    rest_sym = "".join(sym_parts[1:])
                    if rest_sym == c_al or (c_text.lower() == ".py" and rest_sym == "pie"):
                        hits.append((10, 0.99, i, j, "strong_spoken_symbol", c_text + poss_suf))
                        continue
                elif "." in c_text and "dot" in sym_parts[1:-1]:
                    dot_idx = sym_parts.index("dot")
                    left_s = _alnum_lower("".join(sym_parts[:dot_idx]))
                    right_s = _alnum_lower("".join(sym_parts[dot_idx + 1 :]))
                    c_left, c_right = (_alnum_lower(p) for p in c_text.split(".", 1))
                    if left_s == c_left and (right_s == c_right or (c_right == "py" and right_s == "pie")):
                        hits.append((10, 0.99, i, j, "strong_spoken_symbol", c_text + poss_suf))
                        continue
                elif c_text.startswith("--") and (
                    sym_parts[:2] == ["dash", "dash"] or sym_parts[:2] == ["double", "dash"]
                ):
                    if _alnum_lower("".join(sym_parts[2:])) == c_al:
                        hits.append((10, 0.99, i, j, "strong_spoken_symbol", c_text + poss_suf))
                        continue
                elif ":" in c_text and "colon" in sym_parts[1:-1]:
                    col_idx = sym_parts.index("colon")
                    norm_after = [
                        _ORDINAL_WORDS.get(w, _NUMBER_WORDS.get(w, w))
                        for w in sym_parts[col_idx + 1 :]
                    ]
                    if _alnum_lower("".join(sym_parts[:col_idx]) + "".join(norm_after)) == c_al:
                        hits.append((10, 0.99, i, j, "strong_spoken_symbol", c_text + poss_suf))
                        continue

            # Number-word normalized alnum fold (e.g. "twenty Alpine" -> "20-alpine", "G P T one" -> "GPT-1").
            if c_digits and span_len >= 1 and from_vocab:
                norm_parts = [
                    _ORDINAL_WORDS.get(w.lower(), _NUMBER_WORDS.get(w.lower(), w.lower()))
                    for w in eff_cores
                ]
                if _alnum_lower("".join(norm_parts)) == c_al:
                    hits.append((10, 0.98, i, j, "strong_num_fold", c_text + poss_suf))
                    continue

            # Hyphenated compound 2-word phonetic match (e.g. "house two" -> "how-to").
            # Promote to strong ONLY when one part is exact homophone (>=0.95), combined >=0.82,
            # and a number-word second part is followed by a lowercase non-plural noun/word (syntactically anomalous).
            if span_len == 2 and "-" in c_text and from_vocab and not cand_common_lower:
                hp_score = _hyphen_part_phonetic_match(eff_cores, c_text)
                if hp_score >= 0.78:
                    is_anomalous_num_mod = (
                        hp_score >= 0.82
                        and eff_cores[1].lower() in _NUMBER_WORDS
                        and j < n_words
                        and not words[j - 1].clause_end
                        and words[j].core.isalpha()
                        and words[j].core.islower()
                        and len(words[j].core) >= 4
                        and not words[j].core.endswith("s")
                        and words[j].core not in _PHONETIC_STOPWORDS
                    )
                    if is_anomalous_num_mod:
                        hits.append((9, hp_score, i, j, "strong_hyphen_phonetic", c_text + poss_suf))
                    else:
                        hits.append((5, hp_score, i, j, "hint_hyphen_phonetic", c_text + poss_suf))
                    continue

            # --- General phonetic span alignment (1 to 2 contiguous tokens) ---
            if span_len > 2 or len(c_al) < 4 or cand_common_lower:
                continue
            if _digits_of(span_text) != c_digits:
                continue
            # Never match single stopword or all-stopword span.
            if span_len == 1 and eff_cores[0].lower() in _PHONETIC_STOPWORDS:
                continue
            if span_len == 2 and all(w.lower() in _PHONETIC_STOPWORDS for w in eff_cores):
                continue
            # A single known English word must never match a multi-part symbolic/hyphenated/slashed/snake candidate.
            if span_len == 1 and is_known_english_word(eff_cores[0], lexicon) and any(ch in c_text for ch in "-_/ "):
                continue
            # Length compatibility guard.
            if abs(len(span_al) - len(c_al)) > max(2, int(0.35 * len(c_al))):
                continue

            ps = phonetic_similarity(span_text, c_text)
            if not ps.onset_match or not ps.digit_match:
                continue

            # Compute span uncertainty & lexical evidence.
            span_oov = any(
                (not is_known_english_word(ec, lexicon)) and ec.replace("'", "").isalpha()
                for ec in eff_cores
            )
            span_ac_uncertain = any(
                (w.acoustic_confidence is not None and w.acoustic_confidence < 0.72)
                or (w.blank_margin is not None and w.blank_margin < 1.5)
                for w in span_words
            )
            span_mid_cap_single = (
                span_len == 1
                and bool(eff_cores[0])
                and eff_cores[0][0].isupper()
                and not span_words[0].sent_initial
            )
            # 2-word mid-sentence capitalized name split (e.g. "Oh Coffer" -> hint "Okafor", "Ro Jay" -> "row J")
            span_mid_cap_pair = (
                span_len == 2
                and not span_words[0].sent_initial
                and all(bool(ec) and ec[0].isupper() for ec in eff_cores)
            )
            span_mid_cap = span_mid_cap_single or span_mid_cap_pair
            span_all_caps = span_len == 1 and len(eff_cores[0]) >= 3 and eff_cores[0].isupper()
            span_single_known_eng = span_len == 1 and is_known_english_word(eff_cores[0], lexicon)
            # Mild relaxation ONLY for hint tier when Parakeet itself reports low acoustic confidence/margin.
            ac_relax = 0.04 if span_ac_uncertain else 0.0

            # Tier 1 (STRONG): OOV or ALL-CAPS phonetic match (e.g. O'Coffer->Okafor, Fischner->Fisher,
            # Vyte->Vite, Halvorson->Halverson, Kenyarwanda->Kinyarwanda, Schogren->Sjogren, MUCFS->ME/CFS,
            # Yong->Young, Rojay->row J). Never deterministically overwrite a valid single known English word.
            if (
                (span_oov or span_all_caps)
                and not span_single_known_eng
                and ps.score >= 0.78
                and ps.phonetic_sim >= 0.78
                and ps.skeleton_sim >= 0.75
                and (from_vocab or ps.score >= 0.90)
            ):
                hits.append((9, ps.score, i, j, "strong_phonetic_oov", c_text + poss_suf))
                continue

            # Tier 1 (STRONG): Mid-sentence capitalized proper name -> exact phonetic homophone in vocab
            # (e.g. Thomas->Tomas, Alexander->Aleksander, Pung->Poong, Pria->Priya, Cristopher->Kristopher).
            # Phrase-level anti-snap guard: strict >= 0.97 phonetic_sim rejects near-miss common English
            # words like "Brita Elite" -> "Brita Elliot" (psim 0.91), keeping them as hints for LFM3!
            if (
                from_vocab
                and span_mid_cap_single
                and c_text[0].isupper()
                and " " not in c_text
                and ps.score >= 0.96
                and ps.phonetic_sim >= 0.97
                and ps.skeleton_sim >= 0.95
            ):
                hits.append((9, ps.score, i, j, "strong_phonetic_proper", c_text + poss_suf))
                continue

            # Tier 2 (HINT): Plausible phonetic candidate surfaced to refiner Vocabulary for semantic adjudication
            # (e.g. Austrian->Austin, Tricia->Trisha, shogun->Sjogren, Pindanic->Pydantic, Elite->Elliot, Oh Coffer->Okafor).
            if not from_vocab and not span_oov:
                continue

            if (span_oov or span_all_caps or span_ac_uncertain) and ps.score >= (0.72 - ac_relax) and ps.phonetic_sim >= (0.72 - ac_relax) and ps.skeleton_sim >= (0.68 - ac_relax):
                hits.append((5, ps.score, i, j, "hint_phonetic_oov", c_text + poss_suf))
            elif span_mid_cap and c_text[0].isupper() and ps.score >= (0.76 - ac_relax) and ps.phonetic_sim >= 0.76 and ps.skeleton_sim >= 0.75:
                hits.append((5, ps.score, i, j, "hint_phonetic_proper", c_text + poss_suf))
            elif (
                from_vocab
                and span_len == 1
                and len(c_al) >= 6
                and c_text[0].isupper()
                and not is_known_english_word(c_text, lexicon)
                and ps.score >= (0.76 - ac_relax)
                and ps.phonetic_sim >= 0.76
                and ps.skeleton_sim >= 0.75
            ):
                hits.append((4, ps.score, i, j, "hint_phonetic_rare_cand", c_text + poss_suf))

    if not hits:
        return []

    # Greedily keep best non-overlapping spans for this candidate (highest priority, score, longer span, earliest).
    hits.sort(key=lambda h: (-h[0], -h[1], -(h[3] - h[2]), h[2]))
    used: set[int] = set()
    alignments: list[SpanAlignment] = []
    for prio, sc, i, j, kind, repl in hits:
        if any(idx in used for idx in range(i, j)):
            continue
        used.update(range(i, j))
        tier = "strong" if (kind == "exact" or kind.startswith("strong_")) else "hint"
        heard = " ".join(words[k].raw for k in range(i, j))
        alignments.append(
            SpanAlignment(
                w_start=i,
                w_end=j,
                heard_text=heard,
                candidate=cand,
                tier=tier,
                match_kind=kind,
                score=sc,
                replacement_text=repl,
            )
        )
    return sorted(alignments, key=lambda a: a.w_start)


def _promote_adjacent_title_pairs(
    alignments: list[SpanAlignment],
    words: Sequence[WordUncertainty],
) -> list[SpanAlignment]:
    """Promote contiguous pairs of lowercase non-stopword tokens that BOTH match distinct TitleCase vocab terms.

    Example: 'gold cup' when both 'Gold' and 'Cup' are TitleCase terms in active vocabulary -> 'Gold Cup'.
    Single ordinary lowercase English words ('starting', 'wool', 'bake') remain hint-tier only.
    """
    case_by_idx: dict[int, int] = {}
    for pos, al in enumerate(alignments):
        if (
            al.match_kind == "hint_case_common"
            and al.candidate.source == "vocab"
            and al.w_end == al.w_start + 1
            and al.candidate.text[:1].isupper()
            and words[al.w_start].core.lower() not in _PHONETIC_STOPWORDS
        ):
            case_by_idx[al.w_start] = pos

    promoted_positions: set[int] = set()
    for w_idx, pos in case_by_idx.items():
        if (w_idx + 1) in case_by_idx and not words[w_idx].clause_end:
            promoted_positions.add(pos)
            promoted_positions.add(case_by_idx[w_idx + 1])

    if not promoted_positions:
        return alignments

    out: list[SpanAlignment] = []
    for pos, al in enumerate(alignments):
        if pos in promoted_positions:
            out.append(
                SpanAlignment(
                    w_start=al.w_start,
                    w_end=al.w_end,
                    heard_text=al.heard_text,
                    candidate=al.candidate,
                    tier="strong",
                    match_kind="strong_adjacent_title",
                    score=0.98,
                    replacement_text=al.replacement_text,
                )
            )
        else:
            out.append(al)
    return out


def align_phonetic_candidates(
    uncertainty: UtteranceUncertainty,
    candidates: Sequence[ContextCandidate],
    *,
    lexicon: frozenset[str] | None = None,
) -> list[SpanAlignment]:
    """Align ASR word spans to typed context candidates, resolving overlapping spans cleanly."""
    if not uncertainty.words or not candidates:
        return []
    lex = load_english_words() if lexicon is None else lexicon
    vocab_lowers = frozenset(c.text.strip().lower() for c in candidates if c.source == "vocab" and c.text.strip())

    raw_alignments: list[SpanAlignment] = []
    for cand in candidates:
        raw_alignments.extend(_match_single_candidate(cand, uncertainty.words, lex, vocab_lowers))

    if not raw_alignments:
        return []

    # Resolve cross-candidate overlaps: prefer strong > hint, higher score, vocab provenance, longer span.
    def _rank_key(a: SpanAlignment) -> tuple[int, float, int, int, int]:
        tier_val = 2 if a.match_kind == "exact" else (1 if a.tier == "strong" else 0)
        return (-tier_val, -a.score, -a.candidate.source_priority, -(a.w_end - a.w_start), a.w_start)

    raw_alignments.sort(key=_rank_key)
    used_spans: set[int] = set()
    resolved: list[SpanAlignment] = []
    for al in raw_alignments:
        span_set = set(range(al.w_start, al.w_end))
        if used_spans & span_set:
            continue
        used_spans.update(span_set)
        resolved.append(al)

    resolved.sort(key=lambda a: a.w_start)
    return _promote_adjacent_title_pairs(resolved, uncertainty.words)


# ---------------------------------------------------------------------------
# 3. Pre-refiner prompt grounding & post-refiner entity verification
# ---------------------------------------------------------------------------

_DOMAIN_SLASH_RE = re.compile(
    r"\b([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|io|co|app|dev|ai|edu|gov|uk|ca|de|fr|jp|test|local))\s+slash\s+([A-Za-z0-9._-]+)",
    re.IGNORECASE,
)
_TIME_DOT_RE = re.compile(
    r"(?<!\d)(1[0-2]|[1-9])\.([0-5]\d)(\s*(?:a\.m\.|p\.m\.|am|pm))(?![A-Za-z])",
    re.IGNORECASE,
)
_HONORIFIC_STANDALONE_RE = re.compile(
    r"\b(mister|missus|doctor)\s+([A-Z][A-Za-z'’-]{3,})\b",
    re.IGNORECASE,
)
_SPOKEN_CPP_RE = re.compile(r"\b([Cc])\s+plus\s+plus\b", re.IGNORECASE)
_SPOKEN_GPP_RE = re.compile(r"\b([Gg])\s+plus\s+plus\b", re.IGNORECASE)
_SPOKEN_CSHARP_RE = re.compile(
    r"\b([Cc])\s+sharp\b(?!\s+(?:minor|major|note|notes|chord|chords|key|scale|flat)\b)",
    re.IGNORECASE,
)


def _apply_acoustic_agnostic_cleanup(
    text: str,
    uncertainty: UtteranceUncertainty,
) -> tuple[str, list[str]]:
    """Apply zero-risk, general English orthographic normalizations (works in C0_cold and C2)."""
    if not text or not text.strip():
        return text, []

    edits: list[str] = []
    words = uncertainty.words
    if words and (uncertainty.stutter_prefix_indices or uncertainty.compound_split_spans):
        remove_idxs = set(uncertainty.stutter_prefix_indices)
        merge_by_start = {s: (e, merged) for s, e, merged in uncertainty.compound_split_spans}
        out_parts: list[str] = []
        cursor = 0
        i = 0
        while i < len(words):
            if i in remove_idxs:
                w = words[i]
                # Remove word plus one trailing space if present.
                end = w.end_char
                if end < len(text) and text[end] == " ":
                    end += 1
                out_parts.append(text[cursor : w.start_char])
                cursor = end
                edits.append(f"stutter_prefix:{w.raw}")
                i += 1
                continue
            if i in merge_by_start:
                j, merged = merge_by_start[i]
                w_first, w_last = words[i], words[j - 1]
                out_parts.append(text[cursor : w_first.start_char])
                out_parts.append(w_first.lead_punct + merged + w_last.trail_punct)
                cursor = w_last.end_char
                edits.append(f"bound_split:{w_first.core} {w_last.core}->{merged}")
                i = j
                continue
            i += 1
        out_parts.append(text[cursor:])
        text = "".join(out_parts)

    # Spoken URL slash: "fieldbook.app slash new" -> "fieldbook.app/new"
    def _repl_slash(m: re.Match[str]) -> str:
        edits.append(f"url_slash:{m.group(0)}->{m.group(1)}/{m.group(2)}")
        return f"{m.group(1)}/{m.group(2)}"

    text = _DOMAIN_SLASH_RE.sub(_repl_slash, text)

    # Spoken clock-time dot before a.m./p.m.: "5.52 a.m." -> "5:52 a.m."
    def _repl_time(m: re.Match[str]) -> str:
        edits.append(f"time_dot:{m.group(0)}->{m.group(1)}:{m.group(2)}{m.group(3)}")
        return f"{m.group(1)}:{m.group(2)}{m.group(3)}"

    text = _TIME_DOT_RE.sub(_repl_time, text)

    # Spoken honorifics "mister/missus/doctor <Surname>" -> "Mr./Mrs./Dr. <Surname>"
    def _repl_hon(m: re.Match[str]) -> str:
        hon = m.group(1).lower()
        abbr = _HONORIFIC_TO_ABBREV[hon]
        edits.append(f"honorific:{m.group(0)}->{abbr} {m.group(2)}")
        return f"{abbr} {m.group(2)}"

    text = _HONORIFIC_STANDALONE_RE.sub(_repl_hon, text)

    # Spoken programming-language symbols missing from Parakeet's SentencePiece vocab ("C plus plus" -> "C++").
    def _repl_cpp(m: re.Match[str]) -> str:
        edits.append(f"spoken_symbol:{m.group(0)}->C++")
        return "C++"

    def _repl_gpp(m: re.Match[str]) -> str:
        edits.append(f"spoken_symbol:{m.group(0)}->g++")
        return "g++"

    def _repl_csharp(m: re.Match[str]) -> str:
        edits.append(f"spoken_symbol:{m.group(0)}->C#")
        return "C#"

    text = _SPOKEN_CPP_RE.sub(_repl_cpp, text)
    text = _SPOKEN_GPP_RE.sub(_repl_gpp, text)
    text = _SPOKEN_CSHARP_RE.sub(_repl_csharp, text)
    return text, edits


def _apply_span_replacements(
    text: str,
    words: Sequence[WordUncertainty],
    alignments: Sequence[SpanAlignment],
) -> tuple[str, list[str]]:
    """Replace aligned word spans with their canonical replacement text, preserving outer punctuation."""
    reps = [a for a in sorted(alignments, key=lambda x: x.w_start) if a.match_kind != "exact"]
    if not reps:
        return text, []

    out_parts: list[str] = []
    edits: list[str] = []
    cursor = 0
    for al in reps:
        w_first = words[al.w_start]
        w_last = words[al.w_end - 1]
        if w_first.start_char < cursor:
            continue
        new_tok = w_first.lead_punct + al.replacement_text + w_last.trail_punct
        old_span = text[w_first.start_char : w_last.end_char]
        if new_tok == old_span:
            continue
        out_parts.append(text[cursor : w_first.start_char])
        out_parts.append(new_tok)
        cursor = w_last.end_char
        edits.append(f"{al.match_kind}:{old_span}->{new_tok}")
    out_parts.append(text[cursor:])
    return "".join(out_parts), edits


def prune_screen_context(
    on_screen: str,
    transcript: str,
    matched_terms: Sequence[str],
    *,
    mode: str = "relevant_lines",
    max_words: int = 350,
) -> str:
    """Filter irrelevant screen text to prevent attention dilution in small refiners.

    Modes:
      - "full": keep on_screen unchanged (up to max_words).
      - "none": omit on_screen completely.
      - "gated_full": keep the full in-distribution on_screen block when it shares >= 3
        non-stopword content words with the transcript or contains a matched candidate,
        otherwise omit it completely (never sends chopped 4-word fragments).
      - "relevant_lines": keep only lines sharing >= 2 non-stopword content tokens (len >= 4)
        with the transcript, or containing a matched candidate alongside lexical overlap.
    """
    if not on_screen or not on_screen.strip() or mode == "none":
        return ""
    if mode == "full":
        return " ".join(on_screen.split()[:max_words])

    tx_content = {
        w.lower()
        for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{3,}", transcript)
        if w.lower() not in _PHONETIC_STOPWORDS
    }
    matched_lows = {t.strip().lower() for t in matched_terms if t.strip() and len(t.strip()) >= 3}

    if mode == "gated_full":
        screen_low = on_screen.lower()
        screen_words = {
            w.lower()
            for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{3,}", on_screen)
            if w.lower() not in _PHONETIC_STOPWORDS
        }
        if len(tx_content & screen_words) >= 3 or any(mt in screen_low for mt in matched_lows):
            return " ".join(on_screen.split()[:max_words])
        return ""

    kept_lines: list[str] = []
    for raw_line in on_screen.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line_low = line.lower()
        line_words = {
            w.lower()
            for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{3,}", line)
            if w.lower() not in _PHONETIC_STOPWORDS
        }
        overlap = len(tx_content & line_words)
        has_matched_term = any(mt in line_low for mt in matched_lows)
        if overlap >= 2 or (has_matched_term and overlap >= 1):
            kept_lines.append(line)

    if not kept_lines:
        return ""
    return " ".join(" ".join(kept_lines).split()[:max_words])


@dataclass(frozen=True)
class PreparedRefinerInput:
    """Grounded inputs ready to pass into `sidecar.refiner_prompt` / `Light v2c`."""

    raw_transcript: str
    transcript: str
    grounded_vocab: tuple[str, ...]
    grounded_screen: str
    before_cursor: str
    original_vocab: tuple[str, ...]
    uncertainty: UtteranceUncertainty
    alignments: tuple[SpanAlignment, ...]
    pre_edits: tuple[str, ...] = ()
    acoustic_alternatives: tuple[dict[str, Any], ...] = ()


# Strong match kinds safe to pre-resolve before the refiner so the LLM sees clean tokens.
_PRE_RESOLVE_KINDS: frozenset[str] = frozenset(
    {
        "strong_alnum_fold",
        "strong_spoken_symbol",
        "strong_num_fold",
        "strong_phonetic_oov",
        "strong_phonetic_proper",
        "strong_honorific",
        "strong_version",
        "strong_ordinal_date",
        "strong_ordinal_word",
        "strong_magnitude",
        "strong_lang_symbol",
        "strong_glued_acronym",
        "strong_hyphen_phonetic",
        "strong_adjacent_title",
        "strong_case_variant",
    }
)


def format_acoustic_alternatives(prepared: PreparedRefinerInput, max_items: int = 6) -> str:
    """Render compact `Acoustic alternatives:` payload matching canonical '"span" (~"alt")' format."""
    parts: list[str] = []
    for entry in (prepared.acoustic_alternatives or ())[:max_items]:
        span = str(entry.get("span") or entry.get("heard") or "").strip()
        alt = str(entry.get("alt") or "").strip()
        if not span or not alt or span.lower() == alt.lower():
            continue
        parts.append(f'"{span}" (~"{alt}")')
    return ", ".join(parts)


def _normalize_alternatives(
    alternatives: Sequence[Mapping[str, Any]] | None,
    unc: UtteranceUncertainty,
    *,
    max_items: int = 12,
) -> tuple[dict[str, Any], ...]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in alternatives or ():
        if not isinstance(item, Mapping):
            continue
        span = str(item.get("span") or item.get("heard") or "").strip()
        alt = str(item.get("alt") or "").strip()
        if not span or not alt or span == alt:
            continue
        key = (span.lower(), alt.lower())
        if key in seen:
            continue
        seen.add(key)
        mg = _opt_float_field(item, "margin")
        if mg is None:
            mg = _opt_float_field(item, "delta_logp")
        out.append(
            {
                "span": span,
                "alt": alt,
                "margin": round(mg, 2) if mg is not None else None,
                "conf": _opt_float_field(item, "conf"),
                "source": str(item.get("source") or "rescore"),
            }
        )
        if len(out) >= max_items:
            return tuple(out)
    for w in unc.words:
        if not w.alt or w.alt == w.core or w.alt == w.raw:
            continue
        if w.blank_margin is not None and w.blank_margin >= 2.2:
            continue
        key = (w.core.lower(), w.alt.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "span": w.core or w.raw,
                "alt": w.alt,
                "margin": round(w.blank_margin, 2) if w.blank_margin is not None else None,
                "conf": round(w.acoustic_confidence, 4) if w.acoustic_confidence is not None else None,
                "source": "decode_runner_up",
            }
        )
        if len(out) >= max_items:
            break
    return tuple(out)


def prepare_refiner_inputs(
    raw_transcript: str,
    *,
    vocab: Sequence[str] = (),
    on_screen: str = "",
    before_cursor: str = "",
    variable_names: Sequence[str] = (),
    repo_files: Sequence[str] = (),
    tokens: Sequence[TokenScore] | None = None,
    utterance_score: float | None = None,
    alternatives: Sequence[Mapping[str, Any]] | None = None,
    lexicon: frozenset[str] | None = None,
    pre_normalize_text: bool = True,
    pre_ground_strong: bool = True,
    filter_vocab: bool = True,
    screen_mode: str = "full",
    max_vocab: int = 32,
) -> PreparedRefinerInput:
    """Extract ASR uncertainty, align context candidates, and build focused refiner inputs."""
    raw = raw_transcript or ""
    if not raw.strip():
        empty_unc = extract_asr_uncertainty("", utterance_score=utterance_score, lexicon=lexicon)
        return PreparedRefinerInput(
            raw_transcript=raw,
            transcript="",
            grounded_vocab=(),
            grounded_screen="",
            before_cursor=before_cursor or "",
            original_vocab=tuple(v.strip() for v in (vocab or ()) if isinstance(v, str) and v.strip()),
            uncertainty=empty_unc,
            alignments=(),
            pre_edits=(),
            acoustic_alternatives=(),
        )

    lex = load_english_words() if lexicon is None else lexicon
    orig_vocab = tuple(dict.fromkeys(v.strip() for v in (vocab or ()) if isinstance(v, str) and v.strip()))

    # Step 1: Acoustic + linguistic uncertainty extraction on raw transcript.
    unc_raw = extract_asr_uncertainty(
        raw,
        tokens=tokens,
        utterance_score=utterance_score,
        lexicon=lex,
    )

    # Step 2: Acoustic-agnostic orthographic / split cleanup (works in C0_cold and C2).
    pre_edits: list[str] = []
    working_text = raw
    if pre_normalize_text:
        working_text, ortho_edits = _apply_acoustic_agnostic_cleanup(working_text, unc_raw)
        pre_edits.extend(ortho_edits)

    # Re-index word spans if acoustic-agnostic cleanup changed token offsets (preserve acoustic scores when unchanged).
    unc = (
        extract_asr_uncertainty(working_text, tokens=tokens, utterance_score=utterance_score, lexicon=lex)
        if working_text != raw
        else unc_raw
    )

    # Step 3: Harvest typed context candidates and align spans.
    candidates = harvest_context_candidates(
        vocab=orig_vocab,
        variable_names=variable_names,
        repo_files=repo_files,
        on_screen=on_screen,
        lexicon=lex,
    )
    alignments = align_phonetic_candidates(unc, candidates, lexicon=lex)
    ac_alts = _normalize_alternatives(alternatives, unc)

    # Step 4: Optional high-precision pre-refiner grounding of unambiguous strong alignments.
    if pre_ground_strong and alignments:
        strong_to_apply = [a for a in alignments if a.match_kind in _PRE_RESOLVE_KINDS]
        if strong_to_apply:
            working_text, ground_edits = _apply_span_replacements(working_text, unc.words, strong_to_apply)
            pre_edits.extend(ground_edits)

    # Step 5: Focused Vocabulary list (pruning zero-match distractors to avoid attention dilution),
    # while always retaining any vocab/rescore candidate surfaced by close acoustic alternatives.
    if filter_vocab:
        ranked_als = sorted(
            alignments,
            key=lambda a: (
                0 if a.tier == "strong" else 1,
                -a.score,
                -a.candidate.source_priority,
                a.w_start,
            ),
        )
        seen_v: set[str] = set()
        grounded_vocab_list: list[str] = []
        for al in ranked_als:
            t = al.candidate.text
            k = t.lower()
            if k not in seen_v:
                seen_v.add(k)
                grounded_vocab_list.append(t)
                if len(grounded_vocab_list) >= max_vocab:
                    break
        orig_vocab_by_low = {v.lower(): v for v in orig_vocab}
        for alt_item in ac_alts:
            if len(grounded_vocab_list) >= max_vocab:
                break
            alt_text = str(alt_item.get("alt") or "").strip()
            alt_low = alt_text.lower()
            if not alt_text or alt_low in seen_v:
                continue
            src = str(alt_item.get("source") or "")
            if alt_low in orig_vocab_by_low:
                seen_v.add(alt_low)
                grounded_vocab_list.append(orig_vocab_by_low[alt_low])
            elif src.startswith("rescore_"):
                seen_v.add(alt_low)
                grounded_vocab_list.append(alt_text)
        grounded_vocab = tuple(grounded_vocab_list)
    else:
        # Unfiltered fallback: still promote matched terms to the front so small refiners see them first.
        matched_front = list(dict.fromkeys(al.candidate.text for al in alignments))
        seen_f = {t.lower() for t in matched_front}
        rest = [t for t in orig_vocab if t.lower() not in seen_f]
        grounded_vocab = tuple((matched_front + rest)[:max_vocab])

    # Step 6: Relevance-gated screen text (never drops before_cursor!).
    grounded_screen = prune_screen_context(
        on_screen,
        working_text,
        grounded_vocab,
        mode=screen_mode,
    )

    return PreparedRefinerInput(
        raw_transcript=raw,
        transcript=working_text,
        grounded_vocab=grounded_vocab,
        grounded_screen=grounded_screen,
        before_cursor=before_cursor or "",
        original_vocab=orig_vocab,
        uncertainty=unc,
        alignments=tuple(alignments),
        pre_edits=tuple(pre_edits),
        acoustic_alternatives=ac_alts,
    )


def _term_present_boundary(term: str, text: str, *, case_sensitive: bool = True) -> bool:
    cleaned = term.strip()
    if not cleaned or not text:
        return False
    escaped = re.escape(cleaned)
    prefix = r"(?<![A-Za-z0-9_])" if (cleaned[0].isalnum() or cleaned[0] in "_@#$") else ""
    suffix = r"(?![A-Za-z0-9_])" if (cleaned[-1].isalnum() or cleaned[-1] == "_") else r"(?![A-Za-z0-9_+#])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.search(f"{prefix}{escaped}{suffix}", text, flags=flags) is not None


@dataclass(frozen=True)
class GroundedOutput:
    """Post-refiner verified output with audit trail of entity verifications and distractor guards."""

    text: str
    applied_verifications: tuple[str, ...] = ()
    reverted_distractors: tuple[str, ...] = ()


def verify_and_ground_output(
    refiner_output: str,
    prepared: PreparedRefinerInput,
    *,
    lexicon: frozenset[str] | None = None,
    verify_strong_entities: bool = True,
    guard_distractors: bool = True,
) -> GroundedOutput:
    """Post-refiner entity verifier & ungrounded-distractor hallucination guard.

    1. Empty/nonspeech outputs are returned untouched immediately.
    2. Re-verifies unambiguous strong alignments (e.g., if the refiner reverted '$3K' -> '$3,000',
       'v5' -> 'version 5', 'short-staffed' -> 'short staffed', or left an OOV phonetic near-miss).
    3. Guards against the refiner hallucinating a zero-alignment distractor from original_vocab
       that had no phonetic or lexical support in the ASR transcript.
    """
    if not refiner_output or not refiner_output.strip():
        return GroundedOutput(text="")

    lex = load_english_words() if lexicon is None else lexicon
    out_text = refiner_output
    applied: list[str] = []
    reverted: list[str] = []

    # 1. Post-refiner entity verification for strong grounded alignments.
    if verify_strong_entities and prepared.alignments:
        strong_candidates: list[ContextCandidate] = []
        seen_c: set[str] = set()
        for al in prepared.alignments:
            if al.tier == "strong" and al.match_kind in _PRE_RESOLVE_KINDS:
                k = al.candidate.text.lower()
                if k not in seen_c:
                    seen_c.add(k)
                    strong_candidates.append(al.candidate)

        if strong_candidates:
            # Only re-align candidates that are NOT already satisfied (case-sensitive) in refiner_output.
            missing_cands = [
                c for c in strong_candidates if not _term_present_boundary(c.text, out_text, case_sensitive=True)
            ]
            if missing_cands:
                out_unc = extract_asr_uncertainty(out_text, lexicon=lex)
                post_als = align_phonetic_candidates(out_unc, missing_cands, lexicon=lex)
                strong_post = [a for a in post_als if a.match_kind in _PRE_RESOLVE_KINDS]
                if strong_post:
                    out_text, v_edits = _apply_span_replacements(out_text, out_unc.words, strong_post)
                    applied.extend(v_edits)

    # 1b. Possessive-suffix preservation guard: if every ASR occurrence of a phonetic/hint-aligned
    #     entity carried a spoken possessive "'s" (e.g. "shogun's" -> "Sjogren's") and the refiner
    #     substituted the bare vocab form ("Sjogren") dropping "'s", restore "'s" where the
    #     neighboring token context matches.
    if verify_strong_entities and prepared.alignments:
        poss_als = [
            al
            for al in prepared.alignments
            if al.replacement_text.lower().endswith("'s")
            and not al.candidate.text.lower().endswith("'s")
            and al.w_end == al.w_start + 1
        ]
        if poss_als:
            # Group by candidate text; only act if every alignment of this candidate was possessive.
            by_cand: dict[str, list[SpanAlignment]] = {}
            for al in prepared.alignments:
                by_cand.setdefault(al.candidate.text, []).append(al)
            for cand_text, als in by_cand.items():
                if not all(a.replacement_text.lower().endswith("'s") for a in als):
                    continue
                if not _term_present_boundary(cand_text, out_text, case_sensitive=True):
                    continue
                if _term_present_boundary(cand_text + "'s", out_text, case_sensitive=True):
                    continue
                # Collect lowercase neighbor words around original possessive spans.
                raw_words = prepared.uncertainty.words
                prev_neighbors = {
                    raw_words[a.w_start - 1].core.lower()
                    for a in als
                    if a.w_start > 0 and raw_words[a.w_start - 1].core
                }
                next_neighbors = {
                    raw_words[a.w_end].core.lower()
                    for a in als
                    if a.w_end < len(raw_words) and raw_words[a.w_end].core
                }
                out_unc_p = extract_asr_uncertainty(out_text, lexicon=lex)
                owords = out_unc_p.words
                parts_p: list[str] = []
                cur_p = 0
                restored_any = False
                for idx_w, ow in enumerate(owords):
                    if ow.core == cand_text:
                        prev_ok = idx_w > 0 and owords[idx_w - 1].core.lower() in prev_neighbors
                        next_ok = idx_w + 1 < len(owords) and owords[idx_w + 1].core.lower() in next_neighbors
                        if prev_ok or next_ok:
                            parts_p.append(out_text[cur_p : ow.start_char])
                            parts_p.append(ow.lead_punct + cand_text + "'s" + ow.trail_punct)
                            cur_p = ow.end_char
                            restored_any = True
                            applied.append(f"possessive_restore:{cand_text}->{cand_text}'s")
                if restored_any:
                    parts_p.append(out_text[cur_p:])
                    out_text = "".join(parts_p)

    # 2. Post-refiner ungrounded-distractor guard: revert any original_vocab term that was NOT
    #    present in raw_transcript AND had ZERO alignment to raw_transcript, yet appeared in output.
    if guard_distractors and prepared.original_vocab:
        supported_lowers = {al.candidate.text.lower() for al in prepared.alignments}
        raw_words = prepared.raw_transcript.split()
        out_matches = list(re.finditer(r"\S+", out_text))

        for term in prepared.original_vocab:
            tl = term.lower()
            if tl in supported_lowers or " " in term:
                continue
            if _term_present_boundary(term, prepared.raw_transcript, case_sensitive=False):
                continue
            if not _term_present_boundary(term, out_text, case_sensitive=False):
                continue

            # Find single-token swap against raw_words if lengths are close, else record revert warning.
            out_words = [m.group(0) for m in out_matches]
            if len(raw_words) == len(out_words):
                rebuilt = list(out_words)
                changed = False
                for idx, ow in enumerate(out_words):
                    lead, core, trail = _split_word_parts(ow)
                    if core.lower() == tl:
                        _, r_core, _ = _split_word_parts(raw_words[idx])
                        if r_core and r_core.lower() != tl:
                            rebuilt[idx] = lead + r_core + trail
                            changed = True
                if changed:
                    out_text = " ".join(rebuilt)
                    reverted.append(term)
                    out_matches = list(re.finditer(r"\S+", out_text))

    return GroundedOutput(
        text=out_text,
        applied_verifications=tuple(applied),
        reverted_distractors=tuple(reverted),
    )
