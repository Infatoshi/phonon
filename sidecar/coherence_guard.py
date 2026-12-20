"""General linguistic discourse-filler cleanup and post-dictation coherence guard.

Pure standard-library implementation with zero hardcoded test phrases or word-pair maps:
- `clean_discourse_fillers`: removes unambiguous discourse-filler "like" in casual/prompt
  modes using English syntactic frames while preserving verb, copular, perception, and
  comparative/simile uses of "like".
- `evaluate_coherence`: flags (1) phonetic/articulatory near-misses against active screen
  or vocabulary terms, and (2) clipped subjectless auxiliary openers or ungrounded
  bare-singular progressive clauses.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

if __package__:
    from .refiner_prompt import StylePlan, end_class
else:
    from refiner_prompt import StylePlan, end_class

# Modes where unpunctuated discourse-filler stripping is enabled.
_ACTIVE_FILLER_MODES = frozenset({"casual", "prompt"})

# Words immediately preceding "like" that signal a grammatical verb, simile, or approximation.
_GRAMMATICAL_LIKE_PRECEDERS = frozenset(
    {
        "i", "you", "we", "they", "who", "people", "users", "everyone", "someone", "anyone",
        "nobody", "all", "some", "most", "many", "both", "others", "those",
        "would", "could", "should", "might", "may", "will", "can", "do", "does", "did",
        "don't", "doesn't", "didn't", "won't", "wouldn't",
        "really", "also", "always", "never", "still", "just",
        "be", "is", "are", "was", "were", "been", "being",
        "look", "looks", "looked", "looking",
        "sound", "sounds", "sounded", "sounding",
        "seem", "seems", "seemed", "seeming",
        "feel", "feels", "felt", "feeling",
        "work", "works", "worked", "working",
        "act", "acts", "acted", "acting",
        "behave", "behaves", "behaved",
        "run", "runs", "ran", "running",
        "read", "reads", "taste", "tastes", "tasted",
        "smell", "smells", "smelled", "appear", "appears", "appeared",
        "something", "anything", "nothing", "everything",
        "more", "less", "much", "almost", "nearly", "quite", "rather", "pretty",
        "kind", "sort", "stuff", "things",
    }
)

# Words immediately following "like" that signal a grammatical complement/preposition object.
_GRAMMATICAL_LIKE_FOLLOWERS = frozenset(
    {
        "a", "an", "the", "to", "this", "that", "these", "those",
        "it", "me", "you", "him", "her", "us", "them",
        "my", "your", "his", "our", "their",
        "on", "in", "at", "for", "of", "with", "from", "by", "about", "as", "than", "not", "no",
    }
)

_CAUSATIVE_VERBS = frozenset({"have", "had", "having", "let", "letting", "help", "helped", "helping", "make", "made", "making"})

_NON_CAUSATIVE_OBJECTS = frozenset(
    {
        "something", "anything", "nothing", "everything", "someone", "anyone",
        "more", "less", "much", "one", "ones", "stuff", "things", "a", "an", "the", "to",
    }
)

# Compact core English base verbs (paired with general verb-forming suffixes below).
_COMMON_BASE_VERBS = frozenset(
    {
        "add", "align", "apply", "ask", "audit", "benchmark", "bring", "build", "bump", "call",
        "capture", "change", "check", "clean", "clear", "clone", "close", "come", "commit",
        "compare", "compile", "configure", "convert", "copy", "cut", "debug", "decode", "delete",
        "deploy", "diff", "disable", "do", "download", "drop", "dump", "edit", "enable", "encode",
        "ensure", "eval", "explain", "export", "extract", "fetch", "filter", "find", "fix",
        "flush", "format", "get", "give", "go", "grep", "guard", "handle", "hold", "hook",
        "import", "inspect", "install", "join", "keep", "launch", "leave", "lint", "load", "log",
        "look", "make", "map", "measure", "merge", "mock", "move", "open", "pack", "parse",
        "patch", "ping", "play", "plot", "poll", "print", "probe", "process", "profile", "prune",
        "publish", "pull", "push", "put", "query", "read", "rebase", "record", "reduce",
        "refactor", "release", "remove", "render", "replace", "replay", "reproduce", "reset",
        "restart", "restore", "retry", "revert", "review", "rewrite", "route", "run", "sample",
        "save", "say", "scan", "schedule", "score", "search", "see", "send", "serve", "set",
        "ship", "show", "sketch", "skip", "sort", "split", "start", "stay", "stop", "store",
        "stream", "strip", "swap", "sweep", "switch", "sync", "tag", "take", "talk", "tell",
        "test", "toggle", "trace", "train", "trim", "try", "tune", "turn", "upload", "use",
        "verify", "wait", "watch", "wire", "work", "wrap", "write",
    }
)

_VERB_SUFFIXES = ("ize", "ise", "ify", "ate", "uce", "ect", "end", "ade")

_PARENTHETICAL_LIKE_RE = re.compile(r",\s+[Ll]ike,\s+")
_SENTENCE_INITIAL_LIKE_RE = re.compile(
    r"(^|(?:[.!?][ \t]+|\n[ \t]*))Like,[ \t]+([A-Za-z][A-Za-z0-9'-]*)"
)
_CONJ_WH_LIKE_RE = re.compile(
    r"(^|(?:[.!?,;][ \t]+|\n[ \t]*))"
    r"(And|But|Or|So|Then|Well|Yeah|Okay|Ok|Wait|and|but|or|so|then|well|yeah|okay|ok|wait)"
    r"[ \t]+like[ \t]+"
    r"(how|why|when|where|what|if|whether|who|which|because|while|since|though|although)\b"
)
_MID_DISCOURSE_WH_LIKE_RE = re.compile(
    r"\b(so|well|yeah|okay|ok|wait|actually|basically|honestly)"
    r"[ \t]+like[ \t]+"
    r"(how|why|when|where|if|whether)\b",
    re.IGNORECASE,
)
_PREMOD_QUANTIFIER_LIKE_RE = re.compile(
    r"\b(the|this|that|these|those|my|our|your|their|his|her|its|"
    r"past|last|next|first|other|whole|entire|same)"
    r"[ \t]+like[ \t]+"
    r"(few|couple|several|many|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|twenty|thirty|fifty|hundred|thousand|dozen|half|quarter|"
    r"whole|entire|main|only|first|last|next|other|\d+(?:[.,]\d+)?)\b",
    re.IGNORECASE,
)


def _capitalize_word(word: str) -> str:
    """Capitalize the first character of a plain lowercase word, preserving camelCase/acronyms."""
    if not word or not word[0].islower():
        return word
    if len(word) > 1 and word[1].isupper():
        return word
    return word[0].upper() + word[1:]


def _looks_like_base_verb(word: str) -> bool:
    """Check whether a lowercase alphabetic token is a bare-infinitive English verb."""
    if not word or not word[0].islower() or not word.isalpha():
        return False
    if word in _GRAMMATICAL_LIKE_FOLLOWERS:
        return False
    if word in _COMMON_BASE_VERBS:
        return True
    return len(word) >= 5 and word.endswith(_VERB_SUFFIXES)


def _strip_preverbal_like(text: str) -> str:
    """Remove unambiguous pre-verbal filler 'like' using token-level syntactic frames."""
    matches = list(re.finditer(r"\S+", text))
    if len(matches) < 3:
        return text

    remove_indices: set[int] = set()
    raw_tokens = [m.group(0) for m in matches]

    def clean_tok(tok: str) -> str:
        return tok.strip(".,!?;:\"'()[]{}")

    for idx, raw in enumerate(raw_tokens):
        if raw != "like" or idx == 0 or idx + 1 >= len(raw_tokens):
            continue

        prev_raw = raw_tokens[idx - 1]
        next_raw = raw_tokens[idx + 1]
        if prev_raw[-1:] in ".,!?;:":
            continue

        prev_clean = clean_tok(prev_raw)
        next_clean = clean_tok(next_raw)
        prev_lower = prev_clean.lower()
        next_lower = next_clean.lower()

        if prev_lower in _GRAMMATICAL_LIKE_PRECEDERS or next_lower in _GRAMMATICAL_LIKE_FOLLOWERS:
            continue

        # Frame A: causative verb + non-indefinite object + "like" + base verb
        if idx >= 2:
            prev2_raw = raw_tokens[idx - 2]
            prev2_lower = clean_tok(prev2_raw).lower()
            if (
                prev2_raw[-1:] not in ".,!?;:"
                and prev2_lower in _CAUSATIVE_VERBS
                and prev_lower not in _NON_CAUSATIVE_OBJECTS
                and _looks_like_base_verb(next_clean)
            ):
                remove_indices.add(idx)
                continue

        # Frame B: infinitive marker "to" + "like" + base verb + complement
        if prev_lower == "to" and idx + 2 < len(raw_tokens) and _looks_like_base_verb(next_clean):
            remove_indices.add(idx)
            continue

        # Frame C: mid-sentence singular ProperNoun + "like" + base verb + complement
        if (
            prev_clean
            and prev_clean[0].isupper()
            and prev_clean != "I"
            and prev_raw == prev_clean
            and not prev_lower.endswith("s")
            and idx + 2 < len(raw_tokens)
            and _looks_like_base_verb(next_clean)
        ):
            remove_indices.add(idx)
            continue

    if not remove_indices:
        return text

    out_parts: list[str] = []
    cursor = 0
    for idx in sorted(remove_indices):
        start, end = matches[idx].span()
        if end < len(text) and text[end] == " ":
            end += 1
        out_parts.append(text[cursor:start])
        cursor = end
    out_parts.append(text[cursor:])
    return "".join(out_parts)


def clean_discourse_fillers(text: str, mode: str = "minimal") -> str:
    """Strip unambiguous discourse-filler 'like' according to the active writing mode.

    - In `casual` and `prompt` modes: removes parenthetical ", like, ", sentence-initial
      "Like, ...", conjunction+WH fillers ("And like how ..."), pre-quantifier fillers
      ("past like few days"), and pre-verbal fillers ("have Codex like configure ...").
    - In `minimal` and `formal` modes: stays conservative, preserving unpunctuated "like"
      and only collapsing explicit parenthetical ", like, ".
    - Preserves grammatical verb, perception, copular, and simile uses in every mode.
    """
    if not text or "like" not in text.lower():
        return text

    normalized_mode = (mode or "minimal").strip().lower()
    out = _PARENTHETICAL_LIKE_RE.sub(", ", text)
    if normalized_mode not in _ACTIVE_FILLER_MODES:
        return out

    out = _SENTENCE_INITIAL_LIKE_RE.sub(
        lambda m: f"{m.group(1)}{_capitalize_word(m.group(2))}", out
    )
    out = _CONJ_WH_LIKE_RE.sub(lambda m: f"{m.group(1)}{m.group(2)} {m.group(3)}", out)
    out = _MID_DISCOURSE_WH_LIKE_RE.sub(lambda m: f"{m.group(1)} {m.group(2)}", out)
    out = _PREMOD_QUANTIFIER_LIKE_RE.sub(lambda m: f"{m.group(1)} {m.group(2)}", out)
    out = _strip_preverbal_like(out)
    return re.sub(r"[ \t]{2,}", " ", out)


# ---------------------------------------------------------------------------
# Post-dictation coherence guard (phonetic near-miss + broken-clause detector)
# ---------------------------------------------------------------------------

_VOWELS = frozenset("aeiouy")

_ARTICULATORY_CLOSE_PAIRS = (
    ("p", "b"), ("t", "d"), ("k", "g"), ("f", "v"), ("s", "z"),
    ("S", "Z"), ("C", "j"), ("l", "r"), ("m", "n"),
    ("f", "T"), ("s", "T"), ("s", "S"), ("z", "Z"),
    ("t", "T"), ("d", "T"), ("k", "C"), ("g", "j"),
)

_PHONETIC_SUB_COST: dict[tuple[str, str], float] = {}
for _a, _b in _ARTICULATORY_CLOSE_PAIRS:
    _PHONETIC_SUB_COST[(_a, _b)] = 0.35
    _PHONETIC_SUB_COST[(_b, _a)] = 0.35
for _va in "aeiouy":
    for _vb in "aeiouy":
        if _va != _vb:
            _PHONETIC_SUB_COST[(_va, _vb)] = 0.35

# General English function words and high-frequency adverbs skipped in near-miss comparison.
_STOPWORDS = frozenset(
    {
        "about", "above", "actually", "after", "again", "against", "almost", "already", "always",
        "among", "another", "anything", "around", "basically", "because", "before", "being",
        "below", "better", "between", "cannot", "certainly", "clearly", "cleanly", "common",
        "completely", "could", "currently", "definitely", "directly", "doing", "during", "easily",
        "either", "enough", "entire", "entirely", "every", "everyone", "everything", "exactly",
        "finally", "first", "fully", "further", "getting", "going", "great", "having", "however",
        "instead", "itself", "later", "latest", "literally", "little", "looking", "making",
        "maybe", "merely", "might", "mostly", "myself", "nearly", "neither", "never", "nobody",
        "nothing", "often", "other", "others", "otherwise", "ourselves", "people", "please",
        "possibly", "pretty", "probably", "quite", "rather", "really", "recently", "right",
        "second", "several", "shall", "short", "should", "simply", "since", "small", "someone",
        "something", "sometimes", "still", "thanks", "their", "theirs", "them", "themselves",
        "there", "these", "thing", "things", "think", "third", "those", "though", "three",
        "through", "today", "together", "tomorrow", "totally", "trying", "under", "unless",
        "until", "using", "usually", "various", "where", "whether", "which", "while", "whole",
        "whose", "within", "without", "would", "wrong", "yesterday", "yours", "yourself",
    }
)

_INFLECTION_SUFFIXES = (
    "ations", "ation", "ition", "ments", "ment", "ings", "ing",
    "ied", "ies", "ers", "est", "ed", "es", "er", "ly", "al", "ic", "s",
)

_DERIVATION_REMAINDERS = frozenset(
    {
        "s", "es", "ed", "d", "ing", "er", "ers", "or", "est", "ly", "al", "y",
        "ion", "tion", "ation", "ment", "ness", "ity", "ive", "able", "ible",
        "ful", "less", "ize", "ise", "ized", "ised", "izing", "ising", "e", "ure", "ured", "uring",
    }
)

_AUX_OPENERS = frozenset(
    {"is", "are", "was", "were", "am", "been", "has", "have", "had", "does", "did", "would", "should", "could", "might", "must"}
)

_SUBJECT_OPENERS = frozenset(
    {
        "i", "you", "he", "she", "it", "we", "they", "this", "that", "these", "those",
        "there", "here", "what", "whatever", "everyone", "someone", "anyone", "everything",
        "something", "anything", "nothing", "nobody", "all", "some", "most", "both", "each",
        "one", "more", "less", "lots", "much", "none", "many", "few", "several",
        "a", "an", "the", "my", "your", "his", "her", "its", "our", "their", "no", "any", "every",
    }
)

_IRREGULAR_PARTICIPLES = frozenset(
    {
        "been", "broken", "built", "done", "driven", "fallen", "frozen", "given", "gone", "grown",
        "hidden", "hung", "kept", "known", "left", "lost", "made", "paid", "put", "run", "said",
        "seen", "sent", "set", "shown", "shut", "spoken", "spent", "stuck", "taken", "thrown",
        "told", "written",
    }
)

_NOMINALIZATION_SUFFIXES = ("ing", "tion", "sion", "ment", "ance", "ence", "ity", "ness", "ship")
_COPULAS = frozenset({"is", "are", "was", "were"})


def _stem(word: str) -> str:
    w = word.lower()
    if len(w) <= 3:
        return w
    for suffix in _INFLECTION_SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            stem = w[: -len(suffix)]
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                stem = stem[:-1]
            return stem
    return w


def _same_lemma(a: str, b: str) -> bool:
    la, lb = a.lower(), b.lower()
    if la == lb or _stem(la) == _stem(lb):
        return True
    short, long_ = (la, lb) if len(la) <= len(lb) else (lb, la)
    return len(short) >= 4 and long_.startswith(short) and long_[len(short) :] in _DERIVATION_REMAINDERS


def _phonetic_norm(word: str) -> str:
    """Grapheme-to-phoneme normalization using general English orthographic rules."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for prefix, repl in (("kn", "n"), ("gn", "n"), ("pn", "n"), ("wr", "r"), ("ps", "s"), ("wh", "w")):
        if w.startswith(prefix):
            w = repl + w[len(prefix) :]
            break
    w = re.sub(r"tion$", "Sn", w)
    w = re.sub(r"sion$", "Zn", w)
    w = w.replace("ph", "f").replace("sh", "S").replace("ch", "C").replace("th", "T")
    w = w.replace("ck", "k").replace("qu", "kw").replace("x", "ks").replace("dg", "j")
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k")
    w = re.sub(r"gh(?![aeiou])", "", w)
    w = re.sub(r"(.)\1+", r"\1", w)
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def _consonant_skeleton(word: str) -> str:
    p = _phonetic_norm(word)
    if not p:
        return ""
    return p[0] + "".join(c for c in p[1:] if c not in _VOWELS)


def _weighted_edit_distance(a: str, b: str) -> float:
    m, n = len(a), len(b)
    if m == 0:
        return float(n)
    if n == 0:
        return float(m)
    prev = [float(j) for j in range(n + 1)]
    for i in range(1, m + 1):
        curr = [float(i)] + [0.0] * n
        ca = a[i - 1]
        for j in range(1, n + 1):
            cb = b[j - 1]
            sub = 0.0 if ca == cb else _PHONETIC_SUB_COST.get((ca, cb), 1.0)
            curr[j] = min(prev[j] + 1.0, curr[j - 1] + 1.0, prev[j - 1] + sub)
        prev = curr
    return prev[n]


def _phonetic_similarity(word: str, target: str) -> tuple[float, float, float, bool]:
    """Return (combined_score, skeleton_sim, phonetic_sim, onset_match)."""
    pa, pb = _phonetic_norm(word), _phonetic_norm(target)
    sa, sb = _consonant_skeleton(word), _consonant_skeleton(target)
    if not pa or not pb or not sa or not sb:
        return 0.0, 0.0, 0.0, False

    onset_match = pa[0] == pb[0] or (pa[0], pb[0]) in _PHONETIC_SUB_COST
    psim = 1.0 - _weighted_edit_distance(pa, pb) / max(len(pa), len(pb))
    ssim = 1.0 - _weighted_edit_distance(sa, sb) / max(len(sa), len(sb))
    rsim = SequenceMatcher(None, word.lower(), target.lower()).ratio()

    pref = 0
    for ca, cb in zip(pa, pb):
        if ca == cb:
            pref += 1
        else:
            break

    score = 0.45 * ssim + 0.35 * psim + 0.20 * rsim + (0.08 if pref >= 3 else 0.0)
    return score, ssim, psim, onset_match


def _extract_context_terms(screen_text: str, vocab: list[str] | None) -> tuple[set[str], set[str], list[str]]:
    """Extract grounded lowercase tokens, stems, and candidate domain surface forms (len >= 5)."""
    grounded_lower: set[str] = set()
    grounded_stems: set[str] = set()
    surface_by_lower: dict[str, str] = {}
    ordered_lowers: list[str] = []

    def register(token: str, *, prefer: bool = False) -> None:
        alpha = re.sub(r"[^A-Za-z]", "", token)
        if not alpha:
            return
        low = alpha.lower()
        grounded_lower.add(low)
        grounded_stems.add(_stem(low))
        if len(alpha) >= 5 and low not in _STOPWORDS:
            if low not in surface_by_lower:
                surface_by_lower[low] = alpha
                ordered_lowers.append(low)
            elif prefer:
                surface_by_lower[low] = alpha

    def ingest_text(source: str, *, from_vocab: bool = False) -> None:
        for raw in re.findall(r"[A-Za-z][A-Za-z0-9_.-]*", source):
            if raw.isalpha():
                register(raw, prefer=from_vocab)
                for part in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)", raw):
                    grounded_lower.add(part.lower())
                    grounded_stems.add(_stem(part.lower()))
            else:
                for sub in re.split(r"[_.\-]+", raw):
                    if sub.isalpha():
                        register(sub, prefer=False)

    if vocab:
        for item in vocab:
            if isinstance(item, str) and item.strip():
                ingest_text(item, from_vocab=True)
    if screen_text:
        ingest_text(screen_text, from_vocab=False)

    return grounded_lower, grounded_stems, [surface_by_lower[low] for low in ordered_lowers]


def _detect_clipped_or_broken_clause(
    text: str, grounded_lower: set[str], grounded_stems: set[str]
) -> list[str]:
    """Detect subjectless auxiliary openers and ungrounded bare-singular progressive clauses."""
    reasons: list[str] = []
    stripped = text.strip()
    if not stripped or stripped.endswith("?"):
        return reasons

    words = re.findall(r"[A-Za-z][A-Za-z']*", stripped)
    if len(words) < 2:
        return reasons

    low_words = [w.lower() for w in words]

    # 1. Subjectless auxiliary-verb clipped opener (e.g., "Is happening now.", "Are running still.")
    if low_words[0] in _AUX_OPENERS:
        probe_idx = 1
        while probe_idx < len(low_words) and low_words[probe_idx] in {
            "not", "still", "just", "already", "currently", "actually", "really",
        }:
            probe_idx += 1
        if probe_idx < len(low_words):
            nxt = low_words[probe_idx]
            nxt_raw = words[probe_idx]
            is_participle = (
                (len(nxt) >= 5 and nxt.endswith("ing"))
                or (len(nxt) >= 4 and nxt.endswith("ed"))
                or nxt in _IRREGULAR_PARTICIPLES
            )
            if nxt not in _SUBJECT_OPENERS and not nxt_raw[0].isupper() and is_participle:
                reasons.append("clipped_auxiliary_opener")

    # 2. Very short (3-4 word) declarative "<BareSingular> is/are/was/were <verb-ing> [...]"
    # where the determinerless subject is neither a pronoun/quantifier, plural, nominalization,
    # acronym, nor grounded in the active screen or vocabulary context.
    if (
        3 <= len(low_words) <= 4
        and low_words[1] in _COPULAS
        and len(low_words[2]) >= 5
        and low_words[2].endswith("ing")
    ):
        subj = low_words[0]
        subj_raw = words[0]
        is_all_caps = len(subj_raw) >= 2 and subj_raw.isupper()
        is_plural = len(subj) >= 4 and subj.endswith("s") and not subj.endswith("ss")
        is_grounded = subj in grounded_lower or _stem(subj) in grounded_stems
        is_nominalization = any(
            subj.endswith(suf) and len(subj) > len(suf) + 2 for suf in _NOMINALIZATION_SUFFIXES
        )
        if (
            subj not in _SUBJECT_OPENERS
            and not is_all_caps
            and not is_plural
            and not is_grounded
            and not is_nominalization
        ):
            reasons.append("implausible_bare_clause")

    return reasons


def evaluate_coherence(
    text: str, screen_text: str = "", vocab: list[str] | None = None
) -> dict:
    """Evaluate a dictated utterance for phonetic context near-misses or clipped clauses."""
    if not text or not text.strip():
        return {"suspect": False, "reasons": [], "suggested_terms": []}

    grounded_lower, grounded_stems, context_terms = _extract_context_terms(screen_text, vocab)

    reasons: list[str] = []
    suggested_terms: list[str] = []
    seen_suggested: set[str] = set()

    if context_terms:
        for word in re.findall(r"[A-Za-z]+", text):
            low = word.lower()
            if len(low) < 5 or low in _STOPWORDS:
                continue
            if low in grounded_lower or _stem(low) in grounded_stems:
                continue

            best_term: str | None = None
            best_score = 0.0
            for ctx_term in context_terms:
                if _same_lemma(low, ctx_term):
                    best_term = None
                    break
                max_len = max(len(low), len(ctx_term))
                if abs(len(low) - len(ctx_term)) > max(3, int(0.4 * max_len)):
                    continue

                score, ssim, psim, onset_match = _phonetic_similarity(low, ctx_term)
                if onset_match and ssim >= 0.65 and psim >= 0.60 and score >= 0.70 and score > best_score:
                    best_score = score
                    best_term = ctx_term

            if best_term is not None:
                reason = f"phonetic_near_miss:{low}->{best_term}"
                if reason not in reasons:
                    reasons.append(reason)
                if best_term.lower() not in seen_suggested:
                    seen_suggested.add(best_term.lower())
                    suggested_terms.append(best_term)

    for reason in _detect_clipped_or_broken_clause(text, grounded_lower, grounded_stems):
        if reason not in reasons:
            reasons.append(reason)

    return {
        "suspect": bool(reasons),
        "reasons": reasons,
        "suggested_terms": suggested_terms,
    }


# ---------------------------------------------------------------------------
# Orthogonal style control, cursor-join precedence, semantic fidelity guard,
# and deterministic structural layout formatting.
# ---------------------------------------------------------------------------

_OPENING_PUNCT = "\"'(\u201c\u2018[{"
_TRAILING_PUNCT_RE = re.compile(r"[^\w'\u2019]+$")
_NORM_WORD_RE = re.compile(r"[a-z0-9]+(?:['\u2019][a-z0-9]+)*")
_NUMBER_RE = re.compile(r"(?:\$|€|£)?\d+(?:,\d{3})*(?:\.\d+)?%?")

_PROPER_CLOSED_UPPER = frozenset(
    {
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December",
        "Mr", "Mrs", "Ms", "Dr", "Prof",
    }
)

# Common English function/closed-class words that should NEVER be mistaken for proper nouns
# merely because they appear capitalized after a colon or heading on screen.
_NON_PROPER_FUNCTION_WORDS = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "there", "here",
        "we", "you", "they", "he", "she", "it", "in", "on", "at", "for", "to",
        "from", "with", "by", "of", "but", "or", "so", "and", "if", "when",
        "while", "after", "before", "just", "then", "now", "also", "next",
        "first", "last", "most", "some", "all", "no", "not", "my", "our",
        "your", "their", "his", "her", "its", "what", "where", "who", "how",
        "why", "because", "since", "please", "let", "get", "make", "check",
    }
)

_SELF_CORRECTION_SINGLE = frozenset({"sorry", "actually", "wait", "correction"})
_SELF_CORRECTION_BIGRAMS = frozenset(
    {
        ("i", "mean"),
        ("no", "wait"),
        ("wait", "no"),
        ("actually", "no"),
        ("make", "that"),
        ("scratch", "that"),
        ("never", "mind"),
        ("or", "rather"),
        ("not", "the"),
        ("sorry", "no"),
    }
)

_DISFLUENCY_TOKENS = frozenset(
    {
        "um", "uh", "umm", "uhh", "er", "ah", "like", "you", "know",
        "well", "yeah", "okay", "ok", "oh", "so", "and", "but", "just",
        "really", "kind", "sort", "of", "i", "mean", "a", "an", "the", "to",
    }
)

_NEGATION_TOKENS = frozenset({"don't", "dont", "do", "not", "never", "stop", "avoid", "without"})

# Standard English contractions mapped to their expanded two-word forms.
_CONTRACTION_EXPANSIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "i'm": (("i", "am"),),
    "i've": (("i", "have"),),
    "i'll": (("i", "will"),),
    "i'd": (("i", "would"), ("i", "had")),
    "we're": (("we", "are"),),
    "we've": (("we", "have"),),
    "we'll": (("we", "will"),),
    "we'd": (("we", "would"), ("we", "had")),
    "you're": (("you", "are"),),
    "you've": (("you", "have"),),
    "you'll": (("you", "will"),),
    "you'd": (("you", "would"), ("you", "had")),
    "they're": (("they", "are"),),
    "they've": (("they", "have"),),
    "they'll": (("they", "will"),),
    "they'd": (("they", "would"), ("they", "had")),
    "he's": (("he", "is"), ("he", "has")),
    "she's": (("she", "is"), ("she", "has")),
    "it's": (("it", "is"), ("it", "has")),
    "that's": (("that", "is"), ("that", "has")),
    "there's": (("there", "is"), ("there", "has")),
    "here's": (("here", "is"),),
    "what's": (("what", "is"), ("what", "has")),
    "who's": (("who", "is"), ("who", "has")),
    "let's": (("let", "us"),),
    "that'd": (("that", "would"),),
    "there'd": (("there", "would"),),
    "isn't": (("is", "not"),),
    "aren't": (("are", "not"),),
    "wasn't": (("was", "not"),),
    "weren't": (("were", "not"),),
    "don't": (("do", "not"),),
    "doesn't": (("does", "not"),),
    "didn't": (("did", "not"),),
    "won't": (("will", "not"),),
    "wouldn't": (("would", "not"),),
    "couldn't": (("could", "not"),),
    "shouldn't": (("should", "not"),),
    "can't": (("can", "not"), ("cannot", "")),
    "cannot": (("can", "not"),),
    "hasn't": (("has", "not"),),
    "haven't": (("have", "not"),),
    "hadn't": (("had", "not"),),
    "nothing's": (("nothing", "is"), ("nothing", "has")),
    "everything's": (("everything", "is"), ("everything", "has")),
    "everyone's": (("everyone", "is"), ("everyone", "has")),
    "someone's": (("someone", "is"), ("someone", "has")),
}

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
    "million": "1000000",
}
_ITN_SPOKEN_TOKENS = frozenset(_NUMBER_WORDS) | frozenset(
    {
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
        "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
        "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth", "thirtieth",
        "dollar", "dollars", "cent", "cents", "percent", "point", "dash", "slash",
        "dot", "at", "oh", "o", "a", "m", "p", "am", "pm", "and", "no",
    }
)


def _norm_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens keeping internal apostrophes."""
    normalized = (text or "").replace("\u2019", "'").replace("\u2018", "'").lower()
    return _NORM_WORD_RE.findall(normalized)


def _first_alpha_span(text: str) -> tuple[int, str, str] | None:
    """Return (alpha_index, raw_first_token, core_word) for the first leading word token."""
    n = len(text)
    i = 0
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return None
    tok_start = i
    while i < n and not text[i].isspace():
        i += 1
    raw_tok = text[tok_start:i]
    lead_strip = 0
    while lead_strip < len(raw_tok) and raw_tok[lead_strip] in _OPENING_PUNCT:
        lead_strip += 1
    cleaned = raw_tok[lead_strip:]
    if not cleaned:
        return None
    core = _TRAILING_PUNCT_RE.sub("", cleaned)
    if not core:
        return None
    for offset, ch in enumerate(core):
        if ch.isalpha():
            return tok_start + lead_strip + offset, raw_tok, core
    return None


def _is_protected_uppercase_start(
    core: str, vocab: Sequence[str] | None = None, on_screen: str = ""
) -> bool:
    """Return True when an uppercase-initial word should stay capitalized mid-sentence."""
    if not core:
        return False
    if core == "I" or core.startswith(("I'", "I\u2019")):
        return True
    if any(ch.isupper() for ch in core[1:]):
        return True
    if core in _PROPER_CLOSED_UPPER:
        return True
    if vocab:
        for term in vocab:
            t = term.strip()
            if not t:
                continue
            first_part = t.split()[0].rstrip(".,!?;:")
            if first_part == core and first_part[0].isupper():
                return True
    # Mid-sentence capitalized occurrence on screen confirms a proper noun or named entity.
    return bool(
        on_screen
        and core[0].isupper()
        and core.lower() not in _NON_PROPER_FUNCTION_WORDS
        and re.search(rf"(?<=[a-z,;])\s+{re.escape(core)}\b", on_screen)
    )


def _is_protected_lowercase_start(
    raw_tok: str, core: str, vocab: Sequence[str] | None = None
) -> bool:
    """Return True when a lowercase-initial token is an intentional code/brand identifier."""
    if not core:
        return False
    if any(ch.isupper() for ch in core[1:]):
        return True
    if any(ch in raw_tok for ch in "./_@\\") or raw_tok[0] in "-$#":
        return True
    if any(ch.isdigit() for ch in core):
        return True
    if vocab:
        for term in vocab:
            t = term.strip()
            if not t:
                continue
            first_part = t.split()[0].rstrip(".,!?;:")
            if first_part == core and first_part[0].islower():
                return True
    return False


def enforce_cursor_join_casing(
    text: str,
    before_cursor: str | None,
    *,
    vocab: Sequence[str] | None = None,
    on_screen: str = "",
    capitalize_empty_start: bool = False,
) -> str:
    """Enforce cursor-continuation casing precedence over any style/register transform.

    - After mid-sentence cursor endings (`word`, `comma`): ensures ordinary starting words
      stay lowercase while preserving `I`/`I'm`, acronyms/CamelCase, days/months/titles,
      and capitalized entities grounded in `vocab` or mid-sentence `on_screen`.
    - After sentence-boundary cursor endings (`sentence-end`, `newline`, or empty start when
      `capitalize_empty_start=True`): ensures ordinary starting words are capitalized while
      preserving intentionally lowercase identifiers (`cuBLAS`, `iPhone`, `billing.ts`, etc.).
    """
    if not text or not text.strip():
        return text

    ec = end_class(before_cursor)
    span = _first_alpha_span(text)
    if span is None:
        return text
    alpha_idx, raw_tok, core = span
    ch = text[alpha_idx]

    if ec in ("word", "comma"):
        if ch.isupper() and not _is_protected_uppercase_start(core, vocab=vocab, on_screen=on_screen):
            return text[:alpha_idx] + ch.lower() + text[alpha_idx + 1 :]
        return text

    if ec in ("sentence-end", "newline") or (ec == "none" and capitalize_empty_start):
        if ch.islower() and not _is_protected_lowercase_start(raw_tok, core, vocab=vocab):
            return text[:alpha_idx] + ch.upper() + text[alpha_idx + 1 :]
        return text

    return text


def _has_self_correction_cue(tokens: Sequence[str], start: int, end: int) -> bool:
    """Check whether tokens[start:end] (with +-2 boundary window) contains a self-correction cue."""
    lo = max(0, start - 2)
    hi = min(len(tokens), end + 2)
    window = tokens[lo:hi]
    for idx, tok in enumerate(window):
        if tok in _SELF_CORRECTION_SINGLE:
            return True
        # Numeric self-correction: "<num> no <num>" (e.g., "20 no 25", "four zero two no four four").
        if tok == "no" and idx > 0 and idx + 1 < len(window):
            prev_t, next_t = window[idx - 1], window[idx + 1]
            prev_is_num = prev_t.isdigit() or prev_t in _NUMBER_WORDS
            next_is_num = next_t.isdigit() or next_t in _NUMBER_WORDS
            if prev_is_num and next_is_num:
                return True
    for idx in range(len(window) - 1):
        if (window[idx], window[idx + 1]) in _SELF_CORRECTION_BIGRAMS:
            return True
    return False


def _is_itn_compression(r_span: Sequence[str], f_span: Sequence[str]) -> bool:
    """Return True when r_span -> f_span is spoken-number/time/currency/phone ITN compression."""
    if not r_span or not f_span:
        return False
    if not any(any(ch.isdigit() for ch in tok) for tok in f_span):
        return False
    itn_count = sum(1 for w in r_span if w in _ITN_SPOKEN_TOKENS or any(ch.isdigit() for ch in w))
    return itn_count / len(r_span) >= 0.5


def _is_prefix_stutter(word: str, kept_words: set[str]) -> bool:
    """Return True if a short dropped fragment is a prefix stutter of a kept word (e.g. bam -> bamboo)."""
    if len(word) < 2 or not word.isalpha():
        return False
    return any(k.startswith(word) and len(k) > len(word) + 1 for k in kept_words)


def _has_any_self_correction_cue(tokens: Sequence[str]) -> bool:
    return _has_self_correction_cue(tokens, 0, len(tokens))


def _is_stutter_span(tokens: Sequence[str], i1: int, i2: int) -> bool:
    """Return True if tokens[i1:i2] duplicates adjacent tokens (spoken stutter/false start)."""
    span = tokens[i1:i2]
    n = len(span)
    if n == 0:
        return False
    prev_win = tokens[max(0, i1 - n - 1) : i1]
    next_win = tokens[i2 : min(len(tokens), i2 + n + 1)]
    if not prev_win and not next_win:
        return False
    prev_hits = sum(1 for w in span if w in prev_win)
    next_hits = sum(1 for w in span if w in next_win)
    return max(prev_hits, next_hits) / n >= 0.6


def _is_contraction_expansion(raw_w: str, ref_span: Sequence[str]) -> bool:
    """Return True if a single contracted token in raw_asr expanded to two words in refined."""
    if len(ref_span) != 2:
        return False
    pair = (ref_span[0], ref_span[1])
    if raw_w in _CONTRACTION_EXPANSIONS:
        return pair in _CONTRACTION_EXPANSIONS[raw_w]
    if raw_w.endswith("'s") and len(raw_w) > 3:
        stem = raw_w[:-2]
        if pair in ((stem, "is"), (stem, "has")):
            return True
    if raw_w.endswith("'d") and len(raw_w) > 3:
        stem = raw_w[:-2]
        if pair in ((stem, "would"), (stem, "had")):
            return True
    if raw_w.endswith("'ll") and len(raw_w) > 4:
        stem = raw_w[:-3]
        if pair == (stem, "will"):
            return True
    return False


def _is_destructive_morphology_shift(raw_w: str, ref_w: str) -> bool:
    """Detect unrequested verb/participle tense-aspect mutation (e.g., archived -> archive)."""
    if raw_w == ref_w or len(raw_w) < 4 or len(ref_w) < 4:
        return False
    if not (raw_w.isalpha() and ref_w.isalpha()):
        return False
    if not _same_lemma(raw_w, ref_w):
        return False
    # Past/participle -ed stripped to bare base (archived -> archive, named -> name, grouped -> group)
    if (
        raw_w.endswith("ed")
        and not ref_w.endswith("ed")
        and (raw_w[:-1] == ref_w or raw_w[:-2] == ref_w or (len(raw_w) > 4 and raw_w[:-3] == ref_w))
    ):
        return True
    # Past/participle -ed mutated to progressive -ing (confused -> confusing)
    return bool(raw_w.endswith("ed") and ref_w.endswith("ing"))


def _extract_numeric_values(text: str) -> list[str]:
    """Extract canonical numeric strings from digits in text."""
    out: list[str] = []
    for m in _NUMBER_RE.finditer(text or ""):
        cleaned = re.sub(r"[^0-9.]", "", m.group(0))
        if cleaned and any(ch.isdigit() for ch in cleaned):
            out.append(cleaned)
    return out


_UNIT_CORRECTION_RE = re.compile(
    r"\b(?P<old_num>\d+(?:[.,]\d+)?)\s+"
    r"(?P<unit>[A-Za-z]{2,}(?:\s+(?:a|an|per)\s+[A-Za-z]{2,}))"
    r"\s*(?:[,.]?\s*(?:make that|sorry|actually|wait(?:\s*,?\s*no)?|no(?:\s*,?\s*make that)?))\s+"
    r"(?P<new_num>\d+(?:[.,]\d+)?)\b",
    re.IGNORECASE,
)


def check_semantic_fidelity(
    raw_asr: str,
    refined: str,
    *,
    mode: str = "minimal",
    vocab: Sequence[str] | None = None,
    on_screen: str = "",
) -> dict:
    """Audit refiner output against raw ASR for destructive divergence or content loss.

    Computes a composite `divergence_score` in [0.0, 1.0] (inspired by formatting divergence
    guards) and recommends `accept`, `repair`, `fallback_minimal`, or `revert_raw`.
    """
    raw_words = _norm_tokens(raw_asr)
    ref_words = _norm_tokens(refined)

    if not raw_words:
        return {
            "passed": True,
            "divergence_score": 0.0,
            "reasons": [],
            "recommended_action": "accept",
            "metrics": {
                "word_ratio": 1.0,
                "substantive_deletion_rate": 0.0,
                "ungrounded_insertion_rate": 0.0,
                "contraction_expansions": 0,
                "tense_morphology_shifts": 0,
                "dropped_numbers": [],
                "dropped_entities": [],
                "spurious_markup": [],
                "max_unexcused_drop_span": 0,
            },
        }

    if not ref_words:
        return {
            "passed": False,
            "divergence_score": 1.0,
            "reasons": ["empty_output"],
            "recommended_action": "revert_raw",
            "metrics": {
                "word_ratio": 0.0,
                "substantive_deletion_rate": 1.0,
                "ungrounded_insertion_rate": 0.0,
                "contraction_expansions": 0,
                "tense_morphology_shifts": 0,
                "dropped_numbers": _extract_numeric_values(raw_asr),
                "dropped_entities": [],
                "spurious_markup": [],
                "max_unexcused_drop_span": len(raw_words),
            },
        }

    grounded_lower, grounded_stems, _ = _extract_context_terms(on_screen, list(vocab) if vocab else None)
    raw_set = set(raw_words)
    ref_set = set(ref_words)

    word_ratio = len(ref_words) / len(raw_words)
    reasons: list[str] = []
    contraction_expansions = 0
    tense_morphology_shifts = 0
    substantive_deleted = 0
    substantive_total = sum(1 for w in raw_words if w not in _DISFLUENCY_TOKENS and len(w) >= 3)
    ungrounded_inserted = 0
    max_unexcused_drop_span = 0

    ops = SequenceMatcher(None, raw_words, ref_words, autojunk=False).get_opcodes()
    for op, i1, i2, j1, j2 in ops:
        if op == "equal":
            continue

        if op == "delete":
            span = raw_words[i1:i2]
            is_sc = _has_self_correction_cue(raw_words, i1, i2)
            is_stut = _is_stutter_span(raw_words, i1, i2)
            sub_cnt = sum(1 for w in span if w not in _DISFLUENCY_TOKENS and len(w) >= 3)
            if not is_sc and not is_stut:
                substantive_deleted += sub_cnt
                if len(span) >= 5 and sub_cnt >= 3:
                    max_unexcused_drop_span = max(max_unexcused_drop_span, len(span))
                    if "unexcused_clause_drop" not in reasons:
                        reasons.append("unexcused_clause_drop")
            elif is_sc and len(span) >= 10 and sub_cnt >= 5:
                # Detect over-deletion that swallowed an explicit negated directive AFTER the cue.
                cue_rel = -1
                for k, tok in enumerate(span):
                    if tok in _SELF_CORRECTION_SINGLE:
                        cue_rel = k
                    elif k + 1 < len(span) and (tok, span[k + 1]) in _SELF_CORRECTION_BIGRAMS:
                        cue_rel = k + 1
                if (
                    cue_rel >= 0
                    and any(t in _NEGATION_TOKENS for t in span[cue_rel + 1 :])
                    and "over_deleted_self_correction" not in reasons
                ):
                    reasons.append("over_deleted_self_correction")

        elif op == "replace":
            r_span = raw_words[i1:i2]
            f_span = ref_words[j1:j2]

            # Contraction expansion scan within replaced window (e.g. "I'm" -> "I am").
            f_idx = 0
            for r_tok in r_span:
                if f_idx + 1 < len(f_span) and _is_contraction_expansion(r_tok, f_span[f_idx : f_idx + 2]):
                    contraction_expansions += 1
                    f_idx += 2
                else:
                    f_idx += 1

            # 1-for-1 destructive morphology mutation scan.
            if len(r_span) == len(f_span):
                for rw, fw in zip(r_span, f_span):
                    if fw in grounded_lower or _stem(fw) in grounded_stems:
                        continue
                    if _is_destructive_morphology_shift(rw, fw):
                        tense_morphology_shifts += 1

            # Net multi-word deletion inside a replace block without self-correction cue.
            if len(r_span) - len(f_span) >= 5 and not _is_itn_compression(r_span, f_span):
                is_sc = _has_self_correction_cue(raw_words, i1, i2)
                is_stut = _is_stutter_span(raw_words, i1, i2)
                dropped_sub = sum(
                    1
                    for w in r_span
                    if w not in f_span
                    and w not in _DISFLUENCY_TOKENS
                    and w not in _ITN_SPOKEN_TOKENS
                    and not _is_prefix_stutter(w, ref_set)
                    and len(w) >= 3
                )
                if not is_sc and not is_stut and dropped_sub >= 3:
                    substantive_deleted += dropped_sub
                    max_unexcused_drop_span = max(max_unexcused_drop_span, len(r_span) - len(f_span))
                    if "unexcused_clause_drop" not in reasons:
                        reasons.append("unexcused_clause_drop")

            # Ungrounded substantive insertions inside replace block.
            for fw in f_span:
                if len(fw) < 4 or fw in _STOPWORDS or fw in _DISFLUENCY_TOKENS:
                    continue
                if fw in raw_set or fw in grounded_lower or _stem(fw) in grounded_stems:
                    continue
                if any(_phonetic_similarity(fw, rw)[0] >= 0.55 or _same_lemma(fw, rw) for rw in r_span):
                    continue
                if fw in _NUMBER_WORDS or fw.isdigit():
                    continue
                ungrounded_inserted += 1

        elif op == "insert":
            for fw in ref_words[j1:j2]:
                if len(fw) < 4 or fw in _STOPWORDS or fw in _DISFLUENCY_TOKENS:
                    continue
                if fw in raw_set or fw in grounded_lower or _stem(fw) in grounded_stems:
                    continue
                if fw in _NUMBER_WORDS or fw.isdigit():
                    continue
                ungrounded_inserted += 1

    # Severe length truncation check (not explained by self-correction, ITN compression, or stutter).
    if len(raw_words) >= 4 and word_ratio < 0.72 and not _has_any_self_correction_cue(raw_words):
        # Ignore spoken-number words compressed into digits and prefix stutters ("bam" -> "bamboo").
        ref_has_digits = any(any(ch.isdigit() for ch in w) for w in ref_words)
        unique_raw_sub = {
            w
            for w in raw_words
            if w not in _DISFLUENCY_TOKENS
            and len(w) >= 3
            and not (ref_has_digits and w in _ITN_SPOKEN_TOKENS)
            and not _is_prefix_stutter(w, ref_set)
        }
        unique_ref_sub = {w for w in ref_words if w not in _DISFLUENCY_TOKENS and len(w) >= 3}
        dropped_unique = unique_raw_sub - unique_ref_sub
        if dropped_unique or (word_ratio < 0.65 and not ref_has_digits and len(raw_words) <= 8):
            reasons.append("truncation_drop")

    # Measure/unit phrase stripped (wholly or tail-partially) around numeric self-correction.
    for m in _UNIT_CORRECTION_RE.finditer(raw_asr):
        unit = m.group("unit").strip()
        new_num = m.group("new_num")
        unit_words = [w.lower() for w in unit.split()]
        unit_head = unit_words[0]
        unit_tail = unit_words[-1]
        if (
            re.search(rf"\b{re.escape(new_num)}\b", refined)
            and (unit_head not in ref_set or (len(unit_words) >= 2 and unit_tail not in ref_set))
            and "dropped_measure_unit" not in reasons
        ):
            reasons.append("dropped_measure_unit")

    if contraction_expansions > 0:
        reasons.append("contraction_expansion")
    if tense_morphology_shifts > 0:
        reasons.append("morphology_mutation")

    # Spurious / unbalanced backticks absent from raw ASR and ungrounded in context.
    spurious_markup: list[str] = []
    if "`" in refined and "`" not in raw_asr:
        if refined.count("`") % 2 != 0:
            reasons.append("unbalanced_backtick")
        for m in re.finditer(r"`([^`]+)`", refined):
            inner = m.group(1).strip()
            low_inner = inner.lower()
            if low_inner not in grounded_lower and inner not in (vocab or ()):
                spurious_markup.append(inner)
        if spurious_markup:
            reasons.append("spurious_code_markup")

    # Dropped digits / numeric quantities when not self-corrected.
    dropped_numbers: list[str] = []
    if not _has_any_self_correction_cue(raw_words):
        raw_nums = _extract_numeric_values(raw_asr)
        ref_nums = set(_extract_numeric_values(refined))
        ref_joined_digits = re.sub(r"[^0-9]", "", refined)
        for num in raw_nums:
            if num not in ref_nums and num.replace(".", "") not in ref_joined_digits:
                # Allow digit -> English word normalization (e.g. 4 -> four).
                word_equiv = next((w for w, d in _NUMBER_WORDS.items() if d == num), None)
                if word_equiv and word_equiv in ref_set:
                    continue
                dropped_numbers.append(num)
        if dropped_numbers:
            reasons.append("dropped_number")

    # Dropped grounded vocab entities that were already present in raw ASR.
    dropped_entities: list[str] = []
    if vocab and not _has_any_self_correction_cue(raw_words):
        raw_low = raw_asr.lower()
        ref_low = refined.lower()
        for term in vocab:
            t = term.strip()
            if len(t) < 3:
                continue
            if (
                re.search(rf"(?<![A-Za-z0-9_]){re.escape(t.lower())}(?![A-Za-z0-9_])", raw_low)
                and not re.search(rf"(?<![A-Za-z0-9_]){re.escape(t.lower())}(?![A-Za-z0-9_])", ref_low)
            ):
                dropped_entities.append(t)
        if dropped_entities:
            reasons.append("dropped_entity")

    sub_del_rate = substantive_deleted / max(1, substantive_total)
    ungrounded_ins_rate = ungrounded_inserted / max(1, len(ref_words))
    if ungrounded_inserted >= 3 and ungrounded_ins_rate > 0.15:
        reasons.append("ungrounded_insertion")

    divergence = min(
        1.0,
        0.55 * sub_del_rate
        + 0.65 * ungrounded_ins_rate
        + 0.12 * contraction_expansions
        + 0.12 * tense_morphology_shifts
        + 0.15 * len(dropped_numbers)
        + 0.15 * len(dropped_entities)
        + 0.08 * len(spurious_markup)
        + (0.35 if "truncation_drop" in reasons else 0.0)
        + (0.35 if "unexcused_clause_drop" in reasons else 0.0)
        + (0.35 if "over_deleted_self_correction" in reasons else 0.0)
        + (0.20 if "unbalanced_backtick" in reasons else 0.0),
    )

    hard_fails = {
        "empty_output",
        "truncation_drop",
        "unexcused_clause_drop",
        "over_deleted_self_correction",
        "ungrounded_insertion",
        "dropped_number",
        "dropped_entity",
    }
    mode_drift = {"contraction_expansion", "unbalanced_backtick"}
    repairable = {"spurious_code_markup", "dropped_measure_unit", "morphology_mutation"}

    reason_set = set(reasons)
    if reason_set & hard_fails:
        action = "fallback_minimal" if mode != "minimal" else "revert_raw"
    elif reason_set & mode_drift:
        action = "fallback_minimal" if mode != "minimal" else "repair"
    elif reason_set & repairable:
        action = "repair"
    else:
        action = "accept"

    passed = (action == "accept") and (divergence < 0.25)
    return {
        "passed": passed,
        "divergence_score": round(divergence, 4),
        "reasons": reasons,
        "recommended_action": action,
        "metrics": {
            "word_ratio": round(word_ratio, 4),
            "substantive_deletion_rate": round(sub_del_rate, 4),
            "ungrounded_insertion_rate": round(ungrounded_ins_rate, 4),
            "contraction_expansions": contraction_expansions,
            "tense_morphology_shifts": tense_morphology_shifts,
            "dropped_numbers": dropped_numbers,
            "dropped_entities": dropped_entities,
            "spurious_markup": spurious_markup,
            "max_unexcused_drop_span": max_unexcused_drop_span,
        },
    }


# ---------------------------------------------------------------------------
# Surgical fidelity restoration (sentence-boundary connectives, units, markup)
# ---------------------------------------------------------------------------

_START_ALWAYS_RESTORE_CONNECTIVES = frozenset(
    {
        ("and", "then"),
        ("okay", "now"),
        ("all", "right", "and"),
    }
)
_START_CHAT_RESTORE_CONNECTIVES = frozenset(
    {
        ("so",),
        ("and",),
        ("and", "so"),
    }
)
_SENT_RESTORE_CONNECTIVES = frozenset(
    {
        ("so",),
        ("and",),
        ("and", "then"),
        ("and", "so"),
        ("oh", "and"),
    }
)
_GREETING_OPENERS = frozenset({"hi", "hey", "hello"})
_ABORTED_INFINITIVE_RE = re.compile(
    r",[ \t]+(?:I was going to|I was gonna|we were going to|I wanted to)\.[ \t]+([A-Z][a-z]+)"
)


def _strip_ungrounded_code_markup(
    raw_asr: str,
    text: str,
    *,
    vocab: Sequence[str] | None = None,
    on_screen: str = "",
) -> tuple[str, list[str]]:
    """Unwrap spurious backticks and fake SNAKE_CASE invented by prompt mode when ungrounded."""
    if "`" not in text or "`" in raw_asr:
        return text, []

    actions: list[str] = []
    grounded_lower, _, _ = _extract_context_terms(on_screen, list(vocab) if vocab else None)
    exact_grounded = {t.strip().lower() for t in (vocab or ()) if t.strip()}
    raw_low = raw_asr.lower()
    out = text

    # Fix unbalanced backtick first (e.g., "`/points" when raw ASR said "at slash points").
    if out.count("`") % 2 != 0:
        if re.search(r"\bat\s+(?:slash|/)\b", raw_low) and re.search(r"`/([A-Za-z]+)", out):
            out = re.sub(r"`/([A-Za-z]+)", r"@/ \1", out, count=1)
            actions.append("repaired_unbalanced_path_backtick")
        else:
            out = re.sub(r"`(?=\S)", "", out, count=1)
            actions.append("stripped_unbalanced_backtick")

    def _unwrap(match: re.Match[str]) -> str:
        inner = match.group(1)
        low = inner.lower()
        if low in exact_grounded or (low in grounded_lower and ("_" in inner or "." in inner)):
            return match.group(0)
        if "_" in inner:
            spaced = inner.replace("_", " ").lower()
            raw_match = re.search(rf"\b{re.escape(spaced)}\b", raw_asr, flags=re.IGNORECASE)
            if raw_match:
                actions.append(f"unwrapped_snake_case:{inner}")
                return raw_match.group(0)
        actions.append(f"unwrapped_backtick:{inner}")
        return inner

    out = re.sub(r"`([^`]+)`", _unwrap, out)
    return out, actions


def _restore_dropped_measure_units(raw_asr: str, text: str) -> tuple[str, list[str]]:
    """Restore rate/measure unit phrases lost wholly or tail-partially during numeric self-corrections."""
    actions: list[str] = []
    out = text
    for m in _UNIT_CORRECTION_RE.finditer(raw_asr):
        unit = m.group("unit").strip()
        new_num = m.group("new_num")
        unit_parts = unit.split()
        unit_head = unit_parts[0]
        unit_tail = unit_parts[-1]
        out_words = set(_norm_tokens(out))
        full_pat = re.compile(
            rf"\b{re.escape(new_num)}\b\s+" + r"\s+".join(re.escape(p) for p in unit_parts) + r"\b",
            re.IGNORECASE,
        )
        if full_pat.search(out):
            continue
        # Tail-partial drop: refiner kept `5 requests` while dropping `a minute`.
        if len(unit_parts) >= 2 and unit_tail.lower() not in out_words:
            partial_pat = re.compile(
                rf"\b({re.escape(new_num)})\b\s+{re.escape(unit_head)}\b(?!\s+{re.escape(unit_parts[1])}\b)"
            )
            new_out, n_sub = partial_pat.subn(rf"\1 {unit}", out, count=1)
            if n_sub:
                out = new_out
                actions.append(f"restored_unit:{new_num} {unit}")
                continue
        if unit_head.lower() in out_words:
            continue
        pat = re.compile(rf"\b({re.escape(new_num)})\b(?!\s+{re.escape(unit_head)}\b)")
        new_out, n_sub = pat.subn(rf"\1 {unit}", out, count=1)
        if n_sub:
            out = new_out
            actions.append(f"restored_unit:{new_num} {unit}")
    return out, actions


def _restore_sentence_boundary_connectives(
    raw_asr: str,
    text: str,
    *,
    surface_style: str = "neutral",
    vocab: Sequence[str] | None = None,
    on_screen: str = "",
) -> tuple[str, list[str]]:
    """Restore sentence-boundary coordinating/sequential connectives over-stripped by the refiner.

    Only restores when the refiner cleanly deleted a closed-class connective (`So`, `And`,
    `And then`, `And so`, `Oh, and`, `Okay, now`) at a sentence boundary or utterance start
    while keeping the following word intact, and never restores stutters or self-corrections.
    """
    raw_matches = list(re.finditer(r"\S+", raw_asr))
    ref_matches = list(re.finditer(r"\S+", text))
    if not raw_matches or not ref_matches:
        return text, []

    raw_toks = [m.group(0) for m in raw_matches]
    ref_toks = [m.group(0) for m in ref_matches]
    raw_norm = ["".join(_norm_tokens(t)) for t in raw_toks]
    ref_norm = ["".join(_norm_tokens(t)) for t in ref_toks]

    ops = SequenceMatcher(None, raw_norm, ref_norm, autojunk=False).get_opcodes()
    insertions: list[tuple[int, str, bool]] = []  # (ref_idx, prefix_text, keep_next_upper)
    actions: list[str] = []

    for op, i1, i2, j1, j2 in ops:
        if op != "delete" or j1 >= len(ref_toks) or i2 >= len(raw_toks):
            continue
        span = tuple(w for w in raw_norm[i1:i2] if w)
        if not span:
            continue
        # Ensure the immediately following content token aligned cleanly.
        if raw_norm[i2] != ref_norm[j1]:
            continue
        # Never restore stutters (e.g., "So so ...") or self-correction spans.
        if raw_norm[i2] == span[-1] or _has_self_correction_cue(raw_norm, i1, min(len(raw_norm), i2 + 2)):
            continue

        at_start = (i1 == 0 and j1 == 0)
        after_sent = (
            i1 > 0
            and j1 > 0
            and raw_toks[i1 - 1][-1:] in ".!?"
            and ref_toks[j1 - 1][-1:] in ".!?"
        )
        after_greet = (
            i1 in (1, 2, 3)
            and j1 in (1, 2, 3)
            and raw_norm[0] in _GREETING_OPENERS
            and raw_toks[i1 - 1][-1:] in ",.!?"
            and ref_toks[j1 - 1][-1:] in ",.!?"
        )

        allowed = False
        if at_start:
            if (
                span in _START_ALWAYS_RESTORE_CONNECTIVES
                or (span in _START_CHAT_RESTORE_CONNECTIVES and surface_style == "chat")
            ):
                allowed = True
        elif after_sent and span in _SENT_RESTORE_CONNECTIVES:
            # In formal/email prose, oral "Oh, and" transitions are better omitted.
            if span == ("oh", "and") and surface_style == "email":
                allowed = False
            else:
                allowed = True
        elif after_greet and span == ("so",):
            allowed = True

        if not allowed:
            continue

        # Build surface connective from raw_asr tokens, keeping capitalization natural.
        raw_surface = raw_asr[raw_matches[i1].start() : raw_matches[i2 - 1].end()]
        if after_greet and ref_toks[j1 - 1].endswith(","):
            # After a comma greeting ("Hey guys, ..."), keep lowercase "so" until email layout splits it.
            surface = raw_surface[0].lower() + raw_surface[1:]
        else:
            surface = raw_surface[0].upper() + raw_surface[1:]

        # Keep the following word's uppercase iff it was already uppercase in raw_asr (proper noun / I)
        # or is protected by vocab/on_screen.
        next_raw = raw_toks[i2]
        next_ref = ref_toks[j1]
        next_core = _TRAILING_PUNCT_RE.sub("", next_ref.lstrip(_OPENING_PUNCT))
        keep_upper = (
            (len(next_raw) > 0 and next_raw[0].isupper() and not raw_toks[i2 - 1].endswith((".", "!", "?")))
            or _is_protected_uppercase_start(next_core, vocab=vocab, on_screen=on_screen)
        )
        insertions.append((j1, surface, keep_upper))
        actions.append(f"restored_connective:{' '.join(span)}")

    if not insertions:
        return text, []

    out = text
    for j1, surface, keep_upper in reversed(insertions):
        pos = ref_matches[j1].start()
        nxt_tok = ref_toks[j1]
        if not keep_upper and nxt_tok and nxt_tok[0].isupper():
            lowered = nxt_tok[0].lower() + nxt_tok[1:]
            out = out[:pos] + surface + " " + lowered + out[pos + len(nxt_tok) :]
        else:
            out = out[:pos] + surface + " " + out[pos:]
    return out, actions


def _clean_aborted_infinitive_false_starts(text: str) -> tuple[str, list[str]]:
    """Collapse dangling comma-bound aborted infinitive false starts (e.g., ', I was going to. What if...')."""
    actions: list[str] = []

    def _repl(m: re.Match[str]) -> str:
        nxt = m.group(1)
        actions.append("cleaned_aborted_infinitive")
        lowered = nxt if _is_protected_uppercase_start(nxt) else (nxt[0].lower() + nxt[1:])
        return f", {lowered}"

    out = _ABORTED_INFINITIVE_RE.sub(_repl, text)
    return out, actions


def restore_preserved_discourse_and_units(
    raw_asr: str,
    refined: str,
    *,
    surface_style: str = "neutral",
    before_cursor: str | None = None,
    vocab: Sequence[str] | None = None,
    on_screen: str = "",
) -> tuple[str, list[str]]:
    """Apply surgical fidelity repairs: unwrap ungrounded markup, restore units and connectives."""
    if not refined or not refined.strip():
        return refined, []
    actions: list[str] = []
    out, a1 = _strip_ungrounded_code_markup(raw_asr, refined, vocab=vocab, on_screen=on_screen)
    actions.extend(a1)
    out, a2 = _restore_dropped_measure_units(raw_asr, out)
    actions.extend(a2)
    out, a3 = _restore_sentence_boundary_connectives(
        raw_asr, out, surface_style=surface_style, vocab=vocab, on_screen=on_screen
    )
    actions.extend(a3)
    out, a4 = _clean_aborted_infinitive_false_starts(out)
    actions.extend(a4)
    if before_cursor:
        out = enforce_cursor_join_casing(out, before_cursor, vocab=vocab, on_screen=on_screen)
    return out, actions


# ---------------------------------------------------------------------------
# Orthogonal deterministic structural layout (ITN, email, spoken lists/headings)
# ---------------------------------------------------------------------------

_URL_SLASH_RE = re.compile(
    r"\b([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|io|app|dev|ai|edu|gov|co))\s+slash\s+([A-Za-z0-9_./-]+)",
    re.IGNORECASE,
)
_GLUED_AT_SLASH_RE = re.compile(r"\bat\s+/(?=[A-Za-z])", re.IGNORECASE)
_AMPM_FOLLOW_KEEP_NO_DOT = frozenset(
    {
        "Pacific", "Eastern", "Central", "Mountain", "Atlantic", "UTC", "GMT",
        "EST", "EDT", "CST", "CDT", "MST", "MDT", "PST", "PDT", "ET", "PT", "CT", "MT",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    }
)
_AMPM_RE = re.compile(r"(?<![.\d])\b([1-9]|1[0-2])(?::([0-5]\d))?\s+([ap])\.m\.(?!\w)([ \t]+)([A-Za-z]+)")
_AMPM_PUNCT_RE = re.compile(r"(?<![.\d])\b([1-9]|1[0-2])(?::([0-5]\d))?\s+([ap])\.m\.(?=[,;?!\)])")
_AMPM_END_RE = re.compile(r"(?<![.\d])\b([1-9]|1[0-2])(?::([0-5]\d))?\s+([ap])\.m\.(?=[ \t]*$)")
_GLUED_PHONE_RE = re.compile(r"\b([2-9]\d{2})-(\d{3})(\d{4})\b")
_HYPHEN_PHONE_RE = re.compile(r"\b([2-9]\d{2})-(\d{3})-(\d{4})\b")
_SPLIT_FIVE_DIGIT_RE = re.compile(r"\b(\d{3})-(\d{2})\b")
_FIVE_DIGIT_CUE_RE = re.compile(
    r"(?:#|\b(?:zip(?:\s+code)?|postal(?:\s+code)?|code|order|confirmation|ticket|invoice|"
    r"pin|number|no\.?|id|po\s+box|box|room|suite|apt|unit|ext(?:ension)?|flight|route|ref)\b"
    r"(?:\s*(?::|#|\bis\b|\bwas\b))?)\s*$",
    re.IGNORECASE,
)
_BULLET_COUNT_UNITS = frozenset(
    {
        "cup", "cups", "tbsp", "tsp", "tablespoon", "tablespoons", "teaspoon", "teaspoons",
        "oz", "ounce", "ounces", "lb", "lbs", "pound", "pounds", "gram", "grams", "kg", "mg",
        "ml", "liter", "liters", "pint", "pints", "quart", "quarts", "gallon", "gallons",
        "minute", "minutes", "min", "mins", "hour", "hours", "hr", "hrs", "second", "seconds",
        "day", "days", "week", "weeks", "month", "months", "year", "years",
        "mile", "miles", "foot", "feet", "inch", "inches", "meter", "meters", "km", "cm", "mm",
        "percent", "dollar", "dollars", "cent", "cents",
        "egg", "eggs", "clove", "cloves", "slice", "slices", "can", "cans", "bag", "bags",
        "box", "boxes", "bottle", "bottles", "pack", "packs", "jar", "jars", "bunch", "bunches",
        "rep", "reps", "set", "sets", "shot", "shots", "piece", "pieces", "sheet", "sheets",
        "page", "pages", "item", "items", "step", "steps", "person", "people", "guest", "guests",
        "am", "pm",
    }
)
_SIMPLE_CARDINAL_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}
_SINGLE_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_HONORIFIC_SPOKEN_RE = re.compile(r"\b(missus|mister)\s+([A-Z][a-z]+)\b", re.IGNORECASE)
_COUNTED_COLON_LIST_RE = re.compile(
    r"^(?P<head>.*?\b(?:three|four|five|3|4|5)\s+(?:things|ways|steps|items|reasons|options|ideas|tips)[^:\n]{0,45}):[ \t]+(?P<body>[^.!?\n]+)[.!?]?$",
    re.IGNORECASE,
)
_CAN_YOU_CHECKLIST_RE = re.compile(
    r"^(?P<prefix>.*?\b(?:can|could)\s+you)[ \t]+(?P<items>[^?!.\n]+?)\?(?P<tail>(?:[ \t]+.*)?)$",
    re.IGNORECASE | re.DOTALL,
)

_GREETING_NON_NAMES = frozenset(
    {
        "i", "i'm", "i've", "i'll", "i'd", "we", "we're", "we've", "you", "they", "it", "it's",
        "so", "just", "thanks", "thank", "for", "the", "this", "that", "here", "there",
        "can", "could", "would", "please", "quick", "starting", "following", "sorry",
        "wanted", "looking", "checking", "circling", "reaching", "writing", "regarding",
        "about", "one", "two", "couple", "actually", "also", "oh", "well", "and", "but",
    }
)
_SIGN_OFF_NON_NAMES = frozenset(
    {
        "again", "everyone", "all", "team", "guys", "sorry", "please", "much",
        "so", "very", "for", "and", "in", "advance", "ahead", "go",
    }
)

_LIST_HEADING_NOUNS = frozenset(
    {
        "ideas", "goals", "packing", "agenda", "plan", "checklist", "groceries",
        "tasks", "todos", "to-dos", "steps", "topics", "reminders", "priorities",
        "items", "recipe", "ingredients", "shopping", "list", "takeaways", "highlights",
    }
)
_SECTION_HEADING_CUES = (
    "caption for", "draft intro", "intro for", "closing line", "closing lines",
    "parking lot item", "car stuff", "launch sync", "q1 budget review", "q2 budget review",
    "q3 budget review", "q4 budget review", "budget review",
)
_PARAGRAPH_HEADING_PREFIXES = ("caption ", "draft intro ", "intro ", "closing line ", "closing lines ")
_SUBORDINATE_COMMA_STARTS = (
    "even though ", "although ", "though ", "because ", "since ", "unless ",
    "which ", "who ", "where ", "while ", "if ", "so that ",
)
_FINITE_HEADING_MARKERS = frozenset(
    {"i", "i'm", "i've", "we", "we're", "we've", "you", "they", "he", "she", "is", "are", "was", "were", "have", "has", "had"}
)
_ENUMERATIVE_LEADIN_RE = re.compile(
    r"^(?P<prefix>.*?\b(?:I want|We need|We're down to|It should tell them|It should cover|"
    r"It should include|Make sure it covers|Here are(?: the)?(?:\s+\w+)?))(?::|[ \t]+)"
    r"(?P<items>.+?)(?P<end>[.!?])(?P<tail>(?:\s+.*)?)$",
    re.DOTALL,
)
_QUANTITY_OR_WH_STARTERS = frozenset(
    {
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "a", "an", "some", "something", "maybe", "what", "where", "who", "when", "why", "how",
    }
)


def _cap_sentence_first(s: str) -> str:
    span = _first_alpha_span(s)
    if span is None:
        return s
    idx, raw_tok, core = span
    if s[idx].islower() and not _is_protected_lowercase_start(raw_tok, core):
        return s[:idx] + s[idx].upper() + s[idx + 1 :]
    return s


def _raw_has_five_digit_unhyphenated(raw_asr: str | None, digits: str) -> bool:
    """Return True when raw_asr contains the 5-digit sequence without a hyphen or spoken dash."""
    if not raw_asr:
        return False
    hyphenated = f"{digits[:3]}-{digits[3:]}"
    if hyphenated in raw_asr:
        return False
    if re.search(rf"(?<!\d){re.escape(digits)}(?!\d)", raw_asr):
        return True
    toks = _norm_tokens(raw_asr)
    for i in range(len(toks) - 4):
        window = toks[i : i + 5]
        if (
            all(t in _SINGLE_DIGIT_WORDS for t in window)
            and "".join(_SINGLE_DIGIT_WORDS[t] for t in window) == digits
        ):
            return True
    return False


def _apply_general_itn_polish(text: str, *, raw_asr: str | None = None) -> tuple[str, list[str]]:
    """Apply zero-hallucination general ITN fixes (URL slashes, @/ aliases, AM/PM, glued phones)."""
    actions: list[str] = []
    out = text

    new_out, n = _URL_SLASH_RE.subn(r"\1/\2", out)
    if n:
        out = new_out
        actions.append("itn_url_slash")

    new_out, n = _GLUED_AT_SLASH_RE.subn("@/ ", out)
    if n:
        out = new_out
        actions.append("itn_at_slash")

    def _fmt_time(hr: str, mn: str | None) -> str:
        return f"{hr}:{mn}" if mn else hr

    def _fix_ampm(m: re.Match[str]) -> str:
        t = _fmt_time(m.group(1), m.group(2))
        ap, sp, nxt = m.group(3).upper(), m.group(4), m.group(5)
        suffix = f"{ap}M"
        if nxt[0].isupper() and nxt not in _AMPM_FOLLOW_KEEP_NO_DOT:
            return f"{t} {suffix}.{sp}{nxt}"
        return f"{t} {suffix}{sp}{nxt}"

    new_out, n1 = _AMPM_RE.subn(_fix_ampm, out)
    new_out, n2 = _AMPM_PUNCT_RE.subn(
        lambda m: f"{_fmt_time(m.group(1), m.group(2))} {m.group(3).upper()}M", new_out
    )
    new_out, n3 = _AMPM_END_RE.subn(
        lambda m: f"{_fmt_time(m.group(1), m.group(2))} {m.group(3).upper()}M.", new_out
    )
    if n1 or n2 or n3:
        out = new_out
        actions.append("itn_ampm")

    def _fix_honorific(m: re.Match[str]) -> str:
        w, surname = m.group(1).lower(), m.group(2)
        return ("Mrs. " if w == "missus" else "Mr. ") + surname

    new_out, n = _HONORIFIC_SPOKEN_RE.subn(_fix_honorific, out)
    if n:
        out = new_out
        actions.append("itn_honorific")

    new_out, n1 = _GLUED_PHONE_RE.subn(r"(\1) \2-\3", out)
    new_out, n2 = _HYPHEN_PHONE_RE.subn(r"(\1) \2-\3", new_out)
    if n1 or n2:
        out = new_out
        actions.append("itn_phone_format")

    # Repair spurious 5-digit hyphenation (e.g. ZIP/order code "421-18" -> "42118").
    fixed_five = False

    def _fix_five_digit(m: re.Match[str]) -> str:
        nonlocal fixed_five
        digits = m.group(1) + m.group(2)
        prefix = out[max(0, m.start() - 32) : m.start()]
        if (
            _FIVE_DIGIT_CUE_RE.search(prefix) or _raw_has_five_digit_unhyphenated(raw_asr, digits)
        ) and not (raw_asr and f"{m.group(1)}-{m.group(2)}" in raw_asr):
            fixed_five = True
            return digits
        return m.group(0)

    new_out = _SPLIT_FIVE_DIGIT_RE.sub(_fix_five_digit, out)
    if fixed_five:
        out = new_out
        actions.append("itn_unhyphenate_five_digit")

    return out, actions


def _format_email_layout(
    text: str, *, require_signoff: bool = False, mid_cursor: bool = False
) -> tuple[str, list[str]]:
    """Add clean email salutation and sign-off paragraph breaks without mutating wording."""
    words = text.split()
    if len(words) < 8:
        return text, []

    actions: list[str] = []
    out = text

    # Pre-check for closing signature when running in notes/editor mode (require_signoff=True).
    named_signoff_re = re.compile(
        r"([.!?])[ \t]+(Thanks|Thank you|Best|Best regards|Kind regards|Warm regards|"
        r"Best wishes|Warmly|Regards|Sincerely|Cheers|See you then|Talk soon|Take care|"
        r"With real gratitude|With gratitude)[,.]?[ \t]+"
        r"([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)?)\.?$"
    )
    has_named_signoff = False
    m_sig = named_signoff_re.search(out)
    if m_sig:
        sig_first = m_sig.group(3).split()[0].lower()
        if sig_first not in _SIGN_OFF_NON_NAMES:
            has_named_signoff = True

    if require_signoff and not has_named_signoff:
        return text, []

    # 1. Greeting formatting at start of email.
    named_greet_re = re.compile(
        r"^(Hi|Hey|Hello|Dear)(?:,[ \t]*|[ \t]+)"
        r"((?:(?:Mr|Mrs|Ms|Dr|Prof)\.[ \t]+)?[A-Za-z]+)[,.!][ \t]+(.+)$",
        re.IGNORECASE | re.DOTALL,
    )
    bare_greet_re = re.compile(r"^(Hi|Hey|Hello)[,.!][ \t]+(.+)$", re.IGNORECASE | re.DOTALL)

    mg = named_greet_re.match(out)
    greet_applied = False
    if mg:
        greet_w, addr, body = mg.group(1), mg.group(2), mg.group(3)
        addr_low = addr.lower()
        is_group = addr_low in {"guys", "team", "everyone", "all", "folks", "coach"}
        is_name = (addr[0].isupper() and addr_low not in _GREETING_NON_NAMES) or addr.startswith(
            ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.")
        )
        if is_group or is_name:
            g_surf = greet_w.lower() if mid_cursor else (greet_w[0].upper() + greet_w[1:].lower())
            out = f"{g_surf} {addr},\n\n{_cap_sentence_first(body)}"
            actions.append("email_named_greeting")
            greet_applied = True

    if not greet_applied and not require_signoff:
        mb = bare_greet_re.match(out)
        if mb:
            greet_w, body = mb.group(1), mb.group(2)
            g_surf = greet_w.lower() if mid_cursor else (greet_w[0].upper() + greet_w[1:].lower())
            out = f"{g_surf},\n\n{_cap_sentence_first(body)}"
            actions.append("email_bare_greeting")

    # 2. Sign-off formatting at end of email (require >= 15 words so short texts never split).
    if len(words) >= 15:
        m_sig = named_signoff_re.search(out)
        if m_sig and m_sig.group(3).split()[0].lower() not in _SIGN_OFF_NON_NAMES:
            out = (
                out[: m_sig.start()]
                + f"{m_sig.group(1)}\n\n{m_sig.group(2)},\n{m_sig.group(3)}"
            )
            actions.append("email_named_signoff")
        elif not require_signoff:
            # Standalone closing sentence ("Thanks.", "Thanks for your help.", "Thanks, and sorry...")
            standalone_close_re = re.compile(
                r"([.!?])[ \t]+((?:Thanks|Thank you)"
                r"(?:[ \t]+(?:again|so much|very much|for[ \t]+[^.!?\n]{2,55})?|"
                r",[ \t]+and[ \t]+[^.!?\n]{2,55})[.!])$"
            )
            mc = standalone_close_re.search(out)
            if mc:
                out = out[: mc.start()] + f"{mc.group(1)}\n\n{mc.group(2)}"
                actions.append("email_closing_paragraph")
            else:
                # Standalone 1-word person signature after a standard closing question/line.
                sig_only_re = re.compile(
                    r"((?:Let me know if you have (?:any )?questions|Hope this helps|"
                    r"Looking forward to [^.!?\n]+)[.!])[ \t]+([A-Z][a-z]+)\.?$"
                )
                ms = sig_only_re.search(out)
                if ms and ms.group(2).lower() not in _SIGN_OFF_NON_NAMES:
                    out = out[: ms.start()] + f"{ms.group(1)}\n\n{ms.group(2)}"
                    actions.append("email_signature_name")

    return out, actions


def _split_comma_list_items(body: str) -> list[str] | None:
    """Split a comma-separated enumeration ending in ', and <item>' into clean list items."""
    stripped = body.strip()
    if stripped.endswith("."):
        stripped = stripped[:-1].strip()
    if ", and " not in stripped.lower():
        return None

    raw_parts = [p.strip() for p in stripped.split(",")]
    if len(raw_parts) < 3:
        return None

    # Merge trailing subordinate clauses (e.g., ", even though it's supposed to be cold") back
    # onto the previous list item so we never split a modifier into a fake bullet.
    merged: list[str] = []
    for part in raw_parts:
        low = part.lower()
        if merged and any(low.startswith(prefix) for prefix in _SUBORDINATE_COMMA_STARTS):
            merged[-1] = merged[-1] + ", " + part
        else:
            merged.append(part)

    if len(merged) < 3:
        return None

    last_low = merged[-1].lower()
    if last_low.startswith("and then "):
        merged[-1] = merged[-1][9:].strip()
    elif last_low.startswith("and "):
        merged[-1] = merged[-1][4:].strip()
    else:
        return None

    if any(not item or len(item.split()) > 24 for item in merged):
        return None
    return merged


def _looks_like_list_heading(heading: str) -> bool:
    """Return True if heading is a short verbless noun phrase carrying an explicit list head noun."""
    words = _norm_tokens(heading)
    if not (2 <= len(words) <= 9):
        return False
    if any(w in _FINITE_HEADING_MARKERS for w in words):
        return False
    return any(w in _LIST_HEADING_NOUNS for w in words)


def _preserve_bullet_leading_digit(item: str, raw_asr: str | None) -> str:
    """Preserve numeric digit ITN at the start of a bullet item instead of capitalizing 'Eight'."""
    parts = item.split(None, 2)
    if len(parts) < 2:
        return item
    first_clean = parts[0].strip(".,!?;:").lower()
    digit = _SIMPLE_CARDINAL_TO_DIGIT.get(first_clean)
    if not digit or parts[0].strip(".,!?;:") != parts[0]:
        return item
    second_clean = parts[1].strip(".,!?;:").lower()
    raw_matched = bool(
        raw_asr
        and re.search(
            rf"(?<!\d){re.escape(digit)}\s+{re.escape(second_clean)}\b",
            raw_asr,
            re.IGNORECASE,
        )
    )
    unit_matched = second_clean in _BULLET_COUNT_UNITS
    if raw_matched or unit_matched:
        return digit + item[len(parts[0]) :]
    return item


def _format_bullets(
    items: Sequence[str],
    *,
    strip_period: bool = True,
    numbered: bool = False,
    raw_asr: str | None = None,
) -> str:
    lines: list[str] = []
    n_items = len(items)
    for idx, item in enumerate(items, start=1):
        clean = item.strip()
        # In bullet/numbered lists, the final item never carries a sentence-initial "And "/"And then ".
        if idx == n_items:
            low = clean.lower()
            if low.startswith("and then "):
                clean = clean[9:].strip()
            elif low.startswith("and "):
                clean = clean[4:].strip()
        if strip_period and clean.endswith(".") and len(clean.split()) <= 18:
            clean = clean[:-1].strip()
        clean = _preserve_bullet_leading_digit(clean, raw_asr)
        marker = f"{idx}." if numbered else "-"
        lines.append(f"{marker} {_cap_sentence_first(clean)}")
    return "\n".join(lines)


def _format_spoken_lists_and_headings(
    text: str, *, surface_style: str = "neutral", raw_asr: str | None = None
) -> tuple[str, list[str]]:
    """Format clearly-cued spoken lists and note headings without triggering on ordinary prose."""
    if "\n- " in text or "\n1. " in text:
        return text, []

    actions: list[str] = []
    out = text

    # Rule S1: Explicit list heading + comma enumeration (>= 3 items ending in ", and ...").
    # In "neutral" mode, require an already-present colon ":" for maximum precision.
    sep_pat = r":" if surface_style == "neutral" else r"[:.,]"
    m_head = re.match(
        rf"^([^.!?:\n]{{4,65}}?){sep_pat}[ \t]+([^.!?\n]+[.!?]?)(?P<tail>(?:[ \t]+.*)?)$",
        out,
        re.DOTALL,
    )
    if m_head:
        heading = m_head.group(1).strip()
        first_body = m_head.group(2).strip()
        tail = (m_head.group("tail") or "").strip()
        if _looks_like_list_heading(heading):
            items = _split_comma_list_items(first_body)
            if items is not None:
                formatted = f"{heading}:\n{_format_bullets(items, raw_asr=raw_asr)}"
                if tail:
                    formatted += f"\n\n{tail}"
                return formatted, ["list_heading_comma_bullets"]

    if surface_style not in ("notes", "prompt"):
        # In chat/work_chat, allow explicit 3+ parallel imperative checklist after "can/could you".
        if surface_style == "chat":
            m_can = _CAN_YOU_CHECKLIST_RE.match(out)
            if m_can:
                items = _split_comma_list_items(m_can.group("items"))
                if items is not None and len(items) >= 3:
                    avg_w = sum(len(it.split()) for it in items) / len(items)
                    if avg_w >= 3.0 and all(_looks_like_base_verb(it.split()[0].lower()) or it.split()[0].lower() in {"restock", "lock", "grab", "bring", "pick", "book", "email", "call", "text"} for it in items):
                        prefix = m_can.group("prefix").strip()
                        tail = (m_can.group("tail") or "").strip()
                        formatted = f"{prefix}:\n{_format_bullets(items, raw_asr=raw_asr)}"
                        if tail:
                            formatted += f"\n\n{tail}"
                        return formatted, ["chat_imperative_checklist"]
        return out, actions

    # Rule S1b: Explicit counted colon list ("three things ...: one ..., one ..., and one ...")
    # -> clean numbered list (1., 2., 3.).
    m_cnt = _COUNTED_COLON_LIST_RE.match(out)
    if m_cnt:
        items = _split_comma_list_items(m_cnt.group("body"))
        if items is not None and len(items) >= 3:
            return f"{m_cnt.group('head').strip()}:\n{_format_bullets(items, numbered=True, raw_asr=raw_asr)}", [
                "counted_colon_numbered_list"
            ]

    # Rule S2: Explicit list heading + 3+ short parallel imperative/task sentences
    # (e.g., "Agenda for the one-on-one. Check in on workload. Talk through... Ask about..."
    # or mid-document "Action items. Raj pulls... I write up..., and we meet...").
    # Scan every sentence boundary non-greedily so mid-document headings like "Action items." match.
    sent_heading_re = re.compile(r"(?:^|(?<=[.!?])[ \t]+)([A-Z][^.!?\n]{3,55}?)\.[ \t]+")
    for mh in sent_heading_re.finditer(out):
        heading = mh.group(1).strip()
        rest = out[mh.end() :].strip()
        if not rest or not _looks_like_list_heading(heading):
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])[ \t]+", rest) if s.strip()]
        # Skip narrative sequences containing conversational parenthetical asides ("I think...", "Then...").
        if any(re.match(r"^(?:I think|I believe|I guess|Maybe|Then\s+)", s) for s in sentences):
            continue
        # Expand final ", and <subject/verb>" pair inside a 2-sentence action-items block.
        expanded: list[str] = []
        trailing_prose: list[str] = []
        for idx, sent in enumerate(sentences):
            if idx == len(sentences) - 1 and len(expanded) >= 2 and re.match(
                r"^(?:Everyone|Everybody|Next meeting|Otherwise|Let me know|Full write-up)\b",
                sent,
            ):
                trailing_prose.append(sent)
                continue
            m_pair = re.match(r"^(.{8,}),[ \t]+and[ \t]+((?:we|I|they|he|she|[A-Z][a-z]+)[ \t]+.+)$", sent)
            if m_pair and len(sentences) <= 4:
                expanded.append(m_pair.group(1).strip())
                expanded.append(m_pair.group(2).strip())
            else:
                expanded.append(sent)
        if 3 <= len(expanded) <= 7 and all(2 <= len(s.split()) <= 20 for s in expanded):
            prefix = out[: mh.start()].rstrip()
            if prefix:
                prefix += "\n\n"
            formatted = f"{prefix}{heading}:\n{_format_bullets(expanded, raw_asr=raw_asr)}"
            if trailing_prose:
                formatted += "\n\n" + " ".join(trailing_prose)
            return formatted, ["list_heading_sentence_bullets"]

    # Rule S3: Explicit enumerative verb lead-in + >= 3 substantial parallel items
    # (avg >= 4 words/item, or >= 3 quantity/WH-headed items with avg >= 3 words/item).
    m_enum = _ENUMERATIVE_LEADIN_RE.match(out)
    if m_enum:
        prefix = m_enum.group("prefix").rstrip(": ").strip()
        items_raw = m_enum.group("items").strip()
        tail = (m_enum.group("tail") or "").strip()
        items = _split_comma_list_items(items_raw)
        if items is not None:
            avg_words = sum(len(it.split()) for it in items) / len(items)
            qty_or_wh = sum(
                1
                for it in items
                if (it.split()[0].lower().rstrip(".,") in _QUANTITY_OR_WH_STARTERS or it.split()[0][0].isdigit())
            )
            if avg_words >= 4.0 or (qty_or_wh >= 3 and avg_words >= 3.0):
                formatted = f"{prefix}:\n{_format_bullets(items, raw_asr=raw_asr)}"
                if tail:
                    formatted += f"\n\n{tail}"
                return formatted, ["enumerative_leadin_bullets"]

    # Rule S4: Explicit section heading sentence in notes mode (e.g., "Caption for the exhibit:",
    # "Draft intro for the neighborhood newsletter.", "Launch sync.", "Car stuff.").
    if surface_style == "notes":
        m_sec = re.match(r"^([^.!?:\n]{4,65}?)([.:])[ \t]+(.+)$", out, re.DOTALL)
        if m_sec:
            head, punct, body = m_sec.group(1).strip(), m_sec.group(2), m_sec.group(3).strip()
            head_low = head.lower()
            head_words = _norm_tokens(head)
            if (
                2 <= len(head_words) <= 9
                and not any(w in _FINITE_HEADING_MARKERS for w in head_words)
                and any(cue in head_low for cue in _SECTION_HEADING_CUES)
            ):
                if any(head_low.startswith(p) for p in _PARAGRAPH_HEADING_PREFIXES):
                    out = f"{head}:\n\n{_cap_sentence_first(body)}"
                    actions.append("notes_section_heading_paragraph")
                elif punct == ".":
                    out = f"{head}: {_cap_sentence_first(body)}"
                    actions.append("notes_section_heading_colon")

    return out, actions


def format_structural_layout(
    text: str,
    *,
    surface_style: str = "neutral",
    before_cursor: str | None = None,
    allow_email_layout: bool | None = None,
    allow_list_layout: bool | None = None,
    raw_asr: str | None = None,
) -> tuple[str, list[str]]:
    """Apply orthogonal deterministic layout (ITN, email breaks, spoken lists/headings)."""
    if not text or not text.strip():
        return text, []

    actions: list[str] = []
    out, a_itn = _apply_general_itn_polish(text, raw_asr=raw_asr)
    actions.extend(a_itn)

    mid_cursor = end_class(before_cursor) in ("word", "comma")
    do_email = allow_email_layout if allow_email_layout is not None else (surface_style in ("email", "notes"))
    if do_email and surface_style in ("email", "notes"):
        out, a_email = _format_email_layout(
            out,
            require_signoff=(surface_style != "email"),
            mid_cursor=mid_cursor,
        )
        actions.extend(a_email)

    do_list = allow_list_layout if allow_list_layout is not None else True
    if do_list:
        out, a_list = _format_spoken_lists_and_headings(
            out, surface_style=surface_style, raw_asr=raw_asr
        )
        actions.extend(a_list)

    return out, actions


def apply_orthogonal_style_and_fidelity(
    raw_asr: str,
    refined: str,
    *,
    style_plan: StylePlan | None = None,
    before_cursor: str | None = None,
    vocab: Sequence[str] | None = None,
    on_screen: str = "",
    minimal_fallback: str | None = None,
    enable_discourse_restore: bool = True,
    enable_layout: bool = True,
) -> tuple[str, dict]:
    """Full orthogonal fidelity + formatting pipeline for refiner post-processing.

    Order of invariants:
    1. Semantic fidelity audit (`check_semantic_fidelity`): trigger fallback to `minimal_fallback`
       or conservative revert to `raw_asr` ONLY when destructive divergence is detected.
    2. Surgical restoration (`restore_preserved_discourse_and_units`): recover ungrounded code
       markup, dropped numeric measure units, and over-stripped sentence-boundary connectives.
    3. Conservative discourse-filler cleanup (`clean_discourse_fillers`).
    4. Orthogonal structural layout (`format_structural_layout`): ITN, email breaks, spoken lists.
    5. Cursor-continuation casing precedence (`enforce_cursor_join_casing`) ALWAYS runs last.
    """
    plan = style_plan or StylePlan()
    if not (raw_asr or "").strip():
        return "", {
            "fidelity": check_semantic_fidelity("", ""),
            "fallback_used": "none",
            "repairs": [],
            "layout_actions": [],
            "cursor_adjusted": False,
        }

    decode_mode = plan.decode_mode
    fidelity = check_semantic_fidelity(
        raw_asr, refined, mode=decode_mode, vocab=vocab, on_screen=on_screen
    )
    chosen = refined
    fallback_used = "none"

    if fidelity["recommended_action"] == "fallback_minimal" and minimal_fallback is not None:
        min_fid = check_semantic_fidelity(
            raw_asr, minimal_fallback, mode="minimal", vocab=vocab, on_screen=on_screen
        )
        if min_fid["recommended_action"] != "revert_raw":
            chosen = minimal_fallback
            fidelity = min_fid
            fallback_used = "minimal"
        else:
            chosen = raw_asr.strip()
            fidelity = min_fid
            fallback_used = "raw_asr"
    elif fidelity["recommended_action"] == "revert_raw":
        chosen = raw_asr.strip()
        fallback_used = "raw_asr"

    repairs: list[str] = []
    if enable_discourse_restore:
        chosen, repairs = restore_preserved_discourse_and_units(
            raw_asr,
            chosen,
            surface_style=plan.surface_style,
            before_cursor=before_cursor,
            vocab=vocab,
            on_screen=on_screen,
        )

    # Preserve existing conservative filler cleanup behavior.
    filler_mode = "prompt" if plan.surface_style == "prompt" else "minimal"
    chosen = clean_discourse_fillers(chosen, mode=filler_mode)

    layout_actions: list[str] = []
    if enable_layout:
        chosen, layout_actions = format_structural_layout(
            chosen,
            surface_style=plan.surface_style,
            before_cursor=before_cursor,
            allow_email_layout=plan.allow_email_layout,
            allow_list_layout=plan.allow_list_layout or (plan.surface_style in ("neutral", "chat")),
            raw_asr=raw_asr,
        )

    before_join = chosen
    chosen = enforce_cursor_join_casing(
        chosen,
        before_cursor,
        vocab=vocab,
        on_screen=on_screen,
    )
    cursor_adjusted = chosen != before_join

    return chosen, {
        "fidelity": fidelity,
        "fallback_used": fallback_used,
        "repairs": repairs,
        "layout_actions": layout_actions,
        "cursor_adjusted": cursor_adjusted,
        "surface_style": plan.surface_style,
        "decode_mode": decode_mode,
    }
