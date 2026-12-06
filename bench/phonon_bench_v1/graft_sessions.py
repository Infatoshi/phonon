"""PhononBench v1 context-grafting engine.

Takes raw clips (`raw_clips.jsonl`) plus Daytona-generated session templates
(`daytona_envs.json`) and writes `manifest.jsonl` items enriched with a
`session_context` block. Pure and deterministic: the same inputs and seed give
byte-identical output, independent of clip order in the input file.

Tier rules:
  easy                -> blank session_context (cold dictation tripwire)
  medium/hard speech  -> domain-matched template, 0-5 vocab_positive terms taken
                         verbatim from intended_text and injected on screen,
                         8-18 vocab_distractors verified absent from the clip text,
                         before_cursor on ~45% (half mid-sentence, half sentence-end)
  hard nonspeech      -> rich on_screen + exactly 15 distractors, no positives

Usage:
  python graft_sessions.py --raw-clips raw_clips.jsonl \
      --daytona-envs daytona_envs.json --out manifest.jsonl [--seed 1337]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable

DEFAULT_SEED = 1337
BEFORE_CURSOR_RATE = 0.45
NONSPEECH_DISTRACTORS = 15
INJECT_MARKER = "{{INJECT}}"
MAX_POSITIVES = {"medium": 3, "hard": 5}
DISTRACTOR_RANGE = {"medium": (8, 12), "hard": (12, 18)}
SPEECH_DOMAINS = (
    "code", "ai_prompt", "work_chat", "email", "docs_notes",
    "long_form", "personal_messaging", "technical", "medical",
)
# Clip domain -> template domains to draw from, in preference order.
DOMAIN_TEMPLATE_MAP = {
    "code": ["code"],
    "ai_prompt": ["ai_prompt"],
    "work_chat": ["work_chat"],
    "email": ["email"],
    "docs_notes": ["docs_notes"],
    "long_form": ["long_form"],
    "personal_messaging": ["personal_messaging"],
    "technical": ["technical"],
    "medical": ["medical"],
    # Domains emitted by curate_clips.py outside the nine core ones.
    "medical_clinical": ["medical"],
    "technical_lecture": ["technical"],
    "technical_nlp": ["technical", "ai_prompt"],
    "meeting": ["work_chat", "docs_notes"],
    "earnings_call": ["docs_notes"],
    "parliamentary": ["docs_notes"],
    "audiobook": ["long_form"],
    "general_read": ["long_form"],
    "conversational_disfluency": ["personal_messaging"],
    "quiet_farfield": ["docs_notes"],
    "whispered_speech": ["personal_messaging"],
}

STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been before being below
between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few
for from further get got had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself
him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself just let's like me more most
mustn't my myself no nor not now of off on once only or other ought our ours ourselves out over own really same
shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then
there there's these they they'd they'll they're they've this those through to too under until up us very was wasn't
we we'd we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's
will with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves yeah yes okay ok um uh
hmm oh well so actually basically gonna wanna kinda sorta right
""".split())

# Frequent English words that are never "entities" even when capitalized at a sentence start.
COMMON_WORDS = STOPWORDS | frozenset("""
able add added again ago agree ahead already always another anyone anything around ask asked back bad best better
big bit both bring build call came change check clean close come could day days deal didn't different done double
draft each early else end enough even ever every everyone everything fast feel few final find fine first fix fixed
follow found friday get give go going good great guess hand happy hard have help here hey hi high hold hope idea
important instead issue issues keep kind know last late later least left less let look looks lot love main make
many maybe mean means meeting meet might mind minute minutes monday month more morning move much need needs never
new next nice night note nothing number old one ones open over part people please point pretty probably problem
pull push put quick quickly quite ran read ready real reason run running said same saturday say see seems send
sent set should show side since small someone something soon sorry start still stuff sunday sure take talk team
tell thanks thank that's thing things think thursday time today together tomorrow tonight top try trying tuesday
turn two update use used using want wanted way wednesday week weekend went whatever whole work working worked
worry write wrong year yesterday yet three four five six ten hello dear best regards cheers also first second
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-\.'+#/]*[A-Za-z0-9+#]|[A-Za-z0-9]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_SENT_END_RE = re.compile(r"[.?!][\"')\]]*$")


# ---------------------------------------------------------------- text utils
def compact(text: str) -> str:
    """Lowercase alphanumeric-only form, used for the compact absence check."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def word_set(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "")}


def distractor_absent(term: str, texts: Iterable[str]) -> bool:
    """True when `term` shares nothing with any text under three checks.

    raw: case-insensitive substring; word: every alnum sub-word of the term must be
    absent from the text's word set; compact: alnum-compact term not a substring of
    the alnum-compact text (catches "Data Loader" vs "dataloader", "k8s" vs "K-8s").
    """
    ct = compact(term)
    if len(ct) < 3:
        return False
    sub_words = [w.lower() for w in _WORD_RE.findall(term)]
    for text in texts:
        if not text:
            continue
        if term.lower() in text.lower():
            return False
        if ct in compact(text):
            return False
        ws = word_set(text)
        if any(w in ws for w in sub_words):
            return False
    return True


def stable_rng(*parts: Any) -> random.Random:
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def stable_hash(*parts: Any) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()


def _strip_token(tok: str) -> str:
    tok = tok.strip(".-'/")
    if tok.endswith("'s"):
        tok = tok[:-2]
    return tok


def _is_acronym(tok: str) -> bool:
    letters = [c for c in tok if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def _term_score(tok: str, sentence_initial: bool) -> int:
    """Entity-ness score; >=2 counts as a genuine spoken entity/term."""
    low = tok.lower()
    if low in STOPWORDS:
        return 0
    if tok in {"I"} or low.startswith("i'"):
        return 0
    has_digit = any(c.isdigit() for c in tok)
    has_alpha = any(c.isalpha() for c in tok)
    if not has_alpha:
        return 0
    if any(c in tok for c in "_+#/.") or (has_digit and has_alpha):
        return 3
    if "-" in tok and len(tok) >= 5 and low not in COMMON_WORDS:
        return 2
    if _is_acronym(tok):
        return 3
    if any(c.isupper() for c in tok[1:]):  # camelCase / PascalCase / iPhone
        return 3
    if tok[0].isupper() and low not in COMMON_WORDS:
        return 2 if not sentence_initial else 1
    return 0


def extract_vocab_positive(intended_text: str, limit: int) -> list[str]:
    """Case-sensitive entities/terms appearing verbatim in intended_text."""
    out: list[str] = []
    seen: set[str] = set()
    if limit <= 0:
        return out
    for m in _TOKEN_RE.finditer(intended_text or ""):
        tok = _strip_token(m.group(0))
        prefix = intended_text[: m.start()].rstrip()
        sentence_initial = (not prefix) or prefix[-1] in ".?!:\n"
        if not tok or tok in seen:
            continue
        score = _term_score(tok, sentence_initial)
        # A sentence-initial capitalized word counts if it recurs capitalized mid-sentence.
        if score == 1 and re.search(r"(?<![.?!]\s)(?<!^)\b" + re.escape(tok) + r"\b", intended_text[m.end():]):
            score = 2
        if score >= 2 and re.search(r"(?<![A-Za-z0-9])" + re.escape(tok) + r"(?![A-Za-z0-9])", intended_text):
            out.append(tok)
            seen.add(tok)
        if len(out) >= limit:
            break
    return out


# ------------------------------------------------------ before_cursor joining
_I_FORMS = {"i", "i'm", "i'll", "i'd", "i've"}


def before_cursor_kind(before_cursor: str) -> str:
    return "end" if _SENT_END_RE.search(before_cursor.rstrip()) else "mid"


def _first_word(text: str) -> str:
    m = re.search(r"[A-Za-z0-9][A-Za-z0-9_\-'.]*", text or "")
    return m.group(0).rstrip(".'") if m else ""


def is_proper_noun(word: str, intended_text: str, known_entities: Iterable[str] = ()) -> bool:
    if not word or not word[0].isupper():
        return False
    if word in set(known_entities):
        return True
    if word.lower() in COMMON_WORDS:
        return False
    # Recurs capitalized in a non-sentence-initial position later in the text.
    rest = intended_text[len(word):]
    for m in re.finditer(r"\b" + re.escape(word) + r"\b", rest):
        before = rest[: m.start()].rstrip()
        if before and before[-1] not in ".?!":
            return True
    return False


def classify_join(before_cursor: str, intended_text: str, known_entities: Iterable[str] = ()) -> str:
    """Expected case of the first emitted word given the text before the cursor.

    sentence-end (. ? !): "upper", unless the reference itself starts lowercase
        (npm, iPhone, snake_case identifiers) -> "any".
    mid-sentence (word or comma): "lower", unless the first word is "I"/I-contraction,
        an acronym, or a proper noun -> "any" (its own casing wins either way).
    """
    word = _first_word(intended_text)
    if not word:
        return "any"
    styled = (word[0].islower() and any(c.isupper() for c in word)) or any(c in word for c in "_.") \
        or any(c.isdigit() for c in word)
    if before_cursor_kind(before_cursor) == "end":
        return "any" if (styled or word[0].islower()) else "upper"
    if word.lower() in _I_FORMS or _is_acronym(word) or styled:
        return "any"
    if is_proper_noun(word, intended_text, known_entities):
        return "any"
    return "lower"


# ------------------------------------------------------------------ grafting
def blank_context() -> dict[str, Any]:
    """Empty context; keys are a superset of schema.SessionContext (daytona_env_id etc.)."""
    return {
        "env_id": "", "daytona_env_id": "", "template_domain": "", "app_category": "", "app_name": "",
        "window_title": "", "on_screen": "", "variable_names": [], "repo_files": [],
        "vocab_positive": [], "vocab_distractors": [], "before_cursor": "",
        "before_cursor_kind": "", "expected_join_case": "", "trap": False,
    }


def is_nonspeech(clip: dict[str, Any]) -> bool:
    return clip.get("is_nonspeech") is True or str(clip.get("domain", "")).lower() == "nonspeech"


def load_templates(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text())
    templates = data["templates"] if isinstance(data, dict) else data
    return sorted(templates, key=lambda t: t["env_id"])


def _clip_id(clip: dict[str, Any], idx: int) -> str:
    for k in ("id", "clip_id", "uid", "wav_path", "audio_path", "audio"):
        if clip.get(k):
            return str(clip[k])
    return f"idx{idx}"


def _texts(clip: dict[str, Any]) -> tuple[str, str]:
    spoken = clip.get("spoken_text") or clip.get("text") or clip.get("transcript") or ""
    intended = clip.get("intended_text") or spoken
    return spoken, intended


def _templates_for(domain: str, templates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for d in DOMAIN_TEMPLATE_MAP.get(domain, []):
        hit = [t for t in templates if t["domain"] == d]
        if hit:
            return hit
    return templates


INJECT_FORMATS = {
    "code": "    # TODO(review): double-check {terms} before merge",
    "technical": "# NOTE: confirm {terms} in the next run",
    "ai_prompt": "- Keep terminology consistent: {terms}",
    "work_chat": "[10:47] teammate: can someone confirm {terms}?",
    "email": "> Also flagging {terms} before we send this out.",
    "docs_notes": "- Open question: {terms}",
    "long_form": "<!-- terms to check: {terms} -->",
    "personal_messaging": "teammate: did you see {terms}?",
    "medical": "- Reviewer note: confirm {terms}",
}


def render_on_screen(template: dict[str, Any], positives: list[str]) -> str:
    lines = template["on_screen_template"].split("\n")
    out = []
    for line in lines:
        if line.strip() == INJECT_MARKER:
            if positives:
                fmt = INJECT_FORMATS.get(template["domain"], "- {terms}")
                out.append(fmt.format(terms=", ".join(positives)))
            continue
        out.append(line)
    return "\n".join(out)


def _looks_identifier(term: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", term)) and (
        "_" in term or any(c.isupper() for c in term[1:]) or any(c.isdigit() for c in term))


def _looks_filename(term: str) -> bool:
    return bool(re.fullmatch(r"[\w\-/]+\.[A-Za-z]{1,6}", term))


def pick_distractors(clip_key: str, seed: int, n: int, template: dict[str, Any],
                     same_domain: list[dict[str, Any]], all_templates: list[dict[str, Any]],
                     texts: list[str]) -> list[str]:
    rng = stable_rng(seed, clip_key, "distractors")
    tiers = [
        list(template["distractor_pool"]),
        sorted({d for t in same_domain if t is not template for d in t["distractor_pool"]}),
        sorted({d for t in all_templates for d in t["distractor_pool"]}),
    ]
    chosen: list[str] = []
    # Sandbox paths (/work/<env_id>/...) put env_ids on screen; they are not user vocabulary.
    seen_compact: set[str] = {compact(t["env_id"]) for t in all_templates}
    for pool in tiers:
        pool = list(dict.fromkeys(pool))
        rng.shuffle(pool)
        for term in pool:
            if len(chosen) >= n:
                return chosen
            ct = compact(term)
            if ct in seen_compact:
                continue
            if distractor_absent(term, texts):
                chosen.append(term)
                seen_compact.add(ct)
    return chosen


def graft_clip(clip: dict[str, Any], idx: int, templates: list[dict[str, Any]], seed: int,
               bc_plan: dict[str, str]) -> dict[str, Any]:
    item = dict(clip)
    tier = str(clip.get("tier", "")).lower()
    domain = str(clip.get("domain", "")).lower()
    key = _clip_id(clip, idx)
    spoken, intended = _texts(clip)
    if tier == "easy" or tier not in ("medium", "hard"):
        item["session_context"] = blank_context()
        return item

    nonspeech = is_nonspeech(clip)
    pool = templates if nonspeech else _templates_for(domain, templates)
    rng = stable_rng(seed, key, "template")
    template = pool[rng.randrange(len(pool))]
    same_domain = [t for t in templates if t["domain"] == template["domain"]]

    if nonspeech:
        positives: list[str] = []
        n_distract = NONSPEECH_DISTRACTORS
    else:
        limit = MAX_POSITIVES[tier]
        k = stable_rng(seed, key, "npos").randint(0, limit) if tier == "medium" else limit
        positives = extract_vocab_positive(intended, max(k, 0))
        lo, hi = DISTRACTOR_RANGE[tier]
        n_distract = stable_rng(seed, key, "ndis").randint(lo, hi)

    distractors = pick_distractors(key, seed, n_distract, template, same_domain, templates,
                                   [spoken, intended])
    variable_names = list(template["variable_names"])
    repo_files = list(template["repo_files"])
    for p in positives:
        if _looks_identifier(p) and p not in variable_names:
            variable_names.append(p)
        if _looks_filename(p) and p not in repo_files:
            repo_files.append(p)

    ctx = blank_context()
    ctx.update({
        "env_id": template["env_id"], "daytona_env_id": template["env_id"], "template_domain": template["domain"],
        "app_category": template["app_category"], "app_name": template["app_name"],
        "window_title": template["window_title"],
        "on_screen": render_on_screen(template, positives),
        "variable_names": variable_names, "repo_files": repo_files,
        "vocab_positive": positives, "vocab_distractors": distractors, "trap": nonspeech,
    })
    kind = bc_plan.get(key)
    if kind:
        variants = [v for v in template["before_cursor_variants"] if v["kind"] == kind]
        if variants:
            v = variants[stable_rng(seed, key, "bc").randrange(len(variants))]
            ctx["before_cursor"] = v["text"]
            ctx["before_cursor_kind"] = kind
            ctx["expected_join_case"] = classify_join(v["text"], intended, positives)
    item["session_context"] = ctx
    return item


def plan_before_cursor(clips: list[dict[str, Any]], seed: int) -> dict[str, str]:
    """Exactly round(45%) of eligible clips, alternating mid/end in hash order."""
    eligible = []
    for i, c in enumerate(clips):
        tier = str(c.get("tier", "")).lower()
        if tier in ("medium", "hard") and not is_nonspeech(c):
            k = _clip_id(c, i)
            eligible.append((stable_hash(seed, k, "bc-plan"), k))
    eligible.sort()
    n = round(BEFORE_CURSOR_RATE * len(eligible))
    return {k: ("mid" if j % 2 == 0 else "end") for j, (_, k) in enumerate(eligible[:n])}


def graft(clips: list[dict[str, Any]], templates: list[dict[str, Any]], seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    templates = sorted(templates, key=lambda t: t["env_id"])
    plan = plan_before_cursor(clips, seed)
    return [graft_clip(c, i, templates, seed, plan) for i, c in enumerate(clips)]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-clips", required=True)
    ap.add_argument("--daytona-envs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    clips = read_jsonl(args.raw_clips)
    items = graft(clips, load_templates(args.daytona_envs), args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    n_ctx = sum(1 for it in items if it["session_context"]["env_id"])
    n_bc = sum(1 for it in items if it["session_context"]["before_cursor"])
    print(json.dumps({"clips": len(items), "with_context": n_ctx, "with_before_cursor": n_bc,
                      "out": str(args.out)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
