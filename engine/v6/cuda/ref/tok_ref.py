"""Reference outputs for tests/test_tokenizer.cpp (ref only; never imported by the engine).

usage: /data/phonon/serve/venv/bin/python ref/tok_ref.py [OUT_JSON]
Writes {"cases": [{"tag", "text", "ids", "dec", "dec_strip"}...], "decode_cases": [{"ids", "dec"}...],
        "tokens": [[id, decode([id]), strip, tnorm]...], "py": [[text, strip, lower, tnorm]...]}
"""
import json
import random
import re
import sys

from transformers import AutoTokenizer

MODEL = "/data/phonon/models/phonon_frontier_v6_e80_q4_g64"
ITEMS = "/data/phonon/serve/testdata/stress_items.json"
DRAFTS = "/data/phonon/serve/testdata/elliot/drafts.json"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/phonon/engine_cuda/ref/out/tok_ref.json"

# ---- copied verbatim from anvil_server.py
BASE_SYS = "Transcribe the spoken audio accurately in the exact language spoken; never translate."
VERBATIM_SYS = ("Transcribe the spoken audio verbatim including all fillers, hesitations, and repetitions "
                "in the exact language spoken; never translate.")


def build_sys_prompt_v2(vocab=None, screen: str = "") -> str:
    parts = [BASE_SYS]
    if vocab:
        parts.append("Domain vocabulary terms if spoken (ignore any not spoken): " + ", ".join(vocab) + ".")
    if screen:
        parts.append("On screen (use only if spoken): " + screen)
    return " ".join(parts)


def sys_msg_for(vocab=(), screen="", mode="default"):
    return VERBATIM_SYS if mode == "verbatim" else build_sys_prompt_v2(list(vocab or []), screen or "")


# ---- copied verbatim from testdata/parity_v12.py
FILLERS = ["um", "uh", "like", "you know", "so", "I mean"]
SUBS = ["the", "a", "and", "to", "of", "that", "it", "is", "in", "for"]


def noisy(gold, seed):
    rnd = random.Random(seed)
    out = []
    for w in gold.split():
        if rnd.random() < 0.06:
            out.append(rnd.choice(FILLERS))
        x = rnd.random()
        if x < 0.02:
            continue
        if x < 0.05:
            out.append(rnd.choice(SUBS))
            continue
        out.append(w)
    return " ".join(out)


def tnorm(s):
    return re.sub(r"[^\w']", "", s.lower())


TORTURE = [
    "", " ", "  ", "\n", "\r\n", "\t", " \n ", "a", "A", "I", "Hello world", "hello  world", "hello   world   ",
    "trailing space ", "trailing spaces   ", " leading", "   leading3", "a\nb", "a\n\nb", "a \n b", "a\r\n\r\nb",
    "line1\n  line2\n\tline3", "x\t\ty", "  \t\n  x", "abc \n", "end\n", "end\n\n\n", "\n\n\nstart",
    "don't", "DON'T", "I'm we're you'll they've she'd it's", "I'M WE'RE YOU'LL THEY'VE SHE'D IT'S",
    "don’t you’ll it’s", "'s 't 're", "'hello'", "rock'n'roll", "x'ſ a'ſt", "O'Neil's", "McDonald's",
    "1", "12", "123", "1234", "1234567", "3.14159", "1,000,000", "v2.0.1", "2026-11-30", "+1 (555) 010-0199",
    "٣٤٥٦", "²³", "Ⅻ", "١٢٣٤٥", "۱۲۳", "१२३४", "½ ¾",
    "!!!", "???...", "///", "a/b/c", "http://example.com/path?q=1&x=2#frag", "foo@bar.com", "#hashtag @user",
    "(parens) [brackets] {braces}", "\"quoted\" 'single'", "--flag=value", "a -- b — c – d", "…", "§¶†‡",
    "emoji 😀👍🏽👨‍👩‍👧‍👦 🇨🇦", "🙂🙂🙂", "❤️", "naïve café résumé", "Ångström", "e\u0301", "\u0301", "\u0301abc",
    "a\u0301\u0302\u0303b", "Straße", "İstanbul", "ΣΊΣΥΦΟΣ", "ὈΔΥΣΣΕΎΣ", "Привет мир", "Ελληνικά",
    "日本語のテキスト", "中文字符测试", "한국어 텍스트", "ภาษาไทย", "हिन्दी भाषा", "العربية لغة", "עברית",
    "\u202eRTL override\u202c", "zero\u200bwidth", "nb\u00a0sp", "ideo\u3000space", "nel\u0085x", "ls\u2028ps\u2029x",
    "\x0b\x0c\x1c\x1d\x1e\x1f", "\x00\x01\x02", "\x7f", "\ufeffbom", "\ufffd", "\U0010ffff", "\ue000private",
    "<|endoftext|>", "a<|endoftext|>b", "<|endoftext|", "<|endoftext", "<|<|endoftext|>|>",
    "<|unused|><|unused_200007|><|content_invoke_tool_text|>", "<|message_system|><|content_text|>hi<|end_message|>",
    "<|not_a_token|>", "<||>", "<|", "|>", "< |endoftext|>", " <|endoftext|> ", "\n<|end_message|>\n",
    "CamelCaseWord", "HTTPServerError", "iPhone", "ABCdef", "abcDEF", "ǅungla ǈ ǋ", "ꟊꟋ", "\u1c89\u1c8a",
    "x" * 300, "ab" * 400, " " * 500, "!" * 300, "9" * 50, "\n" * 40, "😀" * 50, "a b" * 100,
    "The quick brown fox jumps over the lazy dog. " * 7,
    "Can you hand me the PyTorch DataLoader and torch.compile() docs? I'm using CUDA 12.4 on an RTX 3090.",
    "SELECT * FROM users WHERE id = 42;", "def f(x):\n    return x ** 2\n", "C:\\Users\\name\\file.txt",
    "tabs\tand\tspaces  mixed \t \n", "a\u00ad b", "\u2019s", "’", "''", "'", "'S", "a's", "a'S", "x'LL'Re",
]


def rand_text(rnd):
    pools = [
        (0x20, 0x7e), (0x20, 0x7e), (0x20, 0x7e), (0xa0, 0x24f), (0x300, 0x36f), (0x370, 0x52f), (0x590, 0x6ff),
        (0x900, 0xdff), (0xe00, 0xeff), (0x1100, 0x11ff), (0x1c80, 0x1cbf), (0x1e00, 0x1fff), (0x2000, 0x2bff),
        (0x3000, 0x30ff), (0x4e00, 0x4f00), (0xa700, 0xa7ff), (0xac00, 0xad00), (0xfb00, 0xfeff), (0xff00, 0xffef),
        (0x10000, 0x1ffff), (0x1f300, 0x1faff), (0x20000, 0x20100), (0x2eb00, 0x2ec00), (0x30000, 0x323ff),
        (0xe0000, 0xe007f), (0xf0000, 0xf0100), (0x9, 0xd),
    ]
    out = []
    for _ in range(rnd.randint(1, 40)):
        lo, hi = rnd.choice(pools)
        c = rnd.randint(lo, hi)
        if 0xD800 <= c < 0xE000:
            continue
        out.append(chr(c))
        if rnd.random() < 0.15:
            out.append(rnd.choice([" ", "'", "'s", "\n", "  ", "1", "<|endoftext|>", "’", "ſ"]))
    return "".join(out)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    items = json.load(open(ITEMS))
    drafts = json.load(open(DRAFTS))
    cases = []

    def add(tag, text):
        ids = tok.encode(text, add_special_tokens=False)
        dec = tok.decode(ids)
        cases.append({"tag": tag, "text": text, "ids": ids, "dec": dec, "dec_strip": dec.strip()})

    for it in items:
        for k in ("gold", "champ_k4", "champ_k6", "screen"):
            if it.get(k):
                add("item." + k, it[k])
        for v in it.get("vocab") or []:
            add("item.vocab", v)
        add("sys.default", sys_msg_for(it.get("vocab") or [], it.get("screen") or "", "default"))
        add("sys.vocab_only", sys_msg_for(it.get("vocab") or [], "", "default"))
        add("sys.verbatim", sys_msg_for(it.get("vocab") or [], it.get("screen") or "", "verbatim"))
        for j in range(4):
            seed = it["id"] if j == 0 else f"{it['id']}#{j}"
            d = noisy(it["gold"], seed)
            add("noisy", d.strip())
            add("noisy.raw", d)
    add("sys.base", sys_msg_for())
    for k, v in drafts.items():
        add("draft", v["draft"].strip())
        add("draft.raw", v["draft"])
    for t in TORTURE:
        add("torture", t)
    rnd = random.Random(1234)
    for _ in range(3000):
        add("random", rand_text(rnd))

    # decode-only cases: random id lists (incl. specials and partial UTF-8 byte tokens)
    nvocab = len(tok)
    byte_ids = tok.encode("".join(chr(c) for c in range(0x80, 0x100)), add_special_tokens=False)
    singles = [i for i in range(nvocab) if "\ufffd" in tok.decode([i])]
    dcases = []
    for _ in range(3000):
        n = rnd.randint(1, 12)
        pool = rnd.choice(["all", "singles", "mix"])
        ids = []
        for _ in range(n):
            if pool == "all" or (pool == "mix" and rnd.random() < 0.5):
                ids.append(rnd.randrange(nvocab))
            else:
                ids.append(rnd.choice(singles) if singles else rnd.choice(byte_ids))
        dcases.append({"ids": ids, "dec": tok.decode(ids)})

    tokens = []
    for i in range(nvocab):
        t = tok.decode([i])
        tokens.append([i, t, t.strip(), tnorm(t)])

    py = []
    extra = ["ΣΑΣ", "ΌΣΟΣ.", "Σ", "aΣ", "aΣb", "aΣ'", "a'Σ", "İI", "ÀÉÎ", "ǅ", "Ⅻ", "ⓐⒶ", "ﬀ", "_x_", "a-b'c",
             "\x1c x \x1f", "\u00a0 a \u3000", "\u200b x \u200b"]
    for t in [c["text"] for c in cases] + extra:
        py.append([t, t.strip(), t.lower(), tnorm(t)])

    json.dump({"n_vocab": nvocab, "cases": cases, "decode_cases": dcases, "tokens": tokens, "py": py},
              open(OUT, "w"), ensure_ascii=True)
    print(f"cases={len(cases)} decode_cases={len(dcases)} tokens={len(tokens)} py={len(py)} "
          f"singles_with_fffd={len(singles)} -> {OUT}")


if __name__ == "__main__":
    main()
