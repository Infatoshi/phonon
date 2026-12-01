"""Eval tooling only (not runtime): 240-clip human_stress_v5 parity for phonon_cuda --batch.

  python3 ref/stress_eval.py build ITEMS_OUT.json
  python3 ref/stress_eval.py score OUT.jsonl [REF_PARITY.json]

Drafts and scoring are byte-for-byte the definitions in /data/phonon/serve/testdata/parity_v12.py.
"""
import json
import random
import re
import sys

STRESS = "/data/phonon/serve/testdata/stress_items.json"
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


def norm(s):
    return re.sub(r"[^\w\s']", " ", s.lower().replace("’", "'")).split()


def ed(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def build(path):
    out = []
    for it in json.load(open(STRESS)):
        base = {"path": it["wav"], "topk": 4, "mode": "default", "vocab": it["vocab"], "screen": it["screen"]}
        out.append(dict(base, id=it["id"] + "/plain", prewarm=True))
        out.append(dict(base, id=it["id"] + "/spec", draft_text=noisy(it["gold"], it["id"])))
    json.dump(out, open(path, "w"))
    print(len(out), "items")


def score(path, ref=None):
    gold = {it["id"]: it for it in json.load(open(STRESS))}
    res = {}
    for line in open(path):
        r = json.loads(line)
        cid, kind = r["id"].rsplit("/", 1)
        res.setdefault(cid, {})[kind] = r
    ids = [i for i in gold if i in res]
    gw = sum(len(norm(gold[i]["gold"])) for i in ids)

    def wer(kind):
        return round(100 * sum(ed(norm(gold[i]["gold"]), norm(res[i][kind]["text"])) for i in ids) / gw, 3)

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else None

    summ = {"n": len(ids), "wer": wer("plain"), "wer_spec": wer("spec"),
            "exact_spec_vs_plain": sum(res[i]["plain"]["text"] == res[i]["spec"]["text"] for i in ids),
            "exact_vs_champ_k4": sum(res[i]["plain"]["text"] == gold[i]["champ_k4"] for i in ids),
            "median_ms": med([res[i]["plain"]["ms"] for i in ids]),
            "median_spec_ms": med([res[i]["spec"]["ms"] for i in ids]),
            "median_prefill_ms": med([res[i]["plain"]["prefill_ms"] for i in ids]),
            "median_step_ms": med([res[i]["plain"]["step_ms"] for i in ids if res[i]["plain"].get("step_ms")])}
    if ref:
        rr = {r["id"]: r for r in json.load(open(ref))["rows"]}
        summ["exact_vs_python_plain"] = sum(res[i]["plain"]["text"] == rr[i]["hyp"] for i in ids if i in rr)
        diffs = [i for i in ids if i in rr and res[i]["plain"]["text"] != rr[i]["hyp"]]
        for i in diffs[:20]:
            print("DIFF", i, "\n  py :", rr[i]["hyp"], "\n  cu :", res[i]["plain"]["text"])
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        score(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
