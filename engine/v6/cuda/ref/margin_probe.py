"""Eval tooling only (not runtime): for clips where phonon_cuda and the Python v1.2 server disagree, rerun Python
greedy and report the Python logit margin between its token and the phonon_cuda token at the first divergence.
A small margin (the C++ token ranked 2nd, within bf16/accumulation noise) means a near tie, not a bug.

  python3 ref/margin_probe.py OUT.jsonl [N]
"""
import json
import sys

sys.path.insert(0, "/data/phonon/serve")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import anvil_server as S  # noqa: E402

REF = "/data/phonon/serve/testdata/parity240_v12_spec_k8.json"
STRESS = "/data/phonon/serve/testdata/stress_items.json"
MODEL = "/data/phonon/models/phonon_frontier_v6_e80_q4_g64"

rr = {r["id"]: r for r in json.load(open(REF))["rows"]}
items = {it["id"]: it for it in json.load(open(STRESS))}
cu = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    cid, kind = r["id"].rsplit("/", 1)
    if kind == "plain":
        cu[cid] = r["text"]
diff = [i for i in cu if i in rr and cu[i] != rr[i]["hyp"]][: int(sys.argv[2]) if len(sys.argv) > 2 else 1000]

svc = S.Phonon(MODEL, topk=4, use_graphs=True, compile_decode=True, act_quant="trained", spec_k=8)
m = svc.model
m.topk = 4
rows = []
for cid in diff:
    it = items[cid]
    a, sr = sf.read(it["wav"], dtype="float32")
    wav = S.to_16k_mono(a, sr)
    emb = svc.audio.encode(wav)
    sys_msg = svc.sys_msg_for(it["vocab"], it["screen"], "default")
    pre = svc.prefix_ids(sys_msg)
    P, n_aud = len(pre), emb.shape[0]
    ids = pre + [S.AUDIO_PLACEHOLDER_ID] * n_aud + S.POST_AFTER_AUD + S.ASSIST_PREFIX
    max_new = S.max_new_for(len(wav) / S.SR)
    kv_len = m.kv_bucket(len(ids) + max_new + 1)
    m.ensure_graph(kv_len)
    cu_ids = svc.tok.encode(cu[cid], add_special_tokens=False)
    with torch.no_grad():
        logits = m.prefill(ids, (P, P + n_aud), emb)
        gen, cur, res = [], len(ids), None
        for step in range(max_new):
            lg = logits.float().clone()
            banned = S.ban_repeats(gen)
            if banned:
                lg[torch.tensor(sorted(banned), device=lg.device)] = -1e9
            nxt = int(torch.argmax(lg))
            want = cu_ids[step] if step < len(cu_ids) else None
            if want is None or nxt != want:
                if nxt in S.STOP_IDS and want is None:
                    break
                alt = want if want is not None else S.STOP_IDS[0]
                srt = torch.sort(lg, descending=True).indices
                res = {"id": cid, "step": step, "py_tok": svc.tok.decode([nxt]), "cu_tok": svc.tok.decode([alt]),
                       "margin": round(float(lg[nxt] - lg[alt]), 4),
                       "cu_rank": int((srt == alt).nonzero()[0, 0]) + 1,
                       "top1_top2": round(float(lg[srt[0]] - lg[srt[1]]), 4)}
                break
            if nxt in S.STOP_IDS:
                break
            gen.append(nxt)
            logits = m.decode_graph(nxt, cur, kv_len)
            cur += 1
    if res is None:
        res = {"id": cid, "step": None, "note": "python rerun matched phonon_cuda tokens"}
    rows.append(res)
    print(json.dumps(res), flush=True)
mg = sorted(r["margin"] for r in rows if r.get("margin") is not None)
print("n", len(rows), "median margin", mg[len(mg) // 2] if mg else None, "max", mg[-1] if mg else None,
      "rank2", sum(r.get("cu_rank") == 2 for r in rows))
