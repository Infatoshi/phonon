"""Reference dump for the phonon_cuda decoder (verification only; never part of the engine build/runtime).

Runs the Python v1.2 server code (read-only import) eagerly with hooks and writes float32 .bin tensors + index.json:
  prompt ids, audio embeddings, embed x, per-visit partial outputs (prefill, full prompt, no prefix cache), visit-0
  internals, prefill logits, first 2 decode-step per-visit partials + logits, greedy transcript (plain + prefix-hit).
Usage: decoder_ref.py OUT_DIR WAV [WAV ...]
"""
import json
import os
import sys

sys.path.insert(0, "/data/phonon/serve")
import numpy as np
import soundfile as sf
import torch

import anvil_server as S

MODEL = "/data/phonon/models/phonon_frontier_v6_e80_q4_g64"
out_root = sys.argv[1]
wavs = sys.argv[2:]
os.makedirs(out_root, exist_ok=True)

svc = S.Phonon(MODEL, topk=4, use_graphs=False, compile_decode=True, act_quant="trained", spec_k=8)
m = svc.model

REC = {"on": False, "tag": "", "store": {}}


def put(name, t):
    if REC["on"]:
        REC["store"][f"{REC['tag']}/{name}"] = t.detach().float().cpu().numpy().copy()


orig_visit = S.Inkling.visit


def visit(self, li, blocks, partial, bm, st):
    v = st.visit
    blocks2, partial2 = orig_visit(self, li, blocks, partial, bm, st)
    put(f"visit{v:02d}_partial", partial2)
    if len(blocks2) != len(blocks):
        put(f"visit{v:02d}_newblock", blocks2[-1])
    return blocks2, partial2


S.Inkling.visit = visit

orig_attn = S.Inkling.attention


def attention(self, L, sq, sk, sv, st, O):
    if st.visit == 0:
        put("v0_src_q", sq)
    o = orig_attn(self, L, sq, sk, sv, st, O)
    if st.visit in (0, 5):
        put(f"v{st.visit}_attn_wo", o)
    return o


S.Inkling.attention = attention

orig_fwd = S.Q4Experts.forward
CUR = {"visit": None}


def efwd(self, x, weights, ids, O=None, static=True):
    o = orig_fwd(self, x, weights, ids, O, static)
    if CUR.get("first", True):
        put("v0_mlp_in", x)
        put("v0_route_w", weights)
        put("v0_route_ids", ids.float())
        put("v0_moe_out", o)
        CUR["first"] = False
    return o


S.Q4Experts.forward = efwd

orig_hidden = S.Inkling.hidden


def hidden(self, x, st):
    put("x_embed", x)
    CUR["first"] = True
    h = orig_hidden(self, x, st)
    put("h_final", h)
    return h


S.Inkling.hidden = hidden

index = {}
for wp in wavs:
    name = os.path.splitext(os.path.basename(wp))[0]
    d = os.path.join(out_root, name)
    os.makedirs(d, exist_ok=True)
    a, sr = sf.read(wp, dtype="float32")
    wav = S.to_16k_mono(a, sr)
    wav.astype(np.float32).tofile(os.path.join(d, "wav16k.f32"))
    emb = svc.audio.encode(wav)
    sys_msg = svc.sys_msg_for((), "", "default")
    pre = svc.prefix_ids(sys_msg)
    n_aud = emb.shape[0]
    ids = pre + [S.AUDIO_PLACEHOLDER_ID] * n_aud + S.POST_AFTER_AUD + S.ASSIST_PREFIX
    # 1) instrumented full prefill (no prefix cache) + 2 eager decode steps
    REC.update(on=True, tag="prefill", store={})
    kv_len = m.kv_bucket(len(ids) + S.max_new_for(len(wav) / S.SR) + 1)
    logits = m.prefill(ids, (len(pre), len(pre) + n_aud), emb)
    put("logits", logits)
    store = dict(REC["store"])
    tok = int(torch.argmax(logits))
    toks = [tok]
    cur = len(ids)
    for stp in range(2):
        REC.update(tag=f"step{stp}", store={})
        lg = m.decode_step(torch.tensor([toks[-1]], device="cuda"), torch.tensor([cur], device="cuda"), kv_len)
        put("logits", lg)
        store.update(REC["store"])
        toks.append(int(torch.argmax(lg)))
        cur += 1
    REC["on"] = False
    # 2) plain transcripts: no prefix cache, then prefix miss + hit (as the server runs)
    r0 = svc.transcribe(wav, prefix_cache=False)
    svc.prewarm((), "", "default", 4)
    LAST = {}
    orig_dec = svc.tok.decode
    svc.tok.decode = lambda ids_, *a_, **k_: (LAST.__setitem__("ids", list(ids_)), orig_dec(ids_, *a_, **k_))[1]
    r1 = svc.transcribe(wav)
    svc.tok.decode = orig_dec
    gen_ids = LAST["ids"]
    meta = {"wav": wp, "n_samples": int(len(wav)), "prompt_ids": ids, "P": len(pre), "n_aud": n_aud, "kv_len": kv_len,
            "first_tokens": toks, "text_noprefix": r0["text"], "text_prefix": r1["text"], "tokens_prefix": r1["tokens"],
            "prefix_hit": r1["prefix_hit"], "gen_ids": gen_ids, "top5": torch.topk(logits.float(), 5).indices.tolist(),
            "top5_vals": torch.topk(logits.float(), 5).values.tolist(), "tensors": {}}
    store["prefill/emb"] = emb.float().cpu().numpy()
    for k, v in store.items():
        fn = k.replace("/", "__") + ".f32"
        v.astype(np.float32).tofile(os.path.join(d, fn))
        meta["tensors"][k] = {"file": fn, "shape": list(v.shape)}
    json.dump(meta, open(os.path.join(d, "index.json"), "w"), indent=1)
    print(name, "P", len(pre), "n_aud", n_aud, "top5", meta["top5"], "text", repr(r1["text"]), flush=True)
