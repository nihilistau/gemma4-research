"""A06: ablate Gemma 4 26B A4B's global-layer KV heads one at a time and measure long-range recall.

Ablating KV head g in layer L = zeroing the o_proj input slice of every query head that reads it (GQA group),
so that layer's attention contributes nothing through that group. Probes from local/a06_prep.py (data/tok/a06.npz):
needles (answer NLL + exact greedy match), long companion chats (model-turn NLL by position bucket), short control.
Writes results/A06/metrics.json and a06.log.
"""
import argparse, json, math, pathlib, time
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized")
ap.add_argument("--data", default="data/tok/a06.npz")
ap.add_argument("--out", default="results/A06")
ap.add_argument("--only", default="", help="comma list of config names (smoke test)")
a = ap.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
LOG = open(out / "a06.log", "a")
def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

import transformers as T
m = T.AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
cfg = m.config.text_config if hasattr(m.config, "text_config") else m.config
cap = getattr(cfg, "final_logit_softcapping", None)
lm_head = m.get_output_embeddings()
layers = m.model.language_model.layers
NH = cfg.num_attention_heads
types = list(getattr(cfg, "layer_types", []))
glob = [i for i, t in enumerate(types) if "full" in t or "global" in t]
log("model loaded; global layers", glob, "softcap", cap)

geo = {}
for i, ly in enumerate(layers):
    at = ly.self_attn; o = at.o_proj
    hd = o.in_features // NH
    nkv = at.k_proj.out_features // hd
    geo[i] = (hd, nkv, NH // nkv)
log("geometry (head_dim, kv_heads, q_per_kv):", {i: geo[i] for i in sorted(set(glob + [0, 8]))})

ABL = {}   # layer -> list of kv groups to zero
def pre_hook(i):
    def f(mod, args):
        gs = ABL.get(i)
        if not gs: return None
        x = args[0]; hd, nkv, qpk = geo[i]
        x = x.clone()
        for g in gs:
            x[..., g * qpk * hd:(g + 1) * qpk * hd] = 0
        return (x,) + tuple(args[1:])
    return f
for i, ly in enumerate(layers):
    ly.self_attn.o_proj.register_forward_pre_hook(pre_hook(i))

configs = [("base", {})]
configs += [(f"L{L}h{g}", {L: [g]}) for L in glob for g in range(geo[L][1])]
configs += [(f"L{L}all", {L: list(range(geo[L][1]))}) for L in glob]
configs += [("allglobal", {L: list(range(geo[L][1])) for L in glob})]
configs += [("ctl-L8h0", {8: [0]}), ("ctl-L14h3", {14: [3]}), ("ctl-L20h5", {20: [5]})]
if a.only:
    keep = set(a.only.split(",")); configs = [c for c in configs if c[0] in keep]

D = np.load(a.data)
meta = json.load(open(pathlib.Path(a.data).with_name("a06_meta.json")))

@torch.no_grad()
def score(ids, tgt):
    x = torch.tensor(ids, dtype=torch.long, device="cuda")[None]
    h = m.model(input_ids=x).last_hidden_state[0]           # [T, d]
    pos = np.nonzero(tgt[1:])[0]                             # predict token p+1 from position p
    nll = np.empty(len(pos), np.float32); hit = np.empty(len(pos), bool)
    for s in range(0, len(pos), 512):
        p = torch.tensor(pos[s:s + 512], device="cuda")
        lg = lm_head(h[p]).float()
        if cap: lg = torch.tanh(lg / cap) * cap
        y = x[0, p + 1]
        nll[s:s + 512] = (torch.logsumexp(lg, -1) - lg.gather(1, y[:, None])[:, 0]).cpu().numpy()
        hit[s:s + 512] = (lg.argmax(-1) == y).cpu().numpy()
    return pos + 1, nll, hit

res = json.load(open(out / "metrics.json")) if (out / "metrics.json").exists() else {}
for name, abl in configs:
    if name in res: log("skip", name); continue
    ABL.clear(); ABL.update(abl); t0 = time.time(); r = {"needle": {}, "comp": {}, "short": []}
    for md in meta:
        n = md["name"]; ids, tgt = D[n + "_ids"], D[n + "_tgt"]
        pos, nll, hit = score(ids, tgt)
        if md["kind"] == "needle":
            r["needle"][n] = dict(L=md["target_len"], depth=md["depth"], nll=float(nll.mean()), exact=bool(hit.all()))
        elif md["kind"] == "comp":
            b = {}
            for lo, hi in ((0, 1024), (1024, 4096), (4096, 1 << 30)):
                s = (pos >= lo) & (pos < hi)
                b[f"{lo}-{hi if hi < 1<<30 else 'end'}"] = [float(nll[s].sum()), int(s.sum()), float(hit[s].sum())]
            r["comp"][n] = b
        else:
            r["short"].append([float(nll.sum()), len(nll)])
        torch.cuda.empty_cache()
    res[name] = r
    json.dump(res, open(out / "metrics.json", "w"))
    nd = r["needle"]
    by = {L: sum(v["exact"] for v in nd.values() if v["L"] == L) for L in (800, 4000, 12000, 24000)}
    cb = {k: sum(c[k][0] for c in r["comp"].values()) / max(1, sum(c[k][1] for c in r["comp"].values())) for k in next(iter(r["comp"].values()))}
    sh = sum(s[0] for s in r["short"]) / sum(s[1] for s in r["short"])
    log(f"{name:10s} {time.time()-t0:5.0f}s needles exact/6 {by} nll {np.mean([v['nll'] for v in nd.values()]):.3f} | comp nll {cb} | short {sh:.3f}")
log("A06 DONE")
