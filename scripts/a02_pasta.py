"""A02: PASTA-style persona steering in Gemma 4 26B A4B's global heads.

For selected (layer, KV group) the query heads in that group get +beta added to their attention logits on the persona
span keys (from queries after the span). beta=-inf on every head of every layer = "persona invisible" (noper).
Scored on long companion chats with Kairos's persona.md as the system turn (local/a02_prep.py): model-turn NLL by
position bucket. Then greedy generations at a late turn for a fixed set of configs.
Outputs results/A02/{metrics.json, gens.json, a02.log}.
"""
import argparse, json, pathlib, time, math
import numpy as np, torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized")
ap.add_argument("--data", default="data/tok/a02.npz")
ap.add_argument("--out", default="results/A02")
ap.add_argument("--gen-tokens", type=int, default=160)
a = ap.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
LOG = open(out / "a02.log", "a")
def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

import transformers as T
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
m = T.AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
cfg = m.config.text_config if hasattr(m.config, "text_config") else m.config
log("attn impl", cfg._attn_implementation, "attn softcap", getattr(cfg, "attn_logit_softcapping", None))
assert getattr(cfg, "attn_logit_softcapping", None) in (None, 0), "softcapped attention: wrapper would be wrong"
if cfg._attn_implementation != "sdpa":
    m.set_attn_implementation("sdpa"); log("switched to sdpa")
cap = getattr(cfg, "final_logit_softcapping", None)
lm_head = m.get_output_embeddings()
layers = m.model.language_model.layers
NH = cfg.num_attention_heads
types = list(cfg.layer_types)
GLOB = [i for i, t in enumerate(types) if "full" in t]
QPK = {i: NH // (ly.self_attn.k_proj.out_features // (ly.self_attn.o_proj.in_features // NH)) for i, ly in enumerate(layers)}

PLAN = {}      # layer -> (head_mask[H] bool, beta)
SPAN = [0, 0]
orig = ALL_ATTENTION_FUNCTIONS["sdpa"]
FORCE = set()  # layers to route through our path even with beta 0 (self-check)

def pasta(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    li = getattr(module, "layer_idx", None)
    if li not in PLAN and li not in FORCE:
        return orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
    hm, beta = PLAN.get(li, (torch.zeros(NH, dtype=torch.bool), 0.0))
    B, H, Q, d = query.shape; K = key.shape[2]
    sc = scaling if scaling is not None else module.scaling
    s0, s1 = SPAN; outs = []
    hm_d = hm.to(query.device)
    for r0 in range(0, Q, 1024):
        r1 = min(Q, r0 + 1024); qp = torch.arange(K - Q + r0, K - Q + r1, device=query.device)
        if attention_mask is not None:
            am = attention_mask[..., r0:r1, :K]
            base = torch.zeros(am.shape, dtype=query.dtype, device=query.device).masked_fill(~am, float("-inf")) if am.dtype == torch.bool else am.to(query.dtype)
        else:
            kp = torch.arange(K, device=query.device)
            base = torch.zeros((1, 1, r1 - r0, K), dtype=query.dtype, device=query.device).masked_fill(kp[None, None, None, :] > qp[None, None, :, None], float("-inf"))
        mask = base.expand(B, H, r1 - r0, K).clone()
        if beta != 0.0 and s1 > s0:
            after = (qp >= s1)[None, None, :, None]                       # queries past the span
            sel = hm_d[None, :, None, None] & after
            add = torch.zeros((1, 1, 1, K), dtype=query.dtype, device=query.device)
            add[..., s0:s1] = beta if math.isfinite(beta) else torch.finfo(query.dtype).min
            mask = torch.where(sel, mask + add, mask)
        outs.append(F.scaled_dot_product_attention(query[:, :, r0:r1], key, value, attn_mask=mask, scale=sc, enable_gqa=True))
    o = torch.cat(outs, 2)
    return o.transpose(1, 2).contiguous(), None

ALL_ATTENTION_FUNCTIONS["sdpa"] = pasta

def heads(groups, L):
    hm = torch.zeros(NH, dtype=torch.bool)
    for g in groups: hm[g * QPK[L]:(g + 1) * QPK[L]] = True
    return hm

D = np.load(a.data)
meta = json.load(open(pathlib.Path(a.data).with_name("a02_meta.json"), encoding="utf-8"))

@torch.no_grad()
def hidden(ids):
    x = torch.tensor(ids, dtype=torch.long, device="cuda")[None]
    return x, m.model(input_ids=x).last_hidden_state[0]

@torch.no_grad()
def logits_at(h, p):
    lg = lm_head(h[p]).float()
    return torch.tanh(lg / cap) * cap if cap else lg

# self-check: our path with beta 0 on all globals must match stock sdpa
c0 = next(x for x in meta if x["kind"] == "conv"); ids = D[c0["name"] + "_ids"][:3000]
PLAN.clear(); FORCE.clear(); _, h0 = hidden(ids)
FORCE.update(GLOB); _, h1 = hidden(ids); FORCE.clear()
p = torch.arange(2000, 2999, device="cuda")
l0, l1 = logits_at(h0, p), logits_at(h1, p)
agree = (l0.argmax(-1) == l1.argmax(-1)).float().mean().item()
kl = (F.softmax(l0, -1) * (F.log_softmax(l0, -1) - F.log_softmax(l1, -1))).sum(-1).mean().item()
log(f"self-check (wrapper, beta 0, all globals): top-1 agree {agree:.4f}, mean KL {kl:.5f}, max |dlogit| {(l0 - l1).abs().max().item():.3f} (MoE routing flips amplify bf16 noise)")
assert agree > 0.97 and kl < 0.02, "wrapper does not reproduce stock attention"

def plan_for(name):
    if name == "base": return {}
    if name == "noper": return {L: (torch.ones(NH, dtype=torch.bool), float("-inf")) for L in range(len(layers))}
    hs, b = name.rsplit("_b", 1); b = float(b)
    sets = {"L17h0": {17: [0]}, "L17": {17: [0, 1]}, "L17h0+L29h0": {17: [0], 29: [0]},
            "glob": {L: [0, 1] for L in GLOB}}[hs]
    return {L: (heads(g, L), b) for L, g in sets.items()}

CONFIGS = ["base", "noper"] + [f"{s}_b{b}" for s in ("L17h0", "L17", "L17h0+L29h0", "glob") for b in (1.0, 2.0, 4.0)] + ["glob_b-2.0"]
BUCKETS = ((0, 4096), (4096, 8192), (8192, 1 << 30))
res = json.load(open(out / "metrics.json")) if (out / "metrics.json").exists() else {}
for name in CONFIGS:
    if name in res: continue
    PLAN.clear(); PLAN.update(plan_for(name)); t0 = time.time(); r = {}
    for c in [x for x in meta if x["kind"] == "conv"]:
        SPAN[:] = c["span"]; ids = D[c["name"] + "_ids"]; tgt = D[c["name"] + "_tgt"]
        x, h = hidden(ids); pos = np.nonzero(tgt[1:])[0]; nll = np.empty(len(pos), np.float32)
        for s in range(0, len(pos), 512):
            pp = torch.tensor(pos[s:s + 512], device="cuda"); lg = logits_at(h, pp); y = x[0, pp + 1]
            nll[s:s + 512] = (torch.logsumexp(lg, -1) - lg.gather(1, y[:, None])[:, 0]).cpu().numpy()
        tp = pos + 1
        r[c["name"]] = {f"{lo}-{hi if hi < 1<<30 else 'end'}": [float(nll[(tp >= lo) & (tp < hi)].sum()), int(((tp >= lo) & (tp < hi)).sum())] for lo, hi in BUCKETS}
        del h; torch.cuda.empty_cache()
    res[name] = r; json.dump(res, open(out / "metrics.json", "w"))
    agg = {k: sum(v[k][0] for v in r.values()) / max(1, sum(v[k][1] for v in r.values())) for k in next(iter(r.values()))}
    log(f"{name:18s} {time.time()-t0:4.0f}s " + " ".join(f"{k}:{v:.4f}" for k, v in agg.items()))

GEN = ["base", "noper", "L17_b2.0", "L17h0+L29h0_b2.0", "glob_b1.0", "glob_b2.0", "glob_b4.0"]
gens = json.load(open(out / "gens.json", encoding="utf-8")) if (out / "gens.json").exists() else {}
tok = None
try:
    tok = T.AutoTokenizer.from_pretrained(a.model)
except Exception as e:
    log("tokenizer load failed", e)
for name in GEN:
    if name in gens: continue
    PLAN.clear(); pl = plan_for(name)
    if name == "noper": pl = {L: v for L, v in pl.items() if L in GLOB}   # prefix > 6k: locals can't see the persona anyway
    PLAN.update(pl); gens[name] = {}; t0 = time.time()
    for g in [x for x in meta if x["kind"] == "gen"]:
        SPAN[:] = g["span"]; x = torch.tensor(D[g["name"] + "_ids"], dtype=torch.long, device="cuda")[None]
        with torch.no_grad():
            y = m.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=a.gen_tokens, do_sample=False)
        new = y[0, x.shape[1]:].tolist()
        gens[name][g["name"]] = tok.decode(new, skip_special_tokens=False) if tok else new
        torch.cuda.empty_cache()
    json.dump(gens, open(out / "gens.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"gen {name} {time.time()-t0:.0f}s")
log("A02 DONE")
