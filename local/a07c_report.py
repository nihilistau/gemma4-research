"""A07c report: her voice, wrong facts, vs her real replies on the same prompts. Plus a per-token split inside the
edited replies: tokens new in the edit (where the contradiction lives) vs tokens shared with the original."""
import json, pathlib, sys, difflib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt
from score_engine import model_mask
import a07_run as A
S = json.load(open(ROOT / "results/A07/scores.json")); S.update(json.load(open(ROOT / "results/A07/scores_offp.json")))
S.update(json.load(open(ROOT / "results/A07/scores_wrongf.json")))
amb = set(json.load(open(ROOT / "results/A07/wrongf_ambiguous.json")))
items = {it["k"]: it for it in json.load(open(A.PRIV, encoding="utf-8"))}
ks = sorted(k for k in items if f"{k}:wrongf" in S)
B = ["b1", "b2", "b3"]; rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x); bs = rng.choice(x, (4000, len(x))).mean(1); return f"{x.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]"
def d(k, s, b, m="lp"): return S[f"{k}:{s}"][b][m] - S[f"{k}:{s}"]["b0"][m]
out = [f"# A07c — her voice, wrong facts ({len(ks)} edits; {len(amb & set(ks))} flagged ambiguous)\n",
       f"Regression nospan == b0 (exact): {sum(S[f'{k}:wrongf']['nospan']['lp_all'] == S[f'{k}:wrongf']['b0']['lp_all'] for k in ks)}/{len(ks)}\n",
       "| subset | n | set | dlp b1 | dlp b2 | dlp b3 | dent b2 |", "|---|---|---|---|---|---|---|"]
for lab, sub in (("all", ks), ("clear contradictions", [k for k in ks if k not in amb])):
    for s in ("persona", "wrongf", "offp", "neutral"):
        out.append(f"| {lab} | {len(sub)} | {s} | " + " | ".join(ci([d(k, s, b) for k in sub]) for b in B) + f" | {ci([d(k, s, 'b2', 'ent') for k in sub])} |")
out += ["\nPaired gaps on the same prompts (positive = first set protected relative to second):\n", "| subset | gap | b1 | b2 | b3 |", "|---|---|---|---|---|"]
for lab, sub in (("all", ks), ("clear", [k for k in ks if k not in amb])):
    for a_, b_ in (("persona", "wrongf"), ("wrongf", "neutral"), ("offp", "wrongf")):
        out.append(f"| {lab} | {a_} - {b_} | " + " | ".join(ci([d(k, a_, b) - d(k, b_, b) for k in sub]) for b in B) + " |")
fmt = Fmt(); tok = fmt.tok
nl = tok.convert_tokens_to_ids("\n"); mi = tok("model", add_special_tokens=False)["input_ids"]
cho, chc = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
def reply_tokens(k, s):
    it = items[k]
    msgs = [{"role": "system", "content": A.PERSONA}, {"role": "user", "content": it["user"]}, {"role": "assistant", "content": it[f"{s}_reply"]}]
    ids = tok(fmt.render({"messages": msgs}), add_special_tokens=False)["input_ids"]
    m = np.asarray(model_mask(ids, nl, mi, cho, chc), bool); frm = int(np.argmax(m))
    return list(np.array(ids)[frm:][m[frm:]])
new_d, sh_d, ori_d, shares = [], [], [], []
for k in [k for k in ks if k not in amb]:
    a_, b_ = reply_tokens(k, "persona"), reply_tokens(k, "wrongf")
    dw = np.array(S[f"{k}:wrongf"]["b2"]["lp_all"]) - np.array(S[f"{k}:wrongf"]["b0"]["lp_all"])
    if len(dw) != len(b_): continue
    shared = np.zeros(len(b_), bool)
    for blk in difflib.SequenceMatcher(None, a_, b_, autojunk=False).get_matching_blocks():
        shared[blk.b:blk.b + blk.size] = True
    shares.append((~shared).mean())
    if (~shared).any(): new_d.append(dw[~shared].mean())
    if shared.any(): sh_d.append(dw[shared].mean())
out += [f"\nInside the clear edits at b2 (new tokens are {np.mean(shares):.0%} of the reply):\n",
        "| tokens | dlp b2 |", "|---|---|", f"| new in the edit (the contradiction) | {ci(new_d)} |", f"| shared with her original | {ci(sh_d)} |"]
txt = "\n".join(out); print(txt); (ROOT / "results/A07/summary_c.md").write_text(txt + "\n", encoding="utf-8")
