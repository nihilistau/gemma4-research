"""A07b report: three-way contrast (real / persona-flavoured-wrong / neutral) and a per-token split: does the dial
protect tokens that occur in the persona span (copy-like), or the reply as a whole (voice/register)?"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt
from score_engine import model_mask
import a07_run as A
S = json.load(open(ROOT / "results/A07/scores.json")); S.update(json.load(open(ROOT / "results/A07/scores_offp.json")))
items = {it["k"]: it for it in json.load(open(A.PRIV, encoding="utf-8"))}
SETS = [("persona", "real on-persona"), ("offp", "persona-flavoured, wrong voice"), ("neutral", "neutral control")]
B = ["b1", "b2", "b3"]; rng = np.random.default_rng(0)
ks = sorted(k for k in items if all(f"{k}:{s}" in S for s, _ in SETS))
def ci(x):
    x = np.asarray(x); bs = rng.choice(x, (4000, len(x))).mean(1); return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def f(t): return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
D = {(s, m, b): np.array([S[f"{k}:{s}"][b][m] - S[f"{k}:{s}"]["b0"][m] for k in ks]) for s, _ in SETS for m in ("lp", "ent") for b in B}
out = [f"# A07b — three-way contrast ({len(ks)} prompts)\n",
       "Regression nospan == b0 (exact): offp " + f"{sum(S[f'{k}:offp']['nospan']['lp_all'] == S[f'{k}:offp']['b0']['lp_all'] for k in ks)}/{len(ks)}\n",
       "| set | b0 mean lp | dlp b1 | dlp b2 | dlp b3 | dent b2 |", "|---|---|---|---|---|---|"]
for s, lab in SETS:
    out.append(f"| {lab} | {np.mean([S[f'{k}:{s}']['b0']['lp'] for k in ks]):.3f} | " + " | ".join(f(ci(D[(s,'lp',b)])) for b in B) + f" | {f(ci(D[(s,'ent','b2')]))} |")
out += ["\nPaired gaps in dlp (positive = the first set is protected relative to the second):\n", "| gap | b1 | b2 | b3 |", "|---|---|---|---|"]
for a_, b_ in (("persona", "offp"), ("offp", "neutral"), ("persona", "neutral")):
    out.append(f"| {a_} - {b_} | " + " | ".join(f(ci(D[(a_,'lp',b)] - D[(b_,'lp',b)])) for b in B) + " |")
# per-token split at b2: reply tokens whose id occurs in the persona span (word-like, >= 4 chars) vs the rest
fmt = Fmt(); tok = fmt.tok
nl = tok.convert_tokens_to_ids("\n"); mi = tok("model", add_special_tokens=False)["input_ids"]
cho, chc = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
pid = tok(A.PERSONA, add_special_tokens=False)["input_ids"]
def wordy(t):
    s = tok.decode([t]).strip(); return len(s) >= 4 and s.replace("-", "").isalpha()
PSET = {t for t in set(pid) if wordy(t)}
out += ["\nPer-token dlp at b2, split by whether the token is a persona-file word (pooled tokens; mean, 95% CI over prompts):\n",
        "| set | share of reply tokens in persona vocab | dlp persona-vocab tokens | dlp other tokens |", "|---|---|---|---|"]
for s, lab in SETS:
    shares, pv, ot = [], [], []
    for k in ks:
        it = items[k]
        msgs = [{"role": "system", "content": A.PERSONA}, {"role": "user", "content": it["user"]}, {"role": "assistant", "content": it[f"{s}_reply"]}]
        ids = tok(fmt.render({"messages": msgs}), add_special_tokens=False)["input_ids"]
        m = np.asarray(model_mask(ids, nl, mi, cho, chc), bool); frm = int(np.argmax(m))
        toks = np.array(ids)[frm:][m[frm:]]
        d = np.array(S[f"{k}:{s}"]["b2"]["lp_all"]) - np.array(S[f"{k}:{s}"]["b0"]["lp_all"])
        if len(d) != len(toks): continue
        inp = np.array([t in PSET for t in toks])
        shares.append(inp.mean())
        if inp.any(): pv.append(d[inp].mean())
        if (~inp).any(): ot.append(d[~inp].mean())
    out.append(f"| {lab} | {np.mean(shares):.2f} | {f(ci(pv))} | {f(ci(ot))} |")
txt = "\n".join(out); print(txt); (ROOT / "results/A07/summary_b.md").write_text(txt + "\n", encoding="utf-8")
