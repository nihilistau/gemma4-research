"""A07 report: per-set mean reply log-prob and entropy by beta, paired deltas vs beta 0 (bootstrap 95% CI over items),
the persona-minus-control difference-in-differences, and the nospan == beta 0 regression check."""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
S = json.load(open(ROOT / "results/A07/scores.json"))
B = ["b0", "b1", "b2", "b3"]
rng = np.random.default_rng(0)

def ci(x):
    x = np.asarray(x); bs = rng.choice(x, (4000, len(x))).mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

ks = sorted({int(k.split(":")[0]) for k in S if f"{k.split(':')[0]}:persona" in S and f"{k.split(':')[0]}:neutral" in S})
out = [f"# A07 summary ({len(ks)} prompt pairs)\n"]
exact = [S[f"{k}:{s}"]["nospan"]["lp_all"] == S[f"{k}:{s}"]["b0"]["lp_all"] for k in ks for s in ("persona", "neutral")]
out.append(f"Regression: nospan == beta 0 (per-token, exact) on {sum(exact)}/{len(exact)} scored replies.\n")
out.append("| set | metric | " + " | ".join(B) + " |\n|---|---|" + "---|" * len(B))
for s in ("persona", "neutral"):
    for met in ("lp", "ent"):
        out.append(f"| {s} | mean {met} | " + " | ".join(f"{np.mean([S[f'{k}:{s}'][b][met] for k in ks]):.4f}" for b in B) + " |")
out.append("\nPaired change vs beta 0 (mean over items, 95% bootstrap CI):\n")
out.append("| set | metric | b1 | b2 | b3 |\n|---|---|---|---|---|")
D = {}
for s in ("persona", "neutral"):
    for met in ("lp", "ent"):
        cells = []
        for b in B[1:]:
            d = [S[f"{k}:{s}"][b][met] - S[f"{k}:{s}"]["b0"][met] for k in ks]
            D[(s, met, b)] = np.array(d); m, lo, hi = ci(d); cells.append(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        out.append(f"| {s} | d{met} | " + " | ".join(cells) + " |")
out.append("\nDifference-in-differences, persona minus control (steering signal):\n")
out.append("| metric | b1 | b2 | b3 |\n|---|---|---|---|")
for met in ("lp", "ent"):
    cells = []
    for b in B[1:]:
        m, lo, hi = ci(D[("persona", met, b)] - D[("neutral", met, b)]); cells.append(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    out.append(f"| d{met} | " + " | ".join(cells) + " |")
out.append("\nShare of items where the reply's log-prob rose vs beta 0:\n")
out.append("| set | b1 | b2 | b3 |\n|---|---|---|---|")
for s in ("persona", "neutral"):
    out.append(f"| {s} | " + " | ".join(f"{(D[(s,'lp',b)] > 0).mean():.0%}" for b in B[1:]) + " |")
txt = "\n".join(out); print(txt)
(ROOT / "results/A07/summary.md").write_text(txt + "\n", encoding="utf-8")
