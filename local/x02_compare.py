"""X02: compare an engine scoring run against the stock-k8 baseline (results/SCORE/*/<set>.npz).

    python local/x02_compare.py rare88 random88 code59      # tags = results/SCORE/x02-<name>

Per set, over model-turn tokens: dNLL (exact, nats/token), top-1 agreement with the baseline
(exact), and KL(base || variant) from the baseline's top-32 (approximate: a token missing from the
variant's top-32 is floored at its 32nd log-prob, so this slightly UNDER-states KL). Baseline for
generic is the chat-wrapped run (stock-k8-genchat); variants score generic with --chat-wrap.
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
S = ROOT / "results/SCORE"
BASE = {"companion": "stock-k8", "primer": "stock-k8", "code": "stock-k8", "generic": "stock-k8-genchat"}


def compare(btag, vtag, name):
    b = np.load(S / btag / f"{name}.npz"); v = np.load(S / vtag / f"{name}.npz")
    n_docs = len([k for k in b.files if k.endswith("_mask")])
    tot = dict(tok=0, nll_b=0.0, nll_v=0.0, agree=0, kl=0.0)
    for n in range(n_docs):
        m = b[f"{n}_mask"]
        if not m.any():
            continue
        lb, lv = b[f"{n}_lp"][m], v[f"{n}_lp"][m]
        bi, bl = b[f"{n}_top_id"][m], b[f"{n}_top_lp"][m]
        vi, vl = v[f"{n}_top_id"][m], v[f"{n}_top_lp"][m]
        hit = bi[:, :, None] == vi[:, None, :]                     # (n, 32, 32)
        q = np.where(hit.any(2), (np.where(hit, vl[:, None, :], 0)).sum(2), vl[:, -1:])
        p = np.exp(bl)
        tot["kl"] += float((p * (bl - q)).sum())
        tot["tok"] += int(m.sum()); tot["nll_b"] += float(-lb.sum()); tot["nll_v"] += float(-lv.sum())
        tot["agree"] += int((bi[:, 0] == vi[:, 0]).sum())
    t = tot["tok"]
    return {"tokens": t, "nll_base": tot["nll_b"] / t, "nll_var": tot["nll_v"] / t,
            "dnll": (tot["nll_v"] - tot["nll_b"]) / t, "top1_agree": tot["agree"] / t, "kl_top32": tot["kl"] / t}


def main():
    out = ROOT / "results/X02"; out.mkdir(parents=True, exist_ok=True)
    rows = ["| mask | set | tokens | NLL base | NLL masked | ΔNLL | top-1 same | ≈KL |", "|---|---|---|---|---|---|---|---|"]
    allres = {}
    for name in sys.argv[1:]:
        res = {}
        for s, btag in BASE.items():
            if (S / f"x02-{name}" / f"{s}.npz").exists():
                r = compare(btag, f"x02-{name}", s); res[s] = r
                rows.append(f"| {name} | {s} | {r['tokens']:,} | {r['nll_base']:.3f} | {r['nll_var']:.3f} | {r['dnll']:+.4f} | {100*r['top1_agree']:.2f}% | {r['kl_top32']:.4f} |")
        allres[name] = res
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    (out / "summary.md").write_text("# X02 — expert masks vs the stock-k8 engine baseline\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
