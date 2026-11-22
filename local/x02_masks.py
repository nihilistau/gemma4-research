"""X02 masks from the X01 calib traces (results/X01-calib): rare88, a matched random control, code specialists."""
import json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
X = ROOT / "results/X01-calib"; out = ROOT / "results/X02/masks"; out.mkdir(parents=True, exist_ok=True)
sets = ["companion", "primer", "code", "generic"]
share = {s: (lambda c: c / np.clip(c.sum(1, keepdims=True), 1, None))(np.load(X / f"{s}.npz")["counts"]) for s in sets}
L, E = share["code"].shape
rare = np.ones((L, E), bool)
for s in sets:
    rare &= share[s] < 0.1 / E

def write(name, pairs, why):
    with open(out / f"{name}.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {name}: {why}\n# layer expert\n")
        for l, e in pairs:
            f.write(f"{l} {e}\n")
    print(name, len(pairs))

write("rare88", [(int(l), int(e)) for l, e in zip(*np.nonzero(rare))],
      "experts under 0.1/128 traffic share on all four E02 calib sets (X01-calib)")
rng = np.random.default_rng(23)
ctrl = []
for l in range(L):
    k = int(rare[l].sum())
    pool = np.nonzero(~rare[l])[0]
    ctrl += [(l, int(e)) for e in sorted(rng.choice(pool, k, replace=False))]
write("random88", ctrl, "control: same count per layer as rare88, drawn (seed 23) from experts NOT on the rare list")
spec = json.load(open(X / "summary.json"))["specialisation"]["top_specialists"]
code = [(t["layer"], t["expert"]) for t in spec if t["corpus"] == "code"]
write(f"code{len(code)}", sorted(code), "X01-calib top-60 specialists whose traffic is (almost) all code")
