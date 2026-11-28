"""X02b: grow the expert mask past rare88 and separate allocation from ranking.

Ranking score per expert = max over the four E02 calib sets of its traffic share in that layer
(low only if it is low on every workload; same idea as rare88's "under 0.1/128 on all sets").

Masks written to results/X02/masks/:
  traffic-q{N}  per-layer quotas = rare88's per-layer counts scaled to N (largest remainder),
                lowest-score experts first within each layer
  traffic-g{N}  one global cutoff: the N lowest-score experts anywhere (allocation follows traffic)
  random-q{N}   same quotas as traffic-q{N}, experts drawn at random (seed 28)
  reap50-amd    AMD's REAP-50 prune: every expert NOT in retained_experts.json (64 per layer)
Also writes results/X02/overlap.json: rare88 / code59 vs AMD's dropped set, and quota tables.
"""
import json, pathlib, urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
X = ROOT / "results/X01-calib"
OUT = ROOT / "results/X02/masks"; OUT.mkdir(parents=True, exist_ok=True)
SETS = ["companion", "primer", "code", "generic"]
AMD = "https://huggingface.co/amd/gemma-4-26B-A4B-it-reap-50-llmcompressor/resolve/main/retained_experts.json"

share = {s: (lambda c: c / np.clip(c.sum(1, keepdims=True), 1, None))(np.load(X / f"{s}.npz")["counts"]) for s in SETS}
L, E = share["code"].shape
score = np.max(np.stack([share[s] for s in SETS]), axis=0)          # (L, E)
rare = np.ones((L, E), bool)
for s in SETS:
    rare &= share[s] < 0.1 / E
base_q = rare.sum(1)                                                   # rare88 per-layer shape


def read_mask(name):
    return {tuple(map(int, l.split())) for l in open(OUT / f"{name}.txt") if l[0].isdigit()}


def write(name, pairs, why):
    pairs = sorted(pairs)
    with open(OUT / f"{name}.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {name}: {why}\n# layer expert\n")
        for l, e in pairs:
            f.write(f"{l} {e}\n")
    print(f"{name:14s} {len(pairs):5d}  per-layer max {max(np.bincount([l for l, _ in pairs], minlength=L))}")


def quotas(n):
    raw = base_q * n / base_q.sum()
    q = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - q))[: n - q.sum()]:
        q[i] += 1
    return q


rng = np.random.default_rng(28)
tables = {}
for n in (192, 384):
    q = quotas(n); tables[n] = q.tolist()
    tq = [(l, int(e)) for l in range(L) for e in np.argsort(score[l])[: q[l]]]
    write(f"traffic-q{n}", tq, f"rare88 per-layer shape scaled to {n}; lowest max-share experts first")
    order = np.argsort(score, axis=None)[:n]
    write(f"traffic-g{n}", [(int(l), int(e)) for l, e in zip(*np.unravel_index(order, score.shape))],
          f"global cutoff: the {n} lowest max-share experts")
    rq = [(l, int(e)) for l in range(L) for e in sorted(rng.choice(E, q[l], replace=False))]
    write(f"random-q{n}", rq, f"control: traffic-q{n}'s quotas, experts at random (seed 28)")

with urllib.request.urlopen(AMD, timeout=60) as r:
    kept = json.loads(r.read())
(ROOT / "results/X02/amd_retained_experts.json").write_text(json.dumps(kept))
drop = {(l, e) for l in range(L) for e in range(E) if e not in set(kept[f"model.language_model.layers.{l}"])}
write("reap50-amd", drop, "AMD REAP-50 (LLM Compressor, 128 chat samples): all experts not in retained_experts.json")

ov = {"quotas": tables}
for name in ("rare88", "code59", "traffic-q384", "traffic-g384"):
    m = read_mask(name)
    ov[name] = {"size": len(m), "in_amd_drop": len(m & drop), "share": round(len(m & drop) / len(m), 3)}
# how AMD's drop sits on our traffic ranking: mean within-layer traffic rank (0 = lowest) of dropped experts
ranks = np.argsort(np.argsort(score, axis=1), axis=1)
ov["amd_drop_mean_traffic_rank"] = round(float(np.mean([ranks[l, e] for l, e in drop])), 1)
ov["code_share_of_amd_drop_traffic"] = round(float(sum(share["code"][l, e] for l, e in drop) / L), 3)
ov["chat_share_of_amd_drop_traffic"] = round(float(sum(share["companion"][l, e] for l, e in drop) / L), 3)
(ROOT / "results/X02/overlap.json").write_text(json.dumps(ov, indent=1))
print(json.dumps(ov, indent=1))
