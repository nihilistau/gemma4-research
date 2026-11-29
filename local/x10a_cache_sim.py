"""X10a: replay X01 routing traces through a model of the engine's expert cache.

Engine facts (cuda_forward.cu, ADR-013): one global LRU over (layer, expert), budget SP_G4_MOE_CACHE_GB,
uniform expert stride, a miss runs the expert on the CPU (AVX-512 VNNI) straight from host RAM.
So a miss costs ~ the expert's bytes read from RAM; a hit is free-ish.

Per-expert params: gate_up 2816x1408 + down 704x2816 = 5.95M. q4b today = 12.85 GB / 3840 = 3.35 MB (~4.5 bpw).
Policies, each at a 6 GB budget:
  lru-q4        today's engine (validates the sim against the trace's own resident flags)
  lru-<b>       everything at b bpw, LRU
  tier-<f>-<b>  hottest f of experts (ranked on the OTHER corpus) at q4b, the rest at b bpw, one byte-budget LRU
  pin-<b>       static: hottest experts at q4b pinned until 6 GB is full, the rest never cached, run on CPU at b bpw
Outputs per policy: hit %, CPU MB read per token (miss cost), % of gate mass served by low-bit experts (quality proxy).
"""
import sys, json, collections, numpy as np

L, E = 30, 128
P = 5.95e6
def mb(bpw): return P * bpw / 8 / 1e6
Q4 = 12.85e3 / 3840                      # MB, measured
BUDGET = 6000.0                          # MB

def load(path):
    seq, gate, res = [], [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 7 or p[0] != 'R': continue
            l = int(p[3])
            for tok in p[6].split(','):
                e, g, r = tok.split(':')
                seq.append(l * E + int(e)); gate.append(float(g)); res.append(r == '1')
    return np.array(seq, np.int32), np.array(gate, np.float32), np.array(res, bool)

def lru(seq, gate, size_of, budget):
    od = collections.OrderedDict(); used = 0.0; hits = 0; miss_mb = 0.0
    for k in seq.tolist():
        if k in od:
            od.move_to_end(k); hits += 1
        else:
            s = size_of[k]; miss_mb += s
            od[k] = s; used += s
            while used > budget:
                _, v = od.popitem(last=False); used -= v
    return hits, miss_mb

def run(name, seq, gate, res, rank, ntok):
    out = {}
    n = len(seq); sz_q4 = np.full(L * E, Q4)
    out['trace-actual'] = dict(hit=100 * res.mean())
    h, m = lru(seq, gate, sz_q4, BUDGET); out['lru-q4'] = dict(hit=100 * h / n, cpu_mb_tok=m / ntok, lowbit_mass=0.0)
    for b in (2.06, 2.625):
        h, m = lru(seq, gate, np.full(L * E, mb(b)), BUDGET)
        out[f'lru-{b}'] = dict(hit=100 * h / n, cpu_mb_tok=m / ntok, lowbit_mass=100.0)
    tot = gate.sum()
    for b in (2.06, 2.625):
        for f in (0.25, 0.4, 0.5, 0.6):
            hot = np.zeros(L * E, bool); hot[rank[: int(f * L * E)]] = True
            sz = np.where(hot, Q4, mb(b))
            h, m = lru(seq, gate, sz, BUDGET)
            out[f'tier-{f}-{b}'] = dict(hit=100 * h / n, cpu_mb_tok=m / ntok, lowbit_mass=100 * gate[~hot[seq]].sum() / tot)
        npin = int(BUDGET // Q4); hot = np.zeros(L * E, bool); hot[rank[:npin]] = True
        cold = ~hot[seq]
        out[f'pin-{b}'] = dict(hit=100 * (~cold).mean(), cpu_mb_tok=cold.sum() * mb(b) / ntok,
                              lowbit_mass=100 * gate[cold].sum() / tot, pinned=npin)
    return out

if __name__ == '__main__':
    d = sys.argv[1]
    data = {c: load(f'{d}/{c}.trace') for c in ('wiki', 'code')}
    cnt = {c: np.bincount(v[0], minlength=L * E) for c, v in data.items()}
    results = {}
    for c, other in (('wiki', 'code'), ('code', 'wiki')):
        seq, gate, res = data[c]; ntok = len(seq) / (L * 8)
        rank = np.argsort(-cnt[other], kind='stable')
        results[c] = dict(tokens=int(ntok), q4_mb=Q4, mb_2_06=mb(2.06), mb_2_625=mb(2.625), **run(c, seq, gate, res, rank, ntok))
        # coverage curve: share of accesses served by the top-N experts (own ranking)
        own = np.sort(cnt[c])[::-1]; cum = np.cumsum(own) / own.sum()
        results[c]['coverage'] = {str(n): round(100 * float(cum[n - 1]), 1) for n in (480, 960, 1536, 1790, 1920, 2400, 2880, 3500)}
    json.dump(results, open(sys.argv[2], 'w'), indent=1, default=float)
    for c, r in results.items():
        print(f'== {c} ({r["tokens"]} tok)  coverage top-N: {r["coverage"]}')
        for k, v in r.items():
            if isinstance(v, dict) and 'hit' in v:
                print(f'  {k:16s} hit {v["hit"]:5.1f}%  cpu {v.get("cpu_mb_tok", float("nan")):6.1f} MB/tok  lowbit-mass {v.get("lowbit_mass", float("nan")):5.1f}%')
