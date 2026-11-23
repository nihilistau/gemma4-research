# X02 — expert masks vs the stock-k8 engine baseline

| mask | set | tokens | NLL base | NLL masked | ΔNLL | top-1 same | ≈KL |
|---|---|---|---|---|---|---|---|
| rare88 | companion | 38,594 | 2.142 | 2.144 | +0.0011 | 98.04% | 0.0026 |
| rare88 | primer | 23,535 | 0.801 | 0.804 | +0.0031 | 98.19% | 0.0037 |
| rare88 | code | 52,285 | 2.308 | 2.308 | -0.0003 | 98.28% | 0.0028 |
| rare88 | generic | 59,400 | 2.936 | 2.936 | +0.0006 | 98.08% | 0.0038 |
| random88 | companion | 38,594 | 2.142 | 2.148 | +0.0056 | 91.89% | 0.0433 |
| random88 | primer | 23,535 | 0.801 | 0.816 | +0.0148 | 93.92% | 0.0323 |
| random88 | code | 52,285 | 2.308 | 2.309 | +0.0012 | 93.18% | 0.0504 |
| random88 | generic | 59,400 | 2.936 | 2.935 | -0.0009 | 92.71% | 0.0360 |
| code59 | companion | 38,594 | 2.142 | 2.143 | +0.0005 | 98.56% | 0.0018 |
| code59 | primer | 23,535 | 0.801 | 0.801 | -0.0003 | 99.21% | 0.0005 |
| code59 | code | 52,285 | 2.308 | 2.346 | +0.0374 | 91.65% | 0.1184 |
| code59 | generic | 59,400 | 2.936 | 2.936 | +0.0001 | 99.24% | 0.0016 |

## Read (2026-11-23)

- **rare88 is effectively free:** KL ≈ 0.003 and ΔNLL within ±0.003 nats/token on every set. 98% of top-1 tokens are unchanged, and the 2% that flip are near-ties.
- **The rare list carries real information:** masking the same number of ordinary experts per layer (random88) shifts the distribution 10–15× more (KL 0.03–0.05, top-1 92–94%).
- **Code specialists are causal:** masking X01's 59 code specialists moves code (KL 0.118, ΔNLL +0.037, top-1 91.7%) and leaves the other three sets *less* disturbed than rare88 does (KL 0.0005–0.0018).
- Scale: 88 experts is 2.3% of the 3,840 routed experts. Proof of method, not yet a meaningful size cut. Next: grow the list by threshold until KL starts to rise, and test workload-specific masks (code59 suggests a companion/Primer build can drop code experts nearly for free).

The first automated compare printed nothing (doc count also matched `_top_lp`, and `Δ` failed on a cp1252 console). Re-run 2026-11-23 21:50 with both fixed.
