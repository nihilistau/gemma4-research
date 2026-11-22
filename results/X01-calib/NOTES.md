# X01 on the E02 calibration sets

Run 2026-11-23 01:12–01:51 on beast by `local/x01_calib_trace.py`. Every prefill token of the four E02 calib sets was traced through the stock sp-model (Kairos production forward via `jlens_probe.build_env`, `SP_MOE_TRACE`). Docs go in as E02's exact token ids via `/v1/score` with `score_from = n-1`: one batched prefill per doc, with no second chat template, unlike the first pass's `/v1/oneshot`.

| set | prefill tokens | mean normalised routing entropy | experts per layer under 0.1/128 share |
|---|---|---|---|
| companion | 362,963 | 0.800 | 34.6 |
| primer | 241,310 | 0.858 | 26.9 |
| code | 264,836 | 0.851 | 22.1 |
| generic | 240,799 | 0.886 | 22.6 |

## Findings

- **Rarely used on all four sets: 88 of 3,840 experts.** The first pass said 373, from 16k wiki and 50k code tokens, so most of that list was sampling noise. Per layer: 8, 5, 5, 7, 3, 2, 1, 6, 0, 1, 3, 0, 4, 1, 4, 3, 5, 3, 3, 4, 1, 3, 3, 2, 3, 2, 1, 2, 1, 2, with the heaviest share in layers 0–3. This is the pruning shortlist to test first.
- **Code owns its experts.** 59 of the 60 most workload-specific experts are code experts, with ~99.7% of their traffic from code (e.g. L2 e89, L15 e50, L16 e69, L17 e92). Pruning by overall traffic would remove code ability first, which matches E01b, where code was the set most hurt by cutting k.
- **Specialisation grows with depth:** the mean max-share per layer goes from 0.47 (L1) to 0.63 (L23), where 0.25 is uniform. The first pass's "peak at L10–11" came from wiki-vs-code on small samples and doesn't hold.
- **Companion routes narrowest:** lowest entropy and the most near-idle experts. A companion-only build has the most room to prune, and also the most to lose if a cut hits its few heavily used experts.

Files: `<set>.npz` (counts/mass/hits [30×128]), `summary.json` (per-set entropy, rare counts, top-5 per layer, top-60 specialists with traffic per 1k tokens, rare-on-all per layer).
