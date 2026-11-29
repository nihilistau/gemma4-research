# Companion build: comp-u15 physically pruned (2026-11-29)

- Mask `results/X02/masks/comp-u15.txt`: 15 experts removed in every layer (450, 11.7%), ranked by max traffic share over companion/primer/generic (code ignored). Uniform so it can be cut out of the file (one global expert_count).
- Scored as a mask on the stock engine (vs stock-k8): companion KL 0.0145, dNLL +0.008, top-1 96.46%; primer KL 0.0048, dNLL +0.001, top-1 97.81%. Better than g384-code59 (0.037 / 0.020) at a similar size.
- Built: `local/prune_gguf.py` slices the four expert-indexed tensors (gate_up_exps, down_exps, gate_inp router, down_exps.scale) from the HauhauCS Q4_K_M GGUF, expert_count 113, then `sp_transcode --q4b --stream --verify`.
  - GGUF 15.64 -> 13.99 GB; `.sp-model` 13.56 -> 12.15 GB (difference = exactly 450 x 3,356,672 bytes).
  - File: `D:\F\shannon-prime-repos\models\gemma4-26b-a4b-hauhau-comp-u15.sp-model` (+ `.sp-tokenizer`).
- Equivalence (4 companion docs, results/X02/eqv_result.txt, eqv2_result.txt): pruned file vs full hauhau + same mask agree on 97.5% of top-1 tokens, mean |dlogp| 0.06, model-turn NLL within noise (2.458 vs 2.455, 1.834 vs 1.837, 1.998 vs 1.998).
  - Not the transcoder: today's sp_transcode re-run of the full GGUF + mask gives numbers identical to the Oct-20 file + mask.
  - Not the mask logic: moe_topk_host skips masked experts and renormalises the top-8, which is mathematically the same as removal.
  - So the residual sits in the engine's handling of NE=113 (a path that assumes 128 experts is the prime suspect). Usable; not bit-exact.