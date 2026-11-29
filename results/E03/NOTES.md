# E03 — experts-only low-bit quants vs bf16 (pod, 2026-11-29)

Source: google/gemma-4-26B-A4B-it-qat-q4_0-unquantized → bf16 GGUF → imatrix (E02 calib text, ctx 2048 × 160 chunks).
Variants: everything at Q4_K_M except the routed experts — `ffn_gate_up_exps` at the low-bit type, `ffn_down_exps` at IQ4_NL
(704-wide rows can't take 256-block types). Scored with llama-perplexity b11963 (parse_special patch), ctx 2048 × 8 chunks, KL vs bf16.
IQ1_S skipped (CPU quantise too slow on the A100 box; IQ1_M already shows the floor).

## Mean KLD vs bf16 (same top-1 %)

| model | size | companion | primer | code | generic |
|---|---|---|---|---|---|
| Q4_K_M | 16.80 GB | 0.036 (92.7) | 0.030 (95.9) | 0.119 (87.7) | 0.030 (93.4) |
| exp-Q2_K | 10.94 GB | 0.145 (84.8) | 0.087 (92.3) | 0.298 (80.8) | 0.112 (86.8) |
| exp-IQ2_XXS | 9.87 GB | 0.210 (81.9) | 0.131 (90.7) | 0.379 (77.8) | 0.165 (83.6) |
| exp-IQ1_M | 9.28 GB | 0.321 (77.6) | 0.200 (88.7) | 0.512 (74.4) | 0.250 (80.1) |

99th-pct KLD, companion: Q4_K_M 0.32 · Q2_K 1.18 · IQ2_XXS 1.67 · IQ1_M 2.43.
PPL ratios are in kl_*.log; at 8 chunks they're noisy (IQ2_XXS companion PPL ratio 1.010 < Q2_K 1.077 despite higher KL) — use KL.

## Notes
- **Baseline caveat:** in stock Q4_K_M, llama-quantize falls back `ffn_down_exps` to **Q8_0** (704 not divisible by 256), so the
  baseline's expert down-proj is 8-bit, the variants' is IQ4_NL. Part of the variants' KL is the down change, not just gate_up.
- Cost curve: Q4_K_M→Q2_K saves 5.9 GB for +0.11 companion KL; Q2_K→IQ2_XXS saves 1.1 GB for +0.065; IQ2_XXS→IQ1_M saves 0.6 GB for +0.11. IQ1_M is poor value.
- Uniform low-bit experts cost 4–9× Q4_K_M's KL. For scale: comp-u15 pruning (X02, vs the Q4 engine) cost 0.0145 companion KL.
- Primer is the most robust set, code the least — same ordering as the X02 pruning results.

## For X10
Uniform 2-bit experts land ~10–11 GB but lose 8–11 points of top-1 on companion. X02 showed routing mass is heavily concentrated,
so traffic-tiered precision (hot experts Q4/Q8-down, cold experts IQ2/IQ1) should recover most of the gap at a similar size.
Natural next step: per-expert mixed precision needs per-expert types, which GGUF doesn't support within one tensor —
either split hot/cold into two expert tensors (engine change) or do it in the SP format.
