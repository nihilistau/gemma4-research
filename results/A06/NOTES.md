# A06 — global KV-head ablation (pod, 2026-11-29, A100, ~35 min, ~$1.3)

Gemma 4 26B A4B, HF bf16 (QAT-unquantized). Local layers see 1,024 tokens; the 5 global layers (5/11/17/23/29) have
2 KV heads each (head_dim 512, 8 query heads per KV head). Ablation = zero the o_proj input of every query head in that
KV group. Probes (`local/a06_prep.py`): 24 needles (generic haystack, 0.8k/4k/12k/24k tokens × 3 depths × 2), 4 companion
eval chats of 6–16k tokens (model-turn NLL by position), 6 short raw-text chunks. Script `scripts/a06_heads.py`; raw
`metrics.json`, `a06.log`.

## Needles (exact greedy answer, out of 6 per length: 0.8k / 4k / 12k / 24k)
- base and **every single head: 6/6/6/6** — no single global head is necessary for retrieval.
- whole layer off: L5 6/6/6/6 · L11 6/6/6/5 · L17 6/6/6/**4** · L23 6/6/6/5 · **L29 4/5/5/6** (fails even at 0.8k)
- **all 10 global heads off: 0/0/0/0**, answer NLL 8.6 nats — including the 0.8k needles that sit inside the local window.
- local-head controls (L8h0, L14h3, L20h5): 6/6/6/6.

## Companion model-turn NLL, change vs base (base: 0–1k 2.557 · 1–4k 2.019 · 4k+ 1.865)
| ablation | 0–1k | 1–4k | 4k+ |
|---|---|---|---|
| L5h0 / L5h1 | +0.02 / −0.01 | +0.06 / +0.06 | +0.08 / +0.07 |
| L11h0 / L11h1 | −0.01 / +0.04 | +0.06 / +0.03 | +0.09 / +0.05 |
| **L17h0** / L17h1 | +0.07 / +0.02 | **+0.15** / +0.09 | **+0.19** / +0.12 |
| L23h0 / L23h1 | +0.01 / +0.01 | +0.03 / +0.04 | +0.04 / +0.06 |
| **L29h0** / L29h1 | **+0.16** / +0.02 | +0.13 / +0.03 | +0.16 / +0.03 |
| L5 / L11 / L17 / L23 / L29 all | +0.03 / +0.02 / +0.18 / +0.08 / **+0.59** | +0.13 / +0.08 / +0.27 / +0.16 / **+0.57** | +0.17 / +0.10 / +0.27 / +0.20 / **+0.57** |
| all globals | +0.98 | +1.65 | +1.76 |
| local controls | −0.03…+0.02 | −0.01…+0.03 | −0.01…+0.04 |

## Reading
- **Retrieval/copying lives in the global heads, not just long reach.** With all globals off the model can't fetch a fact
  800 tokens back even though every local layer can see it. Local heads (3 tested) are irrelevant to both probes.
- **Highly redundant across heads**; no single head breaks a needle. Load concentrates in **L17h0** (mid-stack, mostly
  long-range: grows with distance) and **L29h0** (last layer, distance-independent: hurts 0–1k as much as 4k+ — an output/copy head).
- Companion 4k+ is where single-head effects are largest — exactly the regime where persona drift happens.
- Short control is unusable as an absolute (raw text without chat wrap scores ~7.5 nats, as in E01) and noisy as a delta.

## For A02 (PASTA persona steering)
In a long chat the persona/system block is >1k tokens back, so **only the 80 query heads of the 5 global layers can see
it at all.** Steer there. Start with the L17 groups (h0 first) for long-range adherence, add L29h0 for output-side
effect, sweep the attention-boost α per group, and measure persona adherence + companion 4k+ NLL; L23/L5 are the
cheapest to leave alone.
