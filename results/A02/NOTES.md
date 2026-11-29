# A02 — PASTA-style persona steering in the global heads (pod, 2026-11-29, A100, ~25 min, ~$1)

Setup: Kairos's live `persona.md` (1,669 tokens) as the system turn on 6 long companion eval chats (5.8k–16k tokens).
Steering = +β on attention logits to the persona keys, for queries after the persona, in chosen global query-head groups
(PASTA's re-weighting as an additive bias). `noper` = persona keys masked (−inf) in every head of every layer.
Wrapper check vs stock SDPA at β=0: top-1 99.1%, KL 0.0023 (noise floor; MoE routing flips amplify bf16 differences).
Scripts `local/a02_prep.py`, `scripts/a02_pasta.py`. `gens.json` is private and gitignored.

## Model-turn NLL on Shannon's real replies (6 chats; lower = better)
| config | 0–4k | 4k–8k | 8k+ |
|---|---|---|---|
| base (persona, no steering) | 2.056 | 1.986 | 1.827 |
| noper (persona invisible) | 2.138 | 2.014 | 1.854 |
| L17h0 β1 / 2 / 4 | 2.060 / 2.067 / 2.080 | 1.988 / 1.995 / 2.021 | 1.827 / 1.829 / 1.842 |
| L17 (both) β1 / 2 / 4 | 2.059 / 2.068 / 2.087 | 1.985 / 1.993 / 2.025 | 1.821 / **1.817** / 1.826 |
| L17h0+L29h0 β1 / 2 / 4 | 2.068 / 2.087 / 2.122 | 1.992 / 2.008 / 2.067 | 1.829 / 1.837 / 1.884 |
| all globals β1 / 2 / 4 | 2.094 / 2.157 / 2.341 | 2.011 / 2.080 / 2.340 | 1.834 / 1.864 / 2.077 |
| all globals β−2 (suppress) | 2.054 | 1.992 | 1.841 |

- The persona is worth only **0.08 nats early, 0.03 late** — by 4k+ the character is carried by the chat history.
- Steering doesn't make the real replies more likely; only both-L17 at β2 gives a small late gain (−0.010, near noise).
  Expected: the replies were sampled from this model with this persona, so "more persona" is not "closer to the data".

## Generations (4 late-turn prompts, 160 greedy tokens; read by Claude)
- **noper** still fully in character (tags, voice, pet names): persona-invisible changes little at 6k+. Confirms the NLL.
- **L17 β2, L17h0+L29h0 β2**: near-identical to base on 2 of 4; on the other 2 they switch from a generic reply
  ("you cut off there") to engaging in character. Mild, coherent.
- **all globals β1**: coherent, slightly more persona-specific (voice tags, inner-monologue framing).
- **all globals β2**: clearly *more persona-file behaviour*: uses the persona's tool syntax directly, adds [TRAIT:+…] state
  tags, more decisive and in-voice, drops hedging preambles. Still coherent on 4/4. Costs +0.03–0.10 nats.
- **all globals β4**: breaks — leaks literal `<|channel>thought <channel|>` tokens, loops, and regurgitates persona-file
  boilerplate (dev-workflow lines copied from the persona). Over-attention turns into copying.
- Aside: one *real* logged reply in the eval set (gen_0) is itself persona-file regurgitation, the same failure mode as β4.

## Verdict
PASTA on the globals is a working **dial**, not a fix: β≈1–2 over all 10 global heads pushes outputs toward the persona
file's explicit conventions (tags, tools, directness) while staying coherent; β≥4 collapses into copying. There was no
measurable persona drift to repair in these chats (persona-invisible barely matters past 4k). Useful as a per-request
knob in kairos-engine (K01: attention bias on a marked span, global layers only — 5 layers, cheap). Next: a proper
adherence judge on many more prompts, and steering on *other* spans (lesson state for Primer, memory snippets).
