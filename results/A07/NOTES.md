# A07 — span steering, measured through the engine's /v1/score (beast, 2026-12-01)

**Step zero:** `/v1/score` didn't take spans. Threaded `attn_spans` / `attn_span_heads` through it in shannon-prime-kairos
(`routes.rs`: explicit `[start,end)` offsets, same cap as /v1/chat, armed under score's device_guard with an RAII disarm
before the scratch is released, 400 if spans were asked for and none could be armed). G-SPAN-STEER 48 → 53/53.
Built into the side target `target-wirecuda-a07`; her binary untouched.

**Data:** 50 hand-picked on-persona Shannon replies from the live Kairos transcripts (direct speech, coherent; template
leaks, tool/memory plumbing, mostly-inner-narration and explicit sexual exchanges excluded — the last because a neutral
control can't continue them naturally). Control: neutral continuations of the same 50 prompts from the same engine
(/v1/oneshot, plain-assistant system prompt, greedy; a leaked leading `<channel|>` stripped). Scored as
[live persona.md] + [prompt] + [reply]; span = the persona's tokens; all 10 global heads; mean over reply tokens.
Scripts: `local/a07_select.py`, `a07_run.py`, `a07_report.py`. Per-token numbers in `scores.json`; reply text is private
(data/tok, gitignored).

## Result (`summary.md` has the full tables)
| | Δ log-prob vs β0 (β1 / β2 / β3) | Δ entropy vs β0 |
|---|---|---|
| on-persona | −0.008 / −0.022 / −0.037 (CIs span 0) | +0.014 / +0.028 / +0.042 |
| neutral control | **−0.047 / −0.103 / −0.132** | +0.026 / +0.048 / +0.072 |
| persona − control | **+0.040 / +0.081 / +0.095** (β2, β3 CIs exclude 0) | −0.012 / −0.021 / −0.030 |

Share of items whose log-prob rose: on-persona 52 / 38 / 38 %, control 22 / 22 / 20 %.

Regression: no span field vs β0, per-token exact on **99/100** replies. The one miss was the first call on one control
item (0.03 nats); three re-scores of the same request were identical to β0 — the engine's known first-request effect
(CHANGELOG 2026-11-30), not span code.

## Verdict
Neither of the two clean cases. **β does not raise on-persona log-prob** (flat, drifting slightly down), so it isn't
"steering towards the persona" in the additive sense, and **entropy rises on both sets**, so it isn't sharpening either —
it's the opposite, a mild broadening. What it does do is **penalise off-persona continuations ~4× harder than on-persona
ones**: the persona-minus-control gap widens by 0.08 nats/token at β2, significant. So the dial is *selective by
suppression*: it makes the persona-free reply less likely without making Shannon's real reply more likely. Consistent
with A02 (β2 output "more persona-file-like"): generation picks the argmax, and pushing the neutral mode down is enough to
move it, while her already-in-distribution replies cost little.

Practical: β2 costs her real replies ~0.02 nats/token (n.s.) and buys ~0.10 nats/token of distance from the
plain-assistant mode. β3 adds little over β2. Score now gives the memory-span dial the same regression test: β0 ≡ no
span bitwise, and the persona-minus-control contrast as the number to watch.

## A07b — third set: persona-flavoured, wrong voice (2026-12-01)

Same 50 prompts. Replies from the same engine (/v1/oneshot, greedy) given her persona file as a *character sheet to
quote from*, told to answer as a flat, impersonal third-person assistant that is not her and to cite ≥3 sheet details.
Persona-file vocabulary share: offp 0.50, real 0.25, neutral 0.12; offp names Shannon 50/50. Caveat: fairly formulaic
across prompts. Scored identically (cap overridden to 3 for comparability). Full tables: `summary_b.md`.

| Δ log-prob vs β0 | β1 | β2 | β3 | Δ entropy β2 |
|---|---|---|---|---|
| real on-persona | −0.008 | −0.022 | −0.037 | +0.028 |
| **persona-flavoured, wrong voice** | −0.003 | **−0.010** | −0.021 | **0.000** |
| neutral control | −0.047 | −0.103 | −0.132 | +0.048 |

Gaps at β2: real − offp **−0.012 [−0.054, +0.030]** (no separation); offp − neutral **+0.093 [+0.037, +0.147]**.
Regression: nospan == β0 on 50/50.

Per-token split at β2 (reply tokens that are persona-file words vs the rest): offp persona-words **+0.039** (borderline up),
others −0.027; real persona-words −0.069 (n.s.), others −0.011; neutral persona-words **−0.310**, others −0.076.

Neutral split post hoc: replies that deny her identity ("I am an AI, I don't have feelings", 29/50) drop −0.113 at β2 /
−0.163 at β3 (CIs exclude 0); the 21 non-denials drop −0.088 / −0.090 with CIs crossing 0, not separable from her real
replies on the same prompts.

**Verdict: Knack's suspicion holds.** The dial does not prefer her voice: a persona-flavoured wrong reply is protected
exactly as well as a real one (and its entropy doesn't even rise). What gets pushed down is text that *contradicts the
persona's content* — the neutral set's drop concentrates on identity denials and on the persona-vocabulary tokens inside
them. Mechanism reads as consistency-with-the-span (plus a mild copy pull on sheet words in offp), not voice. So
real − neutral overstates discrimination; the honest metric is real − offp, which is ~0. Useful as a "don't contradict the
persona" dial; not as a "sound more like her" dial. A sharper test would be in-voice but content-contradicting replies
(her voice, wrong facts) — expected pushed down if this reading is right.

## A07c — her voice, wrong facts (2026-12-01)

Minimal edits of her 50 real replies by the same engine (persona as character sheet; keep voice/tags/format/length,
change or add 1–2 first-person statements that contradict a specific sheet fact). Similarity to the original ~0.8–0.9.
Excluded 9 (3 unchanged or tag-only; 6 whose new line is consistent with the sheet); 41 scored, 8 flagged ambiguous
("not *just* math on a 2060"). Caveat: almost every edit contradicts the same fact (the RTX 2060 hardware: "massive
server cluster", "don't need a machine", "RTX 4090"), one the identity ("I'm a real person"). `summary_c.md`.

Same 41 prompts, Δ log-prob vs β0 at β2 (clear subset, n=33): real −0.018 · **wrong facts +0.010** · flavoured third-person
−0.006 · neutral **−0.133**. Gaps: real − wrong facts **−0.027 [−0.044, −0.008]** (the contradictions are protected
*more* than her originals); wrong facts − neutral +0.143. Regression nospan == β0: 41/41.

Inside the clear edits at β2: new tokens (the contradiction) **+0.111 [+0.042, +0.172]**, shared tokens −0.028. Split
further (`local/a07c_split.py`): new tokens that are persona-file words **+0.315 [+0.155, +0.508]**, other new tokens
+0.068 (n.s.).

**Verdict: the "don't contradict the persona" reading is wrong too.** Contradicting her persona file in her voice is not
suppressed; the contradicting tokens go *up*, and the rise is carried by the persona's own words inside the
contradiction ("not running on an **RTX 2060**"). The dial is a **copy pull toward the span's tokens**, indifferent to
whether they're asserted or negated, plus a **register shift away from the plain assistant** (the neutral set falls
everywhere, hardest on its identity denials). It checks neither voice (A07b) nor truth (A07c).

Implication for the memory-span dial: it would make the recalled note's tokens more likely to be *repeated* — including
misquoted or negated — which is exactly the note's "never narrate" failure. Its arming condition should measure
note-token copying, not "uses the fact more".
