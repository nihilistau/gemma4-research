# R03 — router-only healing (2026-11-29): negative result

Setup: google/gemma-4-26B-A4B-it-qat-q4_0-unquantized (bf16) on 1x A100 80GB PCIe (RunPod community, $1.19/hr).
Teacher = unmasked model with original routers; student = same weights, expert mask as router logit -inf
(same as the engine's SP_G4_EXPERT_MASK), trainable router proj/scale/per_expert_scale (10.9M params).
Loss = full-vocab KL(teacher || student) on 2048-token windows of all four E02 calib sets. Script: scripts/r03_heal.py.

The HF mask reproduces the engine: traffic-g1152 on companion eval, before training, KL 0.208 / top-1 83.48%
vs the engine's 0.195 / 83.43%.

| run | companion | primer | code | generic |
|---|---|---|---|---|
| lr 1e-3 (full sets), before | 0.208 | 0.218 | 0.189 | 0.330 |
| lr 1e-3, step 100 | 0.622 | 0.686 | 0.550 | 0.710 |
| lr 1e-4 (6-doc subsets), before -> after 61 steps | 0.153 -> 0.150 | 0.349 -> 0.346 | 0.159 -> 0.159 | 0.512 -> 0.511 |
| lr 2e-5 (6-doc subsets), before -> after 61 steps | 0.153 -> 0.153 | 0.349 -> 0.350 | 0.159 -> 0.159 | 0.512 -> 0.510 |

Read: 1e-3 diverges (each Adam step moves router logits ~0.05; training loss climbed 0.46 -> 1.0). Lower rates are
stable but barely move (<2% KL at 1e-4). Re-routing to the surviving experts can't reproduce what the masked
experts computed: the damage at 30% is in the missing expert functions, not in routing choices.
Next options: give the healing capacity (LoRA on the always-on shared MLP, plus routers), or merge masked experts
into survivors instead of dropping them, or accept the ~12-15% unhealed knee from X02.

Logs: results/R03/pod/. Pod stopped (not terminated) with the checkpoint on its volume.
## R03b — LoRA r64 on the shared MLP + routers (2026-11-29, stopped at step 140/549)

LoRA rank 64 on gate/up/down of every layer's always-on shared MLP (28.4M params, lr 2e-4) plus routers at 2e-5,
same KL distillation, traffic-g1152 mask, full eval sets.

| eval | companion | primer | code | generic |
|---|---|---|---|---|
| before (KL) | 0.208 | 0.218 | 0.189 | 0.330 |
| step 100 (KL) | 0.212 | 0.215 | 0.217 | 0.369 |
| step 100 (dNLL vs teacher) | -0.024 (was +0.032) | +0.128 (was +0.140) | -0.054 (was +0.011) | +0.096 (was +0.107) |

Training KL hovered 0.32-0.40 from step 20 on. KL vs the teacher didn't fall (code and generic got worse), while
dNLL improved: the adapter moved the model toward the calib text itself rather than back toward the unmasked model.
Stopped per the step-100 rule; pod stopped. Log: results/R03/pod/r03b_lora64_g1152_stopped.log.

Read: with ~30% of routed experts gone, neither re-routing nor a rank-64 adapter on the shared MLP recovers the
teacher in ~800k tokens. Healing would need adapters on the surviving experts themselves, far more tokens, or merging
instead of dropping. For VRAM, the low-bit tiering line (E03/X10) is the better next bet than deeper pruning.
