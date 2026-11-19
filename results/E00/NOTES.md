# E00 — architecture from config (run 2026-11-19 on beast)

`python scripts/inspect_model.py --model google/gemma-4-26B-A4B-it` (meta device, config only). Raw output: `arch.json`.

## Text decoder
- hidden_size **2816**, 30 layers, vocab 262,144
- MoE: **128 experts, top_k_experts 8**, moe_intermediate_size **704** → 3 × 2816 × 704 = **5.95M params per routed expert** (estimate of 5–6M confirmed)
- Shared expert / dense MLP: intermediate_size **2112** (≈17.8M per layer, 3× a routed expert)
- Router: `model.language_model.layers.N.router.proj`, Linear 2816 → 128, 30 of them, **10.8M params total**
- Attention: 16 query heads
  - sliding layers: 8 KV heads × head_dim 256, window 1024, RoPE θ 10k
  - full layers (**5, 11, 17, 23, 29**): 2 KV heads × head_dim 512, proportional RoPE θ 1M, partial_rotary_factor 0.25
  - 5 local : 1 global confirmed

## Params by component (26.54B incl. vision)
| component | params | share |
|---|---|---|
| routed experts | 22.84B | 86.0% |
| embeddings | 1.48B | 5.6% |
| attention | 1.11B | 4.2% |
| vision tower | 0.57B | 2.2% |
| shared MLP + routers | 0.55B | 2.1% |

(First run bucketed `router.proj` with the shared MLP; the regex is fixed in the script.)

## Corrections to the chat answers
- The KV-head numbers given in chat (16 local / 4 global) were the **31B's** config. 26B A4B is 8 local / 2 global.

## Implications
- Hooks: `router.proj` is a plain Linear → `profile_experts.py` detection works as written.
- Adding 8 experts per layer = 30 × 8 × 5.95M ≈ 1.43B params.
- Router-only tuning (R03) trains 10.8M params; a per-expert bias vector (R02) is 3,840 numbers.
- Engram injection points: layer 2 (local) and ~8 (local); first global is 5.
