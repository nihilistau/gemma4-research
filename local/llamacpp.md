# Running Gemma 4 26B A4B on beast (llama.cpp)

RTX 2060 12 GB + 32 GB RAM. Keep attention, shared expert and KV cache on the GPU; put routed experts in system RAM.

```powershell
hf download unsloth/gemma-4-26B-A4B-it-GGUF --include "*Q4_K_M*" --local-dir models/gemma4-26b-a4b

# experts on CPU, everything else on GPU
llama-server -m models/gemma4-26b-a4b/<file>.gguf -ngl 99 `
  -ot ".ffn_.*_exps.=CPU" -c 16384 -fa off --port 8080
# newer builds: --n-cpu-moe 30 does the same thing
```

## Local experiment knobs (no training)

| Knob | How | Experiment |
|---|---|---|
| Top-k | `--override-kv gemma4.expert_used_count=int:6` (key name: check GGUF metadata with `gguf-dump`) | R01 top-k sweep |
| Expert pruning | swap in community prunes (`0xSero/gemma-4-21b-a4b-it-REAP`, `ManniX-ITA/gemma-4-A4B-98e-*`) | X03 baseline |
| Router dumps | `llama-eval-callback` / `GGML_SCHED` debug prints tensor names incl. `ffn_moe_topk` | X01-lite |
| KV quant | `-ctk q8_0 -ctv q8_0` | A00 long-context budget |

Record tok/s, VRAM and RAM for each config in `results/E01/NOTES.md`.
