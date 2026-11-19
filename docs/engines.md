# Which engine, which format (decided 2026-11-19)

Three tools, three jobs. kairos-engine and the shannon-prime repos stay untouched by this repo: we run their existing builds, and anything worth keeping moves into them later as its own change.

| Job | Tool | Format | Why |
|---|---|---|---|
| **Quality yardstick** (perplexity, KL vs base logits, top-k overrides, community prunes) | llama.cpp b11963-cuda (`D:\F\shannon-prime-repos\llama-cpp-b11963-cuda`) | GGUF | Neutral and reproducible; numbers are comparable with anyone else's; loads REAP/drop-map prunes as-is; `--override-kv gemma4.expert_used_count=int:N` works on these GGUFs |
| **Instrument** (routing traces, hidden taps, steering vectors, later masks/bias) | kairos-engine `sp-daemon` (built binary in shannon-prime-kairos, run read-only) | `.sp-model` | Already has `SP_MOE_TRACE_FILE` (per layer/token: expert, gate weight, cache residency), `SP_HIDDEN_DUMP/TAP`, `SP_STEER_VEC`. Fastest way to profile real Q4 weights on beast |
| **Training / gradients** | HF transformers on RunPod | safetensors | Anything that needs backprop |

Research artefacts stay in portable formats (GGUF, safetensors, npz/json). A winner gets transcoded to `.sp-model` with the existing `sp_transcode` path when it graduates to kairos-engine (track K).

## Models

| Name | File | Use |
|---|---|---|
| **stock** (reference) | `D:\Files\Models\Gemma4\stock-qat\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (unsloth QAT) | Baseline for every experiment. Same source as `models\gemma4-26b-a4b.sp-model`, so llama.cpp and the engine measure identical weights. Matches `google/gemma-4-26B-A4B-it` used on RunPod |
| **hauhau** | `D:\Files\Models\Mine\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M\...gguf` and `models\gemma4-26b-a4b-hauhau.sp-model` | The companion's model. Secondary check: "does this edit still work on the model Shannon actually runs?" |

## Beast constraints that shape runs
- RTX 2060 12 GB, PCIe 3.0 x8 (6.16 GB/s pinned), 32 GB RAM.
- Don't run experiments while Kairos/Shannon is serving (GPU) or while a big compile is running (RAM): `local/e01_queue.ps1` waits for both.
- Windows TdrDelay = 10 and engine expert cache ≤ 5.5 GB (two hard freezes at 6 GB in Sept).
