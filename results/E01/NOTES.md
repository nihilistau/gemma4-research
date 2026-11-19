# E01 — 26B A4B on beast (started 2026-11-19)

## Speed (llama-bench, b11963-cuda, HauhauCS Q4_K_M 15.63 GiB, -ngl 99, 2 reps)

| experts on CPU | pp512 tok/s | tg128 tok/s |
|---|---:|---:|
| `-ncmoe 14` | **373.1 ± 26.8** | **37.84 ± 0.68** |
| `-ncmoe 30` (all) | 205.5 ± 12.2 | 19.85 ± 2.17 |

Consistent with kairos-engine's 2026-10-19 reference (`-ncmoe 14`: 34.4 tok/s decode, ~340 prefill on a 4.2k prompt; kairos-engine 35.5 / 5.95 s). Speed on this card is already well mapped by the kairos-engine work, so E01's real job is the **quality harness**.

## Quality harness (queued: `local/e01_queue.ps1`)
- `local/e01_quality.ps1`: baseline logits at top-8 on `data/eval/wiki_head64k.txt` (4 × 1024 tokens), then KL divergence + perplexity at top-k 4, 6, 10 via `--override-kv gemma4.expert_used_count=int:N`.
- Runs on hauhau, then on the stock QAT GGUF once its download lands, then X01-local traces.
- First attempt was paused: a WW11 build (12 g++ jobs, ~12 GB) left 2.3 GB free RAM and the run was paging. The queue waits for no compiler jobs and ≥16 GB available.

## Decisions
- See `docs/engines.md`: llama.cpp = yardstick, kairos-engine = instrument (read-only), HF/RunPod = training.
- Stock QAT GGUF (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, UD-Q4_K_XL) downloading to `D:\Files\Models\Gemma4\stock-qat` (~3.5 MB/s line, ~70 min).
