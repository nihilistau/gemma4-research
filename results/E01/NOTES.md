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

## Run 2026-11-22 (queue restarted)
The 19 Nov queue never got past `WaitQuiet`: it treated any `llama-server` as busy, and three small CPU-only LFM/embedding servers have been up since 20 Nov. Gate now only counts compilers, sp-daemon, Gemma llama-servers or >4 GB VRAM in use. The hauhau KL base file is deleted after its runs (D: had 5.8 GB free).

Stock QAT speed (`bench_stock.md`, UD-Q4_K_XL 13.26 GiB, `-ncmoe 14`): **448 ± 26 pp512 / 41.6 ± 0.2 tg128**, ~10% faster than hauhau Q4_K_M (smaller file).

Top-k vs the model's own k=8 logits (`wikitext` 4 × 1024 tokens, `-ncmoe 14`):

| model | k | PPL(k)/PPL(8) | mean KLD | 99% KLD | same top-1 |
|---|---:|---:|---:|---:|---:|
| hauhau | 4 | 1.264 | 0.864 | 4.18 | 54.0% |
| hauhau | 6 | 1.212 | 0.444 | 2.67 | 65.2% |
| hauhau | 10 | 0.948 | 0.272 | 2.02 | 72.9% |
| stock | 4 | 1.054 | 0.931 | 4.40 | 53.6% |
| stock | 6 | 0.987 | 0.457 | 2.62 | 65.9% |
| stock | 10 | 0.800 | 0.337 | 2.21 | 70.0% |

**Caveat: the yardstick text is the problem.** Base PPL is 975 (hauhau) / 1173 (stock). `data/eval/wiki_head64k.txt` is raw wikitext-2 (` @-@ `, `= Title =`), which IT checkpoints score as near-noise, so distributions are flat and KLD is inflated. k=10 diverging as much as k=6 from k=8 and *lowering* PPL by 20% on stock says the same thing. Treat these as relative only, and rerun on clean chat-formatted text once E02 exists before reading anything into top-k.
