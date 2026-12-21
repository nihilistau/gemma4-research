# gemma4-research

Model-surgery research program on **Gemma 4 26B A4B** (MoE: 30 layers, 128 routed experts + 1 shared, top-8, hybrid local/global attention).

## What we've found so far

- **About 12% of the experts can go at little cost.** Removing 15 of the 128 routed experts in every layer, chosen by
  how rarely our own workloads use them, keeps the same top token 96.5% of the time on chats from
  [Kairos](https://github.com/nihilistau/Kairos) and 97.8% on pages from
  [Primer](https://github.com/nihilistau/Primer) (KL 0.0145 and 0.0048). The model file for
  [kairos-engine](https://github.com/nihilistau/kairos-engine) drops from 13.56 to 12.15 GB.
  [Notes](results/X02/COMPANION_BUILD.md)
- **Recall lives in the global attention heads, with plenty of redundancy.** With all 10 global KV heads off, the model
  finds 0 of 24 needles, even ones close enough for the local layers to see. With any single one off, it still finds
  all 24. [Notes](results/A06/NOTES.md)
- **Retraining the router doesn't repair heavy pruning (negative result).** With about 30% of the experts masked,
  router-only training either diverged or moved KL by under 2%, and a rank-64 LoRA on the shared MLP didn't bring it
  back either. [Notes](results/R03/NOTES.md)

These are small runs on our own evaluation sets. Every result, dead ends included, is in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Tracks

Four tracks, each run as small, cheap experiments before anything expensive:

| Track | Question |
|---|---|
| **Experts** | What happens when we prune, mask, merge, add or retrain experts? |
| **Routing** | How much can router-only edits (bias, top-k, router tuning) move behaviour? |
| **Attention** | Which heads carry recall / instruction-following, and can we steer, tune or sparsify the global layers? |
| **Engram** | Can a retrofitted conditional-memory (hashed n-gram) table add useful capacity to a frozen Gemma? |

## Status and results

- **Browsable dashboard (GitHub Pages):** https://nihilistau.github.io/gemma4-research/ (experiments, results, research-sweep feed, log)
- **Readable summary:** [EXPERIMENTS.md](EXPERIMENTS.md) (results, suggested experiments by track, feed queue)
- Both are built from the dashboard snapshot in `docs/data/*.json`; refresh with `python scripts/build_experiments_md.py`.

## Where things live

- **Live dashboard (source of truth for status, ratings, notes, ideas):** see `CONTINUITY.md` for the link.
- `CONTINUITY.md` — handoff file for humans and agents. Read first.
- `docs/hardware.md` — what runs on beast (RTX 2060 12 GB / 32 GB RAM) vs RunPod.
- `scripts/` — model inspection and expert-profiling tools.
- `local/` — llama.cpp recipes for running 26B A4B on beast with experts offloaded to CPU.
- `runpod/` — pod bootstrap + per-experiment run notes.
- `results/` — one folder per experiment id (e.g. `results/X01/`), raw outputs + `NOTES.md`.
- `research/journal/` — dated digests written by the every-second-day research sweep.
- `research/state.snapshot.json` — snapshot of the dashboard database, refreshed by the sweep.

## Conventions

- Experiment ids: `E` foundations, `X` experts, `R` routing, `A` attention, `G` engram, `K` kairos-engine integration.
- Every run writes to `results/<id>/` and gets a log line on the dashboard.
- Agents build everything; keep continuity in markdown so anyone (human or agent) can pick it up.

## Related projects

- [Kairos](https://github.com/nihilistau/Kairos): a local-first AI companion with durable, auditable memory. Its chats
  are the "companion" set in the results.
- [Primer](https://github.com/nihilistau/Primer): an offline illustrated primer, where any idea you click branches into
  new pages. Its pages are the "primer" set.
- [kairos-engine](https://github.com/nihilistau/kairos-engine): the CUDA inference engine that runs Gemma 4 on one 12 GB
  card, used for much of the scoring here.
