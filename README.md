# gemma4-research

Model-surgery research program on **Gemma 4 26B A4B** (MoE: 30 layers, 128 routed experts + 1 shared, top-8, hybrid local/global attention).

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
