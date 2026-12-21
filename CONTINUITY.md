# CONTINUITY — gemma4-research

Read this first. It is the handoff file for whoever (human or agent) picks the program up next.

## Links

- **Dashboard (live state):** https://claude.ai/artifact/EE5JsTAHke72iPDacHuhBf
  - artifact slug `6b1a2065-aa76-4bb3-ac66-a9f26446964a`
  - database collections:
    - `experiments/<id>`: id, track (E/X/R/A/G/K), phase (0–3), order, title, summary, why, where (local|runpod|both), gpu, cost, steps[], lookFor[], cmd, deps[], refs, status (idea|queued|running|done|parked), tags[] (promising|interesting|dead-end|blocked), rating 0–5, notes, source, createdAt, updatedAt
    - `feed/<id>`: kind (paper|model|repo|idea|follow-up|news), title, url, summary, suggest, track, date (ISO), state (new|kept|dismissed|promoted), expId, source
    - `log/<id>`: ts (ISO), text, exp, author (you|claude|sweep)
    - `meta/program`: lastSweep, sweepSummary, focus, repo
  - Page source: `dashboard/index.html` (republish from the repo copy if the page needs changing)
- **Repo:** https://github.com/nihilistau/gemma4-research (private)
- **Local working folder:** `D:\Files\Projects\Gemma4-Research` on beast

## Current state (2026-11-19)

- Program created from a chat about retrofitting Engram, editing experts/routing and editing attention on Gemma 4 26B A4B.
- 20 experiments seeded across phases 0–3. Phase 0 queued: **E00** (arch from config), **E01** (llama.cpp on beast), **E02** (calibration sets).
- Scripts: `scripts/inspect_model.py` (E00), `scripts/profile_experts.py` (X01, has `--tiny` CPU pipeline test). Neither has been run yet.
- Research sweep: a scheduled task every second day reads the dashboard and this repo, adds feed items and suggestions, writes `research/journal/YYYY-MM-DD.md`, refreshes `research/state.snapshot.json`.

## Update (2026-11-22)

- E01 and X01-local first pass committed (`a41359c`). See `results/E01/NOTES.md`, `results/X01-local/NOTES.md`.
- **E02 built** (`results/E02/NOTES.md`, `data/calib/manifest.json`): companion 358k/74k, code 265k/59k, generic 242k/59k calib/eval tokens, Gemma-4-template rendered, 80/20 by group. Companion data is gitignored and stays on beast.
- Primer set is still growing: `local/e02_gen_primer.py` generates pages through Primer's prompts on a low-VRAM llama-server (port 8099, experts on CPU), and `local/e02_finish.ps1` rebuilds the set, stops that server and pushes when it's done (log: `results/E02/finish.log`).
- Primer set final (242k/55k). **Sets rebuilt 22:50** with the closed thought channel on every model turn; without it, self-generated text scored 1.9-2.6 nats/token instead of ~0.5 (see E02 NOTES, Template fix).
- **Engine scoring:** sp-daemon `/v1/score` (shannon-prime-kairos `e296d87`) + `local/score_engine.py`: model-turn-only log-probs through her actual forward, ~42 tok/s, deterministic, agrees with llama.cpp.
- **E01b running** (`local/e01b_chain.ps1`, log `results/E01b/chain.log`): patched llama-perplexity (parse_special) builds on C:, then top-k KL on all eval sets x both models; pushes `results/E01b/summary.md` when done.
- Next: engine baseline pass (`score_engine.py --tag stock-k8` over all eval sets) as the reference for prune/routing edits; X01 on `data/calib/*`.
## Update (2026-12-22)

- Since 11-22: X02 b-d (global and workload masks, comp-u15 companion build, physically pruned .sp-model), R03 (router/shared-MLP healing: negative), E03 (experts-only low-bit quants), A02/A06 (persona steering, global-head ablation), X10a (tiering parked on beast), A07/A09 (span steering measured). Each has `results/<id>/NOTES.md`.
- **Dashboard snapshot in the repo:** `docs/data/*.json` (experiments, feed, log, meta) feeds the GitHub Pages site (`docs/index.html`, https://nihilistau.github.io/gemma4-research/) and `EXPERIMENTS.md` (`scripts/build_experiments_md.py`). The live artifact is still the source of truth; re-export the four collections to refresh.
- Next (sweep focus): X22 fixed-route vs routing-residual split on comp-u15 with expert placement pinned (K05), then X20 bias-slot healing, then X19 shared LoRA.

## Assumptions to verify (E00)

- ~5–6M params per routed expert (25.2B / 3,840)
- 5 local : 1 global attention layers, last layer global
- Router is a plain `nn.Linear(d_model, 128)` per layer

## Rules of the road

- Prototype on beast (tiny model / llama.cpp) before renting a GPU.
- Every run writes `results/<id>/` with a `NOTES.md`, and gets a log line + verdict on the dashboard.
- Don't add conventions the owner didn't ask for. Keep continuity in markdown.
