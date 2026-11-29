# X10a — does expert tiering buy decode speed on beast? (2026-11-30)

**Answer: no, not on the 12 GB 2060 with a 5.5–6 GB expert cache.** Cuts X10's speed case on this rig; quality-per-byte
work only matters for smaller VRAM budgets or if the cache is squeezed (long context, K02, other models).

## Evidence (kairos-engine's own decode benches, not re-measured here)
- `BENCH-2026-09-28-decode-profile.md` (4,275 live decode tokens, LRU sim reproduces live hit rate exactly):
  LRU hit 0.869 @4 GB, 0.918 @5 GB, **0.949 @6 GB**; Belady OPT 0.980 @6 GB. Decayed-LFU hl=32 (now the engine default,
  `SP_MOE_EVICT_HL`) beats LRU (11.3 vs 12.4 misses/tok).
- **Static hot-expert pinning loses to LRU, even the hindsight-optimal static set** (0.839 vs 0.869 @33%): reuse is temporal,
  not a fixed hot set. So "pin hot experts at Q4" — the core X10 placement idea — is worse than what already runs.
- CHANGELOG 2026-10-19 replays: at 5.5 GB the **whole exposed miss term is ~0.9 ms/token** of ~34 ms (29.4 tok/s @6 GB).
  The 18.4 ms router sync is hit-rate independent and dominates.
- Engine facts: 2.84 MB per expert slot (q4b), 1,765 slots in 5.5 GB, misses run on the CPU (AVX-512 VNNI) from pinned RAM,
  uniform expert stride required.

## So
Even perfect, free tiering removes at most ~0.9 ms/token (~3%). Against E03's quality cost (2-bit experts: companion KL
0.15–0.21 vs Q4 0.036) that's a bad trade. Decode speed on beast is an engine-pipeline problem (router sync, launches,
GPU idle ~16 ms/token), i.e. kairos-engine work, not a weights problem.

## Local sim (`local/x10a_cache_sim.py`, `sim.json`)
Replayed X01 traces: LRU @6 GB ~99% hit. Over-optimistic — X01 traces are document prefill (high locality), and their
resident flags (43–53%) reflect batched prefill, which doesn't touch the cache. Kept only as a record; trust the engine benches.
