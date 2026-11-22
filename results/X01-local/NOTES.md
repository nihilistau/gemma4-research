# X01-local — expert routing traces via kairos-engine (first pass 2026-11-22)

Stock QAT `.sp-model`, kairos-engine `SP_MOE_TRACE_FILE`, prefill only via `/v1/oneshot`. Corpora: wiki = wikitext head (16,118 tokens), code = kairos-engine/src (49,925 tokens, docs capped at 12k chars). Numbers: `combined.json` (from `combine.py`), raw `wiki.npz` / `code.npz` (counts, gate mass, cache hits per [layer, expert]).

## Getting it to run
`local/x01_engine_trace.py` now builds the daemon env through Kairos's own `tools/jlens_probe.build_env` (her production profile, every memory store redirected to `results/X01-local/probe-var`). Hand-picked `SP_*` knobs left the daemon on the math-core fallback → HTTP 500 on `/v1/oneshot` (needed `SP_DAEMON_BACKEND=cuda`, `SP_DAEMON_KVDECODE=1`, `SP_CUDA_DECODE_INT8=1`, …). The script doesn't stop its daemon when a request fails; kill `sp-daemon` and remove `%TEMP%\sp-daemon.pid` before rerunning.

## First results
- **Gate mass per token per layer = 1.0000** on both corpora: the top-8 gate weights are renormalised (in the engine's forward). That makes a frequency/mass prune preview straightforward.
- **Specialisation (JS divergence wiki vs code, bits) peaks early-middle, not middle:** layers 2–12 at 0.44–0.57, highest at L10 (0.567) and L11 (0.554), falling to 0.22–0.29 in layers 24–29. Routing entropy is high everywhere (0.81–0.92 of max).
- **Cold experts** (<0.1/128 mass share on both corpora): 373 of 3,840 (9.7%), concentrated late: 3–13 per layer in L0–15, 13–22 per layer in L16–29. 724 are under 0.25/128.
- **Experts for 80% of mass:** 33–61 per layer, fewest in late layers.
- 606 strong specialists (>2/128 share in one corpus, >4× the other): 276 wiki-side, 330 code-side.

## Limits
Two corpora only, both well under the ~200k tokens per set E02 calls for, and wiki is wikitext-formatted. Cold lists are a shortlist, not a prune plan (rerouting effects, see feed item sw-20261121-moe-beyond-gradients). The next step is E02 sets, then rerun all of them.
