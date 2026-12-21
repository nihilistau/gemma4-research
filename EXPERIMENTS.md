# Gemma 4 26B A4B Surgery Lab — experiments

Snapshot 2026-12-22 of the lab dashboard (last research sweep 2026-12-21). Browsable version: https://nihilistau.github.io/gemma4-research/ · run notes under `results/`.

## Next up

Run the free fixed-route vs routing-residual split on comp-u15 (X22) with expert placement pinned between reference and edited runs (K05). If expert-side damage dominates, try bias-slot healing (X20), then one shared LoRA per layer (X19) before any per-expert adapter run.

64 experiments: 10 done, 53 ideas, 1 parked · 51 feed items awaiting review.

## Results

### A09 — Span steering, measured: engine /v1/score with persona span (done, interesting, contrastive)

Done 12-01 (repo files: results/A07, NOTES + summary/_b/_c; the card is A09 because A07 was already taken). Regression: beta 0 == no span on 190/191. A07: real replies -0.022 at beta 2 (n.s.), neutral control -0.103, entropy up on both. Default cap lowered 3->2 (kairos 55ed8d8, local). A07b: persona-flavoured replies in the wrong voice are protected as well as real ones (gap -0.012, n.s.). A07c: her voice with the wrong facts (minimal edits, mostly contradicting the RTX 2060 fact) is protected MORE than her originals (gap -0.027, CI excludes 0). The contradicting tokens rise +0.111, carried by the persona-file words inside them (+0.315). Verdict: a copy pull toward the span's tokens, indifferent to whether they're asserted or negated, plus a register shift away from the plain assistant. It checks neither voice nor truth. Memory dial: expect more note-copying (the 'never narrate' failure); measure that before arming.

### X10 — Traffic-tiered experts: sub-1-bit cold experts, Q4 hot experts (parked, dead-end)

PARKED for beast (X10a, 11-30, results/X10a/NOTES.md). The 2060 is 12 GB with a 5.5-6 GB expert cache. kairos-engine's own decode benches: hit rate 0.95 at 6 GB, the whole miss term ~0.9 ms of ~34 ms/token, router sync (18 ms) dominates. Static hot-expert pinning loses to LRU even with hindsight. So tiering saves at most ~3% decode, against E03's quality cost (2-bit experts: companion KL 0.15-0.21 vs 0.036). Revisit only for a smaller VRAM budget.

### X02 — Runtime expert masking sweep (done, promising)

X02 (11-23): rare88 free (KL ~0.003); random88 10-15x worse; code59 hurts only code (KL 0.118). X02b: the 384 global traffic cutoff (10%) costs KL 0.018-0.043 vs random 0.12-0.16; AMD reap50 as a mask is far worse (KL ~0.8). X02c/d workload builds: companion/primer KL 442 = 0.037/0.020, 826 = 0.097/0.087, 1210 = 0.196/0.201. Unhealed knee ~12-15% (R03 healing failed). COMPANION BUILD (11-29, results/X02/COMPANION_BUILD.md): comp-u15 = 15 experts removed in every layer (450), ranked by companion/primer/generic traffic only. Companion KL 0.0145, primer 0.0048 (top-1 96.5% / 97.8%), 2.5-4x better than g384-code59 at the same size. Physically pruned: gemma4-26b-a4b-hauhau-comp-u15.sp-model, 12.15 GB vs 13.56 (113 experts/layer, local/prune_gguf.py + sp_transcode). Pruned file vs mask: 97.5% top-1 agreement, NLL within noise. Not the transcoder or mask logic; the engine's NE=113 path is the suspect.

### R03 — Router-only healing of expert masks (done, dead-end)

Negative result, 2026-11-29 (results/R03/NOTES.md). Router-only: lr 1e-3 diverged (companion KL 0.208 -> 0.622); 1e-4 / 2e-5 flat (<2%). R03b, LoRA r64 on the shared MLP (28.4M params, 2e-4) + routers at 2e-5: at step 100 KL vs teacher was flat or worse (companion 0.208 -> 0.212, primer 0.218 -> 0.215, code 0.189 -> 0.217, generic 0.330 -> 0.369) while dNLL improved, so the adapter learned the calib text, not the teacher. Stopped at step 140. With ~30% of experts masked, healing would need adapters on the surviving experts, many more tokens, or merging instead of dropping. Total RunPod spend ~$2.45.

### A02 — PASTA steering on persona spans (done, interesting)

Done 11-29 (results/A02/NOTES.md). Real persona.md (1,669 tok) on 6 long companion chats. Hiding the persona entirely costs only 0.08 nats early and 0.03 past 8k, so the character rides on the chat history and there was no measurable drift to fix. Steering (+beta on persona keys in global heads) doesn't make the real replies more likely. Generations: beta 1-2 on all 10 global heads stays coherent and pushes output toward the persona file's conventions (tool syntax, state tags, more decisive). beta 4 collapses: channel-token leaks, loops, copying persona boilerplate. Verdict: a dial, not a fix. Engine version is cheap (K01 attention bias, globals only).

### A06 — Start A01 with the 10 global KV heads only (done, promising)

Done 11-29 (results/A06/NOTES.md). Needles 0.8k-24k: every single global head 24/24; whole L29 off 20/24 (fails even at 0.8k); L17 off 22/24; ALL 10 globals off 0/24 even inside the local window, so retrieval/copying lives in the globals. Local-head controls do nothing. Companion NLL past 4k vs base 1.865: L17h0 +0.19, L29h0 +0.16, others +0.03-0.12; L29 off +0.57; all globals off +1.76. L17h0 grows with distance (long-range); L29h0 is flat across distance (output/copy head). Heavy redundancy, no single point of failure.

### E03 — Extreme-low-bit GGUF baseline on the experts (done)

Mean KL vs bf16, companion (same top-1): Q4_K_M 16.80 GB 0.036 (92.7%) - exp-Q2_K 10.94 GB 0.145 (84.8%) - exp-IQ2_XXS 9.87 GB 0.210 (81.9%) - exp-IQ1_M 9.28 GB 0.321 (77.6%). Same ordering on primer/code/generic; primer most robust, code worst. Uniform low-bit experts cost 4-9x Q4's KL; IQ1_M poor value. None fit 6 GB, so partial offload remains. Caveat: stock Q4_K_M quietly puts ffn_down_exps at Q8_0 (704 cols), variants used IQ4_NL. IQ1_S skipped. results/E03/NOTES.md

### E01 — 26B A4B on beast: speed + quality harness (done)

Speed: hauhau Q4_K_M -ncmoe 14 = 373 pp / 37.8 tg; stock QAT UD-Q4_K_XL = 448 pp / 41.6 tg. First quality pass on raw wikitext was too noisy (PPL ~1000), superseded by E01b on the E02 eval sets (special-token-aware llama-perplexity, 16k tok/set): stock k=8 PPL companion 10.8, primer 4.1, code 30.6. k=6 is cheap on chat (KLD 0.04-0.06) but not on code (0.22); k=4 hurts everywhere; k=10 changes little; HauhauCS tracks stock. results/E01/NOTES.md, results/E01b/summary.md

### E02 — Build calibration and eval sets (done, promising)

Done 2026-11-22. Calib/eval tokens: companion 363k/75k, primer 242k/55k, code 265k/59k, generic 242k/59k. 80/20 by group, no leakage; companion eval has 3 convs >8k. Rendered with the stock GGUF's Gemma 4 template, and every model turn opens with the closed thought channel, as it was generated. Without that, self-sampled text scored 1.9-2.6 nats/tok; with it 0.02-0.54. Engine scoring via sp-daemon /v1/score + local/score_engine.py (model turns only, ~42 tok/s, deterministic, matches llama.cpp). Companion data gitignored. results/E02/NOTES.md.

### X01 — Expert activation profiling (done, promising)

Full pass 2026-11-23 (results/X01-calib/NOTES.md): ~1.11M prefill tokens over the four E02 calib sets, exact token ids, stock sp-model. Rarely used on ALL sets: 88/3840 (first pass's 373 was sampling noise), heaviest in L0-3 (8/5/5/7). Code owns its experts: 59 of the top 60 specialists are code-only (~99.7% share), so traffic-based pruning removes code first (matches E01b). Specialisation rises with depth, L1 0.47 -> L23 0.63 (uniform 0.25); the first pass's L10-11 peak doesn't hold. Companion routes narrowest (entropy 0.80, 34.6 near-idle/layer). First pass kept in results/X01-local.

### E00 — Read the real architecture from config (done, interesting)

Ran on beast 2026-11-19 (config only). hidden 2816; 128 experts top-8; routed expert = 3x2816x704 = 5.95M params (22.8B, 86% of checkpoint); shared MLP intermediate 2112; routers layers.N.router.proj = 10.8M params total. Attention: 16 q heads; local 8 KV x 256, window 1024; global layers 5/11/17/23/29 with 2 KV x 512, p-RoPE 25% rotary. Correction: the 16/4 KV figures from chat were the 31B config. Details: results/E00/NOTES.md

## Suggested experiments (ideas, by track)

### E — Evaluation & baselines

| id | experiment | suggestion |
|---|---|---|
| E04 | PI64K: imatrix mixed-precision 26B A4B GGUF at 3.59 bpw; IQ2_S can't quantize 704-wide down_exps | Any 256-block type (IQ1_S/M, IQ2_*) silently falls back on ffn_down_exps, so the real config is low-bit gate_up plus IQ4_NL down unless you pad the 704 rows. Check the fallback count in the quantize log before scoring.… |
| E05 | FEED: calibrate starved experts with tokens built from router-weight differences | E03/E04: rare experts got near-empty imatrix stats. Build FEED tokens from each layer's 128x2816 router, append them to the imatrix input for starved experts only (tau ~64 tokens), re-quantize IQ2_XXS experts and compar… |
| E06 | Gemma-4-MINI 3.18 bpw GGUF: requested IQ2_XXS experts fell back; MoE cache negative on 4 GB | After quantizing, dump per-tensor types (gguf-dump) and check expert tensors got the requested IQ type before comparing KL. |
| E07 | ESE Mobile GGUF of 26B A4B: width-704-native IQ3_KS_R16 down_exps, 7.49 GiB | Cheapest test of whether a block-32 3-bit down_exps beats the pad-to-768 route: run it through the E01 harness against PI64K and D36 at matched size. '-ser 4,0.15' is a reference point for R04. |

### X — Experts: profiling, masking, pruning

| id | experiment | suggestion |
|---|---|---|
| X03 | Workload-targeted prune vs community prunes | Baseline community prunes locally with llama.cpp (E01 harness) |
| X04 | ESFT: tune only the experts a task uses | Pick the top experts per layer covering ~80% of the task's routing mass |
| X05 | Add a gated expert pool | Implement side pool + gate in a forward hook (gate init ~0) |
| X06 | Understanding MoE Decisions Beyond Gradients (predicting expert-swap effects with rerouting) | X02 and the prune-preview idea: don't rank mask/prune candidates by gradient attribution alone. Rank with routing-aware importance (or this predictor), then verify the top candidates with the E01 KL harness, since downs… |
| X07 | Free prune preview from X01 traces in the E01 harness | Ties X01 -> E01 -> X03; tells you how much of X03's gain is mask choice vs operator choice for ~$0. |
| X08 | GEAR²: pruned experts live on through gated reuse of activated experts | Add as a third replacement operator in X03 alongside drop+renorm and mean-output; cheap to implement as a forward hook once X01 masks exist. |
| X09 | LittleBit sub-1-bit on Gemma 4 E2B: find the quality cliff | Clone the LittleBit repo (noncommercial licence: research use only) and confirm the Gemma 4 decoder class is handled, incl. per-layer embeddings |
| X11 | RankServe: keep experts on GPU by savings per byte, not popularity | X10/K01: score each expert as (tokens routed) x (CPU-path cost minus GPU cost) / bytes, from the X01 traces, and compare that placement with traffic-only at the same VRAM budget. |
| X12 | FN-Prune: score experts by how much the next RMSNorm output moves when you subtract them | X02: accumulate FN score in the same SP_MOE_TRACE pass (residual entering the next pre-norm plus each selected expert's weighted output), then compare traffic vs FN masks at identical per-layer counts at 88/192/384 on a… |
| X13 | Tier X10 by per-layer KL sensitivity, not pooled traffic | For each of the 30 layers, requantise that layer's X01-cold experts to IQ1_M and score model-turn KL via /v1/score on all four E02 sets (30 runs). Use per-layer, per-set KL to set each layer's hot share, with a code flo… |
| X14 | What We Keep of What We Forget: replacement operators in training-free expert pruning | Before X03: check whether Gemma 4's router renormalises top-k weights (it does, per X01) and set REAP's renorm to match; add GSM8K-style and code probes to the harness. |
| X15 | LEGO: expert expansion for continual learning (ICML 2026) | Read before designing X05. |
| X16 | Community REAP prunes of 26B A4B (21B, 19B) | Run both through the E01 llama.cpp harness on beast. |
| X17 | One-swap audit of the X02 masks: does independent ranking leave gains on the table? | Take a 20k-token slice of each E02 eval set. Per layer, swap the highest-ranked masked expert with the lowest-ranked kept expert and rescore via /v1/score. If several swaps drop KL by over 10%, grow masks greedily on me… |
| X18 | AdaWhiten: pick whitened vs plain SVD factors per expert projection by estimated KL | For fold-not-drop and merging ideas: if cold experts go low-rank instead of being dropped, score the per-projection choice with whole-stack KL through /v1/score; lower local reconstruction error doesn't mean lower KL. |
| X19 | ShLoRA: one LoRA shared per expert group beats per-expert LoRA on a top-8/128 MoE | For paid healing of comp-u15: start with one shared expert-LoRA per layer (or per 8-16 experts by traffic), rank 32, on companion calib. Next rung up from the bias-slot idea (X20) if expert-side damage dominates. |
| X20 | Idea: heal comp-u15 with 450 trained bias slots, scored by the route-decompose split | Run X22 first. If fixed-route KL dominates, fit biases on comp-u15 and then on comp-u20, and compare companion KL with the untrained-mean and drop baselines. |
| X21 | What to Measure When Allocating Precision in MoE: fixed-route distortion, not routed distortion | For X13 and the X17 audit: score single experts with routing frozen to the stock top-8 path; only the final allocation needs free-routing KL. |
| X22 | Split comp-u15/u20 damage into fixed-route vs routing-residual KL | Free, one extra scoring pass on the companion and primer sets. If fixed-route KL dominates, router healing was the wrong lever and expert-side healing is next (X20, then X19); if the residual is large, a fold or re-weig… |

### R — Routing

| id | experiment | suggestion |
|---|---|---|
| R01 | Top-k sweep (global and per layer) | Find the expert_used_count key in the GGUF metadata |
| R02 | Per-expert bias steering | Start from X01 specialist lists |
| R04 | Gate-mass k: drop to k=6 only when the top-6 already carry the routing mass | From the X01 calib traces, compute per-token renormalised mass of ranks 7-8; run 'k=6 if mass(7,8) < t else 8' for t in {0.05, 0.1, 0.15} per set and plot KLD against mean experts/token. If code tokens naturally keep k=… |
| R05 | RouteVerify: routing interventions move judgments, but rarely by the source's meaning | R02 / X02 pitfall: include a norm-matched random bias/mask control and an opposite-direction control, or a 'specialist' effect may just be routing disruption. |
| R06 | What MoE Routing Controls: causal interventions on expert trajectories | R02: steer a path (most common top-1 expert per layer over exemplar tokens, middle ~third of the 30 layers) rather than single experts; compare against a random-path control. |
| R07 | Stable Routing for MoE in class-incremental learning | Read alongside LEGO before X05. |
| R08 | Watch Your Norms: test-time expert reduction in multilingual MoEs (incl. Gemma 4 26B A4B) | R04/R01: keep the stock renormalisation over surviving experts; don't divide by the full top-8 mass. When pricing speedups, count the shared MLP. |

### A — Attention

| id | experiment | suggestion |
|---|---|---|
| A01 | Head ablation map | Build small needle-in-a-haystack and system-prompt-adherence probes |
| A03 | Attention-only vs MLP-only LoRA | LoRA on q/k/v/o only |
| A04 | Global-layer long-context tuning | Diagnose first: positional (lost in the middle) vs interference failures |
| A05 | Sparse global attention (DSA-style indexer) | Indexer warm-up: KL to dense attention distribution, backbone frozen |
| A07 | Limits of Top-K selection: ranking positions by exact single-deletion effect isn't the best set | A05: when distilling an indexer for the 5 global layers, evaluate selection jointly (block-level KL of the renormalised output), not by per-token importance labels. The same issue applies to X02 rankings; see X17. |
| A08 | Lost in a Few Heads: diagnosing and repairing block selection in sparse attention | A05: design the indexer with a per-head dense fallback; Gemma's globals have only 10 KV heads total, so keeping one or two dense is cheap (A06: L17h0, L29h0). |
| A10 | NoSA: the DSA indexer gets no LM-loss gradient; adding its score to the attention logits fixes that | If A05 runs, compare distill-only against distill plus score-in-logit on the A06 needle set. Design evidence only (trained from scratch, not retrofitted). |

### G — Memory retrofits

| id | experiment | suggestion |
|---|---|---|
| G01 | Engram pipeline on a small model | Check engram-peft supports the Gemma 4 decoder class; patch hooks if not |
| G02 | Engram on 26B A4B | Table in host RAM with sparse optimiser |
| G03 | Memory Grafting fill | Mine frequent n-grams from domain data |
| G04 | Chorus: one shared n-gram table read differently by each layer | G02 design: instead of separate tables at layer 2 and ~8, use one shared table with per-layer hidden-state gating + projection. That roughly halves host-RAM table memory and the sparse-optimizer state, which matters for… |
| G05 | Memory-Grafted shared table: fill once, read at two layers | G03 variant once G01 plumbing works: compare one grafted shared table + 2 per-layer projections vs one grafted table per layer at matched table size, on the companion eval set. Cheap because the fill is a single forward… |
| G06 | Augmenting pretrained LMs with n-gram embeddings through incremental training | G01: separate param group for the table (~50x LR), log \|\|y\|\|/\|\|h\|\| per injection layer, try layer 0 + ~layer 14, and run generic eval with the gate ON, not just at gate=0. |
| G07 | Memorilla-Gemma4-26B-A4B: 16 soft memory tokens for a frozen 4-bit 26B | A cheap memory baseline that leaves the decoder untouched, to set beside G02's cost. Copy the author's wrong-documents control on companion recall from E02, and check that 16 prefix tokens survive kairos-engine's prompt… |
| G08 | engram-peft: unofficial Engram retrofit with a PEFT-style API | Install and try it on a 2-layer Gemma 4 config (G01). |
| G09 | Memory Grafting: offline conditional memory | Basis for G03. |
| G10 | Improving Sparse Memory Finetuning (retrofit pipeline) | Possible alternative to Engram for a companion that keeps learning. |
| G11 | Bigger Model or Bigger Table? Chorus n-gram tables replace at most 0.31 backbone params each | G04/G06: lower expectations for an n-gram table on a 26B backbone. Sweep the table LR separately for the G06 retrofit and judge success on E02 companion/primer NLL, not on a fact quiz. |

### K — Engine (kairos-engine)

| id | experiment | suggestion |
|---|---|---|
| K01 | kairos-engine hooks for surgery knobs | Add per-layer expert mask and bias tensors to the MoE kernel path |
| K02 | Storing the Gemma 4 K=V cache once (exact global-KV saving) | K01: check how kairos-engine stores global-layer KV; if it stores K and V separately, add the compact row (5 globals x 2 KV heads x 640 vs 1,024). On 26B the globals are ~93% of KV at 128K (~2.7 GB fp16 -> ~1.7 GB), whi… |
| K03 | Binary low-rank matmul path in kairos-engine | Bit-pack format: rank r, U_b and V_b as uint32 words, three fp16 scale vectors |
| K04 | Bias-matched decoding: a calibration-free fix for low-bit KV caches | K02 / TRANS-KV path: if the 10 global K=V heads go low-bit, add BMD at dequant time in kairos-engine. Rerun the A06 needle set at K2/K4 with and without it before choosing a bit width. |
| K05 | TwinCore: CPU-offloaded experts change greedy trajectories unless the CPU math mirrors the GPU | Pitfall for every KL number on beast: pin expert placement between the stock-k8 reference and each edited run, or re-score the reference under the same placement, before reading small deltas such as rare88's KL ~0.003. |

## Feed queue (not yet promoted)

| date | kind | track | item | suggestion |
|---|---|---|---|---|
| 2026-12-21 | idea | X | [Idea: stress-test comp-u15's pruned experts with router-synthesised tokens](https://arxiv.org/abs/2612.29854) | For each layer, build RMSNorm(w_i - w_j) probes for the 15 removed experts, run the layer's MoE block with and without them, and rank the removed experts by damage. If a few domin… |
| 2026-12-19 | paper | R | [How Flexible Is MoE Routing? Per-layer 'safe' route swaps don't compose across layers](https://arxiv.org/abs/2612.28906) | R04 and X17 both make per-layer decisions stacked across 30 layers. Accept any per-layer k drop or swap only after a whole-stack KL check through /v1/score with every layer's chan… |
| 2026-12-17 | paper | X | [QUILT: static-bias replacements for pruned MoE experts (direct-bias baseline is the useful part)](https://arxiv.org/abs/2612.24643) | For comp-u15: keep 128 router slots and map the 15 removed slots per layer to trained bias vectors (~1.3M params) instead of renormalising over 113. Heals the expert side (R03 hea… |
| 2026-12-17 | paper | A | [LEASE: certified reuse of sparse-attention routes during decoding](https://arxiv.org/abs/2612.21489) | For A05: if a chunk-level indexer goes on the 5 global layers, use LEASE's bound for decode-time reuse instead of fixed-interval refresh. |
| 2026-12-17 | paper | G | [Fast Weight External Memory (MIT): an MLP memory retrofitted onto a frozen pretrained LM](https://arxiv.org/abs/2612.27029) | For G01: a second small-model memory-retrofit pipeline beside engram-peft, closer fit for a companion that has to remember a session. Check backbone requirements before planning a… |
| 2026-12-15 | paper | R | [When Fewer Experts Generate More Tokens: routing gain and stopping, with a Gemma-4-26B-A4B arm](https://arxiv.org/abs/2612.20396) | Before R01/R04 spend on renormalisation tricks: any gain correction must act after the routed-branch norm, and the k=4 cost is mostly length and stopping, which /v1/score KL won't… |
| 2026-12-15 | paper | K | [LuckySpec: cap the expert union during speculative verification](https://arxiv.org/abs/2612.19204) | For kairos-engine if speculative decoding goes in: log the per-window expert union on the 2060 with the 5.5-6 GB cache and test a 'reuse window experts first' rule. |
| 2026-12-15 | paper | R | [CASE: skip activated experts by estimated output contribution, not gate score](https://arxiv.org/abs/2612.18209) | R04: run gate-mass and contribution rules side by side on companion KL at the same mean k, computed post-hoc from X01 traces. If contribution wins offline, gate-mass isn't worth w… |
| 2026-12-13 | idea | X | [Idea: rank each layer's prune from the already-pruned stream, not the stock model](https://arxiv.org/abs/2612.14972) | Build comp-u20-seq (same per-layer quota, traces from the masked-so-far model, layer 0 -> 29) and score against comp-u20 and the depth-tapered mask. |
| 2026-12-13 | model | K | [DFlash2 draft for 26B A4B in upstream llama.cpp: 1.60x, but MTP still faster (1.65x); roleplay only 1.25x](https://huggingface.co/oneiron-dev/gemma-4-26B-A4B-it-DFlash2-GGUF) | K01: the 18 ms router sync is amortised by a verify batch, but a 4-7 token verify touches the union of experts. Measure expert-cache misses per verify step before porting. Expect… |
| 2026-12-13 | paper | X | [CoPE: prune each layer against a target corrected for error propagated from already-pruned layers](https://arxiv.org/abs/2612.14972) | Transfer to comp-u20: re-collect traffic layer by layer with layers <l masked, re-rank layer l, compare companion KL at the same 600 experts. |
| 2026-12-11 | paper | A | [TRANS-KV: streaming KV quantizer measured on Gemma-4 26B A4B's global K=V cache](https://arxiv.org/abs/2612.16389) | K02/A06: compress the 10 global KV heads rather than evict. After K02, test rotated low-bit global KV in kairos-engine and rerun the A06 needle set. |
| 2026-12-11 | paper | K | [How predictable is expert routing? Next-layer router lens catches ~83% of experts](https://arxiv.org/abs/2612.13265) | Measure the router-lens hit rate on 26B A4B offline from X01 traces; near 83% would make one-layer-ahead prefetch worthwhile. |
| 2026-12-11 | paper | X | [LORE: train experts to be dispensable before pruning (routing-cost aux loss)](https://arxiv.org/abs/2612.15200) | Test adapt-then-prune: a short companion run with LORE's cost loss on router + expert LoRA, then prune at u20/u30 and compare with comp-u15 and R03b. |
| 2026-12-11 | idea | R | [Idea: cheap adapt-before-prune on the companion set, before trying u30+](https://arxiv.org/abs/2612.15200) | ~200 steps of companion SFT with a routing-cost penalty on X01 low-traffic experts plus LoRA r16 on routed experts; then apply g1152 and compare companion KL with 0.21. About $3. |
| 2026-12-09 | paper | X | [Do MoE transformers repair routing errors? (no; late misroutes hurt most)](https://arxiv.org/abs/2612.12529) | Before comp-u20, score a depth-tapered variant (more removed in L0-9, fewer in L20-29) against uniform on companion KL. |
| 2026-12-09 | paper | G | [N-gram PLE: per-layer n-gram embeddings read through channel-wise gates (NVIDIA)](https://arxiv.org/abs/2612.13575) | G-track design: plan for reads at several layers with per-channel gates rather than one or two scalar-gated sites. Design evidence only. |
| 2026-12-09 | idea | X | [Idea: depth-tapered prune at matched size (spare L20-29)](https://arxiv.org/abs/2612.12529) | Remove 600 experts with a linear taper (25/20/15 per layer by thirds) plus a reverse-taper control, companion-ranked; compare with uniform u20. |
| 2026-12-09 | model | E | [Broom-Core: Gemma 4 26B A4B with 1.58-bit ternary experts, 8.63 GiB, CPU engine](https://huggingface.co/BroomAI/Gemma-4-26B-A4B-1.58-Bitnet-CPU) | Only worth a look if its engine can dump logits for the E02 companion set; expect worse than exp-IQ1_M. |
| 2026-12-07 | paper | X | [ZOMoE: zeroth-order MoE fine-tuning with expert replay](https://arxiv.org/abs/2612.03361) | X04 on the 2060 without backprop through 26B: ZO updates on companion-specialist experts with replay. Measure the selection-flip rate first. |
| 2026-12-07 | paper | A | [Projective steering of patching-identified attention heads (relevant to A09)](https://arxiv.org/abs/2611.38708) | Patch real-reply vs in-voice-contradiction pairs (the A07c set), amplify along the consistency direction, re-measure the gaps on /v1/score. |
| 2026-12-07 | paper | R | [KANRoute: learned adaptive expert routing retrofitted on a frozen router (tested on Gemma 4 26B A4B)](https://arxiv.org/abs/2612.06719) | Run native relative-to-top skipping at ~7.0 and ~6.5 experts/token and compare against gate-mass k=6 on companion KL. |
| 2026-12-07 | idea | R | [Idea: draw the dynamic-k curve offline from X01 gate traces before spending GPU](https://arxiv.org/abs/2612.06719) | Compute experts/token vs threshold for relative-to-top, cumulative mass and fixed k; run only the thresholds landing at 7.0/6.5/6.0 through KL. |
| 2026-12-05 | paper | K | [RIVET: router-informed self-speculative decoding with fewer experts](https://arxiv.org/abs/2612.01990) | Draft with the comp-u15 mask (or gate-mass k) and verify with stock k=8; start with fixed top-4, gamma=4, and measure acceptance on companion. |
| 2026-12-05 | model | X | [Nitral-AI Gemma-4-22B-A4.20B: REAP 128->104 experts per layer with top-k raised to 10](https://huggingface.co/Nitral-AI/Gemma-4-22B-A4.20B) | On comp-u15/u20, score companion/primer KL at k=8, 9, 10 via /v1/score before trying merges. |
| 2026-12-05 | idea | G | [Don't prune the 15 cold experts in comp-u15: repurpose them as conditional memory slots](https://arxiv.org/abs/2612.04520) | Keep NE=128, re-initialise a few dropped experts in mid layers, train only those plus their router rows on persona/memory facts; compare with masked comp-u15. |
| 2026-12-05 | paper | X | [Remove, Compensate, Fold or Factorize? Benchmarking 28 FFN neuron-pruning methods](https://arxiv.org/abs/2612.05711) | For fold-not-drop: add a per-layer ridge LS refit and compare drop / fold / fold+refit / drop+refit at comp-u20, with a knowledge probe. |
| 2026-12-05 | paper | X | [Compiling programs into calibration-cold MoE experts](https://arxiv.org/abs/2612.04520) | When comparing community prunes or finetunes against comp-u15, diff cold-expert weights against stock first. |
| 2026-12-05 | paper | A | [AttnEx: size each layer's sparse-attention indexer by attention coverage](https://arxiv.org/abs/2612.01233) | Before any indexer, log attention coverage at k=256/1024/4096 for each of the 10 global KV heads on long companion contexts. |
| 2026-12-03 | model | X | [Gemma 4 26B A4B 'Laptop E64': 128->64 experts per layer by REAP + TIES merging](https://huggingface.co/shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF) | Lift the merge step only and apply it at comp-u15/u20 sizes; score against the plain mask. Keep NE=128 or fix the NE!=128 path first. |
| 2026-12-03 | paper | G | [MLP Cache: post-hoc lookup table of local predictors for a frozen MLP](https://arxiv.org/abs/2612.02874) | Log the shared MLP's inputs at 2-3 layers on companion calib and measure coverage; park it if under ~15%. |
| 2026-12-03 | paper | X | [Laying Off Experts: domain-conditioned pruning, where PPL and accuracy part ways](https://arxiv.org/abs/2612.01722) | Before going past comp-u15, add a generation-level eval (persona fidelity / Primer answers judged pairwise) and run it on comp-u15 and the 826 build. |
| 2026-12-03 | idea | X | [Fold, don't drop: merge comp-u20's removed experts into their nearest survivor, keep NE=128](https://huggingface.co/shubhamsaboo111/gemma-4-26B-A4B-it-laptop-E64-GGUF) | Pair each removed expert with its highest-cosine survivor, add a TIES delta at 0.2/0.35/0.5, mask the removed slots and score against comp-u20 and comp-u15. |
| 2026-12-03 | paper | A | [HeadMem: the model's retrieval heads as a compact, query-later memory](https://arxiv.org/abs/2611.41395) | Rank the 10 global KV heads on the A06 needle set, keep the top 2-4, store PQ codes for a long companion history, and measure recall. |
| 2026-12-01 | paper | X | [RScale: per-token output correction for skipped/pruned experts (training-free)](https://arxiv.org/abs/2611.36514) | Log R per token with the g1152 mask, then fit a per-layer LDA affine and score it via /v1/score alongside MoRA proxies. |
| 2026-12-01 | paper | X | [KEEP: per-request expert sets from prefill routing beat static pruning past 50%](https://arxiv.org/abs/2611.36547) | From X01 traces, mask decode to each conversation's prefill expert set (e.g. 64 of 128) and compare companion KL with comp-u15 at equal kept counts. |
| 2026-12-01 | idea | X | [Idea: push the companion prune past u15 with training-free output correction](https://arxiv.org/abs/2611.36514) | Build comp-u20/u25/u30 masks and score each with no correction, LDA affine and RScale-style per-token scale. |
| 2026-12-01 | follow-up | K | [X02 follow-up: isolate the engine's NE!=128 path with a pad-back-to-128 test](https://huggingface.co/ManniX-ITA/gemma-4-A4B-98e-v6-coder-it) | Re-insert the 15 removed experts as zero weights with router rows at -inf (NE=128). If it matches the mask bit-exactly, grep kairos-engine for hard-coded 128. |
| 2026-12-01 | follow-up | A | [A09 follow-up: split the span dial by head. Bias L17h0 only vs L29h0 only](https://arxiv.org/abs/2311.02262) | Rerun A07/A07b/A07c with attn_spans on L17h0, L29h0, and the other 8 globals at beta 2; report the gaps for each. Free on beast. |
| 2026-12-01 | model | E | [D36-Hybrid 26B A4B GGUF: zero-pad experts 704->768 so K-quants fit; 11.46 GB](https://huggingface.co/Tyoti/Gemma-4-26B-A4B-D36-Hybrid-GGUF) | Score D36 in the E03 harness; reuse the pad-768 trick for E04 once sp_transcode/kairos-engine accept FFN 768. |
| 2026-11-29 | paper | R | [Beyond Retraining-Free MoE Compression (includes gemma-4-26B-A4B)](https://arxiv.org/abs/2609.06076) | Heal g1152 with LM loss on the E02 calib mix, scope shared MLP + attention + routers, including code calib. |
| 2026-11-29 | paper | X | [MoRA: router-bias learning + affine expert approximation for MoE pruning](https://arxiv.org/abs/2610.00367) | Fit affine proxies for g768/g1152 from X01 traces (needs expert outputs dumped) and score through /v1/score. |
| 2026-11-29 | model | E | [U-LM/gemma-4-26B-A4B-it-looped: training-free looping of layers 13-16 with routing pinned](https://huggingface.co/U-LM/gemma-4-26B-A4B-it-looped) | Reproduce the anchored loop in the engine for one or two mid layers and score on E02; check gelu_tanh in any HF/vLLM healing run. |
| 2026-11-29 | idea | R | [Healing ladder on g1152: free affine proxies vs shared-MLP LoRA vs full FT, at matched cost](https://arxiv.org/abs/2609.06076) | Three rungs on g1152; stop at the first that gets companion KL below g768's 0.097. |
| 2026-11-25 | paper | X | [Lit Up but Not Needed: lesions on Gemma-4-26B-A4B's vision experts](https://arxiv.org/abs/2611.31576) | Before any physical prune, check rare88/comp-u15 overlap with the vision-exclusive set and add a small OCR/TextVQA probe. |
| 2026-11-25 | paper | A | [Position-skipped distillation of sparse-attention indexers](https://arxiv.org/abs/2611.29664) | Keep A05 low priority for one user on the 2060; K02 is the better global-layer win. |
| 2026-11-23 | paper | E | [NariQ: sub-3-bit PTQ calibrated on model-written tokens; 1-bit modules much worse than predicted](https://arxiv.org/abs/2611.26157) | E03 already uses model-turn KL; treat NariQ's 1-bit failure as the PTQ baseline LittleBit's QAT has to beat (X09). |
| 2026-11-23 | paper | E | [IsoMoE: expert placement alone changes greedy outputs in llama.cpp (8th/9th near-ties)](https://arxiv.org/abs/2611.27604) | Measure the placement noise floor (-ncmoe 14 vs 20) on the four E02 sets and pin one placement for every harness row (see K05). |
| 2026-11-23 | paper | X | [DPMA: learned prune/merge/absorb keeps MORE experts in early layers](https://arxiv.org/abs/2611.27759) | Score 'drop the 88' against 'drop the same count from L8-24 only'; if early cuts cost more KL per expert, weight budgets by layer sensitivity. |
| 2026-11-21 | repo | E | [llama.cpp v1.0.0: host-memory MoE expert cache with CPU share and selection trace](https://github.com/ggml-org/llama.cpp/pull/30966) | Add one llama-bench row with -cmoe plus --moe-cache-mib ~3000-4000 next to the -ncmoe 14 baseline; cross-check X01 counts with LLAMA_MOE_CACHE_TRACE. |
| 2026-11-19 | model | X | [ManniX 98-expert drop-map prunes (code-targeted)](https://huggingface.co/ManniX-ITA/gemma-4-A4B-98e-v7-coder-it) | Compare its drop map with X01 specialists. |

## Log

- **2026-12-21** (sweep): Sweep: 5 feed items (FEED router-derived quant calibration for E03/E04, ShLoRA shared expert adapters, AdaWhiten, TwinCore expert-placement pitfall, 1 idea: router-synthesised probes for comp-u15's pruned experts).
- **2026-12-19** (sweep): Sweep: 4 feed items (route swaps don't compose across layers; bias-matched low-bit KV decoding; NoSA indexer pitfall; MINI quant with silent IQ2 expert fallback).
- **2026-12-17** (sweep): Sweep: 5 feed items (QUILT bias-slot recovery, ESE width-704-native GGUF, FWEM memory retrofit, LEASE route reuse, 1 idea: trained bias slots for comp-u15).
- **2026-12-15** (sweep): Sweep: 5 feed items (routing-gain paper with a 26B A4B k=4 arm, CASE expert skipping, fixed-route MoE sensitivity, LuckySpec, 1 idea: fixed-route vs routing-residual split of comp-u15).
- **2026-12-13** (sweep): Sweep: 3 feed items (CoPE propagated-error pruning, DFlash2 vs MTP for 26B A4B, 1 idea: pruned-stream re-rank of comp-u20).
- **2026-12-11** (sweep): Sweep: 4 feed items (LORE adapt-before-prune, routing predictability / next-layer router lens, TRANS-KV on 26B A4B, 1 idea: cheap adapt-before-prune on g1152).
- **2026-12-09** (sweep): Sweep: 5 feed items (Watch Your Norms top-k study, routing-errors study, N-gram PLE, Broom ternary 26B A4B, 1 idea: depth-tapered prune).
- **2026-12-07** (sweep): Sweep: 4 feed items (KANRoute on 26B A4B, projective head steering, ZOMoE, 1 idea: offline dynamic-k curve from X01 traces).
- **2026-12-05** (sweep): Sweep: 6 feed items (RIVET, Nitral 104-expert k=10 prune, FFN-pruning benchmark, cold-expert program compiling, AttnEx, 1 idea: cold experts as memory slots).
- **2026-12-03** (sweep): Sweep: 5 feed items (E64 TIES-merge prune, Laying Off Experts, HeadMem, MLP Cache, 1 idea: fold, don't drop, at comp-u20).
- **2026-12-01** (sweep): Sweep: 6 feed items (RScale, KEEP, D36-Hybrid pad-768 GGUF, follow-ups for the A09 head split and the X02 NE!=128 bug, 1 idea: corrected prune ladder).
- **2026-12-01** (claude, A09): A07c: in-voice contradictions of her persona file are protected MORE than her real replies. The persona words inside them rise +0.32 at beta 2. The span dial is a copy pull plus an anti-assistant register shift, not a consistency check.
- **2026-12-01** (claude, A09): A07b: persona-flavoured replies in the wrong voice are protected as well as her real ones (gap -0.01, n.s.). The dial suppresses text that contradicts the persona, not off-voice text.
- **2026-12-01** (claude, A09): A09 (repo: results/A07): /v1/score takes attn_spans. At beta 2: real replies -0.02 nats/token (n.s.), neutral control -0.10, gap +0.08 (significant), entropy up on both. Selective by suppression, not sharpening.
- **2026-11-30** (claude, X10): X10a: tiering parked on beast. The expert cache already hits ~95% at 6 GB and misses cost ~0.9 ms/token. Decode speed is an engine-pipeline problem, not a weights problem.
- **2026-11-29** (claude, A02): A02 done (~$1): persona steering in the global heads is a working dial (beta 1-2 coherent, beta 4 copies the persona and loops). The persona barely matters past 4k (0.03 nats), so there's no drift to fix.
- **2026-11-29** (claude, A06): A06 done (~$1.3): retrieval lives in the 10 global KV heads (all off: 0/24 needles, even at 0.8k), with L17h0 (long-range) and L29h0 (output) carrying most. Local heads irrelevant.
- **2026-11-29** (claude, E03): E03 done: experts-only Q2_K/IQ2_XXS/IQ1_M vs bf16. Companion KL 0.145/0.210/0.321 at 10.9/9.9/9.3 GB vs Q4_K_M 0.036 at 16.8 GB.
- **2026-11-29** (claude, X02): Companion build: comp-u15 (15 experts removed per layer, companion-ranked) scores KL 0.0145 companion / 0.0048 primer, 2.5-4x better than the 442 global mask. Physically pruned .sp-model: 12.15 GB vs 13.56; 97.5% top-1 vs the mask (engine NE!=128 path suspect).
- **2026-11-29** (claude, R03): R03b stopped at step 140: LoRA r64 on the shared MLP + routers doesn't heal the 1,152 mask either. Pruning past ~12-15% looks unhealable this cheaply.
- **2026-11-29** (claude, R03): R03 negative: router-only healing doesn't recover masked experts (1e-3 diverges; 1e-4/2e-5 move KL <2%). The damage is the missing expert functions, not routing.
- **2026-11-29** (claude, X02): X02d done. Global cutoffs, KL companion/primer/code/generic: 768 = 0.097/0.087/0.072/0.144; 1152 = 0.195/0.201/0.171/0.290. Traffic ranking gives about 2x the cut of random at equal damage.
- **2026-11-29** (claude, X02): X02d workload builds (companion/Primer KL): 442 experts 0.037/0.020, 826 0.097/0.087, 1210 0.196/0.201. Knee for an unhealed mask ~12-15%.
- **2026-11-29** (claude, X02): X02c: companion/Primer workload mask (g384 + code59, 442 experts) stacks cleanly; dropping code experts is free for the chat workloads.
- **2026-11-28** (claude, X02): X02b done: masking the 384 lowest-traffic experts costs KL 0.02-0.04 vs 0.12-0.16 for random. AMD's REAP-50 list as a mask is far worse on our sets (KL ~0.8).
- **2026-11-23** (claude, X02): X02 expert masks: rare88 effectively free (KL ~0.003); random88 10-15x worse; code59 hurts only code (KL 0.118).
- **2026-11-23** (claude, X01): X01 done on full calib (~1.1M tokens): 88 experts rarely used anywhere, code has ~60 near-exclusive experts, specialisation grows with depth.
- **2026-11-22** (claude, E01): E01b: PPL ~1000 was the raw-text format (1240 raw vs 16.4 chat-wrapped). k=6 cheap on chat, not on code; k=4 hurts everywhere.
- **2026-11-22** (claude, E02): E02 done; template gap fixed (closed thought channel). New engine path: sp-daemon /v1/score.
- **2026-11-22** (claude, X10): Added a sub-1-bit compression line from Samsung's LittleBit: E03, X09, X10, K03.
- **2026-11-19** (claude, E00): E00 done on beast: 5.95M params per expert, globals at 5/11/17/23/29, KV heads 8 local / 2 global.
- **2026-11-19** (claude): Program set up: 20 experiments across 4 tracks, repo scaffolded, research sweep scheduled every second day.
