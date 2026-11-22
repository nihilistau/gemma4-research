# E02 — calibration and eval sets

Built 2026-11-22 on beast by `local/e02_build_sets.py` (+ `local/e02_gen_primer.py` for extra Primer text).
Counts are Gemma 4 tokens (HF `google/gemma-4-26B-A4B-it` tokenizer) of the rendered text. Full stats: `data/calib/manifest.json`.

| set | calib tokens | calib docs | eval tokens | eval docs | longest eval doc |
|---|---|---|---|---|---|
| companion | 363,157 | 97 | 75,424 | 16 | 16,121 |
| code | 265,056 | 110 | 58,829 | 26 | 4,127 |
| generic | 241,527 | 364 | 59,400 | 91 | 2,068 |
| primer | 241,992 | 341 | 55,320 | 83 | 1,502 |

## Layout

- `data/calib/<set>/calib.{jsonl,txt}`, `data/eval/<set>/eval.{jsonl,txt}`. jsonl rows keep `id`, `group`, `source`, `messages` (or `text`), `tokens`.
- `.txt` = every row rendered with Gemma 4's own template (`data/gemma4_chat_template.jinja`, read from the stock QAT GGUF), with every model turn opened as `<|turn>model\n<|channel>thought\n<channel|>`: the closed thought channel that llama-server (thinking off) and the engine (ADR-013) put in the generation prompt. Generic is raw `<bos>` + text.
- `data/eval/generic/eval.chat.txt`: the same generic docs wrapped as a model turn. Scoring it against `eval.txt` separates "instruct model on raw text" from real quality loss, i.e. the E01 PPL≈1000 question.
- Split is 80/20 by group (a transcript day, a Primer page tree or seed, a source file, a web doc), so nothing straddles calib/eval. Checked: 0 duplicate docs and 0 shared groups across every set.
- Calib docs are cut at turn boundaries to ≤6k tokens (the engine's oneshot cap, so X01 can take them as-is). Eval keeps conversations whole up to 16k, so companion eval has 3 docs over 8k for drift/recall checks.

## Sources and choices

- **companion**: Kairos transcripts from Shannon (`D:\Files\Projects\Shannon\var\memory\transcripts`, 2026-08-01 → today) plus Shannon-13. Dropped 418 `synthetic` turns (agent probes, receipt turns) and 14 turns with leaked `Thinking:` text. Kept 265 `unprompted` turns, since the engine really generates those. Consecutive same-role turns are merged, and a conversation splits on a >3 h gap. No system prompt: transcripts don't store Kairos's per-turn persona/memory prompt, so these are user/model turns only. **Gitignored**: the companion chats stay on beast.
- **primer**: Primer's page graph (`illustrated-primer/var/primer.sqlite`, read from a copy with its WAL): 49 page versions, 24 drafts, 49 highlight calls, 3 stories. Prompts are rebuilt with Primer's own `page_messages` / `highlight_messages` / `story_messages`. 35 of the pages were grounded, and the DB keeps only source titles, not source text, so their source blocks are title-only (approximation). Extra text comes from `e02_gen_primer.py`, which walks 60 seed concepts like a reader (page → highlights → two clicked context pages → story) on the stock QAT GGUF through llama-server with Primer's prompts, temperatures and `enable_thinking=false`. Generated pages use storyteller mode only. Primer docs are short (<1k tokens), so this set has no long-context eval.
- **code**: tracked files from kairos-engine (Rust/CUDA/C), Kairos, illustrated-primer and clockwork-dark, each framed as `Write \`path\` for the <repo> project.` → fenced file in the model turn. Each file is capped at two 12k-char parts so the budget spreads across files (104 files used of 1,583 eligible). Vendored, fixture, build and lock files are skipped.
- **generic**: FineWeb-Edu `sample-10BT`, docs of 800–8,000 chars, streamed in order.

## Caveats for using the sets

- Stock `llama-perplexity` does not parse special tokens. Confirmed on b11963: a chat-formatted probe came to 960 tokens, the literal count, against 560 parsed. E01b uses a build patched to `parse_special=true` on both tokenize calls (`local/e01b_chain.ps1`). It still scores every token, prompts and user turns included, in fixed chunks; `/v1/score` is the model-turn-only path.
- Companion is heavily one persona (Shannon). Fine for "what Kairos actually does", but not a general companion distribution.
- Spotted in Primer's DB: the stored "Battering ram" page describes a trebuchet. It's a Primer content bug and is kept as-is.

## Template fix (rebuilt 2026-11-22 22:50)

The first build rendered model turns without the closed thought channel. HF's template adds it only to the *generation* prompt, so history turns never get it, but every model turn here was generated right after it. Scored through the engine, text the model had sampled itself at T=0.7 came out at 1.9–2.6 nats/token, with 12–19% of tokens over 5 nats. llama.cpp agreed with the engine position by position, so the scorer was fine and the context was wrong. With the channel in place, the same docs score 0.54 (page), 0.54 (context page) and 0.02 (highlights). All four sets were rebuilt; groups and splits are unchanged, and each model turn gained 4 tokens. The first E02 commit (`fd4153b`) and the first Primer push (`16b7aad`) have the old renders.

## Scoring through the engine

`local/score_engine.py` scores any set through sp-daemon's new `/v1/score` route (shannon-prime-kairos `e296d87`). Each row is tokenized with the same tokenizer and template as above. Results are per-position log-probs masked to model-turn content (the closer and user turns are context), with top-k kept for offline KL against a baseline run. It runs at ~42 tok/s, so a full eval pass is ~1.6 h per configuration. Docs over the scratch ceiling (6,136 tokens) are cut and flagged.