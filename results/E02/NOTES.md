# E02 — calibration and eval sets

Built 2026-11-22 on beast by `local/e02_build_sets.py` (+ `local/e02_gen_primer.py` for extra Primer text).
Counts are Gemma 4 tokens (HF `google/gemma-4-26B-A4B-it` tokenizer) of the rendered text. Full stats: `data/calib/manifest.json`.

| set | calib tokens | calib docs | eval tokens | eval docs | longest eval doc |
|---|---|---|---|---|---|
| companion | 357,741 | 97 | 74,368 | 16 | 15,885 |
| code | 264,616 | 110 | 58,725 | 26 | 4,123 |
| generic | 241,527 | 364 | 59,400 | 91 | 2,068 |
| primer | 60,051 → ~200k when generation finishes | 121 | 14,491 → ~50k | 28 | 857 |

## Layout

- `data/calib/<set>/calib.{jsonl,txt}`, `data/eval/<set>/eval.{jsonl,txt}`. jsonl rows keep `id`, `group`, `source`, `messages` (or `text`), `tokens`.
- `.txt` = every row rendered with Gemma 4's own template (`data/gemma4_chat_template.jinja`, read from the stock QAT GGUF): `<bos><|turn>user … <turn|>\n<|turn>model …`. Generic is raw `<bos>` + text.
- `data/eval/generic/eval.chat.txt`: the same generic docs wrapped as a model turn. Scoring it against `eval.txt` separates "instruct model on raw text" from real quality loss, i.e. the E01 PPL≈1000 question.
- Split is 80/20 by group (a transcript day, a Primer page tree or seed, a source file, a web doc), so nothing straddles calib/eval. Checked: 0 duplicate docs and 0 shared groups across every set.
- Calib docs are cut at turn boundaries to ≤6k tokens (the engine's oneshot cap, so X01 can take them as-is). Eval keeps conversations whole up to 16k, so companion eval has 3 docs over 8k for drift/recall checks.

## Sources and choices

- **companion**: Kairos transcripts from Shannon (`D:\Files\Projects\Shannon\var\memory\transcripts`, 2026-08-01 → today) plus Shannon-13. Dropped 418 `synthetic` turns (agent probes, receipt turns) and 14 turns with leaked `Thinking:` text. Kept 265 `unprompted` turns, since the engine really generates those. Consecutive same-role turns are merged, and a conversation splits on a >3 h gap. No system prompt: transcripts don't store Kairos's per-turn persona/memory prompt, so these are user/model turns only. **Gitignored**: the companion chats stay on beast.
- **primer**: Primer's page graph (`illustrated-primer/var/primer.sqlite`, read from a copy with its WAL): 49 page versions, 24 drafts, 49 highlight calls, 3 stories. Prompts are rebuilt with Primer's own `page_messages` / `highlight_messages` / `story_messages`. 35 of the pages were grounded, and the DB keeps only source titles, not source text, so their source blocks are title-only (approximation). Extra text comes from `e02_gen_primer.py`, which walks 60 seed concepts like a reader (page → highlights → two clicked context pages → story) on the stock QAT GGUF through llama-server with Primer's prompts, temperatures and `enable_thinking=false`. Generated pages use storyteller mode only. Primer docs are short (<1k tokens), so this set has no long-context eval.
- **code**: tracked files from kairos-engine (Rust/CUDA/C), Kairos, illustrated-primer and clockwork-dark, each framed as `Write \`path\` for the <repo> project.` → fenced file in the model turn. Each file is capped at two 12k-char parts so the budget spreads across files (104 files used of 1,583 eligible). Vendored, fixture, build and lock files are skipped.
- **generic**: FineWeb-Edu `sample-10BT`, docs of 800–8,000 chars, streamed in order.

## Caveats for using the sets

- `llama-perplexity` in upstream llama.cpp tokenizes its input without parsing special tokens, so `<|turn>` in these `.txt` files would be scored as literal text. Before rerunning E01 on them, confirm that in the b11963 build, then use a patched build, the engine, or a small HF/llama-cpp-python harness.
- Companion is heavily one persona (Shannon). Fine for "what Kairos actually does", but not a general companion distribution.
- Spotted in Primer's DB: the stored "Battering ram" page describes a trebuchet. It's a Primer content bug and is kept as-is.

## Primer generation status

- **primer (final):** calib 240628 tokens / 341 docs, eval 54988 tokens / 83 docs (built 2026-11-22T22:25:20).
