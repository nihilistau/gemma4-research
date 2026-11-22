# Engine baseline: stock sp-model, k=8, through `/v1/score`

Run 2026-11-22/23 on beast by `local/score_engine.py --tag stock-k8 --top-k 32`. Natural-log NLL over **model-turn content only** (the closer and user turns are context), with the per-token log-probs and top-32 kept in `<set>.npz` on beast (gitignored, ~tens of MB) as the KL reference for routing and pruning edits.

| set | model tokens | NLL | PPL | notes |
|---|---|---|---|---|
| primer | 23,535 | 0.801 | 2.23 | |
| companion | 38,594 | 2.142 | 8.52 | 4 of 16 docs cut at 6,136 tokens (scratch ceiling) |
| code | 52,285 | 2.308 | 10.06 | E01b's 30.6 also scored prompts and cut files at chunk edges |
| generic (raw) | 59,309 | 6.702 | 814 | raw `<bos>`+text: unusable as a reference |
| generic (chat-wrapped) | 59,400 | 2.936 | 18.83 | the reference to use for generic (`../stock-k8-genchat/`) |

Deterministic (same docs give byte-identical arrays), ~42 tok/s.
