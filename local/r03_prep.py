"""R03 prep (runs on beast): tokenise the E02 calib + eval sets exactly as score_engine.py does.

Writes data/tok/<split>_<set>.npz with, per doc n: <n>_ids (int32) and <n>_mask (bool, model-turn
tokens; all True for raw text). Generic is chat-wrapped like the engine baselines. Eval docs are cut
to 6136 tokens (the engine's scoring ceiling) so pod numbers line up with /v1/score runs.
The pod never needs the chat template; it just reads these arrays.
"""
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt
from score_engine import model_mask

SETS = ["companion", "primer", "code", "generic"]
OUT = ROOT / "data/tok"; OUT.mkdir(parents=True, exist_ok=True)


def main():
    fmt = Fmt(); tok = fmt.tok
    nl = tok.convert_tokens_to_ids("\n")
    if nl is None:
        nl = tok("\n", add_special_tokens=False)["input_ids"][0]
    model_ids = tok("model", add_special_tokens=False)["input_ids"]
    ch_open, ch_close = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
    stats = {}
    for split in ("calib", "eval"):
        for s in SETS:
            rows = [json.loads(l) for l in open(ROOT / f"data/{split}/{s}/{split}.jsonl", encoding="utf-8")]
            arrays, ntok, nmod = {}, 0, 0
            for n, r in enumerate(rows):
                if "text" in r:   # chat-wrap raw text, as the engine baselines do
                    r = dict({k: v for k, v in r.items() if k != "text"},
                             messages=[{"role": "user", "content": "Write an informative web article."},
                                       {"role": "assistant", "content": r["text"]}])
                ids = tok(fmt.render(r), add_special_tokens=False)["input_ids"]
                if split == "eval":
                    ids = ids[:6136]
                m = model_mask(ids, nl, model_ids, ch_open, ch_close)
                arrays[f"{n}_ids"] = np.array(ids, np.int32); arrays[f"{n}_mask"] = m
                ntok += len(ids); nmod += int(m.sum())
            np.savez_compressed(OUT / f"{split}_{s}.npz", **arrays)
            stats[f"{split}_{s}"] = {"docs": len(rows), "tokens": ntok, "model_tokens": nmod}
            print(split, s, stats[f"{split}_{s}"], flush=True)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
