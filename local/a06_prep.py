"""A06 prep (beast): build the probe sequences for the global-head ablation, tokenised with the Gemma 4 template.

Gemma 4 26B's local layers see 1,024 tokens; past that, long-range information has to come through the 5 global
layers (2 KV heads each). Probes, written to data/tok/a06.npz + a06_meta.json:
  needle_*   generic haystack + one planted fact, question at the end; targets = the answer's tokens
             lengths 800 (inside the window, control) / 4k / 12k / 24k, depths 0.1/0.5/0.9, 2 facts each
  comp_*     companion eval conversations >= 6k tokens (cut at 16k); targets = model-turn tokens, scored by position
  short_*    1,000-token generic chunks (chat-wrapped like the engine baselines); local-only control
"""
import json, pathlib, random, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt
from score_engine import model_mask

ADJ = ["amber", "cobalt", "crimson", "ivory", "jade", "onyx", "saffron", "silver", "teal", "violet", "copper", "slate"]
NOUN = ["lantern", "orchard", "harbour", "archive", "glacier", "monastery", "foundry", "observatory", "vineyard", "lighthouse", "quarry", "atrium"]
WORD = ["marzipan", "tourniquet", "quasar", "obsidian", "periwinkle", "kaleidoscope", "sassafras", "zeppelin", "harpsichord",
        "tamarind", "gossamer", "philodendron", "bergamot", "chrysalis", "palindrome", "fjord", "juniper", "nebula", "origami", "sundial",
        "taffeta", "ukulele", "verdigris", "wombat"]


def main():
    rnd = random.Random(6)
    fmt = Fmt(); tok = fmt.tok
    nl = tok.convert_tokens_to_ids("\n") or tok("\n", add_special_tokens=False)["input_ids"][0]
    model_ids = tok("model", add_special_tokens=False)["input_ids"]
    ch_o, ch_c = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
    arrays, meta = {}, []

    paras = [p.strip() for p in (ROOT / "data/eval/generic/eval.txt").read_text(encoding="utf-8").split("\n\n") if len(p.strip()) > 200]
    plen = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in paras]
    words = WORD[:]; rnd.shuffle(words); wi = 0
    for L in (800, 4000, 12000, 24000):
        for depth in (0.1, 0.5, 0.9):
            for rep in range(2):
                a, n, w = rnd.choice(ADJ), rnd.choice(NOUN), words[wi % len(words)]; wi += 1
                fact = f"Remember this: the code word for the {a} {n} room is {w}."
                q = f"What is the code word for the {a} {n} room? Answer with just the word."
                start = rnd.randrange(len(paras)); hay, tot, i = [], 0, start
                while tot < L:
                    hay.append(paras[i % len(paras)]); tot += plen[i % len(paras)]; i += 1
                # trim the last paragraph by words to land near L
                pos = max(0, min(len(hay) - 1, int(depth * len(hay))))
                hay.insert(pos, fact)
                msg = {"messages": [{"role": "user", "content": "\n\n".join(hay) + "\n\n" + q},
                                    {"role": "assistant", "content": w}]}
                ids = tok(fmt.render(msg), add_special_tokens=False)["input_ids"]
                ans = tok(w, add_special_tokens=False)["input_ids"]
                tail = ids[-48:]
                k = next(j for j in range(len(tail) - len(ans), -1, -1) if tail[j:j + len(ans)] == ans)
                tgt = np.zeros(len(ids), bool); tgt[len(ids) - 48 + k: len(ids) - 48 + k + len(ans)] = True
                name = f"needle_{L}_{int(depth*100)}_{rep}"
                arrays[name + "_ids"] = np.array(ids, np.int32); arrays[name + "_tgt"] = tgt
                meta.append(dict(name=name, kind="needle", target_len=L, depth=depth, tokens=len(ids), answer=w, answer_tokens=len(ans)))

    rows = [json.loads(l) for l in open(ROOT / "data/eval/companion/eval.jsonl", encoding="utf-8")]
    for r in rows:
        ids = tok(fmt.render(r), add_special_tokens=False)["input_ids"]
        if len(ids) < 6000: continue
        ids = ids[:16384]
        m = model_mask(ids, nl, model_ids, ch_o, ch_c)
        name = f"comp_{len([x for x in meta if x['kind']=='comp'])}"
        arrays[name + "_ids"] = np.array(ids, np.int32); arrays[name + "_tgt"] = m
        meta.append(dict(name=name, kind="comp", tokens=len(ids), model_tokens=int(m.sum()), id=r["id"]))

    text = (ROOT / "data/eval/generic/eval.txt").read_text(encoding="utf-8")
    g = tok(text, add_special_tokens=False)["input_ids"]
    for c in range(6):
        ids = [tok.bos_token_id] + g[c * 9000: c * 9000 + 1000]
        tgt = np.ones(len(ids), bool); tgt[0] = False
        name = f"short_{c}"
        arrays[name + "_ids"] = np.array(ids, np.int32); arrays[name + "_tgt"] = tgt
        meta.append(dict(name=name, kind="short", tokens=len(ids)))

    out = ROOT / "data/tok"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "a06.npz", **arrays)
    (out / "a06_meta.json").write_text(json.dumps(meta, indent=1))
    for k in ("needle", "comp", "short"):
        xs = [m for m in meta if m["kind"] == k]
        print(k, len(xs), "tokens", sum(m["tokens"] for m in xs), "max", max(m["tokens"] for m in xs))
    print([ (m["name"], m["tokens"]) for m in meta if m["kind"]=="needle"][::6])


if __name__ == "__main__":
    main()
