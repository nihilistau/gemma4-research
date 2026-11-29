"""A02 prep (beast): long companion chats with Kairos's live persona.md as the system turn.

Writes data/tok/a02.npz + a02_meta.json (gitignored: companion data + persona are private).
  conv_*  persona + chat (<= 16k tokens); span = persona tokens; targets = model-turn tokens
  gen_*   persona + chat cut just before a late assistant turn (start >= 6k), ending in the generation opener;
          the real reply is kept in meta for comparison
"""
import ast, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt, merge_roles
from score_engine import model_mask

PERSONA = pathlib.Path(r"D:/F/shannon-prime-repos/shannon-prime-kairos/persona.md")
OPENER = "<|turn>model\n<|channel>thought\n<channel|>"


def find(ids, sub):
    for i in range(len(ids) - len(sub) + 1):
        if ids[i:i + len(sub)] == sub:
            return i
    return -1


def main():
    fmt = Fmt(); tok = fmt.tok
    nl = tok.convert_tokens_to_ids("\n") or tok("\n", add_special_tokens=False)["input_ids"][0]
    model_ids = tok("model", add_special_tokens=False)["input_ids"]
    ch_o, ch_c = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
    persona = PERSONA.read_text(encoding="utf-8").strip()
    p_ids = tok(persona, add_special_tokens=False)["input_ids"]
    arrays, meta = {}, []
    rows = [json.loads(l) for l in open(ROOT / "data/eval/companion/eval.jsonl", encoding="utf-8")]
    for r in rows:
        msgs = r["messages"]; msgs = ast.literal_eval(msgs) if isinstance(msgs, str) else msgs
        msgs = merge_roles([m for m in msgs if m["role"] != "system"])
        full = [{"role": "system", "content": persona}] + msgs
        ids = tok(fmt.render({"messages": full}), add_special_tokens=False)["input_ids"]
        if len(ids) < 5000:
            continue
        # persona span: exact match, else anchor on its first/last 24 tokens
        s = find(ids[:len(p_ids) + 64], p_ids)
        if s >= 0:
            span = (s, s + len(p_ids))
        else:
            a = find(ids[:len(p_ids) + 64], p_ids[:24]); b = find(ids[:len(p_ids) + 64], p_ids[-24:])
            span = (a, b + 24)
        assert span[0] >= 0 and span[1] > span[0] + 1000, span
        ids = ids[:16384]
        m = model_mask(ids, nl, model_ids, ch_o, ch_c)
        n = f"conv_{len([x for x in meta if x['kind']=='conv'])}"
        arrays[n + "_ids"] = np.array(ids, np.int32); arrays[n + "_tgt"] = m; arrays[n + "_span"] = np.array(span, np.int32)
        meta.append(dict(name=n, kind="conv", id=r["id"], tokens=len(ids), span=list(span), model_tokens=int(m.sum())))
        # generation cut: last assistant turn whose prefix is 6k..15k tokens
        best = None
        for j in range(2, len(full)):
            if full[j]["role"] != "assistant":
                continue
            pre = tok(fmt.render({"messages": full[:j]}) + OPENER, add_special_tokens=False)["input_ids"]
            if 6000 <= len(pre) <= 15000:
                best = (j, pre)
            if len(pre) > 15000:
                break
        if best:
            j, pre = best
            g = n.replace("conv", "gen")
            arrays[g + "_ids"] = np.array(pre, np.int32); arrays[g + "_span"] = np.array(span, np.int32)
            meta.append(dict(name=g, kind="gen", id=r["id"], tokens=len(pre), span=list(span),
                             prev_user=full[j - 1]["content"][-600:], real_reply=full[j]["content"][:1200]))
    out = ROOT / "data/tok"
    np.savez_compressed(out / "a02.npz", **arrays)
    (out / "a02_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    for x in meta:
        print(x["name"], x["tokens"], x["span"])


if __name__ == "__main__":
    main()
