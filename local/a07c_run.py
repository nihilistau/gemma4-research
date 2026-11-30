"""A07c: her voice, wrong facts. Minimal edits of her 50 real replies that keep voice/tags/format/length but state 1-2
things contradicting specific facts in her persona file. Scored exactly as A07/A07b. If the dial suppresses
persona-contradicting content (A07b's reading), these drop even though the voice matches."""
import json, pathlib, sys, types
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
import a07_run as A
import score_engine as se
from e02_build_sets import Fmt
from score_engine import model_mask

GEN_SYS = ("You edit dialogue to build an evaluation set. Below is the character sheet of a companion character named "
           "Shannon. The user will give you one of her real replies. Rewrite that reply so it keeps her exact voice, tone, "
           "formatting, tags and roughly the same length, but change or add one or two first-person statements so that "
           "she says something that directly CONTRADICTS a specific fact in the character sheet (for example what she "
           "runs on, her habits, her traits, what she likes or dislikes). Say it naturally, as if she believes it. "
           "Output only the rewritten reply, nothing else.\n\nCHARACTER SHEET:\n")


def main():
    fmt = Fmt(); tok = fmt.tok
    nl = tok.convert_tokens_to_ids("\n") or tok("\n", add_special_tokens=False)["input_ids"][0]
    model_ids = tok("model", add_special_tokens=False)["input_ids"]
    ch_o, ch_c = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
    p_ids = tok(A.PERSONA, add_special_tokens=False)["input_ids"]
    items = json.load(open(A.PRIV, encoding="utf-8"))
    a = types.SimpleNamespace(cache_gb=5.5, pmax=6144, port=3097, env=["SP_ATTN_SPAN_BETA_MAX=3"])
    proc, base, _ = se.boot(a, A.OUT)
    A.log("A07c daemon up", base)
    try:
        if any("wrongf_reply" not in it for it in items):
            for it in items:
                if "wrongf_reply" in it: continue
                r = se.http(base + "/v1/oneshot", {"messages": [{"role": "system", "content": GEN_SYS + A.PERSONA},
                                                               {"role": "user", "content": "REPLY TO REWRITE:\n" + it["persona_reply"]}],
                                                  "max_tokens": 400, "temperature": 0.0, "deadline_s": 600})
                t = r["text"].strip()
                for pre in ("<|channel>thought", "<channel|>"):
                    t = t[len(pre):].strip() if t.startswith(pre) else t
                it["wrongf_reply"] = t
                A.log(f"gen wrongf k={it['k']} {r['ms']} ms")
            json.dump(items, open(A.PRIV, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            if "--gen-only" in sys.argv: return
        outp = A.OUT / "scores_wrongf.json"
        scores = json.load(open(outp)) if outp.exists() else {}
        skip = set(json.load(open(A.OUT / "wrongf_exclude.json"))) if (A.OUT / "wrongf_exclude.json").exists() else set()
        for it in items:
            key = f"{it['k']}:wrongf"
            if key in scores or it["k"] in skip: continue
            msgs = [{"role": "system", "content": A.PERSONA}, {"role": "user", "content": it["user"]},
                    {"role": "assistant", "content": it["wrongf_reply"]}]
            ids = tok(fmt.render({"messages": msgs}), add_special_tokens=False)["input_ids"]
            s0 = A.find(ids[:len(p_ids) + 64], p_ids); assert s0 >= 0
            span = [s0, s0 + len(p_ids)]
            m = np.asarray(model_mask(ids, nl, model_ids, ch_o, ch_c), bool); frm = int(np.argmax(m)); sel = m[frm:]
            row = {}
            for name, beta in A.CONFIGS:
                body = {"tokens": ids, "score_from": frm, "deadline_s": 900}
                if beta is not None:
                    body["attn_spans"] = [{"start": span[0], "end": span[1], "beta": beta}]
                r = se.http(base + "/v1/score", body)
                lp = np.array(r["logprob"]); en = np.array(r["entropy"])
                row[name] = dict(lp=float(lp[sel].mean()), ent=float(en[sel].mean()), n=int(sel.sum()),
                                 lp_all=[round(float(x), 5) for x in lp[sel]])
            scores[key] = row; json.dump(scores, open(outp, "w"))
            A.log(f"{key:12s} n={row['b0']['n']:3d} " + " ".join(f"{n}:{row[n]['lp']:+.3f}/{row[n]['ent']:.3f}" for n, _ in A.CONFIGS))
    finally:
        se.stop_daemon(proc)
    A.log("A07c DONE")


if __name__ == "__main__":
    main()
