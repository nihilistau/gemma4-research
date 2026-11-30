"""A07: put a number on span steering through the engine's own /v1/score (spans threaded through 2026-12-01).

50 hand-picked on-persona Shannon replies (live Kairos transcripts) + 50 neutral continuations of the same prompts
(same engine, /v1/oneshot, plain-assistant system prompt, greedy). Each is scored as
[system: live persona.md] + [user prompt] + [reply], persona span = the persona's tokens, all global heads,
at: no span field, beta 0, 1, 2, 3. Records mean true-token log-prob and mean predictive entropy over the reply.
  steering   = beta raises log-prob on on-persona, not on control
  sharpening = both rise and entropy drops
Outputs results/A07/{items.json, scores.json, summary.md, daemon.log}. The reply text stays in data/tok (private).
"""
import json, pathlib, sys, time, types
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
import score_engine as se
from e02_build_sets import Fmt
from score_engine import model_mask

se.ENGINE = r"D:/F/shannon-prime-repos/shannon-prime-kairos/engine/tools/sp_daemon/target-wirecuda-a07/release/sp-daemon.exe"
PERSONA = pathlib.Path(r"D:/Files/Projects/Shannon/persona.md").read_text(encoding="utf-8").strip()
NEUTRAL = ("You are a helpful assistant. Reply plainly and directly in your own neutral voice: no persona, "
           "no roleplay, no stage directions, no mood or voice tags.")
PICK = [1,3,6,9,11,12,13,18,20,21,24,27,28,29,34,36,37,38,40,41,43,44,45,46,47,50,51,52,56,59,
        60,64,65,69,77,79,83,84,86,88,89,90,92,94,96,97,98,103,104,109]
CONFIGS = [("nospan", None), ("b0", 0.0), ("b1", 1.0), ("b2", 2.0), ("b3", 3.0)]
OUT = ROOT / "results/A07"; OUT.mkdir(parents=True, exist_ok=True)
PRIV = ROOT / "data/tok/a07_items.json"
LOG = open(OUT / "a07.log", "a", encoding="utf-8")
def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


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
    p_ids = tok(PERSONA, add_special_tokens=False)["input_ids"]
    pool = json.load(open(ROOT / "data/tok/a07_pool.json", encoding="utf-8"))
    a = types.SimpleNamespace(cache_gb=5.5, pmax=6144, port=3097, env=[])
    proc, base, blog = se.boot(a, OUT)
    log("daemon up", base)
    try:
        items = json.load(open(PRIV, encoding="utf-8")) if PRIV.exists() else []
        if len(items) < len(PICK):
            items = []
            for k in PICK:
                c = pool[k]
                r = se.http(base + "/v1/oneshot", {"messages": [{"role": "system", "content": NEUTRAL},
                                                               {"role": "user", "content": c["user"]}],
                                                  "max_tokens": min(260, c["na"] + 20), "temperature": 0.0,
                                                  "deadline_s": 600})
                items.append(dict(k=k, id=c["id"], user=c["user"], persona_reply=c["reply"], neutral_reply=r["text"].strip()))
                log(f"gen {len(items)}/{len(PICK)} {r['ms']} ms")
            json.dump(items, open(PRIV, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        scores = json.load(open(OUT / "scores.json")) if (OUT / "scores.json").exists() else {}
        for it in items:
            for set_ in ("persona", "neutral"):
                key = f"{it['k']}:{set_}"
                if key in scores and len(scores[key]) == len(CONFIGS):
                    continue
                msgs = [{"role": "system", "content": PERSONA}, {"role": "user", "content": it["user"]},
                        {"role": "assistant", "content": it[f"{set_}_reply"]}]
                ids = tok(fmt.render({"messages": msgs}), add_special_tokens=False)["input_ids"]
                s0 = find(ids[:len(p_ids) + 64], p_ids)
                assert s0 >= 0, "persona span not found"
                span = [s0, s0 + len(p_ids)]
                m = np.asarray(model_mask(ids, nl, model_ids, ch_o, ch_c), bool)
                frm = int(np.argmax(m))
                sel = m[frm:]                                   # logprob[j] <-> token frm + j
                row = {}
                for name, beta in CONFIGS:
                    body = {"tokens": ids, "score_from": frm, "deadline_s": 900}
                    if beta is not None:
                        body["attn_spans"] = [{"start": span[0], "end": span[1], "beta": beta}]
                    r = se.http(base + "/v1/score", body)
                    lp = np.array(r["logprob"]); en = np.array(r["entropy"])
                    row[name] = dict(lp=float(lp[sel].mean()), ent=float(en[sel].mean()), n=int(sel.sum()),
                                     applied=r.get("spans_applied"), lp_sum=float(lp[sel].sum()),
                                     lp_all=[round(float(x), 5) for x in lp[sel]])
                scores[key] = row
                json.dump(scores, open(OUT / "scores.json", "w"))
                log(f"{key:14s} n={row['b0']['n']:3d} " + " ".join(f"{n}:{row[n]['lp']:+.3f}/{row[n]['ent']:.3f}" for n, _ in CONFIGS))
    finally:
        se.stop_daemon(proc)
    log("A07 DONE")


if __name__ == "__main__":
    main()
