"""A07 step 1a: candidate (user prompt, Shannon reply) pairs from the live Kairos transcripts, for hand-picking."""
import json, pathlib, random, re, sys
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt
T = pathlib.Path(r"D:/Files/Projects/Shannon/var/memory/transcripts")
fmt = Fmt(); tok = fmt.tok
BAD = re.compile(r"```|<\|channel|<channel\||\bboard\.|ask_for\(|tool_call|\btrace\b|NameError|Traceback|branch `|gates \d|\[RECALL|http")
cands = []
for f in sorted(T.glob("*.jsonl")):
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    for i in range(1, len(rows)):
        u, a = rows[i - 1], rows[i]
        if u.get("role") != "user" or a.get("role") != "assistant":
            continue
        uc, ac = u["content"].strip(), a["content"].strip()
        nu, na = len(tok(uc)["input_ids"]), len(tok(ac)["input_ids"])
        if not (3 <= nu <= 200 and 40 <= na <= 260) or BAD.search(ac) or BAD.search(uc):
            continue
        cands.append(dict(id=f"{f.stem}#{i}", user=uc, reply=ac, nu=nu, na=na))
print("candidates", len(cands), file=sys.stderr)
random.Random(7).shuffle(cands)
pool = cands[:110]
json.dump(pool, open(ROOT / "data/tok/a07_pool.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
for k, c in enumerate(pool):
    print(f"{k:3d} [{c['na']}] U: {c['user'][:70]!r}\n     A: {c['reply'][:170]!r}")
