"""X01 on the E02 calibration sets: expert-routing traces for the EXACT calib tokens.

X01's first pass sent text through /v1/oneshot, which wraps it in a chat turn, so pre-rendered
chat text would be templated twice. This sends the token ids E02 renders to /v1/score with
score_from = n-1, so the engine does one batched prefill of the whole doc (SP_MOE_TRACE records
every prefill token's top-8 routing) and scores a single position. Parse/summary are X01's own.

    python local/x01_calib_trace.py                          # all four calib sets
    python local/x01_calib_trace.py --set code --max-docs 10

Traces go to %TEMP% (~4 KB/token) and are deleted once parsed; per-set counts land in
results/X01-calib/<set>.npz and the cross-set summary in results/X01-calib/summary.json.
"""
import argparse, json, os, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt
from score_engine import boot, stop_daemon, http
from x01_engine_trace import parse, summarise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append")
    ap.add_argument("--split", default="calib")
    ap.add_argument("--out", default="results/X01-calib")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--port", type=int, default=3093)
    ap.add_argument("--pmax", type=int, default=6144)
    ap.add_argument("--cache-gb", type=float, default=5.5)
    ap.add_argument("--env", action="append", default=[], help="extra engine env KEY=VAL (e.g. SP_G4_EXPERT_MASK=...)")
    a = ap.parse_args()
    sets = a.set or ["companion", "primer", "code", "generic"]
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    fmt = Fmt(); tok = fmt.tok
    results = {}
    for name in sets:
        rows = [json.loads(l) for l in open(ROOT / f"data/{a.split}/{name}/{a.split}.jsonl", encoding="utf-8")]
        if a.max_docs:
            rows = rows[:a.max_docs]
        trace = pathlib.Path(os.environ.get("TEMP", ".")) / f"x01_{name}.trace"
        trace.unlink(missing_ok=True)
        bo = argparse.Namespace(cache_gb=a.cache_gb, pmax=a.pmax, port=a.port,
                                env=a.env + ["SP_MOE_TRACE=1", "SP_MOE_TRACE_FILE=" + str(trace).replace("\\", "/")])
        sub = out / name; sub.mkdir(exist_ok=True)
        proc, base, log = boot(bo, sub)
        sent, skipped, t0 = 0, 0, time.time()
        try:
            for i, r in enumerate(rows):
                ids = tok(fmt.render(r), add_special_tokens=False)["input_ids"]
                if len(ids) > a.pmax - 8:
                    skipped += 1; continue
                http(base + "/v1/score", {"tokens": ids, "score_from": len(ids) - 1, "top_k": 0, "deadline_s": 1800})
                sent += len(ids)
                if (i + 1) % 10 == 0 or i + 1 == len(rows):
                    print(f"[{name}] {i+1}/{len(rows)} docs, {sent} tokens, {time.time()-t0:.0f}s", flush=True)
        finally:
            stop_daemon(proc); log.close()
        counts, mass, hits, ntok = parse(trace)
        np.savez(out / f"{name}.npz", counts=counts, mass=mass, hits=hits)
        results[name] = {"counts": counts, "mass": mass, "tokens": ntok}
        print(f"[{name}] parsed {ntok} prefill tokens (sent {sent}, skipped {skipped} over-cap docs, "
              f"trace {trace.stat().st_size/1e6:.0f} MB)", flush=True)
        trace.unlink(missing_ok=True)
    s = summarise(results, out)
    print(json.dumps({k: v for k, v in s.items() if k != "corpora"})[:1500])


if __name__ == "__main__":
    main()
