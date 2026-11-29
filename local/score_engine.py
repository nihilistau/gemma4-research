"""Score E02 sets through the Kairos engine's /v1/score (teacher-forced log-probs on a scratch session).

Boots sp-daemon the X01 way (Kairos jlens_probe.build_env: her production forward, memory stores
redirected to a scratch dir), renders each row with the same HF tokenizer + Gemma 4 template as E02,
and keeps per-position log-probs masked to MODEL-turn tokens (all tokens for raw generic text).

    python local/score_engine.py --set companion --set primer --tag stock-k8 [--max-docs 20] [--top-k 32]
    python local/score_engine.py --set code --tag k6 --env SP_SOMETHING=1   # extra engine env for an ablation

Writes results/SCORE/<tag>/<set>.jsonl (per doc), <set>.npz (logprob/top-k per doc), summary.json.
Docs longer than the scratch ceiling (SP_ONESHOT_PMAX_MAX - 8) are cut to it and flagged.
"""
import argparse, json, os, pathlib, subprocess, sys, time, urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from e02_build_sets import Fmt  # same template + tokenizer as the sets themselves

ENGINE = r"D:/F/shannon-prime-repos/shannon-prime-kairos/engine/tools/sp_daemon/target-wirecuda/release/sp-daemon.exe"
MODEL = os.environ.get("SCORE_MODEL", r"D:/F/shannon-prime-repos/models/gemma4-26b-a4b.sp-model")  # override to score another .sp-model
TOKENIZER = r"D:/F/shannon-prime-repos/models/gemma4-26b-a4b.sp-tokenizer"
KAIROS = r"D:/F/shannon-prime-repos/shannon-prime-kairos"
TURN_START, TURN_END = 105, 106


def http(url, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def model_mask(ids, nl_id, model_ids, ch_open=None, ch_close=None):
    """True for every token inside a model turn (content + its closing <turn|>); the closed
    thought-channel prefix (<|channel>thought\n<channel|>) is context, not scored."""
    m = np.zeros(len(ids), bool)
    i = 0
    while i < len(ids):
        if ids[i] == TURN_START:
            j = i + 1
            while j < len(ids) and ids[j] != nl_id:
                j += 1
            is_model = ids[i + 1:j] == model_ids
            k = j + 1
            while k < len(ids) and ids[k] != TURN_END:
                k += 1
            if is_model:
                c = j + 1
                if ch_open is not None and c < len(ids) and ids[c] == ch_open:
                    while c < len(ids) and ids[c] != ch_close:
                        c += 1
                    c += 1
                m[c:min(k + 1, len(ids))] = True
            i = k + 1
        else:
            i += 1
    return m


PIDFILE = pathlib.Path(os.environ.get("TEMP", ".")) / "sp-daemon.pid"


def stop_daemon(proc):
    """Stop the daemonized sp-daemon this script started (pid file), then the launcher."""
    try:
        pid = int(PIDFILE.read_text().strip())
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        PIDFILE.unlink(missing_ok=True)
    except Exception:
        pass
    if proc.poll() is None:
        proc.kill()


def boot(a, out):
    sys.path.insert(0, KAIROS); sys.path.insert(0, KAIROS + "/tools")
    import jlens_probe
    scratch = str((out / "probe-var").resolve()); os.makedirs(scratch, exist_ok=True)
    env = dict(os.environ); env.update(jlens_probe.build_env(scratch=scratch))
    bad = jlens_probe.violations(env) if hasattr(jlens_probe, "violations") else []
    if bad:
        raise RuntimeError(f"probe env points into Kairos's live stores: {bad}")
    env.update({"SP_DAEMON_BACKEND": "cuda", "SP_DAEMON_KVDECODE": "1", "SP_G4_MOE_CACHE_GB": str(a.cache_gb),
                "SP_G4_MOE_CPU": "1", "SP_G4_MOE_CPU_THREADS": "4", "SP_KV_PREFILL_BATCH": "1",
                "SP_ONESHOT_PMAX_MAX": str(a.pmax), "SP_DAEMON_LOG": str(out / "daemon.log")})
    for kv in a.env:
        k, v = kv.split("=", 1); env[k] = v
    log = open(out / "boot.log", "w", encoding="utf-8")
    proc = subprocess.Popen([ENGINE.replace("/", "\\"), "start", "--model", MODEL, "--tokenizer", TOKENIZER,
                             "--port", str(a.port)], env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    for _ in range(300):
        if proc.poll() not in (None, 0):   # `start` daemonizes: the launcher exits 0, the daemon lives on
            raise RuntimeError(f"daemon exited ({proc.returncode}); see {out / 'boot.log'}")
        try:
            http(base + "/v1/metrics", timeout=3); return proc, base, log
        except Exception:
            time.sleep(1)
    proc.kill(); raise RuntimeError("daemon did not come up")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--match", default="", help="only rows whose id contains this")
    ap.add_argument("--chat-wrap", action="store_true",
                    help="score raw-text rows as a model turn (same wrap as data/eval/generic/eval.chat.txt)")
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--port", type=int, default=3092)
    ap.add_argument("--pmax", type=int, default=6144)
    ap.add_argument("--cache-gb", type=float, default=5.5)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    out = ROOT / "results/SCORE" / a.tag; out.mkdir(parents=True, exist_ok=True)
    fmt = Fmt(); tok = fmt.tok
    nl_id = tok.convert_tokens_to_ids("\n") if tok.convert_tokens_to_ids("\n") is not None else tok("\n", add_special_tokens=False)["input_ids"][0]
    model_ids = tok("model", add_special_tokens=False)["input_ids"]
    ch_open, ch_close = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
    proc, base, log = boot(a, out)
    summary = {}
    try:
        for name in a.set:
            rows = [json.loads(l) for l in open(ROOT / f"data/{a.split}/{name}/{a.split}.jsonl", encoding="utf-8")]
            if a.match:
                rows = [r for r in rows if a.match in r["id"]]
            if a.max_docs:
                rows = rows[:a.max_docs]
            if a.chat_wrap:
                rows = [dict({k: v for k, v in r.items() if k != "text"},
                             messages=[{"role": "user", "content": "Write an informative web article."},
                                       {"role": "assistant", "content": r["text"]}]) if "text" in r else r for r in rows]
            per, arrays, t0 = [], {}, time.time()
            for n, r in enumerate(rows):
                ids = tok(fmt.render(r), add_special_tokens=False)["input_ids"]
                cut = len(ids) > a.pmax - 8
                ids = ids[:a.pmax - 8]
                mask = np.ones(len(ids), bool) if "text" in r else model_mask(ids, nl_id, model_ids, ch_open, ch_close)
                res = http(base + "/v1/score", {"tokens": ids, "score_from": 1, "top_k": a.top_k, "deadline_s": 1800})
                lp = np.array(res["logprob"], np.float32)          # predicts ids[1:]
                m = mask[1:]
                d = {"id": r["id"], "tokens": len(ids), "truncated": cut, "model_tokens": int(m.sum()),
                     "nll_all": float(-lp.mean()), "nll_model": float(-lp[m].mean()) if m.any() else None,
                     "top1_model": float((np.array(res["rank"])[m] == 0).mean()) if m.any() else None,
                     "ms": res["ms"]}
                per.append(d)
                arrays[f"{n}_lp"] = lp; arrays[f"{n}_mask"] = m
                if a.top_k:
                    top = res["top"]
                    arrays[f"{n}_top_id"] = np.array([[t[0] for t in p] for p in top], np.int32)
                    arrays[f"{n}_top_lp"] = np.array([[t[1] for t in p] for p in top], np.float32)
                print(f"[{name}] {n+1}/{len(rows)} {r['id']}: {len(ids)} tok, nll_model {d['nll_model']}, {res['ms']} ms", flush=True)
            with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for d in per:
                    f.write(json.dumps(d) + "\n")
            np.savez_compressed(out / f"{name}.npz", **arrays)
            mt = sum(d["model_tokens"] for d in per)
            nll = sum(d["nll_model"] * d["model_tokens"] for d in per if d["nll_model"] is not None) / max(mt, 1)
            summary[name] = {"docs": len(per), "model_tokens": mt, "nll_model": nll, "ppl_model": float(np.exp(nll)),
                             "truncated": sum(d["truncated"] for d in per), "secs": round(time.time() - t0)}
            print(json.dumps({name: summary[name]}), flush=True)
    finally:
        stop_daemon(proc)
        log.close()
        (out / "summary.json").write_text(json.dumps({"tag": a.tag, "env": a.env, "sets": summary}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
