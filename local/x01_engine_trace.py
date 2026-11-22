"""X01-local: expert-activation profiling on beast with kairos-engine's routing trace.

Uses the engine's existing build read-only (no changes to the kairos-engine repos):
  SP_MOE_TRACE=1 + SP_MOE_TRACE_FILE=<file> makes the CUDA forward write one line per
  (layer, token):   R <fwd> <P|D> <layer> <t> <us> <expert>:<gate>:<resident>,...  (top-8)

For each corpus (data/calib/<name>/*.txt|*.jsonl, or --files) this script:
  1. starts a fresh daemon with the trace pointed at results/X01-local/<name>.trace
  2. sends each document through /v1/oneshot with max_tokens=1 (prefill only)
  3. stops the daemon and parses the trace into counts[30,128] and gate mass[30,128]
Then it writes summary.json in the same shape as scripts/profile_experts.py.

Run from the repo root on beast (GPU must be free: Kairos/Shannon not running):
  python local/x01_engine_trace.py --corpus wiki=data/eval/wiki_head64k.txt --corpus code=<dir>
"""
import argparse, glob, json, math, os, pathlib, subprocess, sys, time, urllib.request

import numpy as np

ENGINE = r"D:/F/shannon-prime-repos/shannon-prime-kairos/engine/tools/sp_daemon/target-wirecuda/release/sp-daemon.exe"
MODEL = r"D:/F/shannon-prime-repos/models/gemma4-26b-a4b.sp-model"          # stock QAT weights
TOKENIZER = r"D:/F/shannon-prime-repos/models/gemma4-26b-a4b.sp-tokenizer"
L, E, K = 30, 128, 8


def http(url, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def load_docs(spec, max_chars):
    """name=path; path is a file or a directory of .txt/.jsonl/.md/.rs/.py files."""
    name, path = spec.split("=", 1)
    p = pathlib.Path(path)
    files = [p] if p.is_file() else sorted(
        f for ext in ("*.txt", "*.jsonl", "*.md", "*.rs", "*.py", "*.cu")
        for f in p.rglob(ext))
    texts = []
    for f in files:
        if f.suffix == ".jsonl":
            texts += [json.loads(l)["text"] for l in open(f, encoding="utf-8") if l.strip()]
        else:
            texts.append(f.read_text(encoding="utf-8", errors="ignore"))
    docs = []  # split into ~max_chars pieces (oneshot prompt cap is ~6k tokens)
    for t in texts:
        for i in range(0, len(t), max_chars):
            piece = t[i:i + max_chars].strip()
            if len(piece) > 200:
                docs.append(piece)
    return name, docs


def run_corpus(a, name, docs, out):
    trace = out / f"{name}.trace"
    if trace.exists():
        trace.unlink()
    # Engine env = Kairos's production profile via jlens_probe.build_env (the isolated probe
    # door: same forward she is served, every memory store redirected to a scratch dir).
    # Hand-picked SP_* knobs left the daemon on the math-core fallback (HTTP 500 on oneshot).
    kairos = r"D:/F/shannon-prime-repos/shannon-prime-kairos"
    sys.path.insert(0, kairos)
    sys.path.insert(0, kairos + "/tools")
    import jlens_probe
    scratch = str((out / "probe-var").resolve())
    os.makedirs(scratch, exist_ok=True)
    env = dict(os.environ)
    env.update(jlens_probe.build_env(scratch=scratch))
    bad = jlens_probe.violations(env) if hasattr(jlens_probe, "violations") else []
    if bad:
        raise RuntimeError(f"probe env points into Kairos's live stores: {bad}")
    env.update({
        "SP_DAEMON_BACKEND": "cuda", "SP_DAEMON_KVDECODE": "1", "SP_MOE_TRACE": "1", "SP_MOE_TRACE_FILE": str(trace).replace("\\", "/"),
        "SP_G4_MOE_CACHE_GB": str(a.cache_gb), "SP_G4_MOE_CPU": "1",
        "SP_G4_MOE_CPU_THREADS": "4", "SP_KV_PREFILL_BATCH": "1",
        "SP_ONESHOT_PMAX_MAX": "6144", "SP_DAEMON_LOG": str(out / f"{name}.daemon.log"),
    })
    if os.path.isdir(a.llvm_bin):
        env["PATH"] = a.llvm_bin + os.pathsep + env["PATH"]
    log = open(out / f"{name}.boot.log", "w", encoding="utf-8")
    proc = subprocess.Popen([a.exe.replace("/", "\\"), "start", "--model", a.model,
                             "--tokenizer", a.tokenizer, "--port", str(a.port)],
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(a.boot_timeout):
            if proc.poll() is not None:
                raise RuntimeError(f"daemon exited ({proc.returncode}); see {name}.boot.log")
            try:
                http(base + "/v1/metrics", timeout=3)
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("daemon did not come up")
        t0 = time.time()
        ntok = 0
        for i, d in enumerate(docs):
            r = http(base + "/v1/oneshot", {"messages": [{"role": "user", "content": d}],
                                             "max_tokens": 1, "temperature": 0.0,
                                             "deadline_s": 600})
            ntok += int(r.get("prompt_tokens", 0))
            print(f"  [{name}] {i+1}/{len(docs)} docs, {ntok} tokens, {time.time()-t0:.0f}s", flush=True)
        return ntok
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except Exception:
            proc.kill()
        log.close()


def parse(trace):
    counts = np.zeros((L, E)); mass = np.zeros((L, E)); hits = np.zeros((L, E))
    lines = 0
    with open(trace, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if not ln.startswith("R "):
                continue
            parts = ln.split()
            if len(parts) < 7 or parts[2] != "P":      # prefill tokens only (no generated token)
                continue
            layer = int(parts[3])
            for item in parts[6].split(","):
                e, w, h = item.split(":")
                e = int(e)
                counts[layer, e] += 1; mass[layer, e] += float(w); hits[layer, e] += int(h) == 1
            lines += 1
    return counts, mass, hits, lines // L


def summarise(results, out):
    names = list(results)
    s = {"source": "kairos-engine SP_MOE_TRACE (stock QAT sp-model)", "corpora": {}}
    for n in names:
        c = results[n]["counts"]
        p = c / np.clip(c.sum(1, keepdims=True), 1, None)
        ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(1) / math.log(E)
        rare = (p < 0.1 / E).sum(1)
        top = np.argsort(-p, axis=1)[:, :5]
        s["corpora"][n] = {"tokens": results[n]["tokens"],
                           "norm_entropy_per_layer": ent.round(3).tolist(),
                           "rare_experts_per_layer": rare.tolist(),
                           "top5_experts_per_layer": top.tolist()}
    if len(names) > 1:
        stack = np.stack([results[n]["counts"] / max(results[n]["tokens"], 1) for n in names])
        share = stack / np.clip(stack.sum(0, keepdims=True), 1e-12, None)
        spec = share.max(0)
        order = np.argsort(-spec, axis=None)[:60]
        s["specialisation"] = {
            "uniform_share": round(1 / len(names), 3),
            "mean_per_layer": spec.mean(1).round(3).tolist(),
            "top_specialists": [{"layer": int(l), "expert": int(e),
                                 "corpus": names[int(share[:, l, e].argmax())],
                                 "share": round(float(spec[l, e]), 3),
                                 "traffic": {n: round(float(stack[i, l, e] * 1000), 2) for i, n in enumerate(names)}}
                                for l, e in zip(*np.unravel_index(order, spec.shape))],
        }
        dead = np.ones((L, E), bool)
        for n in names:
            c = results[n]["counts"]
            dead &= (c / np.clip(c.sum(1, keepdims=True), 1, None)) < 0.1 / E
        s["rare_on_all_corpora_per_layer"] = dead.sum(1).tolist()
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--out", default="results/X01-local")
    ap.add_argument("--exe", default=ENGINE)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--llvm-bin", default=r"C:/Program Files/LLVM/bin")
    ap.add_argument("--port", type=int, default=3091)
    ap.add_argument("--cache-gb", type=float, default=5.5)
    ap.add_argument("--max-chars", type=int, default=16000)
    ap.add_argument("--max-docs", type=int, default=40)
    ap.add_argument("--boot-timeout", type=int, default=240)
    ap.add_argument("--parse-only", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for spec in a.corpus:
        name, docs = load_docs(spec, a.max_chars)
        docs = docs[:a.max_docs]
        if not a.parse_only:
            print(f"[{name}] {len(docs)} docs", flush=True)
            run_corpus(a, name, docs, out)
        counts, mass, hits, ntok = parse(out / f"{name}.trace")
        np.savez(out / f"{name}.npz", counts=counts, mass=mass, hits=hits)
        results[name] = {"counts": counts, "mass": mass, "tokens": ntok}
        print(f"[{name}] parsed {ntok} prefill tokens", flush=True)
    s = summarise(results, out)
    print(json.dumps({k: v for k, v in s.items() if k != "corpora"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
