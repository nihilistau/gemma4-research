"""X01 - Expert activation profiling for Gemma 4 26B A4B.

For each calibration corpus (data/calib/<name>/*.txt or *.jsonl with a "text" field):
  * hooks every router Linear (out_features == num_experts)
  * records per layer: top-k selection counts [L, E] and routed gate mass [L, E]
Then reports per layer: routing entropy, dead/rare experts, and how corpus-specific
each expert is (share of its traffic from one corpus vs uniform).

Modes
  --tiny   random-init model with 2 decoder layers built from the real config.
           CPU-only pipeline test for beast. Numbers are meaningless; shapes and hooks are not.
  default  real weights (RunPod: A100/H100 80GB in bf16, or A6000/L40S with --load-4bit)

Run inspect_model.py first and confirm router modules are detected.
"""
import argparse, json, pathlib, glob, math
import torch, numpy as np
from transformers import AutoConfig, AutoTokenizer

def load(model_id, tiny, load_4bit):
    import transformers as T
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if tiny:
        tc = getattr(cfg, "text_config", cfg)
        tc.num_hidden_layers = 2
        if hasattr(tc, "layer_types") and tc.layer_types:
            tc.layer_types = tc.layer_types[-2:]
        for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            try:
                m = getattr(T, cls).from_config(cfg, torch_dtype=torch.float32, trust_remote_code=True)
                return cfg, m.eval()
            except Exception as e:
                last = e
        raise last
    kw = dict(device_map="auto", trust_remote_code=True)
    if load_4bit:
        kw["quantization_config"] = T.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["torch_dtype"] = torch.bfloat16
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            return cfg, getattr(T, cls).from_pretrained(model_id, **kw).eval()
        except Exception as e:
            last = e
    raise last

def corpora(root, max_docs):
    out = {}
    for d in sorted(pathlib.Path(root).glob("*")):
        if not d.is_dir():
            continue
        docs = []
        for f in sorted(glob.glob(str(d / "*.txt"))):
            docs.append(pathlib.Path(f).read_text(encoding="utf-8", errors="ignore"))
        for f in sorted(glob.glob(str(d / "*.jsonl"))):
            for line in open(f, encoding="utf-8"):
                docs.append(json.loads(line)["text"])
        if docs:
            out[d.name] = docs[:max_docs]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--calib", default="data/calib")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--max-docs", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--out", default="results/X01")
    a = ap.parse_args()

    cfg, model = load(a.model, a.tiny, a.load_4bit)
    tok = AutoTokenizer.from_pretrained(a.model)
    tc = getattr(cfg, "text_config", cfg)
    n_exp = next(getattr(tc, k) for k in ("num_experts", "num_local_experts", "n_routed_experts") if hasattr(tc, k))
    routers = [(n, m) for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and m.out_features == n_exp]
    assert routers, "no router Linear found - check results/E00/arch.json for real module names"
    L = len(routers)
    print(f"{L} routers, {n_exp} experts, top-{a.topk}")

    state = {"counts": None, "mass": None}
    def make_hook(li):
        def hook(_m, _i, logits):
            lg = logits.detach().float().reshape(-1, n_exp)
            p = torch.softmax(lg, -1)
            v, idx = p.topk(a.topk, -1)
            v = v / v.sum(-1, keepdim=True)
            state["counts"][li].index_add_(0, idx.flatten().cpu(), torch.ones(idx.numel()))
            state["mass"][li].index_add_(0, idx.flatten().cpu(), v.flatten().cpu())
        return hook
    hooks = [m.register_forward_hook(make_hook(i)) for i, (_, m) in enumerate(routers)]

    sets = corpora(a.calib, a.max_docs)
    if not sets and a.tiny:
        sets = {"smoke": ["The quick brown fox jumps over the lazy dog. " * 20]}
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    dev = next(model.parameters()).device
    for name, docs in sets.items():
        state["counts"] = torch.zeros(L, n_exp); state["mass"] = torch.zeros(L, n_exp)
        ntok = 0
        with torch.no_grad():
            for d in docs:
                ids = tok(d, return_tensors="pt", truncation=True, max_length=a.max_len).input_ids.to(dev)
                ntok += ids.numel()
                model(input_ids=ids)
        results[name] = {"tokens": ntok, "counts": state["counts"].numpy(), "mass": state["mass"].numpy()}
        np.savez(out / f"{name}.npz", **{k: v for k, v in results[name].items() if k != "tokens"})
        print(f"[{name}] {ntok} tokens")
    for h in hooks:
        h.remove()

    # summary
    summary = {"routers": [n for n, _ in routers], "corpora": {}}
    names = list(results)
    for name in names:
        c = results[name]["counts"]
        p = c / c.sum(1, keepdims=True).clip(min=1)
        ent = -(p * np.log(p.clip(min=1e-12))).sum(1) / math.log(n_exp)
        rare = (p < 0.1 / n_exp).sum(1)
        summary["corpora"][name] = {"tokens": results[name]["tokens"],
                                     "norm_entropy_per_layer": ent.round(3).tolist(),
                                     "rare_experts_per_layer": rare.tolist()}
    if len(names) > 1:
        stack = np.stack([results[n]["counts"] / max(results[n]["tokens"], 1) for n in names])  # C,L,E
        share = stack / stack.sum(0, keepdims=True).clip(min=1e-12)
        spec = share.max(0)  # L,E : 1/C = generalist, 1.0 = one corpus only
        summary["specialisation"] = {
            "mean_per_layer": spec.mean(1).round(3).tolist(),
            "top_specialists": [
                {"layer": int(l), "expert": int(e), "corpus": names[int(share[:, l, e].argmax())], "share": float(spec[l, e])}
                for l, e in zip(*np.unravel_index(np.argsort(-spec, axis=None)[:40], spec.shape))
            ],
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out/'summary.json'}")

if __name__ == "__main__":
    main()
