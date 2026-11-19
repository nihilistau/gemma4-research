"""E00 - Inspect Gemma 4 architecture without downloading weights.

Builds the model on the meta device from config.json only, then prints:
  * text-config fields relevant to surgery (experts, top-k, heads, windows)
  * parameter breakdown by component (embeddings, attention, router, routed experts, shared expert, norms, vision)
  * the module tree of decoder layer 0 (and the first global layer), so other scripts can use real module names
Writes results/E00/arch.json.

Runs on beast in seconds:  python scripts/inspect_model.py --model google/gemma-4-26B-A4B-it
"""
import argparse, json, re, collections, pathlib
import torch
from accelerate import init_empty_weights
from transformers import AutoConfig

def build_empty(model_id):
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    import transformers as T
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"):
        try:
            with init_empty_weights():
                return cfg, getattr(T, cls_name).from_config(cfg, trust_remote_code=True)
        except Exception as e:  # multimodal configs may not map to CausalLM
            last = e
    raise last

BUCKETS = [
    ("vision", r"vision|image|siglip|mm_|multi_modal"),
    ("embeddings", r"embed|lm_head"),
    ("router", r"(router|\.gate)(\.|$)(?!.*proj)"),
    ("shared_expert", r"shared"),
    ("routed_experts", r"experts"),
    ("attention", r"self_attn|attention|q_proj|k_proj|v_proj|o_proj"),
    ("norms", r"norm"),
]

def bucket(name):
    for b, pat in BUCKETS:
        if re.search(pat, name):
            return b
    return "other_mlp_or_misc"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--out", default="results/E00")
    a = ap.parse_args()

    cfg, model = build_empty(a.model)
    text_cfg = getattr(cfg, "text_config", cfg)
    keys = [k for k in text_cfg.to_dict() if re.search(
        r"expert|top_k|router|layer|head|hidden|intermediate|window|rope|vocab|global|local|shared", k)]
    fields = {k: text_cfg.to_dict()[k] for k in sorted(keys)}

    counts = collections.Counter()
    for n, p in model.named_parameters():
        counts[bucket(n)] += p.numel()
    total = sum(counts.values())

    # find routers: Linear layers whose out_features == number of experts
    n_exp = next((v for k, v in fields.items() if re.fullmatch(r"(num_)?(local_)?experts|num_experts", k)), None)
    routers = [n for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and n_exp and m.out_features == n_exp]

    layer0 = None
    for n, m in model.named_modules():
        if re.search(r"layers\.0$", n):
            layer0 = (n, str(m))
            break

    print("== config fields ==")
    for k, v in fields.items():
        print(f"  {k}: {v}")
    print(f"\n== params by component (total {total/1e9:.2f}B) ==")
    for b, c in counts.most_common():
        print(f"  {b:18s} {c/1e9:7.3f}B  {100*c/total:5.1f}%")
    print(f"\n== router modules found: {len(routers)} (expect one per MoE layer) ==")
    for r in routers[:3]:
        print("  ", r)
    if layer0:
        print(f"\n== {layer0[0]} ==\n{layer0[1]}")

    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "arch.json").write_text(json.dumps({
        "model": a.model, "config": fields,
        "params_by_component": dict(counts), "total_params": total,
        "router_modules": routers, "layer0_repr": layer0[1] if layer0 else None,
    }, indent=2, default=str))
    print(f"\nwrote {out/'arch.json'}")

if __name__ == "__main__":
    main()
