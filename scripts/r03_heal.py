"""R03: heal an expert mask by retraining only the routers (Gemma 4 26B A4B, HF transformers).

Teacher = the unmasked model with its original routers. Student = the same weights with the expert
mask applied (router logit -inf for masked experts, exactly like the engine's SP_G4_EXPERT_MASK) and
trainable routers (proj.weight, scale, per_expert_scale: ~10.8M params). Loss = full-vocab
KL(teacher || student) per position. Everything else is frozen; the teacher pass swaps the original
router tensors back in, so one copy of the model serves both.

Data: data/tok/<split>_<set>.npz from local/r03_prep.py (token ids + model-turn masks).
Eval (before and after): on each E02 eval set, over model-turn targets, vs the teacher:
dNLL, top-1 agreement, KL (full vocab) -- the same quantities as local/x02_compare.py.

  python scripts/r03_heal.py --mask results/X02/masks/traffic-g1152.txt --tag g1152 [--epochs 2]
  python scripts/r03_heal.py --tiny --mask results/X02/masks/traffic-g192.txt --tag tiny   # CPU smoke test
Writes results/R03/<tag>/{router.safetensors, metrics.json, train.log}.
"""
import argparse, contextlib, json, math, pathlib, random, re, time
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SETS = ["companion", "primer", "code", "generic"]


def load_model(a):
    import transformers as T
    if a.tiny:
        cfg = T.AutoConfig.from_pretrained(a.model)
        tc = getattr(cfg, "text_config", cfg)
        tc.num_hidden_layers = 2
        if getattr(tc, "layer_types", None):
            tc.layer_types = tc.layer_types[:1] + tc.layer_types[5:6]   # one sliding + one full layer
        m = T.AutoModelForImageTextToText.from_config(cfg, dtype=torch.float32)
        return m.eval(), torch.device("cpu")
    m = T.AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    return m.eval(), torch.device("cuda:0")


def find_routers(model):
    out = {}
    for name, mod in model.named_modules():
        mm = re.search(r"language_model\.layers\.(\d+)\.router$", name)
        if mm and hasattr(mod, "proj"):
            out[int(mm.group(1))] = (name, mod)
    return dict(sorted(out.items()))


class Masker:
    """Adds -inf to masked experts' router logits while .on is True."""
    def __init__(self, routers, pairs, n_exp, device):
        self.on = False
        self.bias = {}
        for L, (_, r) in routers.items():
            b = torch.zeros(n_exp, device=device)
            for l, e in pairs:
                if l == L:
                    b[e] = float("-inf")
            self.bias[L] = b
            r.proj.register_forward_hook(self._hook(L))

    def _hook(self, L):
        def h(_m, _i, out):
            return out + self.bias[L].to(out.dtype) if self.on else out
        return h


class RouterSwap:
    """Holds the original router tensors; `teacher()` swaps them in for a no-grad pass."""
    def __init__(self, routers):
        self.params = [p for _, (_, r) in routers.items() for p in (r.proj.weight, r.scale, r.per_expert_scale)]
        self.orig = [p.detach().clone() for p in self.params]
        self.loras = []

    @contextlib.contextmanager
    def teacher(self):
        cur = [p.data for p in self.params]
        for p, o in zip(self.params, self.orig):
            p.data = o
        for l in self.loras:
            l.enabled = False
        try:
            yield
        finally:
            for p, c in zip(self.params, cur):
                p.data = c
            for l in self.loras:
                l.enabled = True


class LoRALinear(torch.nn.Module):
    """y = base(x) + scale * (x A^T) B^T, A/B in fp32; B starts at zero so the wrapped model starts unchanged."""
    def __init__(self, base, r, alpha, device):
        super().__init__()
        self.base, self.scale, self.enabled = base, alpha / r, True
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, device=device) / math.sqrt(base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=device))

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(y.dtype)
        return y


def add_shared_mlp_lora(model, r, alpha, device):
    """Wrap gate/up/down of every decoder layer's shared (always-on) MLP."""
    wrapped = {}
    for name, mod in list(model.named_modules()):
        mm = re.search(r"language_model\.layers\.(\d+)\.mlp$", name)
        if mm and hasattr(mod, "gate_proj"):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w = LoRALinear(getattr(mod, proj), r, alpha, device)
                setattr(mod, proj, w)
                wrapped[f"{name}.{proj}"] = w
    return wrapped


def read_pairs(path):
    return [tuple(map(int, l.split())) for l in open(path) if l[:1].isdigit()]


def load_tok(split, sets, tiny):
    docs = []
    for s in sets:
        z = np.load(ROOT / f"data/tok/{split}_{s}.npz")
        n = len([k for k in z.files if k.endswith("_ids")])
        for i in range(n):
            ids, m = z[f"{i}_ids"], z[f"{i}_mask"]
            if tiny:
                ids, m = ids[:96], m[:96]
            docs.append((s, ids, m))
        if tiny:
            docs = docs[:3 * (SETS.index(s) + 1)]
    return docs


def windows(docs, seq, min_len=128):
    out = []
    for s, ids, _ in docs:
        for i in range(0, len(ids), seq):
            w = ids[i:i + seq]
            if len(w) >= min_len:
                out.append(w)
    return out


def logits(model, ids):
    return model(input_ids=ids, use_cache=False).logits[0]


def kl_rows(tl, sl, chunk=512):
    """sum over rows of KL(softmax(tl) || softmax(sl)), chunked, fp32."""
    tot = 0.0
    for c in range(0, tl.shape[0], chunk):
        t = tl[c:c + chunk].float().log_softmax(-1)
        s = sl[c:c + chunk].float().log_softmax(-1)
        tot = tot + (t.exp() * (t - s)).sum()
    return tot


@torch.no_grad()
def evaluate(model, masker, swap, docs, device, label, log):
    res = {}
    for s in SETS:
        acc = dict(tok=0, nll_t=0.0, nll_s=0.0, agree=0, kl=0.0)
        for name, ids, m in docs:
            if name != s:
                continue
            x = torch.tensor(ids, device=device, dtype=torch.long)[None]
            tgt = torch.tensor(ids[1:], device=device, dtype=torch.long)
            sel = torch.tensor(m[1:], device=device, dtype=torch.bool)
            if not sel.any():
                continue
            masker.on = False
            with swap.teacher():
                tl = logits(model, x)[:-1][sel]
            masker.on = True
            sl = logits(model, x)[:-1][sel]
            masker.on = False
            ts = tgt[sel]
            acc["tok"] += int(sel.sum())
            for c in range(0, tl.shape[0], 512):      # chunked: full-vocab fp32 rows are 1 MB each
                t_lp, s_lp = tl[c:c + 512].float().log_softmax(-1), sl[c:c + 512].float().log_softmax(-1)
                tc = ts[c:c + 512, None]
                acc["nll_t"] += float(-t_lp.gather(1, tc).sum())
                acc["nll_s"] += float(-s_lp.gather(1, tc).sum())
                acc["agree"] += int((t_lp.argmax(-1) == s_lp.argmax(-1)).sum())
                acc["kl"] += float((t_lp.exp() * (t_lp - s_lp)).sum())
                del t_lp, s_lp
            del tl, sl
        n = max(acc["tok"], 1)
        if acc["tok"]:
            res[s] = {"tokens": acc["tok"], "nll_teacher": acc["nll_t"] / n, "nll_student": acc["nll_s"] / n,
                      "dnll": (acc["nll_s"] - acc["nll_t"]) / n, "top1_agree": acc["agree"] / n, "kl": acc["kl"] / n}
            log(f"[eval {label}] {s}: tok {acc['tok']} dNLL {res[s]['dnll']:+.4f} top1 {100*res[s]['top1_agree']:.2f}% KL {res[s]['kl']:.4f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized")
    ap.add_argument("--mask", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=0, help="optimizer steps between mid-run evals (0 = only before/after)")
    ap.add_argument("--max-eval-docs", type=int, default=0)
    ap.add_argument("--lora-rank", type=int, default=0, help="LoRA rank on the shared MLP (0 = routers only)")
    ap.add_argument("--lora-alpha", type=float, default=0, help="default = rank")
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--router-lr", type=float, default=0, help="default = --lr")
    ap.add_argument("--freeze-routers", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--seed", type=int, default=29)
    a = ap.parse_args()

    out = ROOT / "results/R03" / a.tag; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a", encoding="utf-8")
    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()

    torch.manual_seed(a.seed); random.seed(a.seed)
    model, device = load_model(a)
    for p in model.parameters():
        p.requires_grad_(False)
    routers = find_routers(model)
    n_exp = next(iter(routers.values()))[1].proj.out_features
    pairs = read_pairs(ROOT / a.mask)
    if a.tiny:   # map the mask onto the 2 tiny layers (use the real layers 0 and 5's entries)
        pairs = [(0, e) for l, e in pairs if l == 0] + [(1, e) for l, e in pairs if l == 5]
        a.seq, a.accum, a.epochs, a.warmup = 64, 1, 1, 1
    log(f"model {a.model} | {len(routers)} routers | {n_exp} experts | mask {a.mask}: {len(pairs)} pairs")
    masker = Masker(routers, pairs, n_exp, device)
    swap = RouterSwap(routers)
    groups = []
    if not a.freeze_routers:
        for p in swap.params:
            p.requires_grad_(True)
        groups.append({"params": swap.params, "lr": a.router_lr or a.lr, "name": "routers"})
    loras = {}
    if a.lora_rank:
        loras = add_shared_mlp_lora(model, a.lora_rank, a.lora_alpha or a.lora_rank, device)
        swap.loras = list(loras.values())
        lp = [p for l in loras.values() for p in (l.A, l.B)]
        groups.append({"params": lp, "lr": a.lora_lr, "name": "lora"})
    train_params = [p for g in groups for p in g["params"]]
    for g in groups:
        log(f"trainable {g['name']}: {sum(p.numel() for p in g['params']):,} params, lr {g['lr']}")
    if not a.tiny:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    calib = load_tok("calib", SETS, a.tiny)
    ev = load_tok("eval", SETS, a.tiny)
    if a.max_eval_docs:
        per = {}
        ev = [d for d in ev if per.setdefault(d[0], 0) < a.max_eval_docs and not per.__setitem__(d[0], per[d[0]] + 1)]
    wins = windows(calib, a.seq, min_len=16 if a.tiny else 128)
    n_steps = math.ceil(len(wins) * a.epochs / a.accum)
    log(f"calib windows {len(wins)} (seq {a.seq}), eval docs {len(ev)}, optimizer steps {n_steps}")

    metrics = {"args": vars(a), "mask_pairs": len(pairs)}
    metrics["before"] = evaluate(model, masker, swap, ev, device, "before", log)

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, n_steps) / n_steps)))
    model.train()
    order = []
    step, micro, t0, run = 0, 0, time.time(), 0.0
    while step < n_steps:
        if not order:
            order = list(range(len(wins))); random.shuffle(order)
        x = torch.tensor(wins[order.pop()], device=device, dtype=torch.long)[None]
        with torch.no_grad():
            masker.on = False
            with swap.teacher():
                tl = logits(model, x)
        masker.on = True
        sl = logits(model, x)
        masker.on = False
        loss = kl_rows(tl, sl) / x.shape[1]
        (loss / a.accum).backward()
        run += float(loss); micro += 1
        del tl, sl, loss
        if micro % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step == n_steps:
                el = time.time() - t0
                log(f"step {step}/{n_steps} kl {run / a.accum / (10 if step % 10 == 0 else step % 10):.4f} lr x{sched.get_last_lr()[0] / sched.base_lrs[0]:.3f} "
                    f"{micro * a.seq / el:.0f} tok/s eta {el / step * (n_steps - step) / 60:.1f} min")
                run = 0.0
            if a.eval_every and step % a.eval_every == 0 and step < n_steps:
                model.eval(); metrics[f"step{step}"] = evaluate(model, masker, swap, ev, device, f"step{step}", log); model.train()
    model.eval()
    metrics["after"] = evaluate(model, masker, swap, ev, device, "after", log)

    from safetensors.torch import save_file
    sd = {}
    for L, (name, r) in routers.items():
        sd[f"{name}.proj.weight"] = r.proj.weight.detach().to(torch.float32).cpu().contiguous()
        sd[f"{name}.scale"] = r.scale.detach().to(torch.float32).cpu().contiguous()
        sd[f"{name}.per_expert_scale"] = r.per_expert_scale.detach().to(torch.float32).cpu().contiguous()
    save_file(sd, str(out / "router.safetensors"), metadata={"mask": a.mask, "base": a.model})
    if loras:
        ld = {}
        for name, l in loras.items():
            ld[f"{name}.lora_A"] = l.A.detach().cpu().contiguous()
            ld[f"{name}.lora_B"] = l.B.detach().cpu().contiguous()
        save_file(ld, str(out / "lora.safetensors"), metadata={"rank": str(a.lora_rank), "alpha": str(a.lora_alpha or a.lora_rank)})
    metrics["train_secs"] = round(time.time() - t0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"saved {out / 'router.safetensors'} ({len(sd)} tensors)")


if __name__ == "__main__":
    main()
