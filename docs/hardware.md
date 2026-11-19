# Hardware plan

## beast (local)

- GPU: NVIDIA RTX 2060, 12 GB (Turing, sm_75)
  - No native bf16 → use fp16/fp32 in PyTorch; no FlashAttention 2.
  - Fine for: llama.cpp inference of 26B A4B with routed experts on CPU, top-k / expert-mask sweeps through llama.cpp overrides, config-only architecture inspection, pipeline tests on a randomly initialised 2-layer Gemma 4 MoE, analysis and plotting.
  - Not for: anything that loads 26B A4B in PyTorch (bf16 weights ≈ 50 GB).
- RAM: 32 GB → Q4_K_M GGUF (~16 GB) fits with experts in system RAM.
- OS: Windows; gh + hf CLIs authenticated (GitHub: nihilistau, HF: KnackAU).

## RunPod

Prices (Community Cloud, per-second billing, checked Nov 2026; verify before launching):

| GPU | VRAM | ~$/hr | Use |
|---|---|---|---|
| RTX A6000 | 48 GB | 0.33 | 4-bit 26B profiling, small LoRA |
| L40S | 48 GB | 0.79 | 4-bit 26B work, head ablations |
| A100 80GB | 80 GB | 1.19–1.39 | bf16 26B forward passes, router tuning |
| H100 PCIe/SXM | 80 GB | 1.99–2.69 | training runs (ESFT, attention LoRA, Engram) |

Rule of thumb: prototype every script on beast (tiny random model) first, then rent only for the real pass.
Use a network volume for the HF cache so the 50 GB model download happens once.
