# RunPod workflow

1. Create a network volume (120+ GB) in one region; always launch pods in that region.
2. Launch a pod from the PyTorch template with the GPU the experiment card names, volume at `/workspace`, env `HF_TOKEN` + `GH_TOKEN`.
3. `bash /workspace/gemma4-research/runpod/bootstrap.sh` (first time: `curl` it from GitHub raw with the token, or paste it).
4. Run the experiment command from its dashboard card. Outputs go to `results/<id>/`.
5. Commit + push results, then **stop the pod** (billing is per second; the volume keeps the cache).
6. Add a log line and a verdict on the dashboard.

Spend guide: profiling and ablations are forward-only (A6000/L40S, a few dollars). Training runs (router tuning, ESFT, attention LoRA, Engram) go on A100/H100.
