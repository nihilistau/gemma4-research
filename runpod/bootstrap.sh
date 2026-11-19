#!/usr/bin/env bash
# RunPod pod bootstrap for gemma4-research.
# Template: RunPod PyTorch 2.x (CUDA 12.x). Attach a network volume at /workspace (>= 120 GB).
# Pod env vars to set: HF_TOKEN, GH_TOKEN (fine-grained, read/write on nihilistau/gemma4-research)
set -euo pipefail

export HF_HOME=/workspace/hf_cache
mkdir -p "$HF_HOME"
cd /workspace

if [ ! -d gemma4-research ]; then
  git clone "https://x-access-token:${GH_TOKEN}@github.com/nihilistau/gemma4-research.git"
fi
cd gemma4-research
git pull --ff-only

pip install -q -r requirements.txt
hf auth login --token "$HF_TOKEN" --add-to-git-credential || true

# model download lands on the network volume once (~50 GB bf16)
hf download google/gemma-4-26B-A4B-it --exclude "*.gguf" >/dev/null

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/inspect_model.py
echo "ready: run an experiment, e.g. python scripts/profile_experts.py --calib data/calib"
echo "when done: git add results/ && git commit -m 'results: <id>' && git push   (then STOP the pod)"
