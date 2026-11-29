export HF_HOME=/workspace/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/g4
for lr in 1e-4 2e-5; do
  python -u scripts/r03_heal.py --mask results/X02/masks/traffic-g1152.txt --tag probe-g1152-lr$lr --epochs 0.22 --lr $lr --warmup 10 --eval-every 30 --max-eval-docs 6 > probe_$lr.log 2>&1
done
echo PROBEDONE > probe_done.flag