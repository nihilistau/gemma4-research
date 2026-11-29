export HF_HOME=/workspace/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/g4
python -u scripts/r03_heal.py --mask results/X02/masks/traffic-g1152.txt --tag lora64-g1152 --epochs 2 --lora-rank 64 --lora-lr 2e-4 --router-lr 2e-5 --eval-every 100 > r03b_g1152.log 2>&1
python -u scripts/r03_heal.py --mask results/X02/masks/traffic-g768.txt --tag lora64-g768 --epochs 2 --lora-rank 64 --lora-lr 2e-4 --router-lr 2e-5 --eval-every 100 > r03b_g768.log 2>&1
echo ALLDONE > r03b_done.flag