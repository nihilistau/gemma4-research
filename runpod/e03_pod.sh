#!/usr/bin/env bash
# E03 on the pod: bf16 QAT -> GGUF, imatrix from the E02 calib text, experts-only low-bit variants,
# KL vs the bf16 reference on the E02 eval sets (llama-perplexity b11963, parse_special patch, ctx 2048 x 8 chunks).
# Log: /workspace/e03/e03.log ; results: /workspace/e03/results.md
set -u
export HF_HOME=/workspace/hf
W=/workspace/e03; mkdir -p $W; cd /workspace
log() { echo "$(date +%H:%M:%S) $*" | tee -a $W/e03.log; }

log "deps"
pip install -q torch==2.6.0 transformers==5.20.2 sentencepiece protobuf safetensors numpy gguf cmake ninja >> $W/pip.log 2>&1
pip uninstall -y -q torchvision torchaudio >> $W/pip.log 2>&1

if [ ! -x /workspace/llama.cpp/build/bin/llama-perplexity ]; then
  log "build llama.cpp b11963 (CUDA sm_80)"
  [ -d llama.cpp ] || git clone -q --depth 1 --branch b11963 https://github.com/ggml-org/llama.cpp llama.cpp
  sed -i 's|common_tokenize(ctx, params.prompt, true);|common_tokenize(ctx, params.prompt, true, /*parse_special=*/true);|g' llama.cpp/tools/perplexity/perplexity.cpp
  grep -c "parse_special=\*/true" llama.cpp/tools/perplexity/perplexity.cpp | xargs -I{} echo "parse_special patches: {}" >> $W/e03.log
  cmake -S llama.cpp -B llama.cpp/build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >> $W/build.log 2>&1
  cmake --build llama.cpp/build --target llama-quantize llama-imatrix llama-perplexity -j 10 >> $W/build.log 2>&1 || { log "BUILD FAILED"; exit 1; }
fi
B=/workspace/llama.cpp/build/bin

SNAP=$(ls -d $HF_HOME/hub/models--google--gemma-4-26B-A4B-it-qat-q4_0-unquantized/snapshots/* | head -1)
if [ ! -f $W/g4-bf16.gguf ]; then
  log "convert $SNAP -> bf16 gguf"
  python llama.cpp/convert_hf_to_gguf.py "$SNAP" --outtype bf16 --outfile $W/g4-bf16.gguf >> $W/convert.log 2>&1 || { log "CONVERT FAILED"; tail -20 $W/convert.log >> $W/e03.log; exit 1; }
fi

cat /workspace/g4/data/text/calib_*.txt > $W/calib.txt
if [ ! -f $W/imatrix.dat ]; then
  log "imatrix (ctx 2048, 160 chunks)"
  $B/llama-imatrix -m $W/g4-bf16.gguf -f $W/calib.txt -o $W/imatrix.dat -c 2048 --chunks 160 -ngl 99 --parse-special >> $W/imatrix.log 2>&1 \
    || $B/llama-imatrix -m $W/g4-bf16.gguf -f $W/calib.txt -o $W/imatrix.dat -c 2048 --chunks 160 -ngl 99 >> $W/imatrix.log 2>&1
fi

q() {  # name, extra args...
  local n=$1; shift
  [ -f $W/g4-$n.gguf ] || { log "quantize $n"; $B/llama-quantize --imatrix $W/imatrix.dat "$@" $W/g4-bf16.gguf $W/g4-$n.gguf Q4_K_M >> $W/quant_$n.log 2>&1; }
  ls -l $W/g4-$n.gguf | awk -v n=$n '{printf "size %s %.2f GB\n", n, $5/1e9}' >> $W/e03.log
}
q q4km
q exp-iq2xxs --tensor-type "ffn_gate_up_exps=iq2_xxs" --tensor-type "ffn_down_exps=iq4_nl"
q exp-iq1m   --tensor-type "ffn_gate_up_exps=iq1_m"   --tensor-type "ffn_down_exps=iq4_nl"
q exp-iq1s   --tensor-type "ffn_gate_up_exps=iq1_s"   --tensor-type "ffn_down_exps=iq4_nl"
q exp-q2k    --tensor-type "ffn_gate_up_exps=q2_k"    --tensor-type "ffn_down_exps=iq4_nl"

echo "| set | model | PPL | mean KLD | same top-1 |" > $W/results.md; echo "|---|---|---|---|---|" >> $W/results.md
for s in companion primer code generic_chat; do
  f=/workspace/g4/data/text/eval_$s.txt
  C="-f $f -c 2048 --chunks 8 -ngl 99"
  log "base bf16 $s"
  $B/llama-perplexity -m $W/g4-bf16.gguf $C --kl-divergence-base $W/base_$s.bin > $W/ppl_bf16_$s.log 2>&1
  ppl=$(grep -oE "Final estimate: PPL = [0-9.]+" $W/ppl_bf16_$s.log | grep -oE "[0-9.]+$")
  echo "| $s | bf16 | $ppl | 0 | 100 |" >> $W/results.md
  for n in q4km exp-q2k exp-iq2xxs exp-iq1m exp-iq1s; do
    [ -f $W/g4-$n.gguf ] || continue
    log "KL $n $s"
    $B/llama-perplexity -m $W/g4-$n.gguf $C --kl-divergence --kl-divergence-base $W/base_$s.bin > $W/kl_${n}_$s.log 2>&1
    kld=$(grep -E "^Mean +KLD" $W/kl_${n}_$s.log | awk '{print $3}')
    top=$(grep -E "^Same top p" $W/kl_${n}_$s.log | awk '{print $4}')
    pq=$(grep -E "^Mean +PPL\(Q\)" $W/kl_${n}_$s.log | awk '{print $3}')
    echo "| $s | $n | $pq | $kld | $top |" >> $W/results.md
  done
  rm -f $W/base_$s.bin
done
grep -hE "converting to|fallback|requires|cannot|incompatible" $W/quant_*.log | sort | uniq -c | head -20 > $W/quant_notes.txt
log "E03 DONE"
