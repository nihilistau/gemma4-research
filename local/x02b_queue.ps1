# X02b queue: score the grown masks vs the stock-k8 engine baseline, one at a time, pushing each result.
# Waits before every run until the GPU is free (no sp-daemon, <3 GB VRAM used) and no big compile.
# Log: results\X02\queue_b.log
$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$log = "$root\results\X02\queue_b.log"
$m = "$root\results\X02\masks"
$env:PYTHONIOENCODING = "utf-8"
function Say($t) { "$(Get-Date -Format s)  $t" | Add-Content $log -Encoding utf8 }
function Push($what) {
  git add -A *>> $log
  git commit -q -m "X02b: $what`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzogtpZ4vNKg2vT3tty" *>> $log
  git push -q origin main *>> $log
}
function WaitQuiet {
  # Kairos CPU sidecars (llama-server -ngl 0) are fine; wait on Shannon's daemon, GPU memory and compiles
  while ($true) {
    $busy = @(Get-Process sp-daemon, llama-perplexity, cc1plus, nvcc -ErrorAction SilentlyContinue).Count
    $vram = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if ($busy -eq 0 -and $vram -lt 3000) { return }
    Start-Sleep 60
  }
}
Say "X02b start"
Push "grown masks (q/g/random at 192 and 384, AMD reap50) + overlap"
$order = 'traffic-q192', 'traffic-g192', 'traffic-q384', 'traffic-g384', 'reap50-amd', 'random-q192', 'random-q384'
foreach ($k in $order) {
  WaitQuiet
  Say "scoring $k"
  python -u local\score_engine.py --set companion --set primer --set code --set generic --chat-wrap --tag "x02-$k" --top-k 32 --env "SP_G4_EXPERT_MASK=$m\$k.txt" *> "results\X02\score_$k.log"
  Say "$k exit $LASTEXITCODE"
  $done = @('rare88', 'random88', 'code59') + $order | Where-Object { Test-Path "results\SCORE\x02-$_\summary.json" }
  python local\x02_compare.py @done *>> $log
  Push "mask $k scored vs stock-k8"
}
Say "X02b done"
