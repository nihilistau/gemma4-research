# X02d: find the knee. Workload builds (companion+primer) first, then plain global cutoffs on all four sets.
$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$log = "$root\results\X02\queue_d.log"
function Say($t) { "$(Get-Date -Format s)  $t" | Add-Content $log -Encoding utf8 }
function WaitQuiet {
  while ($true) {
    $busy = @(Get-Process sp-daemon, llama-perplexity, cc1plus, nvcc -ErrorAction SilentlyContinue).Count
    $vram = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if ($busy -eq 0 -and $vram -lt 3000) { return }
    Start-Sleep 60
  }
}
$runs = @(
  @{k='g768-code59';   sets=@('companion','primer')},
  @{k='g1152-code59';  sets=@('companion','primer')},
  @{k='traffic-g768';  sets=@('companion','primer','code','generic')},
  @{k='traffic-g1152'; sets=@('companion','primer','code','generic')}
)
$all = 'rare88','random88','code59','traffic-q192','traffic-g192','traffic-q384','traffic-g384','reap50-amd','random-q192','random-q384','g384-code59','g768-code59','g1152-code59','traffic-g768','traffic-g1152'
Say "X02d start"
foreach ($r in $runs) {
  WaitQuiet
  $k = $r.k; Say "scoring $k on $($r.sets -join ',')"
  $sa = @(); foreach ($x in $r.sets) { $sa += '--set'; $sa += $x }
  python -u local\score_engine.py @sa --chat-wrap --tag "x02-$k" --top-k 32 --env "SP_G4_EXPERT_MASK=$root\results\X02\masks\$k.txt" *> "results\X02\score_$k.log"
  Say "$k exit $LASTEXITCODE"
  $done = $all | Where-Object { Test-Path "results\SCORE\x02-$_\summary.json" }
  python local\x02_compare.py @done *>> $log
  git add -A *>> $log
  git commit -q -m "X02d: mask $k scored vs stock-k8`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzogtpZ4vNKg2vT3tty" *>> $log
  git push -q origin main *>> $log
}
Say "X02d done"