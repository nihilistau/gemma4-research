$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$log = "$root\results\X02\queue_c.log"
function Say($t) { "$(Get-Date -Format s)  $t" | Add-Content $log -Encoding utf8 }
Say "scoring g384-code59"
python -u local\score_engine.py --set companion --set primer --set code --chat-wrap --tag "x02-g384-code59" --top-k 32 --env "SP_G4_EXPERT_MASK=$root\results\X02\masks\g384-code59.txt" *> "results\X02\score_g384-code59.log"
Say "exit $LASTEXITCODE"
$done = 'rare88','random88','code59','traffic-q192','traffic-g192','traffic-q384','traffic-g384','reap50-amd','random-q192','random-q384','g384-code59' | Where-Object { Test-Path "results\SCORE\x02-$_\summary.json" }
python local\x02_compare.py @done *>> $log
git add -A *>> $log
git commit -q -m "X02c: g384+code59 companion/Primer workload mask scored`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzogtpZ4vNKg2vT3tty" *>> $log
git push -q origin main *>> $log
Say "done"