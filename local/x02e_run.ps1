$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$log = "$root\results\X02\queue_e.log"
function Say($t) { "$(Get-Date -Format s)  $t" | Add-Content $log -Encoding utf8 }
Say "scoring comp-u15"
python -u local\score_engine.py --set companion --set primer --chat-wrap --tag "x02-comp-u15" --top-k 32 --env "SP_G4_EXPERT_MASK=$root\results\X02\masks\comp-u15.txt" *> "results\X02\score_comp-u15.log"
Say "exit $LASTEXITCODE"
$done = 'rare88','random88','code59','traffic-q192','traffic-g192','traffic-q384','traffic-g384','reap50-amd','random-q192','random-q384','g384-code59','g768-code59','g1152-code59','traffic-g768','traffic-g1152','comp-u15' | Where-Object { Test-Path "results\SCORE\x02-$_\summary.json" }
python local\x02_compare.py @done *>> $log
Say "done"