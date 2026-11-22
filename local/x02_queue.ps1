# X02 queue: relink sp-daemon with the expert mask, verify it, then score three masks vs the stock-k8 baseline.
# Log: results\X02\queue.log. Each mask run is compared, committed and pushed as it lands.
$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$eng = "D:\F\shannon-prime-repos\shannon-prime-kairos\engine"
New-Item -ItemType Directory -Force "$root\results\X02" | Out-Null
$log = "$root\results\X02\queue.log"
function Say($m) { "$(Get-Date -Format s)  $m" | Add-Content $log }
function Push($what) {
  git add -A
  git commit -q -m "X02: $what`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzm7sQkA4ANGVK6PHU4" *>> $log
  git push origin main *>> $log
}
Say "waiting for the generic rescore + its finisher"
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'score_engine|_genchat_finish' }) { Start-Sleep 30 }

Say "relinking sp-daemon"
(Get-Item "$eng\tools\sp_daemon\src\main.rs").LastWriteTime = Get-Date
cmd.exe /c "`"$eng\build-wirecuda.bat`"" *> "$root\results\X02\build.log"
if (-not (Select-String "$root\results\X02\build.log" -Pattern 'EXITCODE=0' -Quiet)) { Say "BUILD FAILED - stopping"; exit 1 }
$exe = Get-Item "$eng\tools\sp_daemon\target-wirecuda\release\sp-daemon.exe"
Say "built $($exe.LastWriteTime)"

$m = "$root\results\X02\masks"
Say "verify 1: rare88 never routed (trace)"
python -u local\x01_calib_trace.py --set code --max-docs 3 --out results\X02\verify-rare88 --env "SP_G4_EXPERT_MASK=$m\rare88.txt" *> results\X02\verify-rare88.log
$v = python -c "import numpy as np; c=np.load(r'results/X02/verify-rare88/code.npz')['counts']; pairs=[tuple(map(int,l.split())) for l in open(r'results/X02/masks/rare88.txt') if l[0].isdigit()]; print(int(sum(c[l,e] for l,e in pairs)), int(c.sum()))"
$on = Select-String results\X02\verify-rare88\code\boot.log, results\X02\verify-rare88\code\daemon.log -Pattern 'EXPERT MASK ON: 88' -List -EA SilentlyContinue
Say "masked-expert selections / all selections: $v ; mask banner: $([bool]$on)"
if (-not $on -or -not ($v -match '^0 [1-9]')) { Say "VERIFY 1 FAILED - stopping"; exit 1 }

Say "verify 2: no mask = byte-identical to last night"
python -u local\score_engine.py --set primer --match gen: --max-docs 4 --tag x02-nomask-check *> results\X02\verify-nomask.log
$same = python -c "import numpy as np; a=np.load(r'results/SCORE/smoke-gen-fixed/primer.npz'); b=np.load(r'results/SCORE/x02-nomask-check/primer.npz'); print(all(np.array_equal(a[k],b[k]) for k in a.files))"
Say "no-mask identical: $same"
if ($same -ne 'True') { Say "VERIFY 2 FAILED - stopping"; exit 1 }
Push "engine expert mask verified (rare88 never routed; no-mask byte-identical)"

foreach ($k in 'rare88', 'random88', 'code59') {
  Say "scoring mask $k"
  python -u local\score_engine.py --set companion --set primer --set code --set generic --chat-wrap --tag "x02-$k" --top-k 32 --env "SP_G4_EXPERT_MASK=$m\$k.txt" *> "results\X02\score_$k.log"
  Say "$k exit $LASTEXITCODE"
  $done = @('rare88', 'random88', 'code59') | Where-Object { Test-Path "results\SCORE\x02-$_\summary.json" }
  python local\x02_compare.py @done *>> $log
  Push "mask $k scored vs stock-k8"
}
Say "done"
