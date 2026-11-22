# After E01b: engine baseline over all eval sets, then X01 routing traces over all calib sets. GPU jobs, one at a time.
# Log: results\after_e01b.log
$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$log = "$root\results\after_e01b.log"
function Say($m) { "$(Get-Date -Format s)  $m" | Add-Content $log }
Say "waiting for e01b_chain"
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'e01b_chain' }) { Start-Sleep 60 }
Say "E01b finished: $((Get-Content results\E01b\chain.log -Tail 1))"
Say "engine baseline (stock-k8) on eval sets"
python -u local\score_engine.py --set companion --set primer --set code --set generic --tag stock-k8 --top-k 32 *> results\score_stock_k8.log
Say "baseline exit $LASTEXITCODE"
Say "X01 calib trace"
python -u local\x01_calib_trace.py *> results\x01_calib.log
Say "x01 exit $LASTEXITCODE"
git add -A
git commit -q -m "Engine baseline (stock-k8, /v1/score) on E02 eval sets + X01 routing traces on E02 calib sets`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzm7sQkA4ANGVK6PHU4" *>> $log
git push origin main *>> $log
Say "done"
