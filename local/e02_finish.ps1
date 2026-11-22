# E02 finisher: wait for the Primer generator, rebuild the primer set, stop the E02 llama-server,
# update the Primer line in results/E02/NOTES.md, commit and push. Launched detached; logs to results/E02/finish.log.
$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$log = "$root\results\E02\finish.log"
function Say($m) { "$(Get-Date -Format s)  $m" | Add-Content $log }
Say "waiting for e02_gen_primer.py"
while (Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'e02_gen_primer' }) { Start-Sleep 60 }
Say "generator finished: $((Get-Content results\E02\gen_primer.log -Tail 1))"
python local\e02_build_sets.py --only primer *>> $log
$srv = Get-Content results\E02\server.pid -EA SilentlyContinue
if ($srv) { Stop-Process -Id ([int]$srv) -EA SilentlyContinue; Say "stopped llama-server $srv" }
$m = Get-Content data\calib\manifest.json -Raw | ConvertFrom-Json
$line = "- **primer (final):** calib $($m.primer.calib.tokens) tokens / $($m.primer.calib.docs) docs, eval $($m.primer.eval.tokens) tokens / $($m.primer.eval.docs) docs (built $($m.primer.built))."
Add-Content results\E02\NOTES.md "`n$line"
git add -A
git commit -q -m "E02: primer set final (generated pages complete)`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzm7sQkA4ANGVK6PHU4"
git push origin main *>> $log
Say "done"
