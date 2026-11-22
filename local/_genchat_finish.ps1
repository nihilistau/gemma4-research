$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'score_engine' }) { Start-Sleep 30 }
$g = (Get-Content results\SCORE\stock-k8-genchat\summary.json -Raw | ConvertFrom-Json).sets.generic
$n = "results\SCORE\stock-k8\NOTES.md"
$t = Get-Content $n -Raw
$row = "| generic (chat-wrapped) | {0:N0} | {1:N3} | {2:N2} | the reference to use for generic (``../stock-k8-genchat/``) |" -f $g.model_tokens, $g.nll_model, $g.ppl_model
$t = $t -replace '\| generic \(chat-wrapped\) \| see[^\n]*', $row
Set-Content $n $t -Encoding utf8 -NoNewline
git add -A
git commit -q -m "X01 calib notes, engine baseline notes, generic baseline rescored chat-wrapped`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzm7sQkA4ANGVK6PHU4"
git push origin main *> results\genchat_push.log
