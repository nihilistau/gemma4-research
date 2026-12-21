$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$log = "$root\results\X02\eqv2.log"
function Say($t) { "$(Get-Date -Format s)  $t" | Add-Content $log -Encoding utf8 }
$t = "D:\F\shannon-prime-repos\shannon-prime-kairos\engine\tools\sp_transcode\build\sp_transcode.exe"
$in = "D:\Files\Models\Mine\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
$o = "C:\Temp\g4retx\gemma4-26b-a4b-hauhau-retx"
Say "re-transcoding full hauhau with today's sp_transcode"
& $t $in "$o.sp-model" "$o.sp-tokenizer" --q4b --stream --verify *> results\X02\transcode_retx.log
Say "transcode exit $LASTEXITCODE"
$env:SCORE_MODEL = "$o.sp-model".Replace('\','/')
python -u local\score_engine.py --set companion --max-docs 4 --tag eqv-retx-mask --top-k 8 --env "SP_G4_EXPERT_MASK=$root\results\X02\masks\comp-u15.txt" *> results\X02\eqv_retx.log
python "$env:TEMP\eqv2.py" *>> $log
Say "done"