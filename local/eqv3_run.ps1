$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$env:SCORE_MODEL = "C:/Temp/g4retx/gemma4-26b-a4b-hauhau-retx.sp-model"
python -u local\score_engine.py --set companion --max-docs 4 --tag eqv-retx-mask --top-k 8 --env "SP_G4_EXPERT_MASK=$root\results\X02\masks\comp-u15.txt" *> results\X02\eqv_retx.log
python "$env:TEMP\eqv2.py" *> results\X02\eqv2_result.txt