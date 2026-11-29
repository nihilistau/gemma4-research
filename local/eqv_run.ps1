$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$log = "$root\results\X02\eqv.log"
function Say($t) { "$(Get-Date -Format s)  $t" | Add-Content $log -Encoding utf8 }
while (-not (Select-String "$root\results\X02\queue_e.log" -Pattern '  done' -Quiet)) { Start-Sleep 30 }
Say "equivalence: hauhau + comp-u15 mask vs physically pruned hauhau (companion, 4 docs)"
$env:SCORE_MODEL = "D:/F/shannon-prime-repos/models/gemma4-26b-a4b-hauhau.sp-model"
python -u local\score_engine.py --set companion --max-docs 4 --tag eqv-hauhau-mask --top-k 8 --env "SP_G4_EXPERT_MASK=$root\results\X02\masks\comp-u15.txt" *> results\X02\eqv_mask.log
$env:SCORE_MODEL = "D:/F/shannon-prime-repos/models/gemma4-26b-a4b-hauhau-comp-u15.sp-model"
python -u local\score_engine.py --set companion --max-docs 4 --tag eqv-pruned --top-k 8 *> results\X02\eqv_pruned.log
$env:SCORE_MODEL = "D:/F/shannon-prime-repos/models/gemma4-26b-a4b-hauhau.sp-model"
python -u local\score_engine.py --set companion --max-docs 4 --tag eqv-hauhau-full --top-k 8 *> results\X02\eqv_full.log
$py = @"
import numpy as np
a=np.load('results/SCORE/eqv-hauhau-mask/companion.npz'); b=np.load('results/SCORE/eqv-pruned/companion.npz'); c=np.load('results/SCORE/eqv-hauhau-full/companion.npz')
for n in range(4):
    la,lb,lc=a[f'{n}_lp'],b[f'{n}_lp'],c[f'{n}_lp']; m=a[f'{n}_mask']
    print(f'doc{n}: tok {len(la)} | pruned vs mask: max|d| {np.abs(la-lb).max():.5f} top1-agree {(a[f"{n}_top_id"][:,0]==b[f"{n}_top_id"][:,0]).mean()*100:.2f}% | NLL(model) full {-lc[m].mean():.4f} mask {-la[m].mean():.4f} pruned {-lb[m].mean():.4f}')
"@
python -c $py *>> $log
Say "done"