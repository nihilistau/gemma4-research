# E01b: E01 quality rerun on the E02 eval sets with a special-token-aware llama-perplexity.
# 1) clone llama.cpp b11963 to C: and patch tools/perplexity (parse_special=true on the perplexity + KL tokenize)
# 2) wait for the E02 Primer finisher (GPU) and for results\E02\gpu.lock to go (ignored if older than 3 h)
# 3) build llama-perplexity (CUDA 12.4, sm_75, Ninja)
# 4) per model x eval set: k=8 base logits, then KL for k=4,6,10 (ctx 2048, 8 chunks; base on C: temp, deleted per set)
# 5) results\E01b\summary.md, commit + push.  Log: results\E01b\chain.log
$ErrorActionPreference = "Continue"
$root = "D:\Files\Projects\Gemma4-Research"; Set-Location $root
$out = "$root\results\E01b"; New-Item -ItemType Directory -Force $out | Out-Null
$log = "$out\chain.log"; function Say($m) { "$(Get-Date -Format s)  $m" | Add-Content $log }
$src = "C:\Projects\llama-cpp-b11963-ppl"
$models = [ordered]@{ stock = "D:\Files\Models\Gemma4\stock-qat\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf";
                      hauhau = "D:\Files\Models\Mine\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf" }
$sets = [ordered]@{ companion = "data\eval\companion\eval.txt"; primer = "data\eval\primer\eval.txt"; code = "data\eval\code\eval.txt";
                    generic = "data\eval\generic\eval.txt"; generic_chat = "data\eval\generic\eval.chat.txt" }

Say "start"
if (-not (Test-Path "$src\tools\perplexity\perplexity.cpp")) {
  git clone --depth 1 --branch b11963 https://github.com/ggml-org/llama.cpp $src *>> $log
}
$pp = "$src\tools\perplexity\perplexity.cpp"; $t = Get-Content $pp -Raw
$old = 'common_tokenize(ctx, params.prompt, true);'; $new = 'common_tokenize(ctx, params.prompt, true, /*parse_special=*/true);'
$n = ([regex]::Matches($t, [regex]::Escape($old))).Count
if ($n -ne 2 -and -not $t.Contains($new)) { Say "PATCH FAILED: expected 2 matches, found $n"; exit 1 }
if ($n -eq 2) { Set-Content $pp $t.Replace($old, $new) -NoNewline -Encoding utf8; Say "patched 2 tokenize calls" }

Say "waiting for E02 finisher + gpu.lock"
while ($true) {
  $busy = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'e02_gen_primer|e02_finish\.ps1' }
  $lock = Get-Item "$root\results\E02\gpu.lock" -EA SilentlyContinue
  if ($lock -and ((Get-Date) - $lock.LastWriteTime).TotalHours -gt 3) { $lock = $null }
  if (-not $busy -and -not $lock) { break }
  Start-Sleep 60
}

Say "building llama-perplexity"
$nvcc = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/bin/nvcc.exe"
# vcvars64 first: from a plain shell CMake's link step picks up MinGW's rc.exe off PATH and the
# CUDA compiler test fails (2026-11-22). Fresh build dir so that cache is not reused.
$vcv = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$bld = "$src\build-vc"
$bat = "$env:TEMP\e01b_build.cmd"
@"
call "$vcv"
cmake -S "$src" -B "$bld" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "-DCMAKE_CUDA_COMPILER=$nvcc" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF || exit /b 1
cmake --build "$bld" --target llama-perplexity -j 8
"@ | Set-Content $bat -Encoding ascii
cmd.exe /c $bat *>> $log
$exe = Get-ChildItem $bld -Recurse -Filter llama-perplexity.exe | Select-Object -First 1
if (-not $exe) { Say "BUILD FAILED (see log)"; exit 1 }
Say "built $($exe.FullName)"

$base = "$env:TEMP\e01b_kl_base.bin"
foreach ($m in $models.Keys) { foreach ($s in $sets.Keys) {
  $common = @("-m", $models[$m], "-f", "$root\$($sets[$s])", "-c", "2048", "--chunks", "8", "-ngl", "99", "-ncmoe", "14")
  Say "$m/$s base"
  & $exe.FullName @common --kl-divergence-base $base *> "$out\${m}_${s}_k8_base.log"
  foreach ($k in 4, 6, 10) {
    & $exe.FullName @common --kl-divergence --kl-divergence-base $base --override-kv "gemma4.expert_used_count=int:$k" *> "$out\${m}_${s}_k${k}_kl.log"
  }
  Remove-Item $base -EA SilentlyContinue
} }

$rows = @("| model | set | PPL k=8 | k | mean KLD | same top-1 | PPL(Q) |", "|---|---|---|---|---|---|---|")
foreach ($m in $models.Keys) { foreach ($s in $sets.Keys) {
  $b = Select-String "$out\${m}_${s}_k8_base.log" -Pattern 'Final estimate: PPL = ([\d\.]+)' | Select-Object -Last 1
  $ppl = if ($b) { $b.Matches[0].Groups[1].Value } else { "?" }
  foreach ($k in 4, 6, 10) {
    $f = "$out\${m}_${s}_k${k}_kl.log"
    $kl = (Select-String $f -Pattern 'Mean\s+KLD:\s+([\d\.\-e]+)' | Select-Object -Last 1)
    $tp = (Select-String $f -Pattern 'Same top p:\s+([\d\.]+)' | Select-Object -Last 1)
    $pq = (Select-String $f -Pattern 'Mean PPL\(Q\)\s*:\s*([\d\.]+)' | Select-Object -Last 1)
    $g = { param($x) if ($x) { $x.Matches[0].Groups[1].Value } else { "?" } }
    $rows += "| $m | $s | $ppl | $k | $(& $g $kl) | $(& $g $tp) | $(& $g $pq) |"
  }
} }
@("# E01b — top-k quality on the E02 eval sets", "", "llama-perplexity b11963 patched to parse special tokens; ctx 2048 x 8 chunks per set; -ncmoe 14. Built $(Get-Date -Format s).", "") + $rows | Set-Content "$out\summary.md" -Encoding utf8
Say "summary written"
git add -A; git commit -q -m "E01b: top-k quality rerun on E02 eval sets (special-token-aware perplexity)`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_016MRYzm7sQkA4ANGVK6PHU4" *>> $log
git push origin main *>> $log
Say "done"
