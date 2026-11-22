# Unattended E01 + X01-local queue for beast.
# Waits for the machine to be quiet (no compiler jobs, GPU not held by sp-daemon), then runs:
#   1. E01 quality (KL vs top-k) on the HauhauCS GGUF
#   2. waits for the stock QAT GGUF download, then llama-bench + E01 quality on it
#   3. X01-local routing traces on the stock .sp-model (wiki prose vs code)
# Progress: results\E01\queue.log
$ErrorActionPreference = "Continue"
$root  = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$log   = "$root\results\E01\queue.log"
$llama = "D:\F\shannon-prime-repos\llama-cpp-b11963-cuda"
$hau   = "D:\Files\Models\Mine\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
$stock = "D:\Files\Models\Gemma4\stock-qat\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
function Log($m) { "[$(Get-Date -f s)] $m" | Out-File $log -Append -Encoding utf8 }
function WaitQuiet {
  while ($true) {
    # Busy = compilers, sp-daemon, or a llama-server holding a Gemma model / >4 GB of VRAM.
    # (Small CPU-only llama-servers such as the LFM/embedding ones don't count.)
    $busy = @(Get-Process cc1plus, g++, cl, nvcc, sp-daemon -ErrorAction SilentlyContinue)
    $busy += @(Get-CimInstance Win32_Process -Filter "name='llama-server.exe'" | Where-Object { $_.CommandLine -match '(?i)gemma' })
    $vramMiB = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1)
    if ($vramMiB -gt 4096) { $busy += "gpu" }
    $availGB = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue / 1024
    if ($busy.Count -eq 0 -and $availGB -gt 16) { return }
    Start-Sleep 60
  }
}
Set-Location $root
Log "queue start"

WaitQuiet; Log "E01 quality: hauhau"
& powershell -ExecutionPolicy Bypass -File "$root\local\e01_quality.ps1" -Model $hau -Tag hauhau
Log "E01 quality: hauhau done"
# KL base files are ~2 GB each and D: is tight; drop the hauhau one once its runs are done.
Remove-Item "$root\results\E01\kl_base_hauhau.bin" -ErrorAction SilentlyContinue

Log "waiting for stock GGUF"
while (-not (Test-Path $stock) -or (Get-Process hf -ErrorAction SilentlyContinue)) { Start-Sleep 60 }
WaitQuiet; Log "E01 bench: stock"
& "$llama\llama-bench.exe" -m $stock -ngl 99 -ncmoe 14 -p 512 -n 128 -r 2 -o md *> "$root\results\E01\bench_stock.md"
WaitQuiet; Log "E01 quality: stock"
& powershell -ExecutionPolicy Bypass -File "$root\local\e01_quality.ps1" -Model $stock -Tag stock
Log "E01 quality: stock done"

WaitQuiet; Log "X01-local trace"
& python "$root\local\x01_engine_trace.py" --corpus "wiki=$root\data\eval\wiki_head64k.txt" `
    --corpus "code=D:\F\shannon-prime-repos\kairos-engine\src" --max-docs 12 *> "$root\results\E01\x01_local.log"
Log "X01-local done"
Log "QUEUE DONE"

