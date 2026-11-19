# E01 quality harness: baseline logits + KL divergence for runtime knobs (llama.cpp).
# Usage: powershell -ExecutionPolicy Bypass -File local\e01_quality.ps1 -Model <gguf> -Tag hauhau [-Ks 4,6,10]
# Writes results\E01\<tag>_*.log and a KL base file (~0.5 MB per evaluated token; 4096 tokens ~ 2 GB).
param(
  [Parameter(Mandatory=$true)][string]$Model,
  [Parameter(Mandatory=$true)][string]$Tag,
  [int[]]$Ks = @(4,6,10),
  [string]$Text = "",
  [int]$Ctx = 1024,
  [int]$Chunks = 4,
  [int]$Ncmoe = 14,
  [string]$Llama = "D:\F\shannon-prime-repos\llama-cpp-b11963-cuda"
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $Text) { $Text = "$root\data\eval\wiki_head64k.txt" }
$out = "$root\results\E01"
$base = "$out\kl_base_$Tag.bin"
$common = @("-m", $Model, "-f", $Text, "-c", "$Ctx", "--chunks", "$Chunks", "-ngl", "99", "-ncmoe", "$Ncmoe")

"[$(Get-Date -f s)] base k=8" | Out-File "$out\${Tag}_progress.txt" -Encoding utf8
& "$Llama\llama-perplexity.exe" @common --kl-divergence-base $base *> "$out\${Tag}_k8_base.log"

foreach ($k in $Ks) {
  "[$(Get-Date -f s)] k=$k" | Out-File "$out\${Tag}_progress.txt" -Append -Encoding utf8
  & "$Llama\llama-perplexity.exe" @common --kl-divergence --kl-divergence-base $base `
      --override-kv "gemma4.expert_used_count=int:$k" *> "$out\${Tag}_k${k}_kl.log"
}
"[$(Get-Date -f s)] DONE" | Out-File "$out\${Tag}_progress.txt" -Append -Encoding utf8
