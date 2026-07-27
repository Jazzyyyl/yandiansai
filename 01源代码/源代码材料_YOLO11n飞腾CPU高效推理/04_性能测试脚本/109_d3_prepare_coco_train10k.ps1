param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$RootDir = "datasets/coco2017",
  [int]$Count = 10000,
  [int]$Seed = 20260610,
  [string]$Name = "train2017_10k",
  [int]$DownloadWorkers = 12,
  [switch]$NoDownload
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "datasets/coco2017/subsets", "results/logs" | Out-Null

$argsList = @(
  "src/data/d3_prepare_coco_train_subset.py",
  "--root", $RootDir,
  "--count", [string]$Count,
  "--seed", [string]$Seed,
  "--name", $Name,
  "--download-workers", [string]$DownloadWorkers
)

if ($NoDownload) {
  $argsList += "--no-download"
}

& $Python @argsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[D3] COCO train subset ready: datasets/coco2017/coco_${Name}.yaml"

