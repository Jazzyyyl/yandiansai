param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$RootDir = "datasets/coco2017",
  [int]$Count = 2000,
  [int]$Seed = 20260610,
  [string]$Name = "train2017_2k"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "datasets/coco2017/subsets", "results/logs" | Out-Null

& $Python "src/data/d3_prepare_coco_train_subset.py" `
  --root $RootDir `
  --count $Count `
  --seed $Seed `
  --name $Name

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[D3] COCO subset ready: datasets/coco2017/coco_${Name}.yaml"

