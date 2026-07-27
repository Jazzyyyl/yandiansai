param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Data = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$Split = "train",
  [int]$ImgSz = 576,
  [string]$RegMaxValues = "8,12,16",
  [double]$RpRange = 15.0,
  [string]$Modes = "linear,log,quantile,hybrid",
  [int]$SampleLimit = 0,
  [string]$Tag = "train10k_img576"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "docs/report" | Out-Null

& $Python "src/analysis/d3_dfl_center_search.py" `
  --data $Data `
  --split $Split `
  --imgsz $ImgSz `
  --regmax-values $RegMaxValues `
  --rp-range $RpRange `
  --modes $Modes `
  --sample-limit $SampleLimit `
  --json "results/json/d3_dfl_center_search_${Tag}.json" `
  --csv "results/raw_csv/d3_dfl_center_search_${Tag}.csv" `
  --md "docs/report/d3_dfl_center_search_${Tag}.md"

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[D3] DFL center search ready: docs/report/d3_dfl_center_search_${Tag}.md"

