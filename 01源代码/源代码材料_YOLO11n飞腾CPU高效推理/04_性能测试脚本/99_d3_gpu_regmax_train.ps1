param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [int]$RegMax = 4,
  [int]$ImgSz = 576,
  [string]$Data = "coco8.yaml",
  [string]$Weights = "models/raw/yolo11n.pt",
  [int]$Epochs = 1,
  [int]$Batch = 8,
  [int]$Workers = 4,
  [string]$Device = "0",
  [int]$Seed = 20260610,
  [string]$Project = "outputs/d3_regmax_gpu",
  [string]$Name = "",
  [switch]$NoTrain
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "results/logs", "docs/report", "models/arch/d3", "outputs" | Out-Null

Write-Host "[D3] Patch Ultralytics Detect.reg_max to use YOLO_DFL_REG_MAX"
& $Python "src/training/d3_patch_ultralytics_regmax.py" --json "results/json/d3_ultralytics_regmax_patch.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$env:YOLO_DFL_REG_MAX = [string]$RegMax
$env:YOLO_CONFIG_DIR = (Join-Path $Root ".ultralytics")

if ([string]::IsNullOrWhiteSpace($Name)) {
  $Name = "d3_regmax${RegMax}_img${ImgSz}_e${Epochs}_gpu"
}

$argsList = @(
  "src/training/d3_regmax_train.py",
  "--regmax", [string]$RegMax,
  "--imgsz", [string]$ImgSz,
  "--data", $Data,
  "--weights", $Weights,
  "--epochs", [string]$Epochs,
  "--batch", [string]$Batch,
  "--workers", [string]$Workers,
  "--device", $Device,
  "--seed", [string]$Seed,
  "--project", $Project,
  "--name", $Name,
  "--json", "results/json/${Name}.json",
  "--csv", "results/raw_csv/d3_regmax_gpu_train.csv",
  "--md", "docs/report/${Name}.md"
)

if ($NoTrain) {
  $argsList += "--no-train"
}

Write-Host "[D3] Train RegMax candidate: regmax=$RegMax imgsz=$ImgSz epochs=$Epochs batch=$Batch device=$Device"
& $Python @argsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[D3] Done. Report: docs/report/${Name}.md"

