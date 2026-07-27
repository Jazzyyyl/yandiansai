param(
  [ValidateSet("per_level", "dfl")]
  [string]$Mode,
  [string]$Checkpoint,
  [string]$Name,
  [string]$Data = "datasets/coco2017/coco_train2017_10k.yaml",
  [int]$ImgSz = 576,
  [int]$Epochs = 20,
  [int]$Batch = 16,
  [string]$Device = "0",
  [string]$Profile = "pl_c",
  [int]$RegMax = 12,
  [string]$DflCenters = "",
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$argsList = @(
  "src/training/d3_gpu_candidate_finetune.py",
  "--mode", $Mode,
  "--checkpoint", $Checkpoint,
  "--name", $Name,
  "--data", $Data,
  "--imgsz", [string]$ImgSz,
  "--epochs", [string]$Epochs,
  "--batch", [string]$Batch,
  "--device", $Device,
  "--profile", $Profile,
  "--regmax", [string]$RegMax,
  "--rp-range", "15"
)
if ($DflCenters -ne "") {
  $argsList += @("--dfl-centers", $DflCenters)
}

& $Python @argsList

