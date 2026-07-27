param(
  [string]$Profile = "pl_c",
  [int]$ImgSz = 576,
  [int]$MaxImages = 128,
  [int]$Batch = 8,
  [string]$Device = "0",
  [string]$Data = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$Split = "train",
  [string]$Student = "",
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$argsList = @(
  "src/analysis/d3_per_level_regmax_audit.py",
  "--profile", $Profile,
  "--imgsz", [string]$ImgSz,
  "--max-images", [string]$MaxImages,
  "--batch", [string]$Batch,
  "--device", $Device,
  "--data", $Data,
  "--split", $Split,
  "--teacher", "models/raw/yolo11n.pt",
  "--rp-range", "15"
)
if ($Student -ne "") {
  $argsList += @("--student", $Student)
}

& $Python @argsList

