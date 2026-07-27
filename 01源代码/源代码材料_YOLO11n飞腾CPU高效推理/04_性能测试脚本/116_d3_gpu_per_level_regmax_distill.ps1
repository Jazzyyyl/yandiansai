param(
  [string]$Profile = "pl_c",
  [int]$ImgSz = 576,
  [int]$MaxImages = 512,
  [int]$Epochs = 3,
  [int]$Batch = 8,
  [string]$Device = "0",
  [string]$Data = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$Split = "train",
  [string]$Name = "",
  [string]$TrainScope = "box_head",
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$argsList = @(
  "src/training/d3_per_level_regmax_distill.py",
  "--profile", $Profile,
  "--imgsz", [string]$ImgSz,
  "--max-images", [string]$MaxImages,
  "--epochs", [string]$Epochs,
  "--batch", [string]$Batch,
  "--device", $Device,
  "--data", $Data,
  "--split", $Split,
  "--teacher", "models/raw/yolo11n.pt",
  "--rp-range", "15",
  "--train-scope", $TrainScope
)
if ($Name -ne "") {
  $argsList += @("--name", $Name)
}

& $Python @argsList

