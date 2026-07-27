param(
  [int]$RegMax = 12,
  [int]$ImgSz = 576,
  [int]$MaxImages = 128,
  [int]$Batch = 8,
  [string]$Device = "0",
  [string]$Data = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$Split = "train",
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

& $Python src/analysis/d3_decode_aware_dfl_center_search.py `
  --regmax $RegMax `
  --imgsz $ImgSz `
  --max-images $MaxImages `
  --batch $Batch `
  --device $Device `
  --data $Data `
  --split $Split `
  --teacher models/raw/yolo11n.pt `
  --rp-range 15

