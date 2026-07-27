param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Data = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$RunName = "d3_drp_regmax12_hybriddfl_rp15_img576_train10k_e20ft50",
  [string]$DflCenters = "0.0000 0.8750 1.7500 2.6250 3.5000 4.3750 5.2500 6.1250 7.0000 9.6667 12.3333 15.0000",
  [int]$DistillEpochs = 20,
  [int]$FinetuneEpochs = 50,
  [int]$MaxImages = 10000,
  [int]$Batch = 16,
  [int]$TopK = 256,
  [int]$Workers = 4,
  [string]$Device = "0",
  [switch]$InitOnly
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$argsList = @(
  "-NoProfile",
  "-ExecutionPolicy",
  "Bypass",
  "-File",
  "scripts\106_d3_gpu_distill_rpdfl_matrix.ps1",
  "-Python", $Python,
  "-Data", $Data,
  "-Teacher", $Teacher,
  "-Only", "D3-DRP12",
  "-RunName", $RunName,
  "-DistillEpochs", [string]$DistillEpochs,
  "-FinetuneEpochs", [string]$FinetuneEpochs,
  "-MaxImages", [string]$MaxImages,
  "-Batch", [string]$Batch,
  "-TopK", [string]$TopK,
  "-Workers", [string]$Workers,
  "-Device", $Device,
  "-DflCenters", $DflCenters
)

if ($InitOnly) {
  $argsList += "-InitOnly"
}

& powershell.exe @argsList

exit $LASTEXITCODE

