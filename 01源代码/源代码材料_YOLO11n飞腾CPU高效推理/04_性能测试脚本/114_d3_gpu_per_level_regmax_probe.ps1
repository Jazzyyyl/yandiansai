param(
  [string]$Profile = "pl_c",
  [int]$ImgSz = 576,
  [string]$Device = "0",
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

& $Python src/analysis/d3_per_level_regmax_probe.py `
  --profile $Profile `
  --imgsz $ImgSz `
  --device $Device `
  --weights models/raw/yolo11n.pt `
  --rp-range 15

