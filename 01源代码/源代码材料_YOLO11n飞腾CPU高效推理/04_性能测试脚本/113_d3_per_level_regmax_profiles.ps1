param(
  [int]$ImgSz = 576,
  [string]$Python = "py -3"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if ($Python -eq "py -3") {
  & py -3 src/analysis/d3_per_level_regmax_profiles.py --imgsz $ImgSz
} else {
  & $Python src/analysis/d3_per_level_regmax_profiles.py --imgsz $ImgSz
}

