param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$Student,
  [int]$StudentRegMax = 12,
  [double]$StudentRpRange = 15.0,
  [string]$StudentDflCenters = "",
  [string]$Data = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Split = "val",
  [int]$ImgSz = 576,
  [int]$MaxImages = 64,
  [int]$Batch = 1,
  [int]$TopK = 200,
  [string]$Device = "0",
  [string]$Name = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($Student)) {
  Write-Error "Student checkpoint is required. Pass -Student path\to\best.pt"
}

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "docs/report" | Out-Null

& $Python "src/training/d3_patch_ultralytics_regmax.py" --json "results/json/d3_ultralytics_regmax_patch_audit.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python "src/training/d3_patch_range_preserving_dfl.py" --json "results/json/d3_ultralytics_rpdfl_patch_audit.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ([string]::IsNullOrWhiteSpace($Name)) {
  $Name = [System.IO.Path]::GetFileNameWithoutExtension($Student)
}

$env:YOLO_CONFIG_DIR = (Join-Path $Root ".ultralytics")
$argsList = @(
  "src/analysis/d3_teacher_student_error_audit.py",
  "--teacher", $Teacher,
  "--student", $Student,
  "--student-regmax", ([string]$StudentRegMax),
  "--student-rp-range", ([string]$StudentRpRange),
  "--data", $Data,
  "--split", $Split,
  "--imgsz", ([string]$ImgSz),
  "--max-images", ([string]$MaxImages),
  "--batch", ([string]$Batch),
  "--topk", ([string]$TopK),
  "--device", $Device,
  "--json", "results/json/d3_teacher_student_audit_$Name.json",
  "--csv", "results/raw_csv/d3_teacher_student_audit_$Name.csv",
  "--md", "docs/report/d3_teacher_student_audit_$Name.md"
)

if (-not [string]::IsNullOrWhiteSpace($StudentDflCenters)) {
  $argsList += @("--student-dfl-centers", $StudentDflCenters)
}

& $Python @argsList
<#
  --teacher $Teacher `
  --student $Student `
  --student-regmax ([string]$StudentRegMax) `
  --student-rp-range ([string]$StudentRpRange) `
  --student-dfl-centers $StudentDflCenters `
  --data $Data `
  --split $Split `
  --imgsz ([string]$ImgSz) `
  --max-images ([string]$MaxImages) `
  --batch ([string]$Batch) `
  --topk ([string]$TopK) `
  --device $Device `
  --json "results/json/d3_teacher_student_audit_$Name.json" `
  --csv "results/raw_csv/d3_teacher_student_audit_$Name.csv" `
  --md "docs/report/d3_teacher_student_audit_$Name.md"
#>

exit $LASTEXITCODE

