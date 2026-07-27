param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Name = "d3_structure_pl_i_all12_12_12_calib_detectcal_m10000_e6",
  [string]$Checkpoint = "",
  [string]$ExportName = "",
  [ValidateSet("pl_i")]
  [string]$Profile = "pl_i",
  [int]$ImgSz = 576,
  [string]$Formats = "onnx,ncnn",
  [string]$Device = "cpu",
  [double]$RpRange = 15.0,
  [string]$PerLevelRpRanges = "0,15,15",
  [string]$LinearCenters = "0,1,2,3,4,5,6,7,8,9,10,11",
  [switch]$Force
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Invoke-PythonStep {
  param(
    [string]$Title,
    [string[]]$PyArgs
  )
  Write-Host "[D3-PerLevel-Export] $Title"
  $oldErrorActionPreference = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $Python @PyArgs 2>&1 | ForEach-Object { Write-Host $_ }
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $oldErrorActionPreference
  }
  if ($exitCode -ne 0) {
    throw "$Title failed"
  }
}

if ($Checkpoint.Trim().Length -eq 0) {
  $Checkpoint = "outputs/d3_per_level_regmax/${Name}/weights/best_distill.pt"
}
if ($ExportName.Trim().Length -eq 0) {
  $ExportName = "${Name}_img${ImgSz}"
}

$exportArgs = @(
  "src/export_ncnn/export_d3_per_level.py",
  "--model", $Checkpoint,
  "--name", $ExportName,
  "--profile", $Profile,
  "--imgsz", [string]$ImgSz,
  "--formats", $Formats,
  "--device", $Device,
  "--rp-range", [string]$RpRange,
  "--perlevel-rp-ranges", $PerLevelRpRanges,
  "--json", "results/json/${ExportName}_export.json",
  "--md", "docs/report/${ExportName}_export.md"
)
if ($Force) {
  $exportArgs += "--force"
}

Write-Host "[D3-PerLevel-Export] checkpoint=$Checkpoint"
Write-Host "[D3-PerLevel-Export] export name=$ExportName"
Invoke-PythonStep "export ONNX/NCNN" $exportArgs

Invoke-PythonStep "center audit" @(
  "src/analysis/d3_dfl_center_artifact_audit.py",
  "--onnx", "models/onnx/d3/${ExportName}.onnx",
  "--ncnn-bin", "models/ncnn/d3/${ExportName}_ncnn_model/model.ncnn.bin",
  "--ncnn-param", "models/ncnn/d3/${ExportName}_ncnn_model/model.ncnn.param",
  "--regmax", "12",
  "--train-centers", $LinearCenters,
  "--json", "results/json/${ExportName}_center_audit.json",
  "--md", "docs/report/${ExportName}_center_audit.md"
)

$manifest = [ordered]@{
  timestamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
  name = $Name
  checkpoint = $Checkpoint
  export_name = $ExportName
  profile = $Profile
  imgsz = $ImgSz
  regmaxes = "12/12/12"
  rp_range = $RpRange
  perlevel_rp_ranges = $PerLevelRpRanges
  centers_for_native_tail = $LinearCenters
  onnx = "models/onnx/d3/${ExportName}.onnx"
  ncnn_dir = "models/ncnn/d3/${ExportName}_ncnn_model"
  ncnn_param = "models/ncnn/d3/${ExportName}_ncnn_model/model.ncnn.param"
  ncnn_bin = "models/ncnn/d3/${ExportName}_ncnn_model/model.ncnn.bin"
  export_json = "results/json/${ExportName}_export.json"
  center_audit_json = "results/json/${ExportName}_center_audit.json"
}

$jsonPath = "results/json/d3_per_level_export_manifest_${Name}.json"
$mdPath = "docs/report/d3_per_level_export_manifest_${Name}.md"
New-Item -ItemType Directory -Force -Path (Split-Path $jsonPath) | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path $mdPath) | Out-Null
$manifest | ConvertTo-Json -Depth 8 | Set-Content -Path $jsonPath -Encoding UTF8
$manifestMd = @"
# D3 Per-Level Export Manifest

Updated: $($manifest.timestamp)

- Candidate: `$Name`
- Checkpoint: `$Checkpoint`
- Export name: `$ExportName`
- Profile: `$Profile`
- RegMaxes: `$($manifest.regmaxes)`
- Per-level RP ranges: `$PerLevelRpRanges`
- Native tail centers: `$LinearCenters`
- ONNX: `$($manifest.onnx)`
- NCNN param: `$($manifest.ncnn_param)`
- NCNN bin: `$($manifest.ncnn_bin)`
- Center audit: `$($manifest.center_audit_json)`

Next gate: copy the NCNN directory to the Phytium project and run tensor/video
E2E with `--dfl-regmax 12 --dfl-centers "$LinearCenters"`.
"@
$manifestMd | Set-Content -Path $mdPath -Encoding UTF8

Write-Host "[D3-PerLevel-Export] manifest: $jsonPath"

