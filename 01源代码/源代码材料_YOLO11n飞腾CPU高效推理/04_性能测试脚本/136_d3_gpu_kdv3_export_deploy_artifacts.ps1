param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Name = "r10_train_like_kdv3_staged_m2k_s5s5ft20",
  [string]$Checkpoint = "",
  [string]$ExportName = "",
  [int]$ImgSz = 576,
  [string]$Formats = "onnx,ncnn",
  [string]$Device = "cpu",
  [int]$RegMax = 10,
  [double]$RpRange = 15.0,
  [string]$Centers = "0,1,2,3,4,5,6,7,10,15",
  [switch]$Force
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

if ($Checkpoint.Trim().Length -eq 0) {
  $Checkpoint = "outputs/d3_regmax10_kd_v3/${Name}_s3_ft_finetune/weights/best.pt"
}
if ($ExportName.Trim().Length -eq 0) {
  $ExportName = "${Name}_img${ImgSz}"
}

$argsList = @(
  "-ExecutionPolicy", "Bypass",
  "-File", "scripts/124_d3_export_decodeaware_centeraware.ps1",
  "-Python", $Python,
  "-Checkpoint", $Checkpoint,
  "-Name", $ExportName,
  "-ImgSz", [string]$ImgSz,
  "-Formats", $Formats,
  "-Device", $Device,
  "-RegMax", [string]$RegMax,
  "-RpRange", [string]$RpRange,
  "-DflCenters", $Centers
)
if ($Force) {
  $argsList += "-Force"
}

Write-Host "[D3-KDv3-Export] checkpoint=$Checkpoint"
Write-Host "[D3-KDv3-Export] export name=$ExportName"
& powershell @argsList
if ($LASTEXITCODE -ne 0) {
  throw "KDv3 export failed"
}

$manifest = [ordered]@{
  timestamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
  name = $Name
  checkpoint = $Checkpoint
  export_name = $ExportName
  imgsz = $ImgSz
  regmax = $RegMax
  rp_range = $RpRange
  centers = $Centers
  onnx = "models/onnx/d3/${ExportName}.onnx"
  ncnn_dir = "models/ncnn/d3/${ExportName}_ncnn_model"
  ncnn_param = "models/ncnn/d3/${ExportName}_ncnn_model/model.ncnn.param"
  ncnn_bin = "models/ncnn/d3/${ExportName}_ncnn_model/model.ncnn.bin"
  export_json = "results/json/${ExportName}_export.json"
  center_audit_json = "results/json/${ExportName}_center_audit.json"
}

$jsonPath = "results/json/d3_kdv3_export_manifest_${Name}.json"
$mdPath = "docs/report/d3_kdv3_export_manifest_${Name}.md"
New-Item -ItemType Directory -Force -Path (Split-Path $jsonPath) | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path $mdPath) | Out-Null
$manifest | ConvertTo-Json -Depth 8 | Set-Content -Path $jsonPath -Encoding UTF8
$manifestMd = @"
# D3 KDv3 Export Manifest

Updated: $($manifest.timestamp)

- Candidate: `$Name`
- Checkpoint: `$Checkpoint`
- Export name: `$ExportName`
- ONNX: `$($manifest.onnx)`
- NCNN param: `$($manifest.ncnn_param)`
- NCNN bin: `$($manifest.ncnn_bin)`
- Center audit: `$($manifest.center_audit_json)`

Copy the NCNN directory to the Phytium project, then run:

~~~bash
bash scripts/137_d3_kdv3_phytium_deploy_gate.sh --name $Name --export-name $ExportName
~~~
"@
$manifestMd | Set-Content -Path $mdPath -Encoding UTF8

Write-Host "[D3-KDv3-Export] manifest: $jsonPath"

