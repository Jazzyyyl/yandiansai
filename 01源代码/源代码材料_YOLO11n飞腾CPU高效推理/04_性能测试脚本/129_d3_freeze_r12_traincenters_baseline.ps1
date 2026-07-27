param(
  [string]$Name = "d3_r12_traincenters_frozen_20260614",
  [string]$Onnx = "models/onnx/d3/d3_decodeaware9_centeraware_ft20_img576.onnx",
  [string]$NcnnDir = "models/ncnn/d3/d3_decodeaware9_centeraware_ft20_img576_ncnn_model",
  [string]$FullJson = "results/json/d3_direct_eval_traincenters_cocofull.json",
  [string]$Coco1000Json = "results/json/d3_direct_eval_traincenters_coco1000.json",
  [string]$Coco500Json = "results/json/d3_direct_eval_traincenters_coco500.json",
  [string]$TensorJson = "results/json/d3_centeraware_true_traincenters_tail301_tensor_e2e.json",
  [string]$VideoJson = "results/json/d3_centeraware_true_traincenters_tail301_video_e2e_100f.json",
  [string]$ConsistencyJson = "results/json/d3_centeraware_true_traincenters_tail301_consistency.json",
  [string]$Json = "results/json/d3_r12_traincenters_frozen_baseline.json",
  [string]$Csv = "results/raw_csv/d3_r12_traincenters_frozen_baseline.csv",
  [string]$Md = "docs/report/d3_r12_traincenters_frozen_baseline.md"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Read-JsonOrNull([string]$Path) {
  if (Test-Path $Path) {
    return Get-Content -Raw $Path | ConvertFrom-Json
  }
  return $null
}

function Hash-OrNull([string]$Path) {
  if (Test-Path $Path -PathType Leaf) {
    return (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
  }
  return ""
}

function Dir-Manifest([string]$Path) {
  if (-not (Test-Path $Path -PathType Container)) {
    return @()
  }
  return @(Get-ChildItem -File $Path | Sort-Object Name | ForEach-Object {
    [ordered]@{
      file = $_.FullName.Substring($Root.Path.Length + 1).Replace("\", "/")
      bytes = $_.Length
      sha256 = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLowerInvariant()
    }
  })
}

function Metric([object]$Obj, [string[]]$Names) {
  if ($null -eq $Obj) { return $null }
  foreach ($n in $Names) {
    if ($null -ne $Obj.PSObject.Properties[$n]) { return $Obj.$n }
  }
  return $null
}

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "docs/report" | Out-Null

$full = Read-JsonOrNull $FullJson
$c1000 = Read-JsonOrNull $Coco1000Json
$c500 = Read-JsonOrNull $Coco500Json
$tensor = Read-JsonOrNull $TensorJson
$video = Read-JsonOrNull $VideoJson
$consistency = Read-JsonOrNull $ConsistencyJson

$report = [ordered]@{
  timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
  name = $Name
  role = "immutable r12 traincenters direction-3 baseline"
  centers = "0 1 2 3 4 5 6 7 8 9 12 15"
  regmax = 12
  imgsz = 576
  artifacts = [ordered]@{
    onnx = $Onnx
    onnx_sha256 = Hash-OrNull $Onnx
    ncnn_dir = $NcnnDir
    ncnn_manifest = Dir-Manifest $NcnnDir
  }
  accuracy = [ordered]@{
    coco500_json = $Coco500Json
    coco500_map50 = Metric $c500 @("map50", "mAP50")
    coco500_map5095 = Metric $c500 @("map5095", "map50_95", "mAP50_95")
    coco1000_json = $Coco1000Json
    coco1000_map50 = Metric $c1000 @("map50", "mAP50")
    coco1000_map5095 = Metric $c1000 @("map5095", "map50_95", "mAP50_95")
    cocofull_json = $FullJson
    cocofull_map50 = Metric $full @("map50", "mAP50")
    cocofull_map5095 = Metric $full @("map5095", "map50_95", "mAP50_95")
  }
  phytium_gate = [ordered]@{
    tensor_json = $TensorJson
    video_json = $VideoJson
    consistency_json = $ConsistencyJson
    tensor = $tensor
    video = $video
    consistency = $consistency
  }
}

$report | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 $Json

$csvExists = Test-Path $Csv
$row = [pscustomobject]@{
  timestamp = $report.timestamp
  name = $Name
  regmax = 12
  centers = $report.centers
  coco500_map50 = $report.accuracy.coco500_map50
  coco500_map5095 = $report.accuracy.coco500_map5095
  coco1000_map50 = $report.accuracy.coco1000_map50
  coco1000_map5095 = $report.accuracy.coco1000_map5095
  cocofull_map50 = $report.accuracy.cocofull_map50
  cocofull_map5095 = $report.accuracy.cocofull_map5095
  onnx_sha256 = $report.artifacts.onnx_sha256
}
if ($csvExists) {
  $row | Export-Csv -Path $Csv -NoTypeInformation -Append -Encoding UTF8
} else {
  $row | Export-Csv -Path $Csv -NoTypeInformation -Encoding UTF8
}

$mdText = @"
# D3 R12 Traincenters Frozen Baseline

Updated: $($report.timestamp)

## Identity

- Name: `$Name`
- Role: immutable Direction 3 baseline
- RegMax: `12`
- Centers: `$($report.centers)`
- ImgSz: `576`

## Accuracy

| Split | mAP50 | mAP50-95 | Source |
|---|---:|---:|---|
| COCO500 | `$($report.accuracy.coco500_map50)` | `$($report.accuracy.coco500_map5095)` | `$Coco500Json` |
| COCO1000 | `$($report.accuracy.coco1000_map50)` | `$($report.accuracy.coco1000_map5095)` | `$Coco1000Json` |
| COCO full | `$($report.accuracy.cocofull_map50)` | `$($report.accuracy.cocofull_map5095)` | `$FullJson` |

## Artifact Lock

- ONNX: `$Onnx`
- ONNX SHA256: `$($report.artifacts.onnx_sha256)`
- NCNN dir: `$NcnnDir`

## Use

All RegMax10 and layer-wise experiments must compare against this baseline before replacing the Direction 3 main innovation branch.
"@

$mdText | Set-Content -Encoding UTF8 $Md

Write-Host "[D3] frozen baseline json: $Json"
Write-Host "[D3] frozen baseline csv: $Csv"
Write-Host "[D3] frozen baseline md: $Md"

