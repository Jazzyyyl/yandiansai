param(
  [string]$Checkpoint = "outputs/d3_candidate_finetune/d3_decodeaware9_boxhead_e5n10k_ft20/weights/best.pt",
  [string]$Name = "d3_decodeaware9_centeraware_ft20_img576",
  [int]$ImgSz = 576,
  [string]$Formats = "onnx,ncnn",
  [string]$Device = "cpu",
  [string]$DflCenters = "0,1,2,3,4,5,6,7,8,9,12,15",
  [int]$RegMax = 12,
  [double]$RpRange = 15.0,
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$argsList = @(
  "src/export_ncnn/export_d3_decodeaware.py",
  "--model", $Checkpoint,
  "--name", $Name,
  "--imgsz", [string]$ImgSz,
  "--formats", $Formats,
  "--device", $Device,
  "--regmax", [string]$RegMax,
  "--rp-range", [string]$RpRange,
  "--dfl-centers", $DflCenters,
  "--json", "results/json/${Name}_export.json",
  "--md", "docs/report/${Name}_export.md"
)
if ($Force) {
  $argsList += "--force"
}

& $Python @argsList

& $Python "src/analysis/d3_dfl_center_artifact_audit.py" `
  --onnx "models/onnx/d3/${Name}.onnx" `
  --ncnn-bin "models/ncnn/d3/${Name}_ncnn_model/model.ncnn.bin" `
  --ncnn-param "models/ncnn/d3/${Name}_ncnn_model/model.ncnn.param" `
  --regmax $RegMax `
  --train-centers $DflCenters `
  --json "results/json/${Name}_center_audit.json" `
  --md "docs/report/${Name}_center_audit.md"

