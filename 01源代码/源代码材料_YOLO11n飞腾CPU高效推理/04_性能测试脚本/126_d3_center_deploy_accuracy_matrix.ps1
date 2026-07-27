param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Data = "datasets/coco2017/coco_val2017_500.yaml",
  [int]$ImgSz = 576,
  [int]$Batch = 16,
  [string]$Device = "cpu",
  [string]$Project = "results/val_runs/d3_center_deploy_matrix",
  [string]$Csv = "results/raw_csv/d3_center_deploy_onnx_matrix.csv"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = "1"

$models = @(
  @{
    Label = "linear0_11"
    Path = "models/onnx/d3/d3_decodeaware9_ft20_img576.onnx"
  },
  @{
    Label = "traincenters"
    Path = "models/onnx/d3/d3_decodeaware9_centeraware_ft20_img576.onnx"
  },
  @{
    Label = "auto_hybrid_f075_l8"
    Path = "models/onnx/d3/d3_decodeaware9_centeraware_auto_hybrid_f075_l8_img576.onnx"
  }
)

$splitName = [IO.Path]::GetFileNameWithoutExtension($Data)

foreach ($m in $models) {
  $name = "d3_center_deploy_$($m.Label)_onnx_$splitName"
  & $Python "src/validation/validate_ultralytics.py" `
    --model $m.Path `
    --data $Data `
    --imgsz $ImgSz `
    --batch $Batch `
    --device $Device `
    --project $Project `
    --name $name `
    --json "results/json/${name}.json" `
    --csv $Csv `
    --workers 0
  if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
  }
}

