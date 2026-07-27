param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Data = "datasets/coco2017/val2017.yaml",
  [int]$ImgSz = 576,
  [int]$Progress = 1000,
  [string]$Csv = "results/raw_csv/d3_direct_export_coco_eval.csv"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = "1"

$splitName = [IO.Path]::GetFileNameWithoutExtension($Data)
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

foreach ($m in $models) {
  $name = "d3_direct_eval_$($m.Label)_$splitName"
  & $Python "src/validation/d3_export_coco_eval.py" `
    --model $m.Path `
    --data $Data `
    --imgsz $ImgSz `
    --progress $Progress `
    --name $name `
    --json "results/json/${name}.json" `
    --csv $Csv `
    --md "docs/report/${name}.md"
  if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
  }
}

