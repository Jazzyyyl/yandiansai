param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Data = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$Weights = "models/raw/yolo11n.pt",
  [string]$Project = "outputs/d3_regmax_t1",
  [int]$Epochs = 10,
  [int]$Workers = 4,
  [string]$Device = "0",
  [int]$Seed = 20260610,
  [string]$Only = ""
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "results/logs", "docs/report", $Project | Out-Null

& $Python "src/training/d3_patch_ultralytics_regmax.py" --json "results/json/d3_ultralytics_regmax_patch_gpu_t1.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$jobs = @(
  @{ Id="T1-A"; Name="d3_t1_regmax4_img576"; RegMax=4; ImgSz=576; Batch=32; Box=7.5; Cls=0.5; Dfl=1.5 },
  @{ Id="T1-B"; Name="d3_t1_regmax4_img640"; RegMax=4; ImgSz=640; Batch=24; Box=7.5; Cls=0.5; Dfl=1.5 },
  @{ Id="T1-C"; Name="d3_t1_regmax8_img576"; RegMax=8; ImgSz=576; Batch=32; Box=7.5; Cls=0.5; Dfl=1.5 },
  @{ Id="T1-D"; Name="d3_t1_regmax4_img576_boxhi"; RegMax=4; ImgSz=576; Batch=32; Box=9.0; Cls=0.5; Dfl=1.0 }
)

foreach ($job in $jobs) {
  if (-not [string]::IsNullOrWhiteSpace($Only) -and $job.Id -ne $Only -and $job.Name -ne $Only) {
    Write-Host "[D3] skip $($job.Id) $($job.Name)"
    continue
  }

  $env:YOLO_DFL_REG_MAX = [string]$job.RegMax
  $env:YOLO_CONFIG_DIR = (Join-Path $Root ".ultralytics")
  $regmax = [string]$job.RegMax
  $imgsz = [string]$job.ImgSz
  $batch = [string]$job.Batch
  $box = [string]$job.Box
  $cls = [string]$job.Cls
  $dfl = [string]$job.Dfl

  Write-Host "[D3] run $($job.Id): $($job.Name)"
  & $Python "src/training/d3_regmax_train.py" `
    --regmax $regmax `
    --imgsz $imgsz `
    --data $Data `
    --weights $Weights `
    --epochs ([string]$Epochs) `
    --batch $batch `
    --workers ([string]$Workers) `
    --device $Device `
    --seed ([string]$Seed) `
    --project $Project `
    --name $job.Name `
    --box $box `
    --cls $cls `
    --dfl $dfl `
    --json "results/json/$($job.Name).json" `
    --csv "results/raw_csv/d3_regmax_t1_train_matrix.csv" `
    --md "docs/report/$($job.Name).md"

  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[D3] T1 matrix finished or selected job finished."

