param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Data = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$Project = "outputs/d3_drp_dfl",
  [int]$DistillEpochs = 10,
  [int]$FinetuneEpochs = 20,
  [int]$MaxImages = 2000,
  [int]$Workers = 4,
  [string]$Device = "0",
  [int]$Seed = 20260610,
  [string]$Only = "",
  [string]$NameSuffix = "",
  [string]$RunName = "",
  [int]$Batch = 0,
  [int]$TopK = 0,
  [string]$DflCenters = "",
  [switch]$InitOnly
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "results/logs", "docs/report", $Project | Out-Null

& $Python "src/training/d3_patch_ultralytics_regmax.py" --json "results/json/d3_ultralytics_regmax_patch_gpu_drp.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python "src/training/d3_patch_range_preserving_dfl.py" --json "results/json/d3_ultralytics_rpdfl_patch_gpu_drp.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$jobs = @(
  @{ Id="D3-DRP12"; Name="d3_drp_regmax12_rp15_img576"; RegMax=12; RpRange=15.0; ImgSz=576; Batch=16; Lr=0.0001; TopK=256 },
  @{ Id="D3-DRP8"; Name="d3_drp_regmax8_rp15_img576"; RegMax=8; RpRange=15.0; ImgSz=576; Batch=16; Lr=0.0001; TopK=256 }
)

foreach ($job in $jobs) {
  if (-not [string]::IsNullOrWhiteSpace($Only) -and $job.Id -ne $Only -and $job.Name -ne $Only) {
    Write-Host "[D3] skip $($job.Id) $($job.Name)"
    continue
  }

  $jobName = $job.Name
  if (-not [string]::IsNullOrWhiteSpace($RunName)) {
    $jobName = $RunName
  } elseif (-not [string]::IsNullOrWhiteSpace($NameSuffix)) {
    $suffix = $NameSuffix.Trim()
    if (-not $suffix.StartsWith("_")) {
      $suffix = "_" + $suffix
    }
    $jobName = "$($job.Name)$suffix"
  }

  $jobBatch = $job.Batch
  if ($Batch -gt 0) {
    $jobBatch = $Batch
  }
  $jobTopK = $job.TopK
  if ($TopK -gt 0) {
    $jobTopK = $TopK
  }

  $env:YOLO_DFL_REG_MAX = [string]$job.RegMax
  $env:YOLO_DFL_RP_RANGE = [string]$job.RpRange
  $env:YOLO_CONFIG_DIR = (Join-Path $Root ".ultralytics")

  $argsList = @(
    "src/training/d3_distill_rpdfl.py",
    "--teacher", $Teacher,
    "--regmax", [string]$job.RegMax,
    "--rp-range", [string]$job.RpRange,
    "--imgsz", [string]$job.ImgSz,
    "--data", $Data,
    "--split", "train",
    "--max-images", [string]$MaxImages,
    "--distill-epochs", [string]$DistillEpochs,
    "--finetune-epochs", [string]$FinetuneEpochs,
    "--batch", [string]$jobBatch,
    "--workers", [string]$Workers,
    "--device", $Device,
    "--seed", [string]$Seed,
    "--lr", [string]$job.Lr,
    "--topk", [string]$jobTopK,
    "--project", $Project,
    "--name", $jobName,
    "--json", "results/json/$jobName.json",
    "--csv", "results/raw_csv/d3_drp_dfl_train_matrix.csv",
    "--md", "docs/report/$jobName.md"
  )

  if (-not [string]::IsNullOrWhiteSpace($DflCenters)) {
    $argsList += @("--dfl-centers", $DflCenters)
  }

  if ($InitOnly) {
    $argsList += "--init-only"
  }

  Write-Host "[D3] run $($job.Id): $jobName"
  & $Python @argsList
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[D3] DRP-DFL distillation matrix finished or selected job finished."

