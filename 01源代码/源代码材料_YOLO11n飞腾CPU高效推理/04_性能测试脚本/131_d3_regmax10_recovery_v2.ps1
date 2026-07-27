param(
  [ValidateSet("search", "supervised", "val500", "diagnose", "kdv2", "kdv2_val500", "all")]
  [string]$Stage = "all",
  [string]$Only = "",
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$TrainData = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$Val500Data = "datasets/coco2017/coco_val2017_500.yaml",
  [int]$ImgSz = 576,
  [int]$SupervisedEpochs = 10,
  [int]$DistillEpochs = 10,
  [int]$FinetuneEpochs = 20,
  [int]$MaxImages = 10000,
  [int]$SearchTeacherImages = 128,
  [int]$Batch = 16,
  [int]$Workers = 4,
  [string]$Device = "0",
  [string]$TrainScope = "all",
  [string]$Best = "",
  [string]$R12Checkpoint = "",
  [string]$R10Checkpoint = "outputs/d3_regmax10_kd/r10_linear_kd_e20ft50_finetune/weights/best.pt",
  [switch]$InitOnly
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "results/logs", "docs/report", "outputs/d3_regmax10_recovery_v2", "outputs/d3_regmax10_kd_v2" | Out-Null

function Invoke-Python {
  param([string[]]$ArgsList)
  & $Python @ArgsList
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Get-AutoCenters {
  $path = "results/json/d3_regmax10_center_v2_search.json"
  if (-not (Test-Path $path)) { return "" }
  $data = Get-Content -Raw $path | ConvertFrom-Json
  foreach ($row in $data.rows) {
    if ([string]$row.candidate -like "auto_*") {
      return ([string]$row.centers).Replace(" ", ",")
    }
  }
  return ""
}

function Get-Candidates {
  $items = @(
    @{
      Id = "r10_linear_rp15"
      Name = "d3_r10_linear_rp15_img576_e${SupervisedEpochs}"
      Centers = "0,1.6667,3.3333,5,6.6667,8.3333,10,11.6667,13.3333,15"
    },
    @{
      Id = "r10_dense_head_tail"
      Name = "d3_r10_dense_head_tail_img576_e${SupervisedEpochs}"
      Centers = "0,1,2,3,4,5,6,8,11,15"
    },
    @{
      Id = "r10_train_like"
      Name = "d3_r10_train_like_img576_e${SupervisedEpochs}"
      Centers = "0,1,2,3,4,5,6,7,10,15"
    }
  )
  $auto = Get-AutoCenters
  if (-not [string]::IsNullOrWhiteSpace($auto)) {
    $items += @{
      Id = "r10_auto_v2"
      Name = "d3_r10_auto_v2_img576_e${SupervisedEpochs}"
      Centers = $auto
    }
  }
  return $items
}

function Should-Run($Job) {
  if ([string]::IsNullOrWhiteSpace($Only)) { return $true }
  return $Job.Id -eq $Only -or $Job.Name -eq $Only
}

function Resolve-BestCandidate {
  $candidates = Get-Candidates
  if (-not [string]::IsNullOrWhiteSpace($Best)) {
    foreach ($job in $candidates) {
      if ($job.Id -eq $Best -or $job.Name -eq $Best) { return $job }
    }
    throw "Unknown -Best candidate: $Best"
  }
  $decision = "results/json/d3_regmax10_v2_candidate_decision_coco500.json"
  if (Test-Path $decision) {
    $data = Get-Content -Raw $decision | ConvertFrom-Json
    $selected = [string]$data.selected_for_kd
    foreach ($job in $candidates) {
      if ($job.Id -eq $selected -or $job.Name -eq $selected) { return $job }
    }
  }
  return $candidates[0]
}

function Run-Search {
  Write-Host "[D3-R10-V2] center search"
  Invoke-Python @(
    "src/analysis/d3_regmax10_center_v2_search.py",
    "--data", $TrainData,
    "--split", "train",
    "--imgsz", [string]$ImgSz,
    "--regmax", "10",
    "--rp-range", "15",
    "--max-label-images", [string]$MaxImages,
    "--max-teacher-images", [string]$SearchTeacherImages,
    "--batch", [string]([Math]::Min($Batch, 8)),
    "--device", $Device,
    "--json", "results/json/d3_regmax10_center_v2_search.json",
    "--csv", "results/raw_csv/d3_regmax10_center_v2_search.csv",
    "--md", "docs/report/d3_regmax10_center_v2_search.md"
  )
}

function Run-Supervised {
  foreach ($job in Get-Candidates) {
    if (-not (Should-Run $job)) { continue }
    Write-Host "[D3-R10-V2] supervised $($job.Id) centers=$($job.Centers)"
    Invoke-Python @("src/training/d3_patch_ultralytics_regmax.py", "--json", "results/json/d3_r10_v2_ultralytics_regmax_patch.json")
    Invoke-Python @("src/training/d3_patch_range_preserving_dfl.py", "--json", "results/json/d3_r10_v2_ultralytics_rpdfl_patch.json")
    $argsList = @(
      "src/training/d3_regmax_train.py",
      "--regmax", "10",
      "--rp-range", "15",
      "--dfl-centers", $job.Centers,
      "--imgsz", [string]$ImgSz,
      "--data", $TrainData,
      "--weights", "models/raw/yolo11n.pt",
      "--epochs", [string]$SupervisedEpochs,
      "--batch", [string]$Batch,
      "--workers", [string]$Workers,
      "--device", $Device,
      "--project", "outputs/d3_regmax10_recovery_v2",
      "--name", $job.Name,
      "--json", "results/json/$($job.Name)_supervised.json",
      "--csv", "results/raw_csv/d3_regmax10_recovery_v2_supervised.csv",
      "--md", "docs/report/$($job.Name)_supervised.md"
    )
    if ($InitOnly) { $argsList += "--no-train" }
    Invoke-Python $argsList
  }
}

function Run-Val500 {
  $ids = @()
  foreach ($job in Get-Candidates) {
    if (-not (Should-Run $job)) { continue }
    $ids += $job.Id
    $ckpt = "outputs/d3_regmax10_recovery_v2/$($job.Name)/weights/best.pt"
    if ($InitOnly) { $ckpt = "outputs/d3_regmax10_recovery_v2/_init/$($job.Name)_partial_init.pt" }
    $valName = "$($job.Name)_coco500"
    Write-Host "[D3-R10-V2] val500 $($job.Id)"
    Invoke-Python @(
      "src/analysis/d3_gpu_candidate_val.py",
      "--mode", "dfl",
      "--checkpoint", $ckpt,
      "--name", $valName,
      "--data", $Val500Data,
      "--imgsz", [string]$ImgSz,
      "--batch", [string]$Batch,
      "--device", $Device,
      "--regmax", "10",
      "--rp-range", "15",
      "--dfl-centers", $job.Centers,
      "--json", "results/json/d3_gpu_candidate_val_$valName.json",
      "--csv", "results/raw_csv/d3_regmax10_recovery_v2_candidate_val.csv",
      "--md", "docs/report/d3_gpu_candidate_val_$valName.md"
    )
  }
  if ($ids.Count -gt 0) {
    Invoke-Python @(
      "src/analysis/d3_regmax10_candidate_decision.py",
      "--supervised-epochs", [string]$SupervisedEpochs,
      "--split", "coco500",
      "--ids", ($ids -join ","),
      "--topk", "2",
      "--json", "results/json/d3_regmax10_v2_candidate_decision_coco500.json",
      "--csv", "results/raw_csv/d3_regmax10_recovery_v2_candidate_decision.csv",
      "--md", "docs/report/d3_regmax10_v2_candidate_decision_coco500.md"
    )
  }
}

function Run-KDV2 {
  $job = Resolve-BestCandidate
  $name = "$($job.Id)_kdv2_e${DistillEpochs}ft${FinetuneEpochs}"
  Write-Host "[D3-R10-V2] KD v2 $($job.Id) centers=$($job.Centers)"
  Invoke-Python @("src/training/d3_patch_ultralytics_regmax.py", "--json", "results/json/d3_r10_v2_kd_ultralytics_regmax_patch.json")
  Invoke-Python @("src/training/d3_patch_range_preserving_dfl.py", "--json", "results/json/d3_r10_v2_kd_ultralytics_rpdfl_patch.json")
  $argsList = @(
    "src/training/d3_distill_rpdfl_v2.py",
    "--teacher", "models/raw/yolo11n.pt",
    "--regmax", "10",
    "--rp-range", "15",
    "--dfl-centers", $job.Centers,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData,
    "--split", "train",
    "--max-images", [string]$MaxImages,
    "--distill-epochs", [string]$DistillEpochs,
    "--finetune-epochs", [string]$FinetuneEpochs,
    "--batch", [string]$Batch,
    "--workers", [string]$Workers,
    "--device", $Device,
    "--train-scope", $TrainScope,
    "--project", "outputs/d3_regmax10_kd_v2",
    "--name", $name,
    "--json", "results/json/d3_regmax10_$name.json",
    "--csv", "results/raw_csv/d3_regmax10_kd_v2.csv",
    "--md", "docs/report/d3_regmax10_$name.md"
  )
  if ($InitOnly) { $argsList += "--init-only" }
  Invoke-Python $argsList
}

function Run-KDV2Val500 {
  $job = Resolve-BestCandidate
  $name = "$($job.Id)_kdv2_e${DistillEpochs}ft${FinetuneEpochs}"
  $ckpt = "outputs/d3_regmax10_kd_v2/$name" + "_finetune/weights/best.pt"
  if (-not (Test-Path $ckpt)) {
    $ckpt = "outputs/d3_regmax10_kd_v2/$name/weights/best_distill.pt"
  }
  if ($InitOnly) {
    $ckpt = "outputs/d3_regmax10_kd_v2/$name/weights/init_resampled.pt"
  }
  $valName = "d3_regmax10_${name}_coco500"
  Write-Host "[D3-R10-V2] KD v2 val500 $($job.Id)"
  Invoke-Python @(
    "src/analysis/d3_gpu_candidate_val.py",
    "--mode", "dfl",
    "--checkpoint", $ckpt,
    "--name", $valName,
    "--data", $Val500Data,
    "--imgsz", [string]$ImgSz,
    "--batch", [string]$Batch,
    "--device", $Device,
    "--regmax", "10",
    "--rp-range", "15",
    "--dfl-centers", $job.Centers,
    "--json", "results/json/d3_gpu_candidate_val_$valName.json",
    "--csv", "results/raw_csv/d3_regmax10_recovery_v2_candidate_val.csv",
    "--md", "docs/report/d3_gpu_candidate_val_$valName.md"
  )
}

function Run-Diagnose {
  if ([string]::IsNullOrWhiteSpace($R12Checkpoint)) {
    Write-Host "[D3-R10-V2] skip diagnose: -R12Checkpoint not provided"
    return
  }
  if (-not (Test-Path $R12Checkpoint)) {
    Write-Host "[D3-R10-V2] skip diagnose: missing R12 checkpoint $R12Checkpoint"
    return
  }
  if (-not (Test-Path $R10Checkpoint)) {
    Write-Host "[D3-R10-V2] skip diagnose: missing R10 checkpoint $R10Checkpoint"
    return
  }
  Invoke-Python @(
    "src/analysis/d3_coco_error_diagnosis.py",
    "--candidate", "r12_traincenters|$R12Checkpoint|12|15|0,1,2,3,4,5,6,7,8,9,12,15",
    "--candidate", "r10_linear_kd|$R10Checkpoint|10|15|0,1,2,3,4,5,6,7,8,9",
    "--data", $Val500Data,
    "--imgsz", [string]$ImgSz,
    "--batch", [string]$Batch,
    "--device", $Device,
    "--json", "results/json/d3_regmax10_recovery_v2_error_diagnosis.json",
    "--csv", "results/raw_csv/d3_regmax10_recovery_v2_error_diagnosis.csv",
    "--md", "docs/report/d3_regmax10_recovery_v2_error_diagnosis.md"
  )
}

if ($Stage -eq "search" -or $Stage -eq "all") { Run-Search }
if ($Stage -eq "supervised" -or $Stage -eq "all") { Run-Supervised }
if ($Stage -eq "val500" -or $Stage -eq "all") { Run-Val500 }
if ($Stage -eq "diagnose" -or $Stage -eq "all") { Run-Diagnose }
if ($Stage -eq "kdv2" -or $Stage -eq "all") { Run-KDV2 }
if ($Stage -eq "kdv2_val500" -or $Stage -eq "all") { Run-KDV2Val500 }

Write-Host "[D3-R10-V2] stage complete: $Stage"


