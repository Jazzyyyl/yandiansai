param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [ValidateSet("prepare_full", "diagnosis", "smoke", "smoke_gentle", "smoke_kdonly", "train10k", "train10k_epochgate", "train10k_dual_epochgate", "trainfull_dual_epochgate", "all_smoke")]
  [string]$Stage = "all_smoke",
  [string]$Profile = "pl_i",
  [string]$PerLevelRpRanges = "0,15,15",
  [string]$Teacher = "models/raw/yolo11s.pt",
  [string]$ClassTeacher = "models/raw/yolo11n.pt",
  [string]$StudentInit = "outputs/d3_per_level_regmax/d3_perlevel_r6c_kdca10k_joint_lr5e6_e5/weights/best_distill.pt",
  [string]$TrainData2k = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$TrainData10k = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$TrainDataFull = "datasets/coco2017/coco_train2017_full.yaml",
  [string]$Val500 = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Val1000 = "datasets/coco2017/coco_val2017_1000.yaml",
  [string]$ValFull = "datasets/coco2017/val2017.yaml",
  [string]$Device = "0",
  [int]$ImgSz = 576,
  [int]$Batch = 8,
  [double]$SmokeMap5095Min = 0.36,
  [int]$FullTopK = 0,
  [int]$FullEpochs = 1,
  [double]$FullLr = 0.0000007,
  [ValidateSet("detect_head", "neck_detect", "all")]
  [string]$FullTrainScope = "neck_detect",
  [int]$PrepareMaxDownloads = 0,
  [int]$PrepareWorkers = 8,
  [switch]$ForceCoco1000,
  [switch]$SkipVal,
  [switch]$DownloadFullZip,
  [switch]$DownloadMissingFull,
  [switch]$QuietDownloads
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Invoke-Step {
  param(
    [string]$Title,
    [string[]]$PyArgs
  )
  Write-Host "[D3-R7] $Title"
  $oldErrorActionPreference = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $Python @PyArgs 2>&1 | ForEach-Object { Write-Host $_ }
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $oldErrorActionPreference
  }
  if ($exitCode -ne 0) {
    throw "Step failed: $Title"
  }
}

function Get-Map5095 {
  param([string]$JsonPath)
  $data = Get-Content -Raw -Path $JsonPath | ConvertFrom-Json
  return [double]$data.row.map50_95
}

function Invoke-Val {
  param(
    [string]$Name,
    [string]$Checkpoint,
    [string]$DataYaml,
    [string]$Subset
  )
  Invoke-Step "Validation $Name $Subset" @(
    "src/analysis/d3_gpu_candidate_val.py",
    "--mode", "per_level",
    "--checkpoint", $Checkpoint,
    "--data", $DataYaml,
    "--imgsz", [string]$ImgSz,
    "--batch", "16",
    "--device", $Device,
    "--profile", $Profile,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--name", "${Name}_${Subset}",
    "--json", "results/json/d3_r7_val_${Name}_${Subset}.json",
    "--md", "docs/report/d3_r7_val_${Name}_${Subset}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_val.csv"
  )
}

function Invoke-GatedVal {
  param(
    [string]$Name,
    [string]$Checkpoint
  )
  if ($SkipVal) {
    return
  }
  Invoke-Val $Name $Checkpoint $Val500 "coco500"
  $map5095 = Get-Map5095 "results/json/d3_r7_val_${Name}_coco500.json"
  Write-Host "[D3-R7] $Name COCO500 mAP50-95=$map5095 smoke_gate>=$SmokeMap5095Min"
  if (($map5095 -ge $SmokeMap5095Min) -or $ForceCoco1000) {
    Invoke-Val $Name $Checkpoint $Val1000 "coco1000"
  } else {
    Write-Host "[D3-R7] skip COCO1000 for $Name"
  }
}

function Save-EpochGateSummary {
  param(
    [string]$Name,
    [object[]]$Rows
  )
  New-Item -ItemType Directory -Force -Path "results/json" | Out-Null
  New-Item -ItemType Directory -Force -Path "results/raw_csv" | Out-Null
  New-Item -ItemType Directory -Force -Path "docs/report" | Out-Null
  $summary = [ordered]@{
    timestamp = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    name = $Name
    rows = $Rows
  }
  $summary | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 "results/json/d3_r7_epoch_gate_${Name}.json"
  $csv = "results/raw_csv/d3_r7_epoch_gate.csv"
  $exists = Test-Path $csv
  $Rows | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $csv -Append:$exists
  $lines = @(
    "# D3 R7 Epoch Gate",
    "",
    "Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
    "",
    "- Name: ``$Name``",
    "",
    "| Candidate | Checkpoint | COCO500 mAP50-95 | COCO1000 mAP50-95 | Full mAP50-95 |",
    "|---|---|---:|---:|---:|"
  )
  foreach ($row in $Rows) {
    $lines += "| ``$($row.candidate)`` | ``$($row.checkpoint)`` | $($row.coco500_map50_95) | $($row.coco1000_map50_95) | $($row.full_map50_95) |"
  }
  $lines | Set-Content -Encoding UTF8 "docs/report/d3_r7_epoch_gate_${Name}.md"
}

function Invoke-EpochGate {
  param(
    [string]$Name,
    [string]$WeightsDir
  )
  if ($SkipVal) {
    return
  }
  $checkpoints = @(Get-ChildItem -Path $WeightsDir -Filter "epoch_*.pt" -File | Sort-Object Name)
  if (Test-Path (Join-Path $WeightsDir "best_distill.pt")) {
    $checkpoints += Get-Item (Join-Path $WeightsDir "best_distill.pt")
  }
  if ($checkpoints.Count -eq 0) {
    throw "No epoch checkpoints found under $WeightsDir"
  }
  $rows = @()
  foreach ($ckpt in $checkpoints) {
    $candidate = "${Name}_$($ckpt.BaseName)"
    Invoke-Val $candidate $ckpt.FullName $Val500 "coco500"
    $map500 = Get-Map5095 "results/json/d3_r7_val_${candidate}_coco500.json"
    $map1000 = ""
    if (($map500 -ge $SmokeMap5095Min) -or $ForceCoco1000) {
      Invoke-Val $candidate $ckpt.FullName $Val1000 "coco1000"
      $map1000 = Get-Map5095 "results/json/d3_r7_val_${candidate}_coco1000.json"
    }
    $rows += [pscustomobject]@{
      timestamp = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
      name = $Name
      candidate = $candidate
      checkpoint = $ckpt.FullName
      coco500_map50_95 = $map500
      coco1000_map50_95 = $map1000
      full_map50_95 = ""
    }
  }
  if ($FullTopK -gt 0) {
    $ranked = $rows | Where-Object { $_.coco1000_map50_95 -ne "" } | Sort-Object @{Expression = {[double]$_.coco1000_map50_95}; Descending = $true}
    foreach ($row in ($ranked | Select-Object -First $FullTopK)) {
      Invoke-Val $row.candidate $row.checkpoint $ValFull "full"
      $row.full_map50_95 = Get-Map5095 "results/json/d3_r7_val_$($row.candidate)_full.json"
    }
  }
  Save-EpochGateSummary $Name $rows
}

function Invoke-PrepareFull {
  $args = @(
    "src/data/d3_prepare_coco_train_full.py",
    "--root", "datasets/coco2017",
    "--json", "results/json/d3_coco_train2017_full_prepare.json"
  )
  if ($DownloadFullZip) {
    $args += "--download-zip"
  } elseif ($DownloadMissingFull) {
    $args += "--download-missing"
  } else {
    $args += "--allow-partial"
  }
  if (($DownloadMissingFull -or $DownloadFullZip) -and ($PrepareMaxDownloads -gt 0)) {
    $args += "--allow-partial"
  }
  if ($PrepareMaxDownloads -gt 0) {
    $args += @("--max-downloads", [string]$PrepareMaxDownloads)
  }
  if ($PrepareWorkers -gt 0) {
    $args += @("--workers", [string]$PrepareWorkers)
  }
  if ($QuietDownloads) {
    $args += "--quiet-downloads"
  }
  Invoke-Step "Prepare/check full COCO train2017" $args
}

function Invoke-Diagnosis {
  $candidate = "r6c|per_level|$StudentInit|$Profile|15|$PerLevelRpRanges"
  Invoke-Step "COCO500 slice diagnosis baseline vs R6-C" @(
    "src/analysis/d3_coco_error_diagnosis.py",
    "--candidate", "yolo11n|models/raw/yolo11n.pt|16|0|",
    "--candidate", $candidate,
    "--data", $Val500,
    "--split", "val",
    "--imgsz", [string]$ImgSz,
    "--batch", "16",
    "--device", $Device,
    "--json", "results/json/d3_r7_pre_diagnosis_coco500.json",
    "--csv", "results/raw_csv/d3_r7_pre_diagnosis_coco500.csv",
    "--md", "docs/report/d3_r7_pre_diagnosis_coco500.md"
  )
}

function Invoke-R7Smoke {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r7a2_headonly_s_coco500_e1"
  $best = "outputs/d3_per_level_regmax/${name}/weights/best_distill.pt"
  Invoke-Step "R7 strong recovery smoke 500" @(
    "src/training/d3_per_level_strong_recovery.py",
    "--profile", $Profile,
    "--student-init", $StudentInit,
    "--teacher", $Teacher,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData2k,
    "--split", "train",
    "--max-images", "500",
    "--epochs", "1",
    "--batch", [string]$Batch,
    "--device", $Device,
    "--lr", "0.000005",
    "--train-scope", "detect_head",
    "--alpha-gt", "0.15",
    "--alpha-dfl-kl", "0.45",
    "--alpha-dfl-exp", "0.10",
    "--alpha-raw-cls", "0.45",
    "--alpha-match-box-l1", "0.08",
    "--alpha-match-box-ciou", "0.20",
    "--alpha-match-cls", "0.12",
    "--alpha-quality-cls", "0.05",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r7_train_${name}.json",
    "--md", "docs/report/d3_r7_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_strong_recovery.csv"
  )
  Invoke-GatedVal $name $best
}

function Invoke-R7SmokeGentle {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r7a3_headonly_gentle2k_e2"
  $best = "outputs/d3_per_level_regmax/${name}/weights/best_distill.pt"
  Invoke-Step "R7 strong recovery gentle 2k" @(
    "src/training/d3_per_level_strong_recovery.py",
    "--profile", $Profile,
    "--student-init", $StudentInit,
    "--teacher", $Teacher,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData2k,
    "--split", "train",
    "--max-images", "2000",
    "--epochs", "2",
    "--batch", [string]$Batch,
    "--device", $Device,
    "--lr", "0.000002",
    "--train-scope", "detect_head",
    "--alpha-gt", "0.05",
    "--alpha-dfl-kl", "0.30",
    "--alpha-dfl-exp", "0.05",
    "--alpha-raw-cls", "0.30",
    "--alpha-match-box-l1", "0.05",
    "--alpha-match-box-ciou", "0.15",
    "--alpha-match-cls", "0.10",
    "--alpha-quality-cls", "0.04",
    "--alpha-hard-box-l1", "0.02",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r7_train_${name}.json",
    "--md", "docs/report/d3_r7_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_strong_recovery.csv"
  )
  Invoke-GatedVal $name $best
}

function Invoke-R7SmokeKdOnly {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r7a4_headonly_kdonly2k_e3"
  $best = "outputs/d3_per_level_regmax/${name}/weights/best_distill.pt"
  Invoke-Step "R7 low-disturb KD-only 2k" @(
    "src/training/d3_per_level_strong_recovery.py",
    "--profile", $Profile,
    "--student-init", $StudentInit,
    "--teacher", $Teacher,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData2k,
    "--split", "train",
    "--max-images", "2000",
    "--epochs", "3",
    "--batch", [string]$Batch,
    "--device", $Device,
    "--lr", "0.000002",
    "--train-scope", "detect_head",
    "--alpha-gt", "0.0",
    "--alpha-dfl-kl", "0.35",
    "--alpha-dfl-exp", "0.05",
    "--alpha-raw-cls", "0.55",
    "--alpha-match-box-l1", "0.0",
    "--alpha-match-box-ciou", "0.0",
    "--alpha-match-cls", "0.0",
    "--alpha-quality-cls", "0.0",
    "--alpha-hard-box-l1", "0.0",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r7_train_${name}.json",
    "--md", "docs/report/d3_r7_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_strong_recovery.csv"
  )
  Invoke-GatedVal $name $best
}

function Invoke-R7Train10k {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r7b3_headonly_safe10k_e4"
  $best = "outputs/d3_per_level_regmax/${name}/weights/best_distill.pt"
  Invoke-Step "R7 strong recovery 10k" @(
    "src/training/d3_per_level_strong_recovery.py",
    "--profile", $Profile,
    "--student-init", $StudentInit,
    "--teacher", $Teacher,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData10k,
    "--split", "train",
    "--max-images", "10000",
    "--epochs", "4",
    "--batch", [string]$Batch,
    "--device", $Device,
    "--lr", "0.0000015",
    "--train-scope", "detect_head",
    "--alpha-gt", "0.05",
    "--alpha-dfl-kl", "0.28",
    "--alpha-dfl-exp", "0.05",
    "--alpha-raw-cls", "0.28",
    "--alpha-match-box-l1", "0.05",
    "--alpha-match-box-ciou", "0.12",
    "--alpha-match-cls", "0.10",
    "--alpha-quality-cls", "0.04",
    "--alpha-hard-box-l1", "0.02",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r7_train_${name}.json",
    "--md", "docs/report/d3_r7_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_strong_recovery.csv"
  )
  Invoke-GatedVal $name $best
}

function Invoke-R7Train10kEpochGate {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r7b4_headonly_safe10k_epochgate_e6"
  $weightsDir = "outputs/d3_per_level_regmax/${name}/weights"
  Invoke-Step "R7 validation-guided 10k recovery" @(
    "src/training/d3_per_level_strong_recovery.py",
    "--profile", $Profile,
    "--student-init", $StudentInit,
    "--teacher", $Teacher,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData10k,
    "--split", "train",
    "--max-images", "10000",
    "--epochs", "6",
    "--batch", [string]$Batch,
    "--device", $Device,
    "--lr", "0.0000012",
    "--train-scope", "detect_head",
    "--alpha-gt", "0.04",
    "--alpha-dfl-kl", "0.24",
    "--alpha-dfl-exp", "0.05",
    "--alpha-raw-cls", "0.22",
    "--alpha-match-box-l1", "0.05",
    "--alpha-match-box-ciou", "0.12",
    "--alpha-match-cls", "0.08",
    "--alpha-quality-cls", "0.04",
    "--alpha-hard-box-l1", "0.02",
    "--save-epoch-checkpoints",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r7_train_${name}.json",
    "--md", "docs/report/d3_r7_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_strong_recovery.csv"
  )
  Invoke-EpochGate $name $weightsDir
}

function Invoke-R7Train10kDualEpochGate {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r7c1_dualteach_safe10k_epochgate_e6"
  $weightsDir = "outputs/d3_per_level_regmax/${name}/weights"
  Invoke-Step "R7 dual-teacher validation-guided 10k recovery" @(
    "src/training/d3_per_level_strong_recovery.py",
    "--profile", $Profile,
    "--student-init", $StudentInit,
    "--teacher", $Teacher,
    "--class-teacher", $ClassTeacher,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData10k,
    "--split", "train",
    "--max-images", "10000",
    "--epochs", "6",
    "--batch", [string]$Batch,
    "--device", $Device,
    "--lr", "0.0000010",
    "--train-scope", "detect_head",
    "--alpha-gt", "0.04",
    "--alpha-dfl-kl", "0.24",
    "--alpha-dfl-exp", "0.05",
    "--alpha-raw-cls", "0.26",
    "--alpha-match-box-l1", "0.05",
    "--alpha-match-box-ciou", "0.12",
    "--alpha-match-cls", "0.04",
    "--alpha-quality-cls", "0.02",
    "--alpha-hard-box-l1", "0.02",
    "--save-epoch-checkpoints",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r7_train_${name}.json",
    "--md", "docs/report/d3_r7_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_strong_recovery.csv"
  )
  Invoke-EpochGate $name $weightsDir
}

function Invoke-R7TrainFullDualEpochGate {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  if (-not (Test-Path $TrainDataFull)) {
    throw "TrainDataFull not found: $TrainDataFull"
  }
  $name = "d3_perlevel_r7d1_full_dualteach_${FullTrainScope}_e${FullEpochs}"
  $weightsDir = "outputs/d3_per_level_regmax/${name}/weights"
  Invoke-Step "R7 full-COCO dual-teacher recovery" @(
    "src/training/d3_per_level_strong_recovery.py",
    "--profile", $Profile,
    "--student-init", $StudentInit,
    "--teacher", $Teacher,
    "--class-teacher", $ClassTeacher,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainDataFull,
    "--split", "train",
    "--max-images", "0",
    "--epochs", [string]$FullEpochs,
    "--batch", [string]$Batch,
    "--device", $Device,
    "--lr", [string]$FullLr,
    "--train-scope", $FullTrainScope,
    "--alpha-gt", "0.08",
    "--alpha-dfl-kl", "0.18",
    "--alpha-dfl-exp", "0.05",
    "--alpha-raw-cls", "0.20",
    "--alpha-match-box-l1", "0.04",
    "--alpha-match-box-ciou", "0.10",
    "--alpha-match-cls", "0.04",
    "--alpha-quality-cls", "0.02",
    "--alpha-hard-box-l1", "0.015",
    "--save-epoch-checkpoints",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r7_train_${name}.json",
    "--md", "docs/report/d3_r7_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r7_strong_recovery.csv"
  )
  Invoke-EpochGate $name $weightsDir
}

if ($Stage -eq "prepare_full") {
  Invoke-PrepareFull
} elseif ($Stage -eq "diagnosis") {
  Invoke-Diagnosis
} elseif ($Stage -eq "smoke") {
  Invoke-R7Smoke
} elseif ($Stage -eq "smoke_gentle") {
  Invoke-R7SmokeGentle
} elseif ($Stage -eq "smoke_kdonly") {
  Invoke-R7SmokeKdOnly
} elseif ($Stage -eq "train10k") {
  Invoke-R7Train10k
} elseif ($Stage -eq "train10k_epochgate") {
  Invoke-R7Train10kEpochGate
} elseif ($Stage -eq "train10k_dual_epochgate") {
  Invoke-R7Train10kDualEpochGate
} elseif ($Stage -eq "trainfull_dual_epochgate") {
  Invoke-R7TrainFullDualEpochGate
} else {
  Invoke-PrepareFull
  Invoke-Diagnosis
  Invoke-R7Smoke
}

Write-Host "[D3-R7] done"

