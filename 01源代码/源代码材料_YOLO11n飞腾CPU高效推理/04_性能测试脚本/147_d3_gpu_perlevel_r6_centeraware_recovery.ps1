param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [ValidateSet("smoke_finetune", "smoke_kd", "all_smoke")]
  [string]$Stage = "all_smoke",
  [string]$Profile = "pl_i",
  [string]$PerLevelRpRanges = "0,15,15",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$StudentInit = "outputs/d3_per_level_regmax/d3_perlevel_recovery_v2_jointcal_v2_lr5e6_m2000_e5/weights/best_distill.pt",
  [string]$TrainData = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$Val500 = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Val1000 = "datasets/coco2017/coco_val2017_1000.yaml",
  [string]$Device = "0",
  [int]$ImgSz = 576,
  [int]$Batch = 16,
  [int]$MaxImages = 2000,
  [double]$SmokeMap5095Min = 0.35,
  [switch]$ForceCoco1000,
  [switch]$SkipVal
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Invoke-Step {
  param(
    [string]$Title,
    [string[]]$PyArgs
  )
  Write-Host "[D3-R6] $Title"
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
    "--batch", [string]$Batch,
    "--device", $Device,
    "--profile", $Profile,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--name", "${Name}_${Subset}",
    "--json", "results/json/d3_r6_val_${Name}_${Subset}.json",
    "--md", "docs/report/d3_r6_val_${Name}_${Subset}.md",
    "--csv", "results/raw_csv/d3_perlevel_r6_val.csv"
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
  $map5095 = Get-Map5095 "results/json/d3_r6_val_${Name}_coco500.json"
  Write-Host "[D3-R6] $Name COCO500 mAP50-95=$map5095 smoke_gate>=$SmokeMap5095Min"
  if (($map5095 -ge $SmokeMap5095Min) -or $ForceCoco1000) {
    Invoke-Val $Name $Checkpoint $Val1000 "coco1000"
  } else {
    Write-Host "[D3-R6] skip COCO1000 for $Name"
  }
}

function Invoke-SmokeFinetune {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r6a_supca2k_lr3e6_f10_e2"
  $best = "outputs/d3_candidate_finetune/${name}/weights/best.pt"
  Invoke-Step "Center-aware supervised smoke" @(
    "src/training/d3_gpu_candidate_finetune.py",
    "--mode", "per_level",
    "--checkpoint", $StudentInit,
    "--data", $TrainData,
    "--imgsz", [string]$ImgSz,
    "--epochs", "2",
    "--batch", [string]$Batch,
    "--workers", "4",
    "--device", $Device,
    "--profile", $Profile,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--box", "8.0",
    "--cls", "0.5",
    "--dfl", "1.6",
    "--lr0", "0.000003",
    "--lrf", "0.2",
    "--optimizer", "AdamW",
    "--freeze", "10",
    "--warmup-epochs", "0.2",
    "--close-mosaic", "0",
    "--project", "outputs/d3_candidate_finetune",
    "--name", $name,
    "--json", "results/json/d3_r6_train_${name}.json",
    "--md", "docs/report/d3_r6_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r6_finetune.csv"
  )
  Invoke-GatedVal $name $best
}

function Invoke-SmokeKd {
  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  $name = "d3_perlevel_r6b_kdca2k_joint_lr5e6_e4"
  $best = "outputs/d3_per_level_regmax/${name}/weights/best_distill.pt"
  Invoke-Step "Center-aware KD smoke" @(
    "src/training/d3_per_level_regmax_distill.py",
    "--profile", $Profile,
    "--teacher", $Teacher,
    "--student-init", $StudentInit,
    "--rp-range", "15",
    "--perlevel-rp-ranges", $PerLevelRpRanges,
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData,
    "--split", "train",
    "--max-images", [string]$MaxImages,
    "--epochs", "4",
    "--batch", [string]$Batch,
    "--workers", "4",
    "--device", $Device,
    "--lr", "0.000005",
    "--train-scope", "detect_head",
    "--alpha-dfl", "0.20",
    "--alpha-decoded", "0.03",
    "--alpha-topk", "0.08",
    "--alpha-iou", "0.04",
    "--alpha-cls", "0.15",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_r6_train_${name}.json",
    "--md", "docs/report/d3_r6_train_${name}.md",
    "--csv", "results/raw_csv/d3_perlevel_r6_distill.csv"
  )
  Invoke-GatedVal $name $best
}

if ($Stage -eq "smoke_finetune") {
  Invoke-SmokeFinetune
} elseif ($Stage -eq "smoke_kd") {
  Invoke-SmokeKd
} else {
  Invoke-SmokeFinetune
  Invoke-SmokeKd
}

Write-Host "[D3-R6] done"

