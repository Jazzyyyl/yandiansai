param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$Data = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$Val500 = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Val1000 = "datasets/coco2017/coco_val2017_1000.yaml",
  [string]$R12Checkpoint = "outputs/d3_candidate_finetune/d3_decodeaware9_boxhead_e5n10k_ft20/weights/best.pt",
  [string]$KDv2Checkpoint = "outputs/d3_regmax10_kd_v2/r10_train_like_kdv2_e5ft10_finetune/weights/best.pt",
  [string]$Device = "0",
  [int]$ImgSz = 576,
  [int]$Batch = 16,
  [int]$SmokeImages = 16,
  [int]$TrainImages = 2000,
  [int]$DistillEpochs = 5,
  [int]$FinetuneEpochs = 10,
  [string]$Centers = "0,1,2,3,4,5,6,7,10,15",
  [ValidateSet("base", "qcls", "dfl", "combo", "all")]
  [string]$RunSet = "all",
  [switch]$SmokeOnly,
  [switch]$SkipDiagnosis
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root
$Runner = Join-Path $PSScriptRoot "132_d3_gpu_kdv3_matchbox.ps1"

function Invoke-Variant {
  param(
    [string]$Title,
    [string]$VariantName,
    [string[]]$ExtraArgs
  )
  Write-Host "[D3-KDv3-Matrix] $Title -> $VariantName"
  $runnerArgs = @(
    "-ExecutionPolicy", "Bypass",
    "-File", $Runner,
    "-Python", $Python,
    "-Teacher", $Teacher,
    "-Data", $Data,
    "-Val500", $Val500,
    "-Val1000", $Val1000,
    "-R12Checkpoint", $R12Checkpoint,
    "-KDv2Checkpoint", $KDv2Checkpoint,
    "-Device", $Device,
    "-ImgSz", [string]$ImgSz,
    "-Batch", [string]$Batch,
    "-SmokeImages", [string]$SmokeImages,
    "-TrainImages", [string]$TrainImages,
    "-DistillEpochs", [string]$DistillEpochs,
    "-FinetuneEpochs", [string]$FinetuneEpochs,
    "-Centers", $Centers,
    "-Name", $VariantName
  ) + $ExtraArgs
  if ($SmokeOnly) {
    $runnerArgs += @("-SkipTrain", "-SkipVal", "-SkipDiagnosis")
  } elseif ($SkipDiagnosis) {
    $runnerArgs += @("-SkipDiagnosis")
  }
  & powershell @runnerArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Variant failed: $VariantName"
  }
}

if ($RunSet -in @("base", "all")) {
  Invoke-Variant "P1 base matched-box" "r10_train_like_kdv3_matchbox_m2k_e5ft10" @()
  Invoke-Variant "P1 loose matching" "r10_train_like_kdv3_matchbox_loose_m2k_e5ft10" @(
    "-TeacherScoreThr", "0.15",
    "-StudentTopK", "800",
    "-MatchIouThr", "0.25",
    "-QualityGamma", "0.0",
    "-AlphaUnmatchedSuppress", "0.0"
  )
}

if ($RunSet -in @("qcls", "all")) {
  Invoke-Variant "P2 quality-aware cls gamma 0.5" "r10_train_like_kdv3_qcls_g05_m2k_e5ft10" @(
    "-QualityGamma", "0.5",
    "-AlphaQualityCls", "0.25"
  )
  Invoke-Variant "P2 quality-aware cls gamma 1.0" "r10_train_like_kdv3_qcls_g10_m2k_e5ft10" @(
    "-QualityGamma", "1.0",
    "-AlphaQualityCls", "0.25"
  )
}

if ($RunSet -in @("dfl", "all")) {
  Invoke-Variant "P3 DFL mean+variance" "r10_train_like_kdv3_dfl_meanvar_m2k_e5ft10" @(
    "-AlphaDflVar", "0.03"
  )
  Invoke-Variant "P3 DFL entropy+tail" "r10_train_like_kdv3_dfl_entropy_tail_m2k_e5ft10" @(
    "-AlphaDflVar", "0.02",
    "-AlphaDflEntropy", "0.02",
    "-AlphaDflTail", "0.04",
    "-DflShapeWarmupEpochs", "2"
  )
}

if ($RunSet -in @("combo", "all")) {
  Invoke-Variant "P2+P3 conservative combo" "r10_train_like_kdv3_qcls_g05_tail_m2k_e5ft10" @(
    "-QualityGamma", "0.5",
    "-AlphaQualityCls", "0.15",
    "-AlphaDflVar", "0.02",
    "-AlphaDflTail", "0.03",
    "-DflShapeWarmupEpochs", "2"
  )
}

Write-Host "[D3-KDv3-Matrix] done"

