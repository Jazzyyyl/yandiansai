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
  [string]$Name = "r10_train_like_kdv3_matchbox_m2k_e5ft10",
  [double]$TeacherScoreThr = 0.25,
  [int]$TeacherTopK = 100,
  [int]$StudentTopK = 400,
  [double]$TeacherNmsIou = 0.60,
  [double]$MatchIouThr = 0.35,
  [double]$HardMatchIouThr = 0.60,
  [double]$QualityGamma = 0.0,
  [double]$AlphaQualityCls = 0.0,
  [double]$AlphaDflVar = 0.0,
  [double]$AlphaDflEntropy = 0.0,
  [double]$AlphaDflTail = 0.0,
  [string]$DflTailThresholds = "7,10",
  [int]$DflShapeWarmupEpochs = 0,
  [double]$AlphaHardBoxL1 = 0.0,
  [double]$AlphaUnmatchedSuppress = 0.0,
  [switch]$SkipSmoke,
  [switch]$SkipTrain,
  [switch]$SkipVal,
  [switch]$SkipDiagnosis,
  [switch]$SkipGate
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Invoke-Step {
  param(
    [string]$Title,
    [string[]]$PyArgs
  )
  Write-Host "[D3-KDv3] $Title"
  & $Python @PyArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Step failed: $Title"
  }
}

$common = @(
  "src/training/d3_distill_rpdfl_v3.py",
  "--teacher", $Teacher,
  "--regmax", "10",
  "--rp-range", "15",
  "--dfl-centers", $Centers,
  "--imgsz", [string]$ImgSz,
  "--data", $Data,
  "--split", "train",
  "--batch", [string]$Batch,
  "--workers", "4",
  "--device", $Device,
  "--train-scope", "all",
  "--teacher-score-thr", [string]$TeacherScoreThr,
  "--teacher-topk", [string]$TeacherTopK,
  "--student-topk", [string]$StudentTopK,
  "--teacher-nms-iou", [string]$TeacherNmsIou,
  "--match-iou-thr", [string]$MatchIouThr,
  "--hard-match-iou-thr", [string]$HardMatchIouThr,
  "--quality-gamma", [string]$QualityGamma,
  "--alpha-dfl-kl", "1.0",
  "--alpha-dfl-exp", "0.25",
  "--alpha-dfl-var", [string]$AlphaDflVar,
  "--alpha-dfl-entropy", [string]$AlphaDflEntropy,
  "--alpha-dfl-tail", [string]$AlphaDflTail,
  "--dfl-tail-thresholds", $DflTailThresholds,
  "--dfl-shape-warmup-epochs", [string]$DflShapeWarmupEpochs,
  "--alpha-raw-cls-kl", "0.5",
  "--alpha-match-box-l1", "0.5",
  "--alpha-match-box-ciou", "1.0",
  "--alpha-match-cls", "0.25",
  "--alpha-quality-cls", [string]$AlphaQualityCls,
  "--alpha-hard-box-l1", [string]$AlphaHardBoxL1,
  "--alpha-unmatched-suppress", [string]$AlphaUnmatchedSuppress,
  "--alpha-feature", "0.05",
  "--finetune-box", "8.0",
  "--finetune-cls", "0.5",
  "--finetune-dfl", "1.6",
  "--project", "outputs/d3_regmax10_kd_v3",
  "--csv", "results/raw_csv/d3_regmax10_kd_v3_matchbox.csv"
)

if (-not $SkipSmoke) {
  $smokeName = "${Name}_smoke_e1"
  Invoke-Step "matched-box smoke" ($common + @(
    "--name", $smokeName,
    "--max-images", [string]$SmokeImages,
    "--distill-epochs", "1",
    "--finetune-epochs", "0",
    "--json", "results/json/d3_regmax10_${smokeName}.json",
    "--md", "docs/report/d3_regmax10_${smokeName}.md"
  ))
}

if (-not $SkipTrain) {
  Invoke-Step "matched-box train2k" ($common + @(
    "--name", $Name,
    "--max-images", [string]$TrainImages,
    "--distill-epochs", [string]$DistillEpochs,
    "--finetune-epochs", [string]$FinetuneEpochs,
    "--json", "results/json/d3_regmax10_${Name}.json",
    "--md", "docs/report/d3_regmax10_${Name}.md"
  ))
}

$ckpt = "outputs/d3_regmax10_kd_v3/${Name}_finetune/weights/best.pt"

if (-not $SkipVal) {
  Invoke-Step "COCO500 validation" @(
    "src/analysis/d3_gpu_candidate_val.py",
    "--mode", "dfl",
    "--checkpoint", $ckpt,
    "--data", $Val500,
    "--imgsz", [string]$ImgSz,
    "--batch", [string]$Batch,
    "--device", $Device,
    "--regmax", "10",
    "--rp-range", "15",
    "--dfl-centers", $Centers,
    "--name", "${Name}_coco500",
    "--json", "results/json/d3_goal_val_${Name}_coco500.json",
    "--md", "docs/report/d3_goal_val_${Name}_coco500.md",
    "--csv", "results/raw_csv/d3_kdv3_matchbox_val.csv"
  )
  Invoke-Step "COCO1000 validation" @(
    "src/analysis/d3_gpu_candidate_val.py",
    "--mode", "dfl",
    "--checkpoint", $ckpt,
    "--data", $Val1000,
    "--imgsz", [string]$ImgSz,
    "--batch", [string]$Batch,
    "--device", $Device,
    "--regmax", "10",
    "--rp-range", "15",
    "--dfl-centers", $Centers,
    "--name", "${Name}_coco1000",
    "--json", "results/json/d3_goal_val_${Name}_coco1000.json",
    "--md", "docs/report/d3_goal_val_${Name}_coco1000.md",
    "--csv", "results/raw_csv/d3_kdv3_matchbox_val.csv"
  )
}

if ((-not $SkipVal) -and (-not $SkipDiagnosis)) {
  Invoke-Step "COCO1000 AP90 diagnosis" @(
    "src/analysis/d3_coco_error_diagnosis.py",
    "--candidate", "r12_traincenters|$R12Checkpoint|12|15|0,1,2,3,4,5,6,7,8,9,12,15",
    "--candidate", "r10_train_like_kdv2a|$KDv2Checkpoint|10|15|$Centers",
    "--candidate", "$Name|$ckpt|10|15|$Centers",
    "--data", $Val1000,
    "--imgsz", [string]$ImgSz,
    "--batch", [string]$Batch,
    "--device", $Device,
    "--json", "results/json/d3_goal_coco1000_${Name}_ap90_diagnosis.json",
    "--csv", "results/raw_csv/d3_goal_coco1000_${Name}_ap90_diagnosis.csv",
    "--md", "docs/report/d3_goal_coco1000_${Name}_ap90_diagnosis.md"
  )
}

if ((-not $SkipVal) -and (-not $SkipDiagnosis) -and (-not $SkipGate)) {
  Invoke-Step "KDv3 intermediate gate" @(
    "src/analysis/d3_kdv3_final_gate.py",
    "--candidate-name", $Name,
    "--candidate-coco1000-json", "results/json/d3_goal_val_${Name}_coco1000.json",
    "--diagnosis-json", "results/json/d3_goal_coco1000_${Name}_ap90_diagnosis.json",
    "--candidate-diagnosis-name", $Name,
    "--json", "results/json/d3_kdv3_final_gate_${Name}.json",
    "--md", "docs/report/d3_kdv3_final_gate_${Name}.md",
    "--csv", "results/raw_csv/d3_kdv3_final_gate.csv"
  )
}

Write-Host "[D3-KDv3] done"

