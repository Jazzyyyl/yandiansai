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
  [int]$TrainImages = 2000,
  [int]$S1Epochs = 5,
  [int]$S2Epochs = 5,
  [int]$S3DistillEpochs = 0,
  [int]$S3FinetuneEpochs = 20,
  [string]$Centers = "0,1,2,3,4,5,6,7,10,15",
  [string]$Name = "r10_train_like_kdv3_staged_m2k_s5s5ft20",
  [string]$InitialStudent = "",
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
  Write-Host "[D3-KDv3-Staged] $Title"
  & $Python @PyArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Step failed: $Title"
  }
}

function Invoke-KDv3 {
  param(
    [string]$Title,
    [string]$StageName,
    [string]$TrainScope,
    [int]$DistillEpochs,
    [int]$FinetuneEpochs,
    [string]$StudentInit,
    [string[]]$ExtraArgs
  )
  $pyArgs = @(
    "src/training/d3_distill_rpdfl_v3.py",
    "--teacher", $Teacher,
    "--regmax", "10",
    "--rp-range", "15",
    "--dfl-centers", $Centers,
    "--imgsz", [string]$ImgSz,
    "--data", $Data,
    "--split", "train",
    "--max-images", [string]$TrainImages,
    "--distill-epochs", [string]$DistillEpochs,
    "--finetune-epochs", [string]$FinetuneEpochs,
    "--batch", [string]$Batch,
    "--workers", "4",
    "--device", $Device,
    "--train-scope", $TrainScope,
    "--teacher-score-thr", "0.20",
    "--teacher-topk", "100",
    "--student-topk", "600",
    "--teacher-nms-iou", "0.60",
    "--match-iou-thr", "0.30",
    "--hard-match-iou-thr", "0.60",
    "--alpha-dfl-kl", "1.0",
    "--alpha-dfl-exp", "0.25",
    "--alpha-raw-cls-kl", "0.5",
    "--alpha-match-box-l1", "0.5",
    "--alpha-match-box-ciou", "1.0",
    "--alpha-match-cls", "0.25",
    "--alpha-feature", "0.03",
    "--finetune-box", "8.0",
    "--finetune-cls", "0.5",
    "--finetune-dfl", "1.6",
    "--project", "outputs/d3_regmax10_kd_v3",
    "--name", $StageName,
    "--json", "results/json/d3_regmax10_${StageName}.json",
    "--md", "docs/report/d3_regmax10_${StageName}.md",
    "--csv", "results/raw_csv/d3_regmax10_kd_v3_staged.csv"
  )
  if ($StudentInit.Trim().Length -gt 0) {
    $pyArgs += @("--student-init", $StudentInit)
  }
  $pyArgs += $ExtraArgs
  Invoke-Step $Title $pyArgs
}

$s1Name = "${Name}_s1_boxalign"
$s2Name = "${Name}_s2_qcls"
$s3Name = "${Name}_s3_ft"
$s1Best = "outputs/d3_regmax10_kd_v3/${s1Name}/weights/best_distill.pt"
$s2Best = "outputs/d3_regmax10_kd_v3/${s2Name}/weights/best_distill.pt"
$s3Best = "outputs/d3_regmax10_kd_v3/${s3Name}_finetune/weights/best.pt"

Invoke-KDv3 "S1 box/DFL head alignment" $s1Name "box_head" $S1Epochs 0 $InitialStudent @(
  "--quality-gamma", "0.0",
  "--alpha-quality-cls", "0.0",
  "--alpha-dfl-var", "0.02",
  "--alpha-dfl-entropy", "0.0",
  "--alpha-dfl-tail", "0.0",
  "--dfl-shape-warmup-epochs", "0"
)

Invoke-KDv3 "S2 quality-aware detect head" $s2Name "detect_head" $S2Epochs 0 $s1Best @(
  "--quality-gamma", "0.5",
  "--alpha-quality-cls", "0.20",
  "--alpha-dfl-var", "0.02",
  "--alpha-dfl-entropy", "0.01",
  "--alpha-dfl-tail", "0.02",
  "--dfl-shape-warmup-epochs", "2"
)

Invoke-KDv3 "S3 low-LR supervised fine-tune" $s3Name "all" $S3DistillEpochs $S3FinetuneEpochs $s2Best @(
  "--quality-gamma", "0.5",
  "--alpha-quality-cls", "0.10",
  "--alpha-dfl-var", "0.01",
  "--alpha-dfl-entropy", "0.0",
  "--alpha-dfl-tail", "0.01",
  "--dfl-shape-warmup-epochs", "0",
  "--lr", "0.00005"
)

if (-not $SkipVal) {
  Invoke-Step "COCO500 validation" @(
    "src/analysis/d3_gpu_candidate_val.py",
    "--mode", "dfl",
    "--checkpoint", $s3Best,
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
    "--csv", "results/raw_csv/d3_kdv3_staged_val.csv"
  )
  Invoke-Step "COCO1000 validation" @(
    "src/analysis/d3_gpu_candidate_val.py",
    "--mode", "dfl",
    "--checkpoint", $s3Best,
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
    "--csv", "results/raw_csv/d3_kdv3_staged_val.csv"
  )
}

if ((-not $SkipVal) -and (-not $SkipDiagnosis)) {
  Invoke-Step "COCO1000 AP90 diagnosis" @(
    "src/analysis/d3_coco_error_diagnosis.py",
    "--candidate", "r12_traincenters|$R12Checkpoint|12|15|0,1,2,3,4,5,6,7,8,9,12,15",
    "--candidate", "r10_train_like_kdv2a|$KDv2Checkpoint|10|15|$Centers",
    "--candidate", "$Name|$s3Best|10|15|$Centers",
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

Write-Host "[D3-KDv3-Staged] done"

