param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$Data = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$Val500 = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Val1000 = "datasets/coco2017/coco_val2017_1000.yaml",
  [string]$R12Checkpoint = "outputs/d3_candidate_finetune/d3_decodeaware9_boxhead_e5n10k_ft20/weights/best.pt",
  [string]$KDv2Checkpoint = "outputs/d3_regmax10_kd_v2/r10_train_like_kdv2_e5ft10_finetune/weights/best.pt",
  [ValidateSet("supft", "s1only", "noqcls", "all")]
  [string]$Variant = "supft",
  [string]$Device = "0",
  [int]$ImgSz = 576,
  [int]$Batch = 16,
  [int]$TrainImages = 2000,
  [int]$SupFtEpochs = 30,
  [int]$S1Epochs = 3,
  [int]$S2Epochs = 3,
  [int]$StageFtEpochs = 25,
  [double]$FtLr = 0.00003,
  [double]$DistillLr = 0.00005,
  [double]$Coco500Map5095Min = 0.353,
  [string]$Centers = "0,1,2,3,4,5,6,7,10,15",
  [switch]$ForceCoco1000,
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
  Write-Host "[D3-KDv3-LowDisturb] $Title"
  $oldErrorActionPreference = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $Python @PyArgs
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $oldErrorActionPreference
  }
  if ($exitCode -ne 0) {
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
    [double]$Lr,
    [string[]]$ExtraArgs
  )
  $pyArgs = @(
    "src/training/d3_distill_rpdfl_v3.py",
    "--teacher", $Teacher,
    "--student-init", $StudentInit,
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
    "--lr", [string]$Lr,
    "--project", "outputs/d3_regmax10_kd_v3",
    "--name", $StageName,
    "--json", "results/json/d3_regmax10_${StageName}.json",
    "--md", "docs/report/d3_regmax10_${StageName}.md",
    "--csv", "results/raw_csv/d3_regmax10_kd_v3_lowdisturb.csv"
  )
  $pyArgs += $ExtraArgs
  Invoke-Step $Title $pyArgs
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
    "--mode", "dfl",
    "--checkpoint", $Checkpoint,
    "--data", $DataYaml,
    "--imgsz", [string]$ImgSz,
    "--batch", [string]$Batch,
    "--device", $Device,
    "--regmax", "10",
    "--rp-range", "15",
    "--dfl-centers", $Centers,
    "--name", "${Name}_${Subset}",
    "--json", "results/json/d3_goal_val_${Name}_${Subset}.json",
    "--md", "docs/report/d3_goal_val_${Name}_${Subset}.md",
    "--csv", "results/raw_csv/d3_kdv3_lowdisturb_val.csv"
  )
}

function Get-Map5095 {
  param([string]$JsonPath)
  $data = Get-Content -Raw -Path $JsonPath | ConvertFrom-Json
  return [double]$data.row.map50_95
}

function Invoke-DiagnosisAndGate {
  param(
    [string]$Name,
    [string]$Checkpoint
  )
  if (-not $SkipDiagnosis) {
    Invoke-Step "COCO1000 AP90 diagnosis $Name" @(
      "src/analysis/d3_coco_error_diagnosis.py",
      "--candidate", "r12_traincenters|$R12Checkpoint|12|15|0,1,2,3,4,5,6,7,8,9,12,15",
      "--candidate", "r10_train_like_kdv2a|$KDv2Checkpoint|10|15|$Centers",
      "--candidate", "$Name|$Checkpoint|10|15|$Centers",
      "--data", $Val1000,
      "--imgsz", [string]$ImgSz,
      "--batch", [string]$Batch,
      "--device", $Device,
      "--json", "results/json/d3_goal_coco1000_${Name}_ap90_diagnosis.json",
      "--csv", "results/raw_csv/d3_goal_coco1000_${Name}_ap90_diagnosis.csv",
      "--md", "docs/report/d3_goal_coco1000_${Name}_ap90_diagnosis.md"
    )
  }

  if ((-not $SkipDiagnosis) -and (-not $SkipGate)) {
    Invoke-Step "KDv3 gate $Name" @(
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
}

function Test-And-Continue {
  param([string]$Name)
  $jsonPath = "results/json/d3_goal_val_${Name}_coco500.json"
  $map5095 = Get-Map5095 $jsonPath
  Write-Host "[D3-KDv3-LowDisturb] $Name COCO500 mAP50-95=$map5095 gate>=$Coco500Map5095Min"
  if (($map5095 -lt $Coco500Map5095Min) -and (-not $ForceCoco1000)) {
    Write-Host "[D3-KDv3-LowDisturb] skip COCO1000/diagnosis for $Name"
    return $false
  }
  return $true
}

function Run-SupFt {
  $name = "r10_train_like_kdv3_kdv2init_supft_m2k_ft${SupFtEpochs}_lr3e5"
  Invoke-KDv3 "KDv2-init supervised-only low-LR fine-tune" $name "all" 0 $SupFtEpochs $KDv2Checkpoint $FtLr @(
    "--alpha-feature", "0.0",
    "--quality-gamma", "0.0",
    "--alpha-quality-cls", "0.0",
    "--alpha-dfl-var", "0.0",
    "--alpha-dfl-entropy", "0.0",
    "--alpha-dfl-tail", "0.0",
    "--dfl-shape-warmup-epochs", "0"
  )
  $ckpt = "outputs/d3_regmax10_kd_v3/${name}_finetune/weights/best.pt"
  Invoke-Val $name $ckpt $Val500 "coco500"
  if (Test-And-Continue $name) {
    Invoke-Val $name $ckpt $Val1000 "coco1000"
    Invoke-DiagnosisAndGate $name $ckpt
  }
}

function Run-S1Only {
  $name = "r10_train_like_kdv3_kdv2init_s1only_m2k_s${S1Epochs}ft${StageFtEpochs}_lr3e5"
  $s1Name = "${name}_s1_boxalign"
  $ftName = "${name}_ft"
  $s1Best = "outputs/d3_regmax10_kd_v3/${s1Name}/weights/best_distill.pt"
  Invoke-KDv3 "S1-only KDv2-init box/DFL alignment" $s1Name "box_head" $S1Epochs 0 $KDv2Checkpoint $DistillLr @(
    "--quality-gamma", "0.0",
    "--alpha-quality-cls", "0.0",
    "--alpha-dfl-var", "0.01",
    "--alpha-dfl-entropy", "0.0",
    "--alpha-dfl-tail", "0.0",
    "--dfl-shape-warmup-epochs", "0"
  )
  Invoke-KDv3 "S1-only supervised low-LR fine-tune" $ftName "all" 0 $StageFtEpochs $s1Best $FtLr @(
    "--alpha-feature", "0.0",
    "--quality-gamma", "0.0",
    "--alpha-quality-cls", "0.0",
    "--alpha-dfl-var", "0.0",
    "--alpha-dfl-entropy", "0.0",
    "--alpha-dfl-tail", "0.0",
    "--dfl-shape-warmup-epochs", "0"
  )
  $ckpt = "outputs/d3_regmax10_kd_v3/${ftName}_finetune/weights/best.pt"
  Invoke-Val $name $ckpt $Val500 "coco500"
  if (Test-And-Continue $name) {
    Invoke-Val $name $ckpt $Val1000 "coco1000"
    Invoke-DiagnosisAndGate $name $ckpt
  }
}

function Run-NoQcls {
  $name = "r10_train_like_kdv3_kdv2init_noqcls_m2k_s${S1Epochs}s${S2Epochs}ft${StageFtEpochs}_lr3e5"
  $s1Name = "${name}_s1_boxalign"
  $s2Name = "${name}_s2_noqcls"
  $ftName = "${name}_ft"
  $s1Best = "outputs/d3_regmax10_kd_v3/${s1Name}/weights/best_distill.pt"
  $s2Best = "outputs/d3_regmax10_kd_v3/${s2Name}/weights/best_distill.pt"
  Invoke-KDv3 "No-qcls S1 box/DFL alignment" $s1Name "box_head" $S1Epochs 0 $KDv2Checkpoint $DistillLr @(
    "--quality-gamma", "0.0",
    "--alpha-quality-cls", "0.0",
    "--alpha-dfl-var", "0.01",
    "--alpha-dfl-entropy", "0.0",
    "--alpha-dfl-tail", "0.0",
    "--dfl-shape-warmup-epochs", "0"
  )
  Invoke-KDv3 "No-qcls S2 detect-head mild DFL alignment" $s2Name "detect_head" $S2Epochs 0 $s1Best $DistillLr @(
    "--quality-gamma", "0.0",
    "--alpha-quality-cls", "0.0",
    "--alpha-dfl-var", "0.01",
    "--alpha-dfl-entropy", "0.0",
    "--alpha-dfl-tail", "0.005",
    "--dfl-shape-warmup-epochs", "0"
  )
  Invoke-KDv3 "No-qcls supervised low-LR fine-tune" $ftName "all" 0 $StageFtEpochs $s2Best $FtLr @(
    "--alpha-feature", "0.0",
    "--quality-gamma", "0.0",
    "--alpha-quality-cls", "0.0",
    "--alpha-dfl-var", "0.0",
    "--alpha-dfl-entropy", "0.0",
    "--alpha-dfl-tail", "0.0",
    "--dfl-shape-warmup-epochs", "0"
  )
  $ckpt = "outputs/d3_regmax10_kd_v3/${ftName}_finetune/weights/best.pt"
  Invoke-Val $name $ckpt $Val500 "coco500"
  if (Test-And-Continue $name) {
    Invoke-Val $name $ckpt $Val1000 "coco1000"
    Invoke-DiagnosisAndGate $name $ckpt
  }
}

if ($Variant -eq "supft" -or $Variant -eq "all") {
  Run-SupFt
}
if ($Variant -eq "s1only" -or $Variant -eq "all") {
  Run-S1Only
}
if ($Variant -eq "noqcls" -or $Variant -eq "all") {
  Run-NoQcls
}

Write-Host "[D3-KDv3-LowDisturb] done"

