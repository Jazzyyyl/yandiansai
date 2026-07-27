param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [ValidateSet("pl_g", "pl_h", "pl_i", "all")]
  [string]$Profile = "pl_g",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$TrainData = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$Val500 = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Val1000 = "datasets/coco2017/coco_val2017_1000.yaml",
  [string]$Device = "0",
  [int]$ImgSz = 576,
  [int]$Batch = 16,
  [int]$DistillImages = 2000,
  [int]$DistillEpochs = 5,
  [int]$FineTuneEpochs = 20,
  [double]$DistillLr = 0.00005,
  [double]$Coco500Map5095Min = 0.353,
  [switch]$ForceCoco1000,
  [switch]$SkipProbe,
  [switch]$SkipFineTune,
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
  Write-Host "[D3-Structure] $Title"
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

function Get-ProfileSpec {
  param([string]$Key)
  switch ($Key) {
    "pl_g" { return @{ Profile = "pl_g"; Regs = "12/12/10"; Name = "pl_g_p5safe_12_12_10" } }
    "pl_h" { return @{ Profile = "pl_h"; Regs = "12/10/10"; Name = "pl_h_midtail_12_10_10" } }
    "pl_i" { return @{ Profile = "pl_i"; Regs = "12/12/12"; Name = "pl_i_all12_12_12" } }
    default { throw "unknown profile $Key" }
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
    [string]$ProfileKey,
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
    "--profile", $ProfileKey,
    "--rp-range", "15",
    "--name", "${Name}_${Subset}",
    "--json", "results/json/d3_goal_val_${Name}_${Subset}.json",
    "--md", "docs/report/d3_goal_val_${Name}_${Subset}.md",
    "--csv", "results/raw_csv/d3_structure_recovery_val.csv"
  )
}

function Invoke-StructureCandidate {
  param([string]$ProfileKey)

  $spec = Get-ProfileSpec $ProfileKey
  $profileName = $spec.Name
  $baseName = "d3_structure_${profileName}_m${DistillImages}_e${DistillEpochs}ft${FineTuneEpochs}"
  $distillName = "${baseName}_boxhead"
  $fineTuneName = "${baseName}_ft"
  $distillBest = "outputs/d3_per_level_regmax/${distillName}/weights/best_distill.pt"
  $finalBest = if ($SkipFineTune) {
    $distillBest
  } else {
    "outputs/d3_candidate_finetune/${fineTuneName}/weights/best.pt"
  }

  if (-not $SkipProbe) {
    Invoke-Step "Probe $profileName" @(
      "src/analysis/d3_per_level_regmax_probe.py",
      "--profile", $ProfileKey,
      "--imgsz", [string]$ImgSz,
      "--weights", $Teacher,
      "--rp-range", "15",
      "--device", $Device,
      "--json", "results/json/d3_structure_probe_${profileName}_img${ImgSz}.json",
      "--md", "docs/report/d3_structure_probe_${profileName}_img${ImgSz}.md",
      "--csv", "results/raw_csv/d3_structure_probe.csv"
    )
  }

  Invoke-Step "Box-head distill $profileName" @(
    "src/training/d3_per_level_regmax_distill.py",
    "--profile", $ProfileKey,
    "--teacher", $Teacher,
    "--rp-range", "15",
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData,
    "--split", "train",
    "--max-images", [string]$DistillImages,
    "--epochs", [string]$DistillEpochs,
    "--batch", [string]$Batch,
    "--workers", "4",
    "--device", $Device,
    "--lr", [string]$DistillLr,
    "--train-scope", "box_head",
    "--alpha-dfl", "1.0",
    "--alpha-decoded", "0.25",
    "--alpha-topk", "0.5",
    "--alpha-iou", "0.25",
    "--alpha-cls", "0.02",
    "--project", "outputs/d3_per_level_regmax",
    "--name", $distillName,
    "--json", "results/json/d3_structure_${distillName}.json",
    "--md", "docs/report/d3_structure_${distillName}.md",
    "--csv", "results/raw_csv/d3_structure_recovery_distill.csv"
  )

  if (-not $SkipFineTune) {
    Invoke-Step "Supervised fine-tune $profileName" @(
      "src/training/d3_gpu_candidate_finetune.py",
      "--mode", "per_level",
      "--checkpoint", $distillBest,
      "--data", $TrainData,
      "--imgsz", [string]$ImgSz,
      "--epochs", [string]$FineTuneEpochs,
      "--batch", [string]$Batch,
      "--workers", "4",
      "--device", $Device,
      "--profile", $ProfileKey,
      "--rp-range", "15",
      "--box", "8.0",
      "--cls", "0.5",
      "--dfl", "1.6",
      "--project", "outputs/d3_candidate_finetune",
      "--name", $fineTuneName,
      "--json", "results/json/d3_structure_${fineTuneName}.json",
      "--md", "docs/report/d3_structure_${fineTuneName}.md",
      "--csv", "results/raw_csv/d3_structure_recovery_finetune.csv"
    )
  }

  if (-not $SkipVal) {
    Invoke-Val $baseName $ProfileKey $finalBest $Val500 "coco500"
    $map5095 = Get-Map5095 "results/json/d3_goal_val_${baseName}_coco500.json"
    Write-Host "[D3-Structure] $baseName COCO500 mAP50-95=$map5095 gate>=$Coco500Map5095Min"
    if (($map5095 -ge $Coco500Map5095Min) -or $ForceCoco1000) {
      Invoke-Val $baseName $ProfileKey $finalBest $Val1000 "coco1000"
    } else {
      Write-Host "[D3-Structure] skip COCO1000 for $baseName"
    }
  }
}

if ($Profile -eq "all") {
  Invoke-StructureCandidate "pl_g"
  Invoke-StructureCandidate "pl_h"
  Invoke-StructureCandidate "pl_i"
} else {
  Invoke-StructureCandidate $Profile
}

Write-Host "[D3-Structure] done"

