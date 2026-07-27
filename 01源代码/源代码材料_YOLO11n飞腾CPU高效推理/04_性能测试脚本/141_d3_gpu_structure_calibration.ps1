param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [ValidateSet("boxcont", "classcal", "detectcal", "all")]
  [string]$Variant = "classcal",
  [ValidateSet("pl_i")]
  [string]$Profile = "pl_i",
  [string]$Teacher = "models/raw/yolo11n.pt",
  [string]$StudentInit = "outputs/d3_per_level_regmax/d3_structure_pl_i_all12_12_12_m10000_e20ft0_boxhead/weights/best_distill.pt",
  [string]$TrainData = "datasets/coco2017/coco_train2017_2k.yaml",
  [string]$Val500 = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Val1000 = "datasets/coco2017/coco_val2017_1000.yaml",
  [string]$Device = "0",
  [int]$ImgSz = 576,
  [int]$Batch = 16,
  [int]$MaxImages = 2000,
  [double]$Coco500Map5095Min = 0.353,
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
  Write-Host "[D3-Struct-Calib] $Title"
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
    "--name", "${Name}_${Subset}",
    "--json", "results/json/d3_goal_val_${Name}_${Subset}.json",
    "--md", "docs/report/d3_goal_val_${Name}_${Subset}.md",
    "--csv", "results/raw_csv/d3_structure_calibration_val.csv"
  )
}

function Get-VariantSpec {
  param([string]$Key)
  switch ($Key) {
    "boxcont" {
      return @{
        Scope = "box_head"
        Epochs = 10
        Lr = "0.00002"
        AlphaDfl = "1.0"
        AlphaDecoded = "0.25"
        AlphaTopk = "0.5"
        AlphaIou = "0.25"
        AlphaCls = "0.02"
      }
    }
    "classcal" {
      return @{
        Scope = "class_head"
        Epochs = 6
        Lr = "0.00002"
        AlphaDfl = "0.0"
        AlphaDecoded = "0.0"
        AlphaTopk = "0.0"
        AlphaIou = "0.0"
        AlphaCls = "0.5"
      }
    }
    "detectcal" {
      return @{
        Scope = "detect_head"
        Epochs = 6
        Lr = "0.00001"
        AlphaDfl = "0.25"
        AlphaDecoded = "0.05"
        AlphaTopk = "0.1"
        AlphaIou = "0.05"
        AlphaCls = "0.2"
      }
    }
    default { throw "unknown calibration variant $Key" }
  }
}

function Invoke-CalibVariant {
  param([string]$Key)

  if (-not (Test-Path $StudentInit)) {
    throw "StudentInit not found: $StudentInit"
  }
  if (-not (Test-Path $TrainData)) {
    throw "TrainData not found: $TrainData"
  }

  $spec = Get-VariantSpec $Key
  $name = "d3_structure_pl_i_all12_12_12_calib_${Key}_m${MaxImages}_e$($spec.Epochs)"
  $best = "outputs/d3_per_level_regmax/${name}/weights/best_distill.pt"

  Invoke-Step "Calibration $Key from $StudentInit" @(
    "src/training/d3_per_level_regmax_distill.py",
    "--profile", $Profile,
    "--teacher", $Teacher,
    "--student-init", $StudentInit,
    "--rp-range", "15",
    "--imgsz", [string]$ImgSz,
    "--data", $TrainData,
    "--split", "train",
    "--max-images", [string]$MaxImages,
    "--epochs", [string]$spec.Epochs,
    "--batch", [string]$Batch,
    "--workers", "4",
    "--device", $Device,
    "--lr", [string]$spec.Lr,
    "--train-scope", $spec.Scope,
    "--alpha-dfl", $spec.AlphaDfl,
    "--alpha-decoded", $spec.AlphaDecoded,
    "--alpha-topk", $spec.AlphaTopk,
    "--alpha-iou", $spec.AlphaIou,
    "--alpha-cls", $spec.AlphaCls,
    "--project", "outputs/d3_per_level_regmax",
    "--name", $name,
    "--json", "results/json/d3_structure_${name}.json",
    "--md", "docs/report/d3_structure_${name}.md",
    "--csv", "results/raw_csv/d3_structure_calibration_distill.csv"
  )

  if (-not $SkipVal) {
    Invoke-Val $name $best $Val500 "coco500"
    $map5095 = Get-Map5095 "results/json/d3_goal_val_${name}_coco500.json"
    Write-Host "[D3-Struct-Calib] $name COCO500 mAP50-95=$map5095 gate>=$Coco500Map5095Min"
    if (($map5095 -ge $Coco500Map5095Min) -or $ForceCoco1000) {
      Invoke-Val $name $best $Val1000 "coco1000"
    } else {
      Write-Host "[D3-Struct-Calib] skip COCO1000 for $name"
    }
  }
}

if ($Variant -eq "all") {
  Invoke-CalibVariant "classcal"
  Invoke-CalibVariant "boxcont"
  Invoke-CalibVariant "detectcal"
} else {
  Invoke-CalibVariant $Variant
}

Write-Host "[D3-Struct-Calib] done"

