param(
  [ValidateSet("supervised", "val500", "val1000", "kd", "kd_val500", "kd_val1000", "layerwise", "all")]
  [string]$Stage = "all",
  [string]$Only = "",
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$TrainData = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$Val500Data = "datasets/coco2017/coco_val2017_500.yaml",
  [string]$Val1000Data = "datasets/coco2017/coco_val2017_1000.yaml",
  [int]$ImgSz = 576,
  [int]$SupervisedEpochs = 20,
  [int]$DistillEpochs = 20,
  [int]$FinetuneEpochs = 50,
  [int]$MaxImages = 10000,
  [int]$Batch = 16,
  [int]$Workers = 4,
  [string]$Device = "0",
  [string]$TrainScope = "box_head",
  [string]$Best = "",
  [switch]$InitOnly
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "results/logs", "docs/report", "outputs/d3_regmax10_supervised", "outputs/d3_regmax10_kd" | Out-Null

$Candidates = @(
  @{
    Id = "r10_linear"
    Name = "d3_r10_linear_img576_e${SupervisedEpochs}"
    Centers = "0,1,2,3,4,5,6,7,8,9"
  },
  @{
    Id = "r10_dense_tail"
    Name = "d3_r10_dense_tail_img576_e${SupervisedEpochs}"
    Centers = "0,1,2,3,4,5,6,8,11,15"
  },
  @{
    Id = "r10_mid_balance"
    Name = "d3_r10_mid_balance_img576_e${SupervisedEpochs}"
    Centers = "0,1,2,3,4,5,7,9,12,15"
  }
)

function Should-Run($Job) {
  if ([string]::IsNullOrWhiteSpace($Only)) { return $true }
  return $Job.Id -eq $Only -or $Job.Name -eq $Only
}

function Run-Supervised {
  foreach ($job in $Candidates) {
    if (-not (Should-Run $job)) { continue }
    Write-Host "[D3-R10] supervised $($job.Id) centers=$($job.Centers)"
    & $Python "src/training/d3_patch_ultralytics_regmax.py" --json "results/json/d3_r10_ultralytics_regmax_patch.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python "src/training/d3_patch_range_preserving_dfl.py" --json "results/json/d3_r10_ultralytics_rpdfl_patch.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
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
      "--project", "outputs/d3_regmax10_supervised",
      "--name", $job.Name,
      "--json", "results/json/$($job.Name)_supervised.json",
      "--csv", "results/raw_csv/d3_regmax10_supervised.csv",
      "--md", "docs/report/$($job.Name)_supervised.md"
    )
    if ($InitOnly) { $argsList += "--no-train" }
    & $Python @argsList
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  }
}

function Run-Val([string]$Split, [string]$Data) {
  foreach ($job in $Candidates) {
    if (-not (Should-Run $job)) { continue }
    $ckpt = "outputs/d3_regmax10_supervised/$($job.Name)/weights/best.pt"
    $valName = "$($job.Name)_$Split"
    Write-Host "[D3-R10] val $Split $($job.Id)"
    & $Python "src/analysis/d3_gpu_candidate_val.py" `
      --mode dfl `
      --checkpoint $ckpt `
      --name $valName `
      --data $Data `
      --imgsz $ImgSz `
      --batch $Batch `
      --device $Device `
      --regmax 10 `
      --rp-range 15 `
      --dfl-centers $job.Centers `
      --json "results/json/d3_gpu_candidate_val_$valName.json" `
      --csv "results/raw_csv/d3_regmax10_candidate_val.csv" `
      --md "docs/report/d3_gpu_candidate_val_$valName.md"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  }
}

function Run-Decision([string]$Split) {
  Write-Host "[D3-R10] decision $Split"
  & $Python "src/analysis/d3_regmax10_candidate_decision.py" `
    --supervised-epochs $SupervisedEpochs `
    --split $Split `
    --json "results/json/d3_regmax10_candidate_decision_$Split.json" `
    --csv "results/raw_csv/d3_regmax10_candidate_decision.csv" `
    --md "docs/report/d3_regmax10_candidate_decision_$Split.md"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Resolve-BestCandidate {
  if (-not [string]::IsNullOrWhiteSpace($Best)) {
    foreach ($job in $Candidates) {
      if ($job.Id -eq $Best -or $job.Name -eq $Best) { return $job }
    }
    throw "Unknown -Best candidate: $Best"
  }
  $decision = "results/json/d3_regmax10_candidate_decision_coco500.json"
  if (Test-Path $decision) {
    $data = Get-Content -Raw $decision | ConvertFrom-Json
    $selected = [string]$data.selected_for_kd
    foreach ($job in $Candidates) {
      if ($job.Id -eq $selected -or $job.Name -eq $selected) { return $job }
    }
  }
  return $Candidates[0]
}

function Run-KD {
  $job = Resolve-BestCandidate
  $name = "$($job.Id)_kd_e${DistillEpochs}ft${FinetuneEpochs}"
  Write-Host "[D3-R10] KD $($job.Id) centers=$($job.Centers)"
  & $Python "src/training/d3_patch_ultralytics_regmax.py" --json "results/json/d3_r10_kd_ultralytics_regmax_patch.json"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  & $Python "src/training/d3_patch_range_preserving_dfl.py" --json "results/json/d3_r10_kd_ultralytics_rpdfl_patch.json"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  $argsList = @(
    "src/training/d3_distill_rpdfl.py",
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
    "--topk", "256",
    "--train-scope", $TrainScope,
    "--project", "outputs/d3_regmax10_kd",
    "--name", $name,
    "--json", "results/json/d3_regmax10_$name.json",
    "--csv", "results/raw_csv/d3_regmax10_kd.csv",
    "--md", "docs/report/d3_regmax10_$name.md"
  )
  if ($InitOnly) { $argsList += "--init-only" }
  & $Python @argsList
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Run-KDVal([string]$Split, [string]$Data) {
  $job = Resolve-BestCandidate
  $name = "$($job.Id)_kd_e${DistillEpochs}ft${FinetuneEpochs}"
  $ckpt = "outputs/d3_regmax10_kd/$name" + "_finetune/weights/best.pt"
  if (-not (Test-Path $ckpt)) {
    $ckpt = "outputs/d3_regmax10_kd/$name/weights/best_distill.pt"
  }
  $valName = "d3_regmax10_${name}_$Split"
  Write-Host "[D3-R10] KD val $Split $($job.Id)"
  & $Python "src/analysis/d3_gpu_candidate_val.py" `
    --mode dfl `
    --checkpoint $ckpt `
    --name $valName `
    --data $Data `
    --imgsz $ImgSz `
    --batch $Batch `
    --device $Device `
    --regmax 10 `
    --rp-range 15 `
    --dfl-centers $job.Centers `
    --json "results/json/d3_gpu_candidate_val_$valName.json" `
    --csv "results/raw_csv/d3_regmax10_candidate_val.csv" `
    --md "docs/report/d3_gpu_candidate_val_$valName.md"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Run-Layerwise {
  Write-Host "[D3-R10] layerwise RegMax profile pl_d smoke/distill"
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts/116_d3_gpu_per_level_regmax_distill.ps1" `
    -Profile "pl_d" `
    -ImgSz $ImgSz `
    -MaxImages ([Math]::Min($MaxImages, 2000)) `
    -Epochs ([Math]::Min($DistillEpochs, 5)) `
    -Batch ([Math]::Min($Batch, 8)) `
    -Device $Device `
    -Data $TrainData `
    -TrainScope "box_head" `
    -Name "d3_layerwise_pl_d_after_r10_probe"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Stage -eq "supervised" -or $Stage -eq "all") { Run-Supervised }
if ($Stage -eq "val500" -or $Stage -eq "all") { Run-Val "coco500" $Val500Data; Run-Decision "coco500" }
if ($Stage -eq "val1000" -or $Stage -eq "all") { Run-Val "coco1000" $Val1000Data; Run-Decision "coco1000" }
if ($Stage -eq "kd" -or $Stage -eq "all") { Run-KD }
if ($Stage -eq "kd_val500" -or $Stage -eq "all") { Run-KDVal "coco500" $Val500Data }
if ($Stage -eq "kd_val1000" -or $Stage -eq "all") { Run-KDVal "coco1000" $Val1000Data }
if ($Stage -eq "layerwise" -or $Stage -eq "all") { Run-Layerwise }

Write-Host "[D3-R10] stage complete: $Stage"

