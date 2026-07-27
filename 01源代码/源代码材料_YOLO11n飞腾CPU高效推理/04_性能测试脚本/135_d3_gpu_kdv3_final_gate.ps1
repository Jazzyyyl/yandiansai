param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Name = "r10_train_like_kdv3_staged_m2k_s5s5ft20",
  [string]$CandidateCoco1000Json = "",
  [string]$CandidateFullJson = "",
  [string]$DiagnosisJson = "",
  [string]$TensorJson = "",
  [string]$VideoJson = "",
  [string]$ConsistencyJson = "",
  [string]$CandidateDiagnosisName = ""
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

if ($CandidateCoco1000Json.Trim().Length -eq 0) {
  $CandidateCoco1000Json = "results/json/d3_goal_val_${Name}_coco1000.json"
}
if ($CandidateFullJson.Trim().Length -eq 0) {
  $CandidateFullJson = "results/json/d3_goal_val_${Name}_cocofull.json"
}
if ($DiagnosisJson.Trim().Length -eq 0) {
  $DiagnosisJson = "results/json/d3_goal_coco1000_${Name}_ap90_diagnosis.json"
}
if ($CandidateDiagnosisName.Trim().Length -eq 0) {
  $CandidateDiagnosisName = $Name
}

$pyArgs = @(
  "src/analysis/d3_kdv3_final_gate.py",
  "--candidate-name", $Name,
  "--candidate-coco1000-json", $CandidateCoco1000Json,
  "--candidate-full-json", $CandidateFullJson,
  "--diagnosis-json", $DiagnosisJson,
  "--candidate-diagnosis-name", $CandidateDiagnosisName,
  "--json", "results/json/d3_kdv3_final_gate_${Name}.json",
  "--md", "docs/report/d3_kdv3_final_gate_${Name}.md",
  "--csv", "results/raw_csv/d3_kdv3_final_gate.csv"
)

if ($TensorJson.Trim().Length -gt 0) {
  $pyArgs += @("--tensor-json", $TensorJson)
}
if ($VideoJson.Trim().Length -gt 0) {
  $pyArgs += @("--video-json", $VideoJson)
}
if ($ConsistencyJson.Trim().Length -gt 0) {
  $pyArgs += @("--consistency-json", $ConsistencyJson)
}

& $Python @pyArgs
if ($LASTEXITCODE -ne 0) {
  throw "KDv3 final gate failed"
}

