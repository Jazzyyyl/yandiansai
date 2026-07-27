param(
  [string]$ThreadId = "manual-final-defense",
  [string]$OutputDir = "docs\presentation",
  [string]$NodeBin = "C:\Users\yy257\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe",
  [string]$PythonBin = "C:\Users\yy257\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe",
  [string]$PresentationsSkillDir = "C:\Users\yy257\.codex\plugins\cache\openai-primary-runtime\presentations\26.601.10930\skills\presentations"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildScript = Join-Path $PresentationsSkillDir "scripts\build_artifact_deck.mjs"
$QaScript = Join-Path $PresentationsSkillDir "scripts\check_layout_quality.mjs"

if (!(Test-Path -LiteralPath $NodeBin)) {
  throw "Node runtime not found: $NodeBin"
}
if (!(Test-Path -LiteralPath $PythonBin)) {
  throw "Python runtime not found: $PythonBin"
}
if (!(Test-Path -LiteralPath $BuildScript)) {
  throw "Presentations build script not found: $BuildScript"
}

Push-Location $Root
try {
  & $NodeBin .\src\presentation\make_final_pptx_workspace.mjs --thread-id $ThreadId --output-dir $OutputDir

  $Workspace = (Resolve-Path ".\outputs\$ThreadId\presentations\phytium-final-defense").Path
  $Slides = Join-Path $Workspace "slides"
  $Preview = Join-Path $Workspace "preview"
  $Layout = Join-Path $Workspace "layout"
  $Qa = Join-Path $Workspace "qa"
  $ResolvedOutputDir = (Resolve-Path $OutputDir).Path
  $OutPptx = Join-Path $ResolvedOutputDir "phytium-vision-turbo-final-defense.pptx"
  $Manifest = Join-Path $ResolvedOutputDir "artifact-build-manifest.json"
  $Contact = Join-Path $Qa "contact-sheet.png"

  $env:HOME = "C:\Users\yy257"
  $env:PYTHON = $PythonBin
  & $NodeBin $BuildScript `
    --workspace $Workspace `
    --slides-dir $Slides `
    --out $OutPptx `
    --preview-dir $Preview `
    --layout-dir $Layout `
    --contact-sheet $Contact `
    --manifest $Manifest `
    --slide-count 10 `
    --slide-size 1280x720 `
    --scale 1

  & $NodeBin $QaScript --layout $Layout --warn-only |
    Tee-Object -FilePath (Join-Path $Qa "layout-quality.txt")

  Copy-Item -LiteralPath $Contact -Destination (Join-Path $ResolvedOutputDir "final-defense-contact-sheet.png") -Force

  Get-ChildItem -LiteralPath $OutPptx, $Manifest, (Join-Path $ResolvedOutputDir "final-defense-contact-sheet.png") |
    Select-Object FullName, Length
}
finally {
  Pop-Location
}

