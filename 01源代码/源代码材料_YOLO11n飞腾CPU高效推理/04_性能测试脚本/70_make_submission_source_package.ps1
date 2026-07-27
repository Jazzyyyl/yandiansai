param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$StageDir = "",
    [string]$ZipPath = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($StageDir)) {
    $StageDir = Join-Path $Root "dist\submission_source_package"
}
if ([string]::IsNullOrWhiteSpace($ZipPath)) {
    $ZipPath = Join-Path $Root "dist\submission_package_yolo11n_phytium_cpu.zip"
}

$Root = (Resolve-Path $Root).Path
$Dist = Split-Path -Parent $StageDir
New-Item -ItemType Directory -Force -Path $Dist | Out-Null
if (Test-Path $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}
if (Test-Path $ZipPath) {
    Remove-Item -LiteralPath $ZipPath -Force
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$Added = New-Object System.Collections.Generic.List[object]
$Missing = New-Object System.Collections.Generic.List[object]
$Skipped = New-Object System.Collections.Generic.List[object]
$Disallowed = "(?i)yolo(?:v)?8"
$ExcludePath = "\\(__pycache__|node_modules|\.git)(\\|$)|\.pyc$|\.pyo$|\.local_check|docs\\submission\\final\\demo_video_draft\\segments\\|docs\\submission\\final\\demo_video_draft\\qa_frames\\|docs\\submission\\final\\demo_video_draft\\narrated_qa_frames\\|docs\\submission\\final\\demo_video_draft\\tts\\"

function Add-FileRel {
    param(
        [string]$Rel,
        [bool]$Required = $true,
        [string]$Reason = ""
    )
    $src = Join-Path $Root $Rel
    if (-not (Test-Path $src)) {
        $Missing.Add([pscustomobject]@{ path = $Rel; required = $Required; reason = $Reason }) | Out-Null
        if ($Required) { Write-Warning "Required file missing: $Rel" }
        return
    }
    if ($Rel -match $Disallowed) {
        $Skipped.Add([pscustomobject]@{ path = $Rel; reason = "non-main model term in path" }) | Out-Null
        return
    }
    $dst = Join-Path $StageDir $Rel
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst -Force
    $Added.Add([pscustomobject]@{ path = $Rel; bytes = (Get-Item $src).Length; reason = $Reason }) | Out-Null
}

function Add-DirFiles {
    param(
        [string]$RelDir,
        [string]$Reason = "",
        [string[]]$Include = @("*"),
        [string]$ExtraExclude = ""
    )
    $dir = Join-Path $Root $RelDir
    if (-not (Test-Path $dir)) {
        $Missing.Add([pscustomobject]@{ path = $RelDir; required = $true; reason = $Reason }) | Out-Null
        return
    }
    Get-ChildItem -LiteralPath $dir -Recurse -File -Include $Include | ForEach-Object {
        $rel = $_.FullName.Substring($Root.Length + 1)
        if ($rel -match $ExcludePath -or $rel -match $Disallowed -or ($ExtraExclude -and $rel -match $ExtraExclude)) {
            $Skipped.Add([pscustomobject]@{ path = $rel; reason = "excluded by package policy" }) | Out-Null
            return
        }
        Add-FileRel -Rel $rel -Required $true -Reason $Reason
    }
}

# Formal written deliverables.
Add-DirFiles -RelDir "docs\submission" -Reason "formal submission drafts and clean evidence" -Include @("*.md", "*.docx", "*.pptx", "*.pdf", "*.txt", "*.png", "*.webp", "*.json")

# Selected report evidence and result tables.
Add-DirFiles -RelDir "results\figures\final_evidence" -Reason "report and PPT figures" -Include @("*.png")
Add-FileRel "results\raw_csv\submission_requirement_matrix.csv" $true "submission requirement matrix"
Add-FileRel "results\raw_csv\submission_story_claims.csv" $true "claim register"

@(
    "results\json\model_select_yolo11n_pytorch.json",
    "results\json\final_evidence_package.json",
    "results\json\final_route_profiles.json",
    "results\json\submission_materials_audit.json",
    "results\json\materials_completion_audit.json",
    "results\json\final_visual_structural_qa.json",
    "results\json\val_coco_val2017_full_yolo11n_ncnn_fp32.json",
    "results\json\val_coco_val2017_full_yolo11n_ncnn_img576_specific.json",
    "results\json\winograd_n88_delivery_candidate.json",
    "results\json\perlevel_yuv_direct_video_output_100f.json",
    "results\json\sunlogin_ssh_tunnel_probe.json",
    "results\json\live_demo_rehearsal_orchestrator.json"
) | ForEach-Object { Add-FileRel $_ $false "selected structured evidence" }

# Demo videos.
@(
    "videos\output\perlevel_yuv_direct_video_output_100f_baseline.mp4",
    "videos\output\perlevel_yuv_direct_video_output_100f_candidate.mp4",
    "videos\output\ncnn_winograd_n88_video_baseline.mp4",
    "videos\output\ncnn_winograd_n88_video_candidate.mp4",
    "docs\submission\final\demo_video_draft\demo_video_draft_yolo11n_phytium_cpu.mp4",
    "docs\submission\final\demo_video_draft\DEMO_VIDEO_DRAFT_QA.md",
    "docs\submission\final\demo_video_draft\demo_video_narrated_yolo11n_phytium_cpu.mp4",
    "docs\submission\final\demo_video_draft\NARRATED_VIDEO_QA.md",
    "docs\submission\final\demo_video_draft\narration_script.md",
    "docs\submission\final\demo_video_draft\narration_subtitles.srt"
) | ForEach-Object { Add-FileRel $_ $false "demo video evidence" }

# Main and innovation-branch deployment artifacts. The raw PyTorch weight is excluded because
# binary training metadata can contain stale experiment names unrelated to the formal narrative.
@(
    "models\ncnn\yolo11n_ultralytics_ncnn_model\metadata.yaml",
    "models\ncnn\yolo11n_ultralytics_ncnn_model\model.ncnn.param",
    "models\ncnn\yolo11n_ultralytics_ncnn_model\model.ncnn.bin",
    "models\onnx\d3\d3_perlevel_all12_detectcal_clean_img576.onnx",
    "models\ncnn\d3\d3_perlevel_all12_detectcal_clean_img576_ncnn_model\metadata.yaml",
    "models\ncnn\d3\d3_perlevel_all12_detectcal_clean_img576_ncnn_model\model.ncnn.param",
    "models\ncnn\d3\d3_perlevel_all12_detectcal_clean_img576_ncnn_model\model.ncnn.bin"
) | ForEach-Object { Add-FileRel $_ $false "selected YOLO11n model artifact" }

# Clean source subset.
Add-DirFiles -RelDir "src\ncnn" -Reason "NCNN C++ kernels and Phytium optimization probes" -Include @("*.cpp", "*.h", "CMakeLists.txt") -ExtraExclude "README\.md"
Add-DirFiles -RelDir "src\baseline_pytorch" -Reason "YOLO11n PyTorch baseline runner" -Include @("*.py")
Add-DirFiles -RelDir "src\export_ncnn" -Reason "NCNN export helpers" -Include @("*.py")
Add-DirFiles -RelDir "src\export_onnx" -Reason "ONNX export helpers" -Include @("*.py")
Add-DirFiles -RelDir "src\common" -Reason "shared utilities" -Include @("*.py")

@(
    "src\analysis\build_final_docx.py",
    "src\analysis\build_formal_paper_docx.py",
    "src\analysis\build_final_pptx.mjs",
    "src\analysis\render_final_pptx_qa.mjs",
    "src\analysis\build_demo_video_draft.py",
    "src\analysis\build_demo_video_narrated.py",
    "src\analysis\d3_perlevel_tail_contract.py",
    "src\analysis\size_specific_ncnn_report.py",
    "src\analysis\ncnn_runtime_options_matrix.py",
    "src\analysis\native_ncnn_e2e_matrix.py",
    "src\analysis\native_video_e2e_matrix.py",
    "src\analysis\live_demo_rehearsal_audit.py"
) | ForEach-Object { Add-FileRel $_ $true "selected analysis source" }

@(
    "scripts\41_benchmark_native_tensor_e2e.sh",
    "scripts\48_run_size_specific_ncnn.sh",
    "scripts\49_make_final_delivery.sh",
    "scripts\60_make_final_evidence_package.sh",
    "scripts\61_make_final_defense_materials.sh",
    "scripts\64_audit_final_delivery.sh",
    "scripts\67_make_submission_materials.sh",
    "scripts\72_run_live_demo_rehearsal.ps1",
    "scripts\73_fetch_live_demo_rehearsal_results.ps1",
    "scripts\75_probe_sunlogin_ssh_tunnel.ps1",
    "scripts\76_run_live_demo_rehearsal_orchestrator.ps1",
    "scripts\71_sync_remote_model_bin.ps1",
    "scripts\151_probe_phytium_libs.sh",
    "scripts\159_probe_phytium_accel_suite.sh",
    "scripts\209_build_ncnn_winograd_n88_candidate.sh",
    "scripts\212_run_perlevel_yuv_direct_video_gate.sh",
    "scripts\213_run_perlevel_yuv_direct_video_output_gate.sh",
    "scripts\214_live_demo_rehearsal.sh"
) | ForEach-Object { Add-FileRel $_ $true "selected reproduction script" }

Set-Content -Encoding UTF8 -Path (Join-Path $StageDir "README.md") -Value @(
    "# YOLO11n Phytium CPU Efficient Inference Submission Package",
    "",
    "This package keeps the formal YOLO11n route, final deliverables, clean evidence, selected source code, model artifacts, and reproduction scripts.",
    "",
    "Primary entry points:",
    "- docs/submission/final/README.md",
    "- docs/submission/final/ARTIFACT_QA.md",
    "- docs/submission/04_source_package_plan.md",
    "- SUBMISSION_PACKAGE_MANIFEST.md",
    "",
    "Narrative boundary:",
    "- Formal baseline: YOLO11n PyTorch FP32, about 203.47 ms/image.",
    "- Formal default route: YOLO11n + NCNN FP32 + 640.",
    "- Speed route: YOLO11n + NCNN FP32 + 576 size-specific export.",
    "- Historical exploration files are intentionally excluded."
)

$Manifest = [pscustomobject]@{
    generated_at = (Get-Date).ToString("s")
    root = $Root
    stage_dir = $StageDir
    zip_path = $ZipPath
    added_count = $Added.Count
    missing_count = $Missing.Count
    skipped_count = $Skipped.Count
    added = $Added
    missing = $Missing
    skipped = $Skipped
}

$manifestJson = Join-Path $StageDir "SUBMISSION_PACKAGE_MANIFEST.json"
$manifestMd = Join-Path $StageDir "SUBMISSION_PACKAGE_MANIFEST.md"
$Manifest | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $manifestJson

$md = @()
$md += "# Source Submission Package Manifest"
$md += ""
$md += "Generated at: $($Manifest.generated_at)"
$md += ""
$md += "| Metric | Value |"
$md += "|---|---:|"
$md += "| Added files | $($Added.Count) |"
$md += "| Missing files | $($Missing.Count) |"
$md += "| Skipped files | $($Skipped.Count) |"
$md += ""
$md += "## Missing Files"
$md += ""
if ($Missing.Count -eq 0) {
    $md += "None."
} else {
    $md += "| File | Required | Reason |"
    $md += "|---|---|---|"
    foreach ($m in $Missing) {
        $md += "| " + $m.path + " | " + $m.required + " | " + $m.reason + " |"
    }
}
$md += ""
$md += "## Notes"
$md += ""
$md += "- This package keeps only the formal YOLO11n route and core innovation evidence."
$md += "- Historical exploration files, caches, node_modules, __pycache__, and raw training weights with stale binary metadata are excluded."
$md += "- If remote model files such as `model.ncnn.bin` are missing, sync them from the Phytium machine and rerun this script."
$md | Set-Content -Encoding UTF8 $manifestMd

Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipPath -Force
Write-Host "STAGE=$StageDir"
Write-Host "ZIP=$ZipPath"
Write-Host "ADDED=$($Added.Count) MISSING=$($Missing.Count) SKIPPED=$($Skipped.Count)"

