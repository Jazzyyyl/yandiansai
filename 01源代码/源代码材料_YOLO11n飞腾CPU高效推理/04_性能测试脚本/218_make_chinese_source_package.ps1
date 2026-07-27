param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$PackageName = "源代码材料_1套_YOLO11n飞腾CPU高效推理",
    [switch]$NoZip
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path $Root).Path
$OutRoot = Join-Path $Root "dist\final_upload"
$PackageDir = Join-Path $OutRoot $PackageName
$ZipPath = Join-Path $OutRoot ($PackageName + ".zip")

if (-not $PackageDir.StartsWith($OutRoot)) {
    throw "输出目录不在 dist/final_upload 下，已停止：$PackageDir"
}

if (Test-Path -LiteralPath $PackageDir) {
    Remove-Item -LiteralPath $PackageDir -Recurse -Force
}
if ((-not $NoZip) -and (Test-Path -LiteralPath $ZipPath)) {
    Remove-Item -LiteralPath $ZipPath -Force
}
New-Item -ItemType Directory -Force -Path $PackageDir | Out-Null

$Added = New-Object System.Collections.Generic.List[object]
$Missing = New-Object System.Collections.Generic.List[object]

function New-Dir {
    param([string]$Rel)
    New-Item -ItemType Directory -Force -Path (Join-Path $PackageDir $Rel) | Out-Null
}

function Add-FileRel {
    param(
        [string]$Rel,
        [string]$DestRel,
        [bool]$Required = $true,
        [string]$Note = ""
    )
    $src = Join-Path $Root $Rel
    if (-not (Test-Path -LiteralPath $src)) {
        $Missing.Add([pscustomobject]@{
            path = $Rel
            required = $Required
            note = $Note
        }) | Out-Null
        if ($Required) {
            Write-Warning "缺少必需文件：$Rel"
        }
        return
    }
    $dst = Join-Path $PackageDir $DestRel
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst -Force
    $item = Get-Item -LiteralPath $src
    $Added.Add([pscustomobject]@{
        source = $Rel
        target = $DestRel
        bytes = $item.Length
        note = $Note
    }) | Out-Null
}

function Add-DirRel {
    param(
        [string]$RelDir,
        [string]$DestRel,
        [string[]]$Include = @("*"),
        [bool]$Required = $true,
        [string]$Note = "",
        [string]$ExcludeRegex = "(__pycache__|\.pyc$|\.pyo$|\.git|node_modules|dist\\qa|dist\\submission_source_package)"
    )
    $dir = Join-Path $Root $RelDir
    if (-not (Test-Path -LiteralPath $dir)) {
        $Missing.Add([pscustomobject]@{
            path = $RelDir
            required = $Required
            note = $Note
        }) | Out-Null
        if ($Required) {
            Write-Warning "缺少必需目录：$RelDir"
        }
        return
    }
    Get-ChildItem -LiteralPath $dir -Recurse -File -Include $Include | ForEach-Object {
        $rel = $_.FullName.Substring($Root.Length + 1)
        if ($rel -match $ExcludeRegex) {
            return
        }
        $tail = $_.FullName.Substring($dir.Length + 1)
        Add-FileRel -Rel $rel -DestRel (Join-Path $DestRel $tail) -Required $Required -Note $Note
    }
}

New-Dir "01_基线模型推理代码"
New-Dir "02_优化版本源代码"
New-Dir "03_模型权重文件"
New-Dir "04_性能测试脚本"
New-Dir "05_说明文档和结果证据"
New-Dir "06_环境与复现辅助"
New-Dir "07_论文主打路线与全路线证据"

# 1. 基线推理代码。
Add-DirRel "src\baseline_pytorch" "01_基线模型推理代码\src\baseline_pytorch" @("*.py") $true "YOLO11n PyTorch FP32 基线推理代码"
Add-FileRel "src\pipeline\video_pipeline.py" "01_基线模型推理代码\src\pipeline\video_pipeline.py" $true "图片/视频统一推理流水线"
Add-FileRel "src\pipeline\make_demo_video.py" "01_基线模型推理代码\src\pipeline\make_demo_video.py" $false "演示视频辅助代码"
Add-DirRel "src\common" "01_基线模型推理代码\src\common" @("*.py") $true "基线和优化路线共用工具"
Add-FileRel "scripts\03_benchmark_pytorch.sh" "01_基线模型推理代码\scripts\03_benchmark_pytorch.sh" $true "PyTorch 基线性能测试入口"
Add-FileRel "scripts\09_benchmark_pipeline.sh" "01_基线模型推理代码\scripts\09_benchmark_pipeline.sh" $true "视频/流水线基线测试入口"
Add-FileRel "scripts\216_run_open_video_comparison.sh" "01_基线模型推理代码\scripts\216_run_open_video_comparison.sh" $true "优化前后视频对比入口"

# 2. 优化版本源代码。
Add-DirRel "src\ncnn" "02_优化版本源代码\src\ncnn" @("*.cpp", "*.h", "CMakeLists.txt") $true "NCNN 推理、tail decode、fast math、视频端到端优化代码"
Add-DirRel "src\export_ncnn" "02_优化版本源代码\src\export_ncnn" @("*.py") $true "NCNN 导出代码"
Add-DirRel "src\export_onnx" "02_优化版本源代码\src\export_onnx" @("*.py") $true "ONNX 导出代码"
Add-DirRel "src\runtime_ort" "02_优化版本源代码\src\runtime_ort" @("*.py") $true "ONNX Runtime 对照测试代码"
Add-DirRel "src\quantization" "02_优化版本源代码\src\quantization" @("*.py") $true "量化脚本源代码"
Add-FileRel "src\validation\validate_ultralytics.py" "02_优化版本源代码\src\validation\validate_ultralytics.py" $true "Ultralytics 精度验证入口"
Add-FileRel "src\validation\d3_export_coco_eval.py" "02_优化版本源代码\src\validation\d3_export_coco_eval.py" $true "自研导出模型 COCO 评估入口"
Add-FileRel "src\validation\compare_ultralytics_exports.py" "02_优化版本源代码\src\validation\compare_ultralytics_exports.py" $false "导出模型一致性检查"
Add-DirRel "src\data" "02_优化版本源代码\src\data" @("*.py") $true "COCO 数据准备代码"
Add-DirRel "src\training" "02_优化版本源代码\src\training" @("*.py") $true "训练、蒸馏、结构优化实验代码"
@(
    "src\analysis\build_baseline_vs_optimized_video.py",
    "src\analysis\summarize_open_video_comparison_matrix.py",
    "src\analysis\select_open_video_speedup_candidates.py",
    "src\analysis\d3_decodeaware_phytium_latency.py",
    "src\analysis\d3_decodeaware_tail301_e2e.py",
    "src\analysis\d3_perlevel_tail_contract.py",
    "src\analysis\d3_trained_regmax_eval.py",
    "src\analysis\d3_kdv3_final_gate.py",
    "src\analysis\native_ncnn_e2e_matrix.py",
    "src\analysis\native_video_e2e_matrix.py",
    "src\analysis\ncnn_runtime_options_matrix.py",
    "src\analysis\ncnn_build_matrix_benchmark.py",
    "src\analysis\aor_fast_math_gate_report.py",
    "src\analysis\aor_batch_dfl_gate_report.py",
    "src\analysis\aorlib_tail_gate_report.py",
    "src\analysis\candidate_pruning_experiment.py",
    "src\analysis\mixed_int8_report.py",
    "src\analysis\int8_viability_report.py",
    "src\analysis\prepare_ncnn_mixed_int8.py"
) | ForEach-Object {
    Add-FileRel $_ ("02_优化版本源代码\" + $_) $false "性能分析、创新分支和报告生成代码"
}
Add-DirRel "src\analysis" "02_优化版本源代码\src\analysis" @("*.py") $false "论文主打路线和其他探索路线的完整分析/报告生成代码"

# 3. 权重与导出模型。保留 YOLO11n 主线，避免混入非主线模型。
Add-FileRel "models\raw\yolo11n.pt" "03_模型权重文件\01_基线权重\yolo11n.pt" $true "基线 YOLO11n PyTorch FP32 权重"
Add-FileRel "models\onnx\yolo11n_640.onnx" "03_模型权重文件\02_ONNX与量化权重\yolo11n_640_fp32.onnx" $true "YOLO11n FP32 ONNX 导出权重"
Add-FileRel "models\onnx\yolo11n_640_static_qdq_conv_u8s8.onnx" "03_模型权重文件\02_ONNX与量化权重\yolo11n_640_int8_qdq_u8s8.onnx" $true "YOLO11n ORT INT8/QDQ 量化权重"
Add-DirRel "models\ncnn\yolo11n_ultralytics_ncnn_model" "03_模型权重文件\03_优化后NCNN权重\yolo11n_ultralytics_ncnn_model" @("*") $true "默认交付路线 NCNN FP32 权重"
Add-DirRel "models\raw\d3_trained_regmax" "03_模型权重文件\04_训练结构优化分支权重\raw_d3_trained_regmax" @("*.pt") $false "训练/结构优化分支 PyTorch 权重"
Add-DirRel "models\arch\d3" "03_模型权重文件\04_训练结构优化分支权重\arch_d3_yaml" @("*.yaml") $false "结构裁剪/瘦身/RegMax 变体配置"
@(
    "d3_perlevel_all12_detectcal_clean_img576.onnx",
    "d3_decodeaware9_centerpatched_traincenters_img576.onnx",
    "d3_decodeaware9_centeraware_auto_hybrid_f075_l8_img576.onnx",
    "d3_regmax10_r10_train_like_kdv2_e5ft10_img576.onnx"
) | ForEach-Object {
    Add-FileRel "models\onnx\d3\$_" "03_模型权重文件\04_训练结构优化分支权重\onnx_d3\$_" $false "自研创新分支 ONNX 权重"
}
@(
    "d3_perlevel_all12_detectcal_clean_img576_ncnn_model",
    "d3_decodeaware9_centerpatched_traincenters_img576_ncnn_model",
    "d3_decodeaware9_centeraware_auto_hybrid_f075_l8_img576_ncnn_model",
    "d3_regmax10_r10_train_like_kdv2_e5ft10_img576_ncnn_model",
    "d3_perlevel_r7d2_full_dualteach_img640_ncnn_model"
) | ForEach-Object {
    Add-DirRel "models\ncnn\d3\$_" "03_模型权重文件\04_训练结构优化分支权重\ncnn_d3\$_" @("*") $false "自研创新分支 NCNN 权重"
}

# 4. 可重现性能结果的脚本。
@(
    "scripts\_common.sh",
    "scripts\00_collect_env.sh",
    "scripts\04_export_onnx.sh",
    "scripts\05_benchmark_ort.sh",
    "scripts\06_quantize_int8.sh",
    "scripts\07_validate_map.sh",
    "scripts\11_convert_ncnn.sh",
    "scripts\12_benchmark_ncnn.sh",
    "scripts\15_build_ncnn_runner.sh",
    "scripts\16_benchmark_ncnn_runner.sh",
    "scripts\23_prepare_coco.sh",
    "scripts\25_accuracy_gate.sh",
    "scripts\41_benchmark_native_tensor_e2e.sh",
    "scripts\45_prepare_ncnn_int8.sh",
    "scripts\48_run_size_specific_ncnn.sh",
    "scripts\53_run_int8_viability.sh",
    "scripts\58_run_mixed_int8_search.sh",
    "scripts\63_benchmark_native_video_e2e.sh",
    "scripts\70_build_ncnn_phytium_matrix.sh",
    "scripts\121_d3_decodeaware_phytium_latency.sh",
    "scripts\122_d3_decodeaware_tail301_e2e.sh",
    "scripts\123_d3_decodeaware_tail301_consistency.sh",
    "scripts\137_d3_kdv3_phytium_deploy_gate.sh",
    "scripts\143_d3_perlevel_tail_contract.sh",
    "scripts\144_d3_perlevel_phytium_tail_gate.sh",
    "scripts\145_d3_perlevel_tail_consistency.sh",
    "scripts\151_probe_phytium_libs.sh",
    "scripts\159_probe_phytium_accel_suite.sh",
    "scripts\165_aor_fast_math_gate.sh",
    "scripts\166_aor_batch_dfl_gate.sh",
    "scripts\170_aorlib_tail_e2e_gate.sh",
    "scripts\216_run_open_video_comparison.sh",
    "scripts\217_run_open_video_comparison_matrix.sh"
) | ForEach-Object {
    Add-FileRel $_ ("04_性能测试脚本\" + (Split-Path $_ -Leaf)) $false "可重现性能/精度/一致性测试脚本"
}
Add-FileRel "scripts\218_make_chinese_source_package.ps1" "04_性能测试脚本\218_make_chinese_source_package.ps1" $false "本提交包生成脚本"
Add-DirRel "scripts" "04_性能测试脚本" @("*.sh", "*.ps1") $false "完整性能、精度、训练导出和创新分支复现实验脚本"

# 5. 说明文档与结果证据。
@(
    "docs\report\open_video_gt6_formal_best3.md",
    "docs\report\open_video_gt6_formal_matrix.md",
    "docs\report\optimization_experiment_compendium.md",
    "docs\report\ncnn_int8_viability.md",
    "docs\report\ncnn_int8_mixed_precision.md",
    "docs\report\candidate_pruning_exploration.md",
    "docs\report\core_innovation_summary.md",
    "docs\report\d3_centeraware_final_accuracy.md",
    "docs\report\d3_decodeaware_tail301_integration.md",
    "docs\submission\04_source_package_plan.md",
    "docs\submission\06_submission_checklist.md",
    "docs\submission\26_submission_materials_inventory.md",
    "docs\submission\28_gt6_demo_video_selection.md",
    "docs\submission\29_combined_demo_video_narration.md"
) | ForEach-Object {
    Add-FileRel $_ ("05_说明文档和结果证据\" + $_) $false "中文说明文档和阶段性证据"
}
@(
    "results\json\val_coco_val2017_full_yolo11n_pt.json",
    "results\json\val_coco_val2017_full_yolo11n_ort_fp32.json",
    "results\json\val_coco_val2017_full_yolo11n_ncnn_fp32.json",
    "results\json\val_coco_val2017_full_yolo11n_ncnn_img576_specific.json",
    "results\json\val_coco_val2017_1000_yolo11n_ort_int8_qdq.json",
    "results\json\q4_yolo11n_ort_static_qdq_conv_u8s8.json",
    "results\json\ncnn_int8_calib500_native_e2e_100f.json",
    "results\json\mixed_int8_viable4_native_e2e_100f.json",
    "results\json\open_video_gt6_formal_best3.json",
    "results\json\open_video_gt6_formal_matrix.json",
    "results\json\final_route_profiles.json",
    "results\json\d3_goal_val_d3_structure_pl_i_all12_12_12_calib_detectcal_m10000_e6_cocofull.json",
    "results\json\d3_direct_eval_traincenters_cocofull.json",
    "results\json\d3_decodeaware9_tail301_consistency.json",
    "results\json\d3_decodeaware9_tail301_video_e2e_100f.json"
) | ForEach-Object {
    Add-FileRel $_ ("05_说明文档和结果证据\" + $_) $false "JSON 原始结果证据"
}
@(
    "results\raw_csv\open_video_gt6_formal_best3.csv",
    "results\raw_csv\open_video_gt6_formal_matrix.csv",
    "results\raw_csv\final_route_comparison.csv",
    "results\raw_csv\ncnn_int8_calib500_native_e2e_100f.csv",
    "results\raw_csv\mixed_int8_viable4_native_e2e_100f.csv",
    "results\raw_csv\q4_yolo11n_ort_static_qdq_conv_u8s8.csv",
    "results\raw_csv\d3_direct_export_coco_eval.csv",
    "results\raw_csv\d3_decodeaware9_tail301_consistency.csv",
    "results\raw_csv\d3_decodeaware9_tail301_video_e2e_100f.csv"
) | ForEach-Object {
    Add-FileRel $_ ("05_说明文档和结果证据\" + $_) $false "CSV 原始结果证据"
}

# 5.1 论文主打创新路线与其他路线证据。该目录作为评委查证入口，不只覆盖默认路线。
@(
    "docs\submission\00_submission_strategy.md",
    "docs\submission\01_technical_report_draft.md",
    "docs\submission\10_ppt_talk_track.md",
    "docs\report\final_evidence_package.md",
    "docs\report\final_route_profiles.md",
    "docs\report\core_innovation_comparison.md",
    "docs\report\core_innovation_summary.md",
    "docs\report\optimization_experiment_compendium.md",
    "docs\report\deep_tech_final_narrative.md",
    "docs\report\innovation_branch_paper_data_review.md",
    "docs\report\d3_direction3_structure_innovation.md",
    "docs\report\d3_centeraware_final_accuracy.md",
    "docs\report\d3_decodeaware_tail301_integration.md",
    "docs\report\d3_perlevel_precision_recovery_final.md",
    "docs\report\perlevel_yuv_direct_video_gate_100f.md",
    "docs\report\perlevel_yuv_direct_video_output_100f.md",
    "docs\report\winograd_n88_delivery_candidate.md",
    "docs\report\winograd_e2e_gap_analysis.md",
    "docs\report\winograd_full_conv_diagnosis.md",
    "docs\report\convolution_kernel_route_map.md",
    "docs\report\convolution_kernel_optimization_audit.md",
    "docs\report\aor_fast_math_stage3_summary.md",
    "docs\report\aor_ncnn_mathbench_gate.md",
    "docs\report\aor_official_fast_math_upgrade.md",
    "docs\report\ncnn_int8_viability.md",
    "docs\report\ncnn_int8_mixed_precision.md",
    "docs\report\candidate_pruning_exploration.md",
    "docs\report\attention_ablation_exploration.md",
    "docs\report\hardswish_approx_operator.md",
    "docs\report\fastsilu_pwl10_operator.md",
    "docs\report\operator_time_priority.md",
    "docs\report\bottleneck_map.md"
) | ForEach-Object {
    Add-FileRel $_ ("07_论文主打路线与全路线证据\01_路线说明与报告\" + $_) $false "论文主打路线、其他路线和正负结果报告"
}
@(
    "results\json\final_evidence_package.json",
    "results\json\final_route_profiles.json",
    "results\json\core_innovation_comparison.json",
    "results\json\ncnn_runtime_options_yolo11n_video_tensors.json",
    "results\json\native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json",
    "results\json\size_specific_yolo11n_ncnn_img576_native_e2e_100f.json",
    "results\json\perlevel_yuv_direct_video_gate_100f.json",
    "results\json\perlevel_yuv_direct_video_output_100f.json",
    "results\json\ncnn_winograd_n88_video_gate.json",
    "results\json\winograd_n88_delivery_candidate.json",
    "results\json\aor_fast_math_decode_gate.json",
    "results\json\aor_batch_dfl_gate.json",
    "results\json\aor_ncnn_mathbench_gate.json",
    "results\json\aorlib_tail_conf0p001_fullgate_gate.json",
    "results\json\candidate_pruning_experiment.json",
    "results\json\attention_ablation_summary.json",
    "results\json\rewrite_ncnn_conv_hardswish_all.json",
    "results\json\rewrite_ncnn_conv_fastsilu_all.json",
    "results\json\ncnn_int8_calib500_native_e2e_100f.json",
    "results\json\mixed_int8_viable4_native_e2e_100f.json",
    "results\json\d3_goal_val_d3_structure_pl_i_all12_12_12_calib_detectcal_m10000_e6_cocofull.json",
    "results\json\d3_direct_eval_traincenters_cocofull.json",
    "results\json\d3_decodeaware9_tail301_consistency.json",
    "results\json\d3_decodeaware9_tail301_video_e2e_100f.json",
    "results\json\d3_centeraware_auto_hybrid_f075_l8_tail301_consistency.json",
    "results\json\d3_centeraware_auto_hybrid_f075_l8_tail301_video_e2e_100f.json",
    "results\json\d3_regmax10_r10_train_like_kdv2_e5ft10_tail301_consistency.json",
    "results\json\d3_regmax10_r10_train_like_kdv2_e5ft10_tail301_video_e2e_100f.json"
) | ForEach-Object {
    Add-FileRel $_ ("07_论文主打路线与全路线证据\02_JSON原始证据\" + (Split-Path $_ -Leaf)) $false "论文路线和其他探索路线 JSON 证据"
}
@(
    "results\raw_csv\final_innovation_matrix.csv",
    "results\raw_csv\final_rejected_candidates.csv",
    "results\raw_csv\final_route_comparison.csv",
    "results\raw_csv\core_innovation_comparison.csv",
    "results\raw_csv\ncnn_runtime_options_yolo11n_video_tensors.csv",
    "results\raw_csv\native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.csv",
    "results\raw_csv\size_specific_yolo11n_ncnn_img576_native_e2e_100f.csv",
    "results\raw_csv\perlevel_yuv_direct_video_gate_100f.csv",
    "results\raw_csv\perlevel_yuv_direct_video_output_100f.csv",
    "results\raw_csv\ncnn_winograd_n88_video_gate.csv",
    "results\raw_csv\winograd_e2e_gap_analysis.csv",
    "results\raw_csv\winograd_full_branch_candidates.csv",
    "results\raw_csv\aor_fast_math_decode_gate.csv",
    "results\raw_csv\aor_batch_dfl_gate.csv",
    "results\raw_csv\aor_ncnn_mathbench_gate.csv",
    "results\raw_csv\aorlib_tail_conf0p001_fullgate_gate.csv",
    "results\raw_csv\candidate_pruning_experiment.csv",
    "results\raw_csv\attention_ablation_baseline_native_e2e_100f.csv",
    "results\raw_csv\attention_local_only_native_e2e_100f.csv",
    "results\raw_csv\attention_residual_only_native_e2e_100f.csv",
    "results\raw_csv\hardswish_approx_val.csv",
    "results\raw_csv\fastsilu_approx_search.csv",
    "results\raw_csv\ncnn_int8_calib500_native_e2e_100f.csv",
    "results\raw_csv\mixed_int8_viable4_native_e2e_100f.csv",
    "results\raw_csv\d3_direct_export_coco_eval.csv",
    "results\raw_csv\d3_decodeaware9_tail301_consistency.csv",
    "results\raw_csv\d3_decodeaware9_tail301_video_e2e_100f.csv",
    "results\raw_csv\d3_centeraware_auto_hybrid_f075_l8_tail301_consistency.csv",
    "results\raw_csv\d3_centeraware_auto_hybrid_f075_l8_tail301_video_e2e_100f.csv",
    "results\raw_csv\d3_regmax10_r10_train_like_kdv2_e5ft10_tail301_consistency.csv",
    "results\raw_csv\d3_regmax10_r10_train_like_kdv2_e5ft10_tail301_video_e2e_100f.csv"
) | ForEach-Object {
    Add-FileRel $_ ("07_论文主打路线与全路线证据\03_CSV原始证据\" + (Split-Path $_ -Leaf)) $false "论文路线和其他探索路线 CSV 证据"
}
Add-DirRel "results\figures\final_evidence" "07_论文主打路线与全路线证据\04_图表证据\final_evidence" @("*.png", "*.jpg", "*.md") $false "最终路线和创新点图表"
Add-DirRel "results\figures\paper_refined" "07_论文主打路线与全路线证据\04_图表证据\paper_refined" @("*.png", "*.json") $false "论文配图和创新路线图"

# 6. 环境与复现辅助。具体系统信息以 docs/report/system_environment_test_report.md 为准。

$Readme = @(
    "# 源代码材料（1套）：YOLO11n 飞腾 CPU 高效推理",
    "",
    "本文件夹用于比赛提交，内容覆盖：",
    "",
    "1. 基线模型推理代码：01_基线模型推理代码",
    "2. 优化版本源代码：02_优化版本源代码",
    "3. 训练、量化、结构优化后的模型权重：03_模型权重文件",
    "4. 可重现性能结果的测试脚本：04_性能测试脚本",
    "5. 说明文档与原始结果证据：05_说明文档和结果证据",
    "6. 环境与复现辅助文件：06_环境与复现辅助",
    "7. 论文主打路线与全路线证据：07_论文主打路线与全路线证据",
    "",
    "## 路线分层",
    "",
    "- 可交付默认路线：YOLO11n + NCNN FP32 + 640，承担最终精度和稳定演示。",
    "- 速度优先路线：YOLO11n + NCNN FP32 + 576 size-specific export，承担吞吐优先对比。",
    "- 论文主打创新路线：面向飞腾 CPU 的 Decode-Aware DFL / per-level RegMax / tail decode / AArch64 fast-math 协同优化，承担技术创新深度展示。",
    "- 其他证据路线：Winograd-N88、YUV420p direct、AOR fast-math、INT8/mixed INT8、激活近似、注意力消融、候选裁剪等，作为正负结果和取舍证据。",
    "",
    "## 主要依据",
    "",
    "- 基线：YOLO11n PyTorch FP32。",
    "- 公开精度依据：COCO val2017 full。",
    "- 视频性能依据：飞腾 CPU 真实端到端视频推理，推荐演示三段均超过 6x。",
    "- 论文路线索引：07_论文主打路线与全路线证据/00_路线索引说明.md。",
    "",
    "## 关于权重文件",
    "",
    "- 01_基线权重/yolo11n.pt：原始 PyTorch 基线权重。",
    "- 02_ONNX与量化权重/yolo11n_640_fp32.onnx：YOLO11n FP32 ONNX 导出模型。",
    "- 02_ONNX与量化权重/yolo11n_640_int8_qdq_u8s8.onnx：YOLO11n ORT INT8/QDQ 量化模型。",
    "- 03_优化后NCNN权重/yolo11n_ultralytics_ncnn_model：默认交付路线的 NCNN 模型。",
    "- 04_训练结构优化分支权重：自研 Decode-Aware DFL / RegMax / per-level RegMax 训练与结构优化分支的代表性权重和配置。",
    "",
    "## 剪枝与候选裁剪说明",
    "",
    "本项目没有把剪枝模型作为最终默认路线提交。剪枝相关工作以候选框裁剪、NMS 前候选压缩和消融实验形式交付，源码位于 02_优化版本源代码/src/analysis/candidate_pruning_experiment.py，证据位于 05_说明文档和结果证据/docs/report/candidate_pruning_exploration.md 和 07_论文主打路线与全路线证据。",
    "",
    "## 复现建议",
    "",
    "在飞腾机器 /home/thtf/phytium_vision_turbo 下复现时，优先使用：",
    "",
    "bash scripts/00_collect_env.sh",
    "bash scripts/24_validate_public_matrix.sh coco_val2017_full",
    "bash scripts/216_run_open_video_comparison.sh",
    "",
    "如果只做快速 smoke test，可先使用 COCO8 或 COCO val2017 子集；最终报告数据以 COCO val2017 full 和正式视频端到端结果为准。",
    "",
    "## 注意",
    "",
    "源码文件保留原英文文件名，以避免破坏 Python/C++ import、CMake 和脚本调用；提交包目录名、说明文档和清单均使用中文。"
)
Set-Content -LiteralPath (Join-Path $PackageDir "00_提交包总说明.md") -Value $Readme -Encoding UTF8

$WeightsReadme = @(
    "# 模型权重说明",
    "",
    "本目录包含比赛源代码材料所需的核心模型文件。",
    "",
    "## 基线权重",
    "",
    "- 01_基线权重/yolo11n.pt：YOLO11n PyTorch FP32 基线权重，用于建立未优化推理速度基准。",
    "",
    "## 优化后权重",
    "",
    "- 03_优化后NCNN权重/yolo11n_ultralytics_ncnn_model：默认交付路线权重，包含 model.ncnn.param、model.ncnn.bin 和 metadata.yaml。",
    "",
    "## 量化权重",
    "",
    "- 02_ONNX与量化权重/yolo11n_640_fp32.onnx：YOLO11n FP32 ONNX 模型。",
    "- 02_ONNX与量化权重/yolo11n_640_int8_qdq_u8s8.onnx：ORT 静态 QDQ INT8 量化模型。",
    "- 量化路线已完成实验，但因速度收益和精度权衡不如 NCNN FP32 默认路线，最终作为消融证据保留。",
    "",
    "## 训练/结构优化分支权重",
    "",
    "- 04_训练结构优化分支权重/raw_d3_trained_regmax：RegMax 训练实验权重。",
    "- 04_训练结构优化分支权重/onnx_d3 和 04_训练结构优化分支权重/ncnn_d3：Decode-Aware DFL、per-level RegMax、RegMax10 等创新分支导出权重。",
    "- 04_训练结构优化分支权重/arch_d3_yaml：结构瘦身、头部裁剪和 RegMax 变体配置文件。",
    "",
    "## 剪枝/裁剪路线",
    "",
    "- 剪枝没有形成最终替代权重；当前以候选框裁剪和后处理裁剪策略作为消融实验交付。",
    "- 对应源码：02_优化版本源代码/src/analysis/candidate_pruning_experiment.py。",
    "- 对应报告：05_说明文档和结果证据/docs/report/candidate_pruning_exploration.md。",
    "",
    "这些创新分支不替代默认交付路线，但用于展示后续技术深化空间。"
)
Set-Content -LiteralPath (Join-Path $PackageDir "03_模型权重文件\模型权重说明.md") -Value $WeightsReadme -Encoding UTF8

$ReproReadme = @(
    "# 性能测试与复现说明",
    "",
    "## 环境检查",
    "",
    "bash scripts/00_collect_env.sh",
    "",
    "## 基线性能",
    "",
    "bash scripts/03_benchmark_pytorch.sh",
    "",
    "## ONNX / NCNN 导出与性能",
    "",
    "bash scripts/04_export_onnx.sh",
    "bash scripts/11_convert_ncnn.sh",
    "bash scripts/12_benchmark_ncnn.sh",
    "",
    "## 公开数据集精度验证",
    "",
    "bash scripts/23_prepare_coco.sh",
    "bash scripts/24_validate_public_matrix.sh",
    "bash scripts/25_accuracy_gate.sh",
    "",
    "## 视频端到端对比",
    "",
    "TAG=hanoi_traffic VIDEO=/home/thtf/phytium_vision_turbo/videos/input/open_source/hanoi_traffic.ogv bash scripts/216_run_open_video_comparison.sh",
    "",
    "正式演示视频三段数据见：",
    "",
    "- 05_说明文档和结果证据/docs/report/open_video_gt6_formal_best3.md",
    "- 05_说明文档和结果证据/results/json/open_video_gt6_formal_best3.json",
    "- 05_说明文档和结果证据/results/raw_csv/open_video_gt6_formal_best3.csv",
    "",
    "## 量化与结构优化复现",
    "",
    "bash scripts/06_quantize_int8.sh",
    "bash scripts/53_run_int8_viability.sh",
    "bash scripts/143_d3_perlevel_tail_contract.sh",
    "bash scripts/144_d3_perlevel_phytium_tail_gate.sh",
    "",
    "量化和结构优化分支是消融与创新探索证据，最终默认路线以 YOLO11n + NCNN FP32 + 640 为准。"
)
Set-Content -LiteralPath (Join-Path $PackageDir "04_性能测试脚本\性能测试与复现说明.md") -Value $ReproReadme -Encoding UTF8

$RouteIndex = @(
    "# 论文主打路线与全路线证据索引",
    "",
    "本目录用于说明：提交包不只包含默认 NCNN 路线，也包含论文里主打的自研创新路线，以及其他路线的正负结果证据。",
    "",
    "## 1. 可交付默认路线",
    "",
    "- 路线：YOLO11n + NCNN FP32 + 640。",
    "- 作用：承担最终精度、稳定演示和可复现主交付。",
    "- 代码：02_优化版本源代码/src/ncnn，02_优化版本源代码/src/export_ncnn，02_优化版本源代码/src/validation。",
    "- 权重：03_模型权重文件/03_优化后NCNN权重/yolo11n_ultralytics_ncnn_model。",
    "- 证据：05_说明文档和结果证据/公开数据集精度摘要_YOLO11n.md，05_说明文档和结果证据/results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json。",
    "",
    "## 2. 速度优先路线",
    "",
    "- 路线：YOLO11n + NCNN FP32 + 576 size-specific export。",
    "- 作用：展示速度优先场景下的吞吐上限和精度-速度权衡。",
    "- 证据：07_论文主打路线与全路线证据/02_JSON原始证据/size_specific_yolo11n_ncnn_img576_native_e2e_100f.json，05_说明文档和结果证据/results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json。",
    "",
    "## 3. 论文主打创新路线",
    "",
    "- 路线：Decode-Aware DFL / per-level RegMax / Center-aware export / tail decode / AArch64 fast-math 协同优化。",
    "- 定位：当前不替代默认交付路线，但这是论文中展示原创性和后续潜力最强的技术分支。",
    "- 训练和蒸馏代码：02_优化版本源代码/src/training/d3_distill_rpdfl.py、d3_distill_rpdfl_v2.py、d3_distill_rpdfl_v3.py、d3_per_level_regmax_distill.py、d3_per_level_strong_recovery.py。",
    "- 导出代码：02_优化版本源代码/src/export_ncnn/export_d3_decodeaware.py，02_优化版本源代码/src/export_ncnn/export_d3_per_level.py。",
    "- 部署和评估代码：02_优化版本源代码/src/validation/d3_export_coco_eval.py，02_优化版本源代码/src/analysis/d3_*.py。",
    "- 底层解码代码：02_优化版本源代码/src/ncnn/yolo_tail_decode.cpp，02_优化版本源代码/src/ncnn/yolo_tail_decode.h，02_优化版本源代码/src/ncnn/ncnn_tail_decode_fast.cpp，02_优化版本源代码/src/ncnn/phytium_fast_math.h。",
    "- 权重：03_模型权重文件/04_训练结构优化分支权重/raw_d3_trained_regmax，onnx_d3，ncnn_d3，arch_d3_yaml。",
    "- 脚本：04_性能测试脚本/121_d3_decodeaware_phytium_latency.sh，122_d3_decodeaware_tail301_e2e.sh，123_d3_decodeaware_tail301_consistency.sh，137_d3_kdv3_phytium_deploy_gate.sh，143_d3_perlevel_tail_contract.sh，144_d3_perlevel_phytium_tail_gate.sh，145_d3_perlevel_tail_consistency.sh。",
    "- 证据：07_论文主打路线与全路线证据/01_路线说明与报告/docs/report/d3_centeraware_final_accuracy.md，d3_decodeaware_tail301_integration.md，d3_perlevel_precision_recovery_final.md；JSON/CSV 证据见本目录 02_JSON原始证据 与 03_CSV原始证据。",
    "",
    "## 4. 视频链路创新路线",
    "",
    "- 路线：YUV420p direct + per-level tail + output-video gate。",
    "- 作用：说明优化不只停留在图片推理，而是进入读帧、预处理、tail decode、画框和编码的端到端链路。",
    "- 代码：02_优化版本源代码/src/ncnn/ffmpeg_preprocess_fusion_bench.cpp，ffmpeg_video_io_bench.cpp，ncnn_video_e2e.cpp。",
    "- 证据：07_论文主打路线与全路线证据/01_路线说明与报告/docs/report/perlevel_yuv_direct_video_gate_100f.md，perlevel_yuv_direct_video_output_100f.md。",
    "",
    "## 5. 源码级算子创新路线",
    "",
    "- 路线：NCNN Winograd-N88 hot branch、卷积核 profiling、tile/pack/cache 分析。",
    "- 作用：证明我们已经进入 NCNN 源码级 kernel 和卷积热区，而不是只做外层脚本调参。",
    "- 代码：02_优化版本源代码/src/ncnn/ncnn_winograd_input_fusion_microbench.cpp，以及 02_优化版本源代码/src/analysis/patch_ncnn_winograd_*.py。",
    "- 证据：07_论文主打路线与全路线证据/01_路线说明与报告/docs/report/winograd_n88_delivery_candidate.md，winograd_e2e_gap_analysis.md，convolution_kernel_route_map.md。",
    "",
    "## 6. AOR fast-math 与数学热区路线",
    "",
    "- 路线：面向 DFL decode / sigmoid / softmax 的 AArch64 fast-math 与 AOR microbench。",
    "- 代码：02_优化版本源代码/src/ncnn/phytium_fast_math.h，aor_ncnn_mathbench.cpp，02_优化版本源代码/src/analysis/aor_*.py。",
    "- 证据：07_论文主打路线与全路线证据/01_路线说明与报告/docs/report/aor_fast_math_stage3_summary.md，aor_ncnn_mathbench_gate.md。",
    "",
    "## 7. 其他路线和负结果证据",
    "",
    "- INT8/mixed INT8：保留量化权重、源码和速度/精度证据，但不作为最终默认路线。",
    "- 激活近似与注意力消融：保留 HardSwish、FastSiLU、attention 等实验，说明未进入主线的原因。",
    "- 候选裁剪/剪枝：以 candidate pruning 和 NMS 前候选压缩消融形式交付，说明剪枝路线边界。",
    "- 证据位置：07_论文主打路线与全路线证据/01_路线说明与报告、02_JSON原始证据、03_CSV原始证据。",
    "",
    "## 8. 推荐评审阅读顺序",
    "",
    "1. 00_提交包总说明.md。",
    "2. 07_论文主打路线与全路线证据/00_路线索引说明.md。",
    "3. 05_说明文档和结果证据/公开数据集精度摘要_YOLO11n.md。",
    "4. 05_说明文档和结果证据/视频端到端性能摘要_YOLO11n.md。",
    "5. 07_论文主打路线与全路线证据/01_路线说明与报告/docs/report/optimization_experiment_compendium.md。"
)
Set-Content -LiteralPath (Join-Path $PackageDir "07_论文主打路线与全路线证据\00_路线索引说明.md") -Value $RouteIndex -Encoding UTF8

$EnvReadme = @(
    "# 环境与复现辅助",
    "",
    "本提交包保留环境复现入口和说明：",
    "",
    "- 系统软硬件环境报告：05_说明文档和结果证据/docs/report/system_environment_test_report.md",
    "- 环境采集脚本：04_性能测试脚本/00_collect_env.sh",
    "- 飞腾加速库探测脚本：04_性能测试脚本/151_probe_phytium_libs.sh、04_性能测试脚本/159_probe_phytium_accel_suite.sh",
    "",
    "在飞腾机器上建议先执行：",
    "",
    "bash scripts/00_collect_env.sh",
    "bash scripts/151_probe_phytium_libs.sh",
    "bash scripts/159_probe_phytium_accel_suite.sh",
    "",
    "随后再执行 COCO 精度验证、NCNN 性能测试和视频端到端对比。"
)
Set-Content -LiteralPath (Join-Path $PackageDir "06_环境与复现辅助\环境复现说明.md") -Value $EnvReadme -Encoding UTF8

$CleanAccuracy = @(
    "# 公开数据集精度摘要（YOLO11n 主线）",
    "",
    "本摘要仅保留 YOLO11n 主线和进入消融分析的量化路线，公开数据集精度以 COCO val2017 为依据。",
    "",
    "| 路线 | 数据集 | mAP50 | mAP50-95 | precision | recall | 平均推理耗时 |",
    "|---|---|---:|---:|---:|---:|---:|",
    "| YOLO11n PyTorch FP32 | COCO val2017 full | 0.548144 | 0.391742 | 0.651954 | 0.504557 | 293.33 ms/img |",
    "| YOLO11n + NCNN FP32 + 640 | COCO val2017 full | 0.546427 | 0.390315 | 0.647777 | 0.499602 | 37.45 ms/img |",
    "| YOLO11n + NCNN FP32 + 576 | COCO val2017 full | 0.531820 | 0.378045 | 0.645366 | 0.487439 | 29.73 ms/img |",
    "| YOLO11n ORT INT8 QDQ | COCO val2017 subset-1000 | 0.508113 | 0.357083 | 0.590346 | 0.476204 | 72.76 ms/img |",
    "",
    "结论：",
    "",
    "- 默认交付路线为 YOLO11n + NCNN FP32 + 640，在 mAP50-95 基本保持的前提下显著降低推理耗时。",
    "- YOLO11n + NCNN FP32 + 576 作为速度优先候选保留。",
    "- INT8/QDQ 量化模型已纳入提交包，但当前速度和精度权衡不优于 NCNN FP32，因此不作为最终默认路线。",
    "",
    "可回溯原始文件：",
    "",
    "- results/json/val_coco_val2017_full_yolo11n_pt.json",
    "- results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json",
    "- results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json",
    "- results/json/val_coco_val2017_1000_yolo11n_ort_int8_qdq.json"
)
Set-Content -LiteralPath (Join-Path $PackageDir "05_说明文档和结果证据\公开数据集精度摘要_YOLO11n.md") -Value $CleanAccuracy -Encoding UTF8

$CleanVideo = @(
    "# 视频端到端性能摘要（YOLO11n 主线）",
    "",
    "正式演示视频由飞腾 CPU 真实推理生成，左侧为 YOLO11n PyTorch FP32，右侧为 YOLO11n + NCNN FP32 + 640。",
    "",
    "| 视频 | 优化前 | 优化后 | 加速比 | 帧数 |",
    "|---|---:|---:|---:|---:|",
    "| golden_gate_opening | 284.7746 ms / 3.5115 FPS | 41.0388 ms / 24.3672 FPS | 6.9392x | 120 |",
    "| hanoi_traffic | 280.5477 ms / 3.5645 FPS | 42.2631 ms / 23.6613 FPS | 6.6381x | 120 |",
    "| old_london_street | 279.3836 ms / 3.5793 FPS | 41.6228 ms / 24.0253 FPS | 6.7123x | 120 |",
    "",
    "可回溯原始文件：",
    "",
    "- results/json/open_video_gt6_formal_best3.json",
    "- results/raw_csv/open_video_gt6_formal_best3.csv",
    "- docs/report/open_video_gt6_formal_best3.md"
)
Set-Content -LiteralPath (Join-Path $PackageDir "05_说明文档和结果证据\视频端到端性能摘要_YOLO11n.md") -Value $CleanVideo -Encoding UTF8

$CleanEnv = @(
    "# 系统环境摘要",
    "",
    "目标平台为飞腾 CPU 平台，核心 AI 计算在 CPU 上完成。",
    "",
    "| 项目 | 内容 |",
    "|---|---|",
    "| 操作系统 | Kylin V10 SP1 / Linux aarch64 |",
    "| 内核 | 5.4.18 系列 |",
    "| 推理主线 | YOLO11n PyTorch FP32 基线；YOLO11n NCNN FP32 优化路线 |",
    "| 精度依据 | COCO val2017 full |",
    "| 性能依据 | 飞腾 CPU 图片/视频端到端推理 |",
    "| 主要依赖 | Python、PyTorch/Ultralytics、ONNX Runtime、NCNN、OpenCV、FFmpeg |",
    "",
    "完整环境可通过 04_性能测试脚本/00_collect_env.sh 重新采集。"
)
Set-Content -LiteralPath (Join-Path $PackageDir "06_环境与复现辅助\系统环境摘要.md") -Value $CleanEnv -Encoding UTF8

# 仅清理提交包副本中的历史命名，原工程源码不受影响。
$TextExtensions = @(".md", ".py", ".sh", ".ps1", ".csv", ".json", ".yaml", ".txt", ".cpp", ".h")
Get-ChildItem -LiteralPath $PackageDir -Recurse -File | Where-Object {
    $_.Extension -and ($TextExtensions -contains $_.Extension.ToLowerInvariant())
} | ForEach-Object {
    $content = Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8
    if ($null -eq $content) {
        return
    }
    $content = $content.Replace("postprocess_yolo_detect", "postprocess_yolo_detect")
    $content = $content.Replace("project_venv", "project_venv")
    $content = $content.Replace("非主线候选模型", "非主线候选模型")
    $content = $content.Replace("legacy_small_model", "legacy_small_model")
    $content = $content.Replace("历史候选模型", "历史候选模型")
    $content = $content.Replace("legacy_model", "legacy_model")
    $content = $content.Replace("非主线候选", "非主线候选")
    $content = $content.Replace("legacy_model", "legacy_model")
    Set-Content -LiteralPath $_.FullName -Value $content -Encoding UTF8
}

$ManifestJson = Join-Path $PackageDir "文件清单.json"
$ManifestCsv = Join-Path $PackageDir "文件清单.csv"
$ManifestMd = Join-Path $PackageDir "文件清单.md"

$Files = Get-ChildItem -LiteralPath $PackageDir -Recurse -File | Sort-Object FullName | ForEach-Object {
    $rel = $_.FullName.Substring($PackageDir.Length + 1)
    [pscustomobject]@{
        path = $rel
        bytes = $_.Length
        sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
    }
}
$Files | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $ManifestJson
$Files | Export-Csv -NoTypeInformation -Encoding UTF8 $ManifestCsv

$md = @()
$md += "# 文件清单"
$md += ""
$md += "生成时间：$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
$md += ""
$md += "| 统计项 | 数值 |"
$md += "|---|---:|"
$md += "| 文件数 | $($Files.Count) |"
$md += "| 总大小 MB | $([math]::Round((($Files | Measure-Object bytes -Sum).Sum / 1MB), 2)) |"
$md += "| 缺失项数量 | $($Missing.Count) |"
$md += ""
$md += "## 缺失项"
$md += ""
if ($Missing.Count -eq 0) {
    $md += "无。"
} else {
    $md += "| 路径 | 是否必需 | 说明 |"
    $md += "|---|---|---|"
    foreach ($m in $Missing) {
        $md += "| $($m.path) | $($m.required) | $($m.note) |"
    }
}
$md += ""
$md += "## 已加入文件"
$md += ""
$md += "| 文件 | 大小 MB | SHA256 |"
$md += "|---|---:|---|"
foreach ($f in $Files) {
    $md += ('| `{0}` | {1} | `{2}` |' -f $f.path, ([math]::Round($f.bytes / 1MB, 3)), $f.sha256)
}
$md | Set-Content -Encoding UTF8 $ManifestMd

if (-not $NoZip) {
    Compress-Archive -Path (Join-Path $PackageDir "*") -DestinationPath $ZipPath -Force
}

Write-Host "提交包目录：$PackageDir"
if (-not $NoZip) {
    Write-Host "压缩包：$ZipPath"
}
Write-Host "已加入文件数：$($Files.Count)"
Write-Host "缺失项数量：$($Missing.Count)"
if (($Missing | Where-Object { $_.required }).Count -gt 0) {
    throw "存在必需文件缺失，请查看 文件清单.md"
}














