from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a delivery writing blueprint from final evidence.")
    parser.add_argument("--final-evidence-json", default="results/json/final_evidence_package.json")
    parser.add_argument("--route-json", default="results/json/final_route_profiles.json")
    parser.add_argument("--audit-json", default="results/json/final_delivery_audit.json")
    parser.add_argument("--archive-json", default="results/json/experiment_archive_index.json")
    parser.add_argument("--out-md", default="docs/report/delivery_writing_blueprint.md")
    parser.add_argument("--out-json", default="results/json/delivery_writing_blueprint.json")
    parser.add_argument("--claim-csv", default="results/raw_csv/delivery_claim_register.csv")
    return parser.parse_args()


def read_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def write_text(path: str, lines: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    fields = ["id", "claim", "allowed_wording", "key_numbers", "evidence", "caveat", "where_to_use"]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def table_line(values: List[Any]) -> str:
    return "| " + " | ".join(str(v).replace("\n", " ") for v in values) + " |"


def by_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("id", "")): row for row in rows}


def build_claims(package: Dict[str, Any], route_profiles: Dict[str, Any], audit: Dict[str, Any], archive: Dict[str, Any]) -> List[Dict[str, str]]:
    routes = {row.get("profile"): row for row in package.get("routes", [])}
    innovations = by_id(package.get("innovations", []))
    rejected = by_id(package.get("rejected", []))
    accuracy = routes.get("accuracy_profile", {})
    speed = routes.get("speed_profile", {})

    def inv(id_: str) -> Dict[str, Any]:
        return innovations.get(id_, {})

    def rej(id_: str) -> Dict[str, Any]:
        return rejected.get(id_, {})

    return [
        {
            "id": "C0",
            "claim": "初始 PyTorch 基线",
            "allowed_wording": "本项目从 YOLO11n PyTorch FP32 作为初始基线出发，飞腾 CPU 单图总耗时约 203.47 ms/image，后续所有部署和底层优化都围绕 YOLO11n 主线展开。",
            "key_numbers": "YOLO11n PyTorch FP32 total=203.47 ms/image; inference=190.67 ms/image; FPS=4.91",
            "evidence": "results/json/model_select_yolo11n_pytorch.json",
            "caveat": "这是初始工程单图基线；COCO full 精度/速度表使用公开验证口径，不能和视频 E2E 数字混用。",
            "where_to_use": "baseline 章节、PPT baseline 页、答辩开场",
        },
        {
            "id": "C1",
            "claim": "最终高精度路线",
            "allowed_wording": "最终高精度默认路线采用 YOLO11n + NCNN FP32 + 640，在 COCO val2017 full 上保持接近 ORT FP32 的精度，并在飞腾端取得更好的推理吞吐。",
            "key_numbers": f"mAP50={accuracy.get('map50','')}; mAP50-95={accuracy.get('map5095','')}; native={accuracy.get('native_ms_frame','')} ms/frame; FPS={accuracy.get('native_fps','')}",
            "evidence": accuracy.get("evidence_json", "results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json"),
            "caveat": "精度结论限定在 COCO val2017 full；视频只证明端到端吞吐和演示效果。",
            "where_to_use": "摘要、最终路线章节、PPT 总结页",
        },
        {
            "id": "C2",
            "claim": "速度优先路线",
            "allowed_wording": "当任务更重视吞吐时，可以使用 YOLO11n + NCNN FP32 + 576 size-specific export 作为速度优先候选。",
            "key_numbers": f"mAP50={speed.get('map50','')}; mAP50-95={speed.get('map5095','')}; native={speed.get('native_ms_frame','')} ms/frame; speedup={speed.get('speedup_vs_accuracy_profile','')}",
            "evidence": speed.get("evidence_json", "results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json"),
            "caveat": "576 路线存在可量化精度损失，不能替代最高精度默认路线。",
            "where_to_use": "速度/精度权衡章节、PPT 路线对比页",
        },
        {
            "id": "C3",
            "claim": "NCNN packing/layout 飞腾适配",
            "allowed_wording": "通过飞腾端实测选择 NCNN packing layout、线程和运行配置，形成适合 Phytium D3000 的部署路径。",
            "key_numbers": f"{inv('A').get('baseline_ms','')} -> {inv('A').get('optimized_ms','')} ms; {inv('A').get('speedup','')}x",
            "evidence": inv("A").get("evidence", ""),
            "caveat": "这是后端部署与运行时配置优化，不应写成自研推理框架。",
            "where_to_use": "优化路线第一层、硬件适配章节",
        },
        {
            "id": "C4",
            "claim": "native tensor E2E 测量闭环",
            "allowed_wording": "建立 native tensor E2E harness，剥离 Python wrapper 噪声，为后续源码级 kernel 和解码优化提供统一门禁。",
            "key_numbers": f"{inv('A2').get('baseline_ms','')} -> {inv('A2').get('optimized_ms','')} ms; {inv('A2').get('speedup','')}x",
            "evidence": inv("A2").get("evidence", ""),
            "caveat": "它主要是测量和工程闭环创新，不是直接面向用户的独立模型。",
            "where_to_use": "实验方法、可复现性、答辩解释 microbench/E2E 差异",
        },
        {
            "id": "C5",
            "claim": "NCNN Winograd-N88 源码级热分支",
            "allowed_wording": "针对 NCNN Winograd63 热分支进行 N88 tile/pack8/output path 调整，获得小幅但输出完全一致的源码级收益；它体现了我们具备进入推理框架底层 kernel 路径做定制化优化的能力。",
            "key_numbers": f"{inv('H').get('baseline_ms','')} -> {inv('H').get('optimized_ms','')} ms; {inv('H').get('speedup','')}x",
            "evidence": inv("H").get("evidence", ""),
            "caveat": "收益属于 relaxed industrial gate，不应写成大幅加速；其价值在于源码级深度探索和可组合潜力。",
            "where_to_use": "技术创新章节、源码级算子优化章节、潜力方向章节",
        },
        {
            "id": "C6",
            "claim": "YUV420p direct 无输出视频链路",
            "allowed_wording": "在 no-draw 测量口径下，将 per-level tail 与 FFmpeg linked YUV420p direct 预处理组合，显著降低视频链路读帧和预处理成本。",
            "key_numbers": f"{inv('I').get('baseline_ms','')} -> {inv('I').get('optimized_ms','')} ms; {inv('I').get('speedup','')}x",
            "evidence": inv("I").get("evidence", ""),
            "caveat": "no-draw/no-output 是性能上界口径，必须和正式输出视频口径分开写。",
            "where_to_use": "视频流水线优化章节、消融表",
        },
        {
            "id": "C7",
            "claim": "YUV420p direct 正式输出视频路径",
            "allowed_wording": "在保留画框和编码输出的演示路径下，YUV direct 仍能获得稳定端到端收益。",
            "key_numbers": f"{inv('I-output').get('baseline_ms','')} -> {inv('I-output').get('optimized_ms','')} ms; {inv('I-output').get('speedup','')}x",
            "evidence": inv("I-output").get("evidence", ""),
            "caveat": "证据限定在当前 100 帧视频 gate；不同视频分辨率和编码器需重新测。",
            "where_to_use": "演示材料、PPT 视频链路页、最终答辩 demo",
        },
        {
            "id": "C8",
            "claim": "方向三模型结构创新边界",
            "allowed_wording": "RegMax/DecodeAware/per-level DFL 系列证明了训练-导出-底层解码协同优化的可行性，并已能与视频链路优化组合；这是最有机会发展成自研模型结构创新的方向。",
            "key_numbers": "per-level tail 已进入视频链路组合；严格 COCO 精度仍低于 YOLO11n FP32 主线",
            "evidence": "docs/report/d3_direction3_structure_innovation.md; docs/report/d3_perlevel_precision_recovery_final.md",
            "caveat": "方向三目前更适合作为创新分支和速度候选，不应替代最高精度默认路线。",
            "where_to_use": "模型结构创新章节、潜力方向章节、后续工作章节",
        },
        {
            "id": "C9",
            "claim": "INT8 不是当前主路线",
            "allowed_wording": "量化路线经过 ORT QDQ、NCNN full INT8 和 protected mixed-INT8 检验，当前未同时满足速度提升和精度/候选保留要求。",
            "key_numbers": f"full INT8 speedup={rej('F').get('speedup','')}; mixed INT8 speedup={rej('F3').get('speedup','')}",
            "evidence": f"{rej('F').get('evidence','')}; {rej('F3').get('evidence','')}",
            "caveat": "不能笼统说 INT8 无用，只能说当前模型、后端和飞腾环境下未达主线门禁。",
            "where_to_use": "负结果章节、答辩问答",
        },
        {
            "id": "C10",
            "claim": "激活近似和 fast-math 的取舍",
            "allowed_wording": "HardSwish 近似存在速度但精度损失过大；FastSiLU/AOR 等 fast-math 在局部热区有价值，但默认 E2E 占比不足。",
            "key_numbers": f"HardSwish speedup={rej('B2').get('speedup','')}; FastSiLU speedup={rej('B3').get('speedup','')}",
            "evidence": f"{rej('B2').get('evidence','')}; {rej('B3').get('evidence','')}; docs/report/aor_fast_math_stage3_summary.md",
            "caveat": "不要把 microbench 局部收益直接外推为全链路收益。",
            "where_to_use": "负结果章节、技术反思章节",
        },
        {
            "id": "C11",
            "claim": "公开标准数据集口径",
            "allowed_wording": "因为赛题未限定具体业务场景，最终精度验证采用公开标准检测数据集 COCO val2017 full，并用 subset-500/1000 做迭代门禁。",
            "key_numbers": "COCO val2017 full=5000 images; subset seed=20260610",
            "evidence": "docs/report/public_dataset_accuracy.md; results/raw_csv/val_coco2017_matrix.csv",
            "caveat": "COCO8 和伪标签真实帧只作为 smoke，不作为最终精度证据。",
            "where_to_use": "实验设置、数据集章节",
        },
        {
            "id": "C12",
            "claim": "交付证据可复现",
            "allowed_wording": "所有关键结论均有 Markdown、JSON、CSV 证据，并通过最终交付审计和交付实验档案索引追溯。",
            "key_numbers": f"audit={audit.get('status','')}; checks={audit.get('passed_checks','')}/{audit.get('total_checks','')}; delivery_archive_artifacts={archive.get('artifact_count','')}; timeline={archive.get('timeline_count','')}",
            "evidence": "docs/report/final_delivery_audit.md; docs/report/experiment_archive_index.md",
            "caveat": "复现实验依赖飞腾端环境、模型文件和 COCO 数据集路径一致。",
            "where_to_use": "可复现性章节、答辩收尾页",
        },
    ]


def build_markdown(
    package: Dict[str, Any],
    route_profiles: Dict[str, Any],
    audit: Dict[str, Any],
    archive: Dict[str, Any],
    claims: List[Dict[str, str]],
) -> List[str]:
    routes = package.get("routes", [])
    innovations = package.get("innovations", [])
    rejected = package.get("rejected", [])

    lines: List[str] = [
        "# 交付材料写作蓝图",
        "",
        f"生成时间：{time.strftime('%F %T')}",
        "",
        "这份蓝图用于把实验总梳理转化成最终报告、PPT 和答辩问答。它的核心是 claim register：每个可写结论都必须带数字、证据路径和限定语。",
        "",
        "## 1. 最终报告建议结构",
        "",
        "| Section | 主线内容 | 必引证据 | 写作提醒 |",
        "|---|---|---|---|",
        table_line(["1. 赛题与硬件环境", "飞腾 CPU 平台上实现 AI 模型从能跑、好用到高效的推理路径", "`results/env/*`; `docs/report/system_environment_report.md`", "强调 Linux 用户态 AI 吞吐优化，不宣称 AMP/RTOS 已完成"]),
        table_line(["2. 数据集与评价口径", "COCO val2017 full 为精度主证据，subset 用于门禁", "`docs/report/public_dataset_accuracy.md`", "demo 视频不承担 mAP 证明"]),
        table_line(["3. Baseline", "YOLO11n PyTorch FP32 初始基线、ORT/NCNN 部署基线", "`results/json/model_select_yolo11n_pytorch.json`; `results/raw_csv/val_coco2017_matrix.csv`", "baseline 写清楚，不只写优化后"]),
        table_line(["4. 主路线选择", "640 高精度路线与 576 速度路线", "`docs/report/final_route_profiles.md`", "速度优先路线必须附带精度损失"]),
        table_line(["5. 部署与测量闭环", "NCNN packing/layout + native tensor E2E harness", "`results/json/ncnn_runtime_options_yolo11n_video_tensors.json`; `results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json`", "说明为什么需要剥离 Python 噪声"]),
        table_line(["6. 源码级算子探索", "Winograd-N88、direct conv、exact shape、microbench vs E2E 差距", "`docs/report/winograd_n88_delivery_candidate.md`; `docs/report/winograd_e2e_gap_analysis.md`", "收益小但技术深，要写成潜力最大的底层创新候选"]),
        table_line(["7. 视频链路优化", "FFmpeg linked YUV420p direct + per-level tail，含正式输出路径", "`docs/report/perlevel_yuv_direct_video_output_100f.md`", "区分 no-output 与 output-video 口径"]),
        table_line(["8. 模型结构探索", "RegMax/DecodeAware/per-level DFL/KD 训练-导出-解码协同", "`docs/report/d3_direction3_structure_innovation.md`; `docs/report/d3_perlevel_precision_recovery_final.md`", "作为最有潜力的自研结构创新分支，不替代当前最高精度路线"]),
        table_line(["9. 负结果与边界", "INT8、HardSwish、FastSiLU、attention、native full-video 初版", "`results/raw_csv/final_rejected_candidates.csv`", "这部分是可信度加分项"]),
        table_line(["10. 最终交付与复现", "脚本、JSON/CSV/MD、视频、图表、审计", "`docs/report/final_delivery_audit.md`; `docs/report/experiment_archive_index.md`", "把命令和证据路径写成附录"]),
        "",
        "## 2. PPT 建议页序",
        "",
        "| Slide | 标题 | 一句话信息 | 证据/素材 |",
        "|---|---|---|---|",
        table_line(["1", "赛题目标", "在飞腾 CPU 上完成主流检测模型高效推理", "赛题截图/环境报告"]),
        table_line(["2", "评价口径", "精度看 COCO full，性能看飞腾 E2E", "`public_dataset_accuracy.md`"]),
        table_line(["3", "Baseline 演进", "从 YOLO11n PyTorch 203ms 级基线到 NCNN 部署路线", "`model_select_yolo11n_pytorch.json`; `model_selection.md`"]),
        table_line(["4", "最终路线", "640 高精度 + 576 速度优先双路线", "`final_route_profiles.md`"]),
        table_line(["5", "优化总览", "7 个正向创新，6 个负结果/消融", "`final_evidence_package.md`"]),
        table_line(["6", "NCNN 部署适配", "packing/layout 和线程配置带来显著收益", "`ncnn_runtime_options_yolo11n_video_tensors.json`"]),
        table_line(["7", "源码级 kernel", "Winograd-N88 热分支小幅但一致收益，具备继续深挖潜力", "`winograd_n88_delivery_candidate.md`"]),
        table_line(["8", "视频链路", "YUV direct 正式输出路径仍有 1.0594x", "`perlevel_yuv_direct_video_output_100f.md`"]),
        table_line(["9", "模型结构创新", "per-level RegMax tail 与视频链路组合，是下一步最有潜力的自研结构方向", "`d3_direction3_structure_innovation.md`"]),
        table_line(["10", "负结果", "量化和激活近似没有被包装成主路线", "`final_rejected_candidates.csv`"]),
        table_line(["11", "复现与审计", f"{audit.get('passed_checks','')}/{audit.get('total_checks','')} 审计通过，交付档案 {archive.get('artifact_count','')} 个工件", "`final_delivery_audit.md`; `experiment_archive_index.md`"]),
        table_line(["12", "结论", "选择 NCNN FP32 主线，突出 Winograd/YUV/per-level 三条深度创新线", "`core_innovation_comparison.md`"]),
        "",
        "## 2.1 创新点突出策略",
        "",
        "| 层级 | 创新点 | 当前定位 | 后续潜力 | 报告写法 |",
        "|---|---|---|---|---|",
        table_line(["主创新", "飞腾感知 NCNN packing/layout + native E2E gate", "已经进入主路线证据链", "可继续扩展到自动线程/亲和性/shape 策略选择", "写成硬件适配和测量闭环创新"]),
        table_line(["主创新", "YUV420p direct + per-level tail 视频链路", "已经有 no-output 和 output-video 双口径", "可继续推进 YUV 平面画框、零拷贝编码、批量视频吞吐", "写成端到端流水线创新"]),
        table_line(["深度候选", "NCNN Winograd-N88 源码级热分支", "收益小但 exact，证明底层 kernel 可控", "可扩展到完整 Winograd conv、epilogue fusion、cache-aware tile search", "写成最有底层技术深度的潜力方向"]),
        table_line(["深度候选", "RegMax/DecodeAware/per-level DFL", "已接入 tail/video 链路，精度仍需恢复", "若结合 KD/QAT/center search，可形成自研检测头结构", "写成最有模型结构原创性的潜力方向"]),
        table_line(["保留探索", "AOR fast-math/TopK/DFL fused tail", "局部 microbench 有意义，E2E 占比不足", "若把 class gate 和 DFL decode 统一下沉，可放大收益", "写成后续工作，不作为当前主成果"]),
        "",
        "## 3. Claim Register",
        "",
        "| ID | Claim | Allowed wording | Key numbers | Evidence | Caveat | Use |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in claims:
        lines.append(
            table_line(
                [
                    row["id"],
                    row["claim"],
                    row["allowed_wording"],
                    row["key_numbers"],
                    f"`{row['evidence']}`",
                    row["caveat"],
                    row["where_to_use"],
                ]
            )
        )

    lines.extend(
        [
            "",
            "## 4. 可直接写入正文的数字",
            "",
            "| Type | Count | Source |",
            "|---|---:|---|",
            table_line(["final_routes", len(routes), "`results/json/final_evidence_package.json`"]),
            table_line(["promoted_innovations", len(innovations), "`results/json/final_evidence_package.json`"]),
            table_line(["rejected_or_ablation", len(rejected), "`results/json/final_evidence_package.json`"]),
            table_line(["audit_checks", f"{audit.get('passed_checks','')}/{audit.get('total_checks','')}", "`results/json/final_delivery_audit.json`"]),
        table_line(["delivery_archive_artifacts", archive.get("artifact_count", ""), "`results/json/experiment_archive_index.json`"]),
            table_line(["timeline_entries", archive.get("timeline_count", ""), "`results/raw_csv/experiment_timeline_index.csv`"]),
            "",
            "## 5. 写作红线",
            "",
            "- 不把 `Winograd-N88` 写成大幅加速，只能写成源码级热分支候选和 relaxed gate 收益。",
            "- 不把 `INT8` 写成成功优化；当前是有依据的负结果。",
            "- 不把 `YUV direct no-output` 和 `output-video` 数字混用。",
            "- 不把方向三 per-level RegMax 写成最终最高精度路线；它是结构创新分支和组合速度候选。",
            "- 不用 COCO8、伪标签帧或 demo 视频替代 COCO val2017 full 精度结论。",
            "",
            "## 6. 最小交付材料包",
            "",
            "- 总梳理：`docs/report/optimization_experiment_compendium.md`。",
            "- 写作蓝图：`docs/report/delivery_writing_blueprint.md`。",
            "- 交付档案：`docs/report/experiment_archive_index.md`。",
            "- 最终证据：`docs/report/final_evidence_package.md`。",
            "- 路线画像：`docs/report/final_route_profiles.md`。",
            "- 创新对比：`docs/report/core_innovation_comparison.md`。",
            "- 审计报告：`docs/report/final_delivery_audit.md`。",
        ]
    )
    return lines


def main() -> None:
    args = parse_args()
    package = read_json(args.final_evidence_json)
    route_profiles = read_json(args.route_json)
    audit = read_json(args.audit_json)
    archive = read_json(args.archive_json)
    claims = build_claims(package, route_profiles, audit, archive)

    write_text(args.out_md, build_markdown(package, route_profiles, audit, archive, claims))
    write_csv(args.claim_csv, claims)

    summary = {
        "timestamp": time.strftime("%F %T"),
        "claim_count": len(claims),
        "outputs": {
            "md": args.out_md,
            "json": args.out_json,
            "claim_csv": args.claim_csv,
        },
        "sources": {
            "final_evidence_json": args.final_evidence_json,
            "route_json": args.route_json,
            "audit_json": args.audit_json,
            "archive_json": args.archive_json,
        },
    }
    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"writing blueprint md: {args.out_md}")
    print(f"writing blueprint json: {args.out_json}")
    print(f"claim register csv: {args.claim_csv}")


if __name__ == "__main__":
    main()

