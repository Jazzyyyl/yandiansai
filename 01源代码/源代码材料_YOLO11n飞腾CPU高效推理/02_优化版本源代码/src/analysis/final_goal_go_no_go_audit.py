from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {"_read_error": str(exc)}


def file_info(rel: str) -> dict[str, Any]:
    path = ROOT / rel
    exists = path.exists() and path.is_file()
    info: dict[str, Any] = {
        "path": rel,
        "exists": exists,
        "bytes": path.stat().st_size if exists else 0,
    }
    if exists:
        info["updated_at"] = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    return info


def ok_file(rel: str, min_bytes: int = 1) -> bool:
    info = file_info(rel)
    return bool(info["exists"] and info["bytes"] >= min_bytes)


def count_files(rel_dir: str, pattern: str) -> int:
    path = ROOT / rel_dir
    if not path.exists():
        return 0
    return sum(1 for p in path.glob(pattern) if p.is_file())


def status_label(done: bool, pending: bool = False) -> str:
    if done:
        return "pass"
    if pending:
        return "pending"
    return "fail"


def main() -> None:
    final_upload_qa = read_json(ROOT / "results/json/final_upload_package_qa.json")
    live_audit = read_json(ROOT / "results/json/live_demo_rehearsal_audit.json")
    final_visual = read_json(ROOT / "results/json/final_visual_structural_qa.json")

    checks: list[dict[str, Any]] = []

    def add_check(
        requirement: str,
        status: str,
        evidence: str,
        note: str,
        score_item: str,
    ) -> None:
        checks.append(
            {
                "requirement": requirement,
                "status": status,
                "evidence": evidence,
                "note": note,
                "score_item": score_item,
            }
        )

    report_ok = (
        ok_file("docs/submission/final/赛题三_技术报告_YOLO11n飞腾CPU高效推理.docx", 10_000)
        and ok_file("docs/submission/final/赛题三_技术报告_YOLO11n飞腾CPU高效推理.pdf", 10_000)
        and count_files("dist/qa/iteration_07_docx_render", "page-*.png") >= 8
    )
    add_check(
        "技术报告 1 份，结构完整、实验充分、可读",
        status_label(report_ok),
        "docs/submission/final/*.docx; *.pdf; dist/qa/iteration_07_docx_render/",
        "DOCX/PDF 均存在，且已经完成页面级渲染 QA。",
        "技术论文 10",
    )

    ppt_ok = (
        ok_file("docs/submission/final/赛题三_演示PPT_YOLO11n飞腾CPU高效推理.pptx", 10_000)
        and count_files("dist/qa/final_pptx_render", "slide-*.png") == 13
        and "追问跳页" in (ROOT / "docs/submission/final/赛题三_演示PPT_YOLO11n飞腾CPU高效推理.pptx.inspect.ndjson").read_text(
            encoding="utf-8", errors="ignore"
        )
    )
    add_check(
        "演示 PPT 1 份，主题突出、逻辑清晰、备注支撑答辩",
        status_label(ppt_ok),
        "docs/submission/final/*.pptx; dist/qa/final_pptx_render/",
        "13 页 PPT 已渲染，备注包含评分项导航和高压追问跳页。",
        "作品展示 30",
    )

    video_ok = (
        ok_file("docs/submission/final/demo_video_draft/demo_video_narrated_yolo11n_phytium_cpu.mp4", 1_000_000)
        and ok_file("docs/submission/final/demo_video_draft/NARRATED_VIDEO_QA.md", 100)
    )
    add_check(
        "演示视频 1 个，5-10 分钟，包含平台验证、同视频对比、核心逻辑和成果总结",
        status_label(video_ok),
        "docs/submission/final/demo_video_draft/",
        "旁白版草案约 8.08 分钟，QA 文件记录时长和内容结构。",
        "作品展示 30",
    )

    source_ok = (
        ok_file("dist/submission_package_yolo11n_phytium_cpu.zip", 1_000_000)
        and final_upload_qa.get("status") == "pass"
        and final_upload_qa.get("source_zip", {}).get("manifest_missing_count") == 0
        and not final_upload_qa.get("source_zip", {}).get("missing_required_extract_files")
    )
    add_check(
        "源代码 1 套，包含基线、优化源码、模型、复现脚本和说明",
        status_label(source_ok),
        "dist/submission_package_yolo11n_phytium_cpu.zip; results/json/final_upload_package_qa.json",
        "源码包可解压，关键条目完整，包内文本扫描通过。",
        "作品展示 30",
    )

    innovation_ok = ok_file("docs/submission/19_judge_score_attack_map.md", 500) and ok_file(
        "results/json/final_evidence_package.json", 500
    )
    add_check(
        "创新/创意表达：系统思维、底层优化、结构探索与负结果门禁",
        status_label(innovation_ok),
        "docs/submission/19_judge_score_attack_map.md; results/json/final_evidence_package.json",
        "材料按成熟主线、源码级候选、结构级潜力分层表达创新点。",
        "创新/创意 40",
    )

    app_value_ok = ok_file("docs/submission/19_judge_score_attack_map.md", 500) and ok_file(
        "docs/submission/15_submission_requirement_final_audit.md", 500
    )
    add_check(
        "应用价值：飞腾 CPU 用户态、国产 CPU 边缘视觉落地",
        status_label(app_value_ok),
        "docs/submission/15_submission_requirement_final_audit.md; docs/submission/19_judge_score_attack_map.md",
        "强调不依赖专用加速卡，面向边缘视频分析、工业巡检和园区监控。",
        "应用价值 20",
    )

    upload_ok = (
        final_upload_qa.get("status") == "pass"
        and not final_upload_qa.get("missing_upload_files")
        and ok_file("dist/final_upload/submission_package_yolo11n_phytium_cpu.zip", 1_000_000)
    )
    add_check(
        "最终上传目录齐全，上传前可直接取用",
        status_label(upload_ok),
        "dist/final_upload/; docs/submission/20_final_upload_package_qa.md",
        "上传目录包含报告、PPT、视频、源码包、清单、QA 和评委作战图。",
        "交付完整性",
    )

    live_status = live_audit.get("status")
    live_ok = live_status == "pass"
    live_exists = (ROOT / "results/json/live_demo_rehearsal_audit.json").exists() and (
        ROOT / "docs/submission/17_live_demo_rehearsal_audit.md"
    ).exists()
    add_check(
        "实物作品或远程实验环境现场演示",
        status_label(live_ok, pending=not live_ok),
        "results/json/live_demo_rehearsal_audit.json; docs/submission/17_live_demo_rehearsal_audit.md",
        "需要真实飞腾实机短彩排 pass；当前仍待回收审计结果。"
        if not live_ok
        else "实机彩排审计已通过。",
        "作品展示 30",
    )

    blocking = [c for c in checks if c["status"] == "fail"]
    pending = [c for c in checks if c["status"] == "pending"]
    all_required_done = not blocking and not pending
    materials_ready = not blocking and any(c["requirement"].startswith("实物作品") for c in pending)

    audit = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "complete" if all_required_done else ("materials_ready_rehearsal_pending" if materials_ready else "blocked_by_missing_materials"),
        "can_mark_goal_complete": all_required_done,
        "materials_ready_for_upload": not blocking,
        "checks": checks,
        "blocking": blocking,
        "pending": pending,
        "supporting_metrics": {
            "ppt_rendered_slides": count_files("dist/qa/final_pptx_render", "slide-*.png"),
            "docx_rendered_pages": count_files("dist/qa/iteration_07_docx_render", "page-*.png"),
            "final_upload_status": final_upload_qa.get("status"),
            "zip_bytes": file_info("dist/submission_package_yolo11n_phytium_cpu.zip")["bytes"],
            "zip_unique_files": final_upload_qa.get("source_zip", {}).get("extract_unique_file_count"),
            "final_visual_status": final_visual.get("status", "available" if final_visual else "missing"),
            "live_rehearsal_status": live_status or ("missing" if not live_exists else "unknown"),
        },
    }

    out_json = ROOT / "results/json/final_goal_go_no_go_audit.json"
    out_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []
    lines.append("# 最终 Go/No-Go 总仪表盘")
    lines.append("")
    lines.append(f"生成时间：`{audit['generated_at']}`")
    lines.append("")
    lines.append("## 1. 总结论")
    lines.append("")
    lines.append("| 项目 | 判定 |")
    lines.append("|---|---|")
    lines.append(f"| 材料是否可上传 | {'Go' if audit['materials_ready_for_upload'] else 'No-Go'} |")
    lines.append(f"| 是否可标记总目标完成 | {'Go' if audit['can_mark_goal_complete'] else 'No-Go'} |")
    lines.append(f"| 当前总状态 | `{audit['status']}` |")
    lines.append("")
    if pending:
        lines.append("当前唯一剩余硬门槛是飞腾实机彩排审计。材料层面已经齐备，但在没有 `live_demo_rehearsal_audit.json` 的 `pass` 证据前，不应标记总目标完成。")
    else:
        lines.append("所有明确赛题要求均已有当前证据支撑，可以进入完成审计。")
    lines.append("")
    lines.append("## 2. 逐项检查")
    lines.append("")
    lines.append("| 赛题要求 | 状态 | 评分项 | 证据 | 说明 |")
    lines.append("|---|---|---|---|---|")
    for c in checks:
        lines.append(
            f"| {c['requirement']} | `{c['status']}` | {c['score_item']} | `{c['evidence']}` | {c['note']} |"
        )
    lines.append("")
    lines.append("## 3. 关键指标")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|---|---:|")
    for key, value in audit["supporting_metrics"].items():
        lines.append(f"| `{key}` | `{value}` |")
    lines.append("")
    lines.append("## 4. 下一步")
    lines.append("")
    lines.append("1. 打开向日葵 SSH 隧道，确认本地端口。")
    lines.append("2. 按 `docs/submission/17_rehearsal_execution_card.md` 执行短彩排。")
    lines.append("3. 回收 `results/json/live_demo_rehearsal_audit.json` 和 `docs/submission/17_live_demo_rehearsal_audit.md`。")
    lines.append("4. 重新运行本脚本；若实机彩排为 `pass`，再执行最终完成审计。")
    lines.append("")

    out_md = ROOT / "docs/submission/21_final_go_no_go_dashboard.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"FINAL_GO_NO_GO_AUDIT status={audit['status']} can_complete={audit['can_mark_goal_complete']} md={out_md}")


if __name__ == "__main__":
    main()

