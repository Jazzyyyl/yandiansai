from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List


MOJIBAKE_MARKERS = ["锛", "銆", "鐨", "宲", "鈥", "浼"]
DISALLOWED_PUBLIC_TERMS = ["历史候选模型", "legacy_model", "非主线候选", "legacy_model"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the optimization-materials pack for delivery writing readiness.")
    parser.add_argument("--compendium-md", default="docs/report/optimization_experiment_compendium.md")
    parser.add_argument("--compendium-json", default="results/json/optimization_experiment_compendium.json")
    parser.add_argument("--archive-md", default="docs/report/experiment_archive_index.md")
    parser.add_argument("--archive-json", default="results/json/experiment_archive_index.json")
    parser.add_argument("--blueprint-md", default="docs/report/delivery_writing_blueprint.md")
    parser.add_argument("--blueprint-json", default="results/json/delivery_writing_blueprint.json")
    parser.add_argument("--evidence-csv", default="results/raw_csv/optimization_experiment_evidence_index.csv")
    parser.add_argument("--claim-csv", default="results/raw_csv/delivery_claim_register.csv")
    parser.add_argument("--timeline-csv", default="results/raw_csv/experiment_timeline_index.csv")
    parser.add_argument("--final-evidence-json", default="results/json/final_evidence_package.json")
    parser.add_argument("--final-audit-json", default="results/json/final_delivery_audit.json")
    parser.add_argument("--out-md", default="docs/report/materials_completion_audit.md")
    parser.add_argument("--out-json", default="results/json/materials_completion_audit.json")
    return parser.parse_args()


def read_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")


def read_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(path: str) -> List[Dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(name: str, passed: bool, message: str, details: Dict[str, Any] | None = None) -> Dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "message": message,
        "details": details or {},
    }


def no_mojibake(text: str) -> bool:
    return all(marker not in text for marker in MOJIBAKE_MARKERS)


def no_disallowed_public_terms(text: str) -> bool:
    return all(term not in text for term in DISALLOWED_PUBLIC_TERMS)


def table_line(values: Iterable[Any]) -> str:
    return "| " + " | ".join(str(v).replace("\n", " ") for v in values) + " |"


def write_text(path: str, lines: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_checks(args: argparse.Namespace) -> List[Dict[str, Any]]:
    compendium = read_text(args.compendium_md)
    archive = read_text(args.archive_md)
    blueprint = read_text(args.blueprint_md)
    compendium_json = read_json(args.compendium_json)
    archive_json = read_json(args.archive_json)
    blueprint_json = read_json(args.blueprint_json)
    final_evidence = read_json(args.final_evidence_json)
    final_audit = read_json(args.final_audit_json)
    evidence_rows = read_csv(args.evidence_csv)
    claim_rows = read_csv(args.claim_csv)
    timeline_rows = read_csv(args.timeline_csv)

    compendium_sections = [
        "当前总结论",
        "最终路线矩阵",
        "公开标准数据集精度闭环",
        "核心创新点",
        "负结果",
        "方向一",
        "方向二",
        "方向三",
        "方向四",
        "复现命令入口",
        "证据索引",
        "交付实验档案索引",
    ]
    archive_sections = ["交付实验档案索引", "档案规模", "交付优先阅读清单", "阶段实验日志摘要", "分类档案摘录"]
    blueprint_sections = ["交付材料写作蓝图", "最终报告建议结构", "PPT 建议页序", "Claim Register", "写作红线"]
    expected_innovations = {"A", "A-real", "A2", "G", "H", "I", "I-output"}
    expected_rejected = {"A3", "B2", "B3", "C", "F", "F3"}

    innovation_ids = {str(row.get("id", "")) for row in final_evidence.get("innovations", [])}
    rejected_ids = {str(row.get("id", "")) for row in final_evidence.get("rejected", [])}
    evidence_missing = [row for row in evidence_rows if row.get("status") != "present"]

    return [
        check(
            "compendium_exists_and_covers_core_sections",
            Path(args.compendium_md).exists()
            and len(compendium.splitlines()) >= 220
            and all(section in compendium for section in compendium_sections)
            and no_mojibake(compendium),
            "总梳理材料存在、足够长、覆盖核心章节且无常见乱码",
            {"lines": len(compendium.splitlines()), "missing_sections": [s for s in compendium_sections if s not in compendium]},
        ),
        check(
            "archive_index_covers_full_experiment_artifacts",
            Path(args.archive_md).exists()
            and archive_json.get("artifact_count", 0) >= 1000
            and archive_json.get("timeline_count", 0) >= 30
            and all(section in archive for section in archive_sections)
            and no_mojibake(archive),
            "交付档案索引覆盖大量实验工件和阶段日志",
            {
                "artifact_count": archive_json.get("artifact_count", 0),
                "timeline_count": archive_json.get("timeline_count", 0),
                "missing_sections": [s for s in archive_sections if s not in archive],
            },
        ),
        check(
            "writing_blueprint_has_claim_register",
            Path(args.blueprint_md).exists()
            and blueprint_json.get("claim_count", 0) >= 12
            and len(claim_rows) >= 12
            and all(section in blueprint for section in blueprint_sections)
            and no_mojibake(blueprint),
            "写作蓝图含报告结构、PPT 页序、claim register 和写作红线",
            {"claim_count": blueprint_json.get("claim_count", 0), "claim_csv_rows": len(claim_rows)},
        ),
        check(
            "final_evidence_has_routes_innovations_and_rejections",
            len(final_evidence.get("routes", [])) >= 2
            and expected_innovations.issubset(innovation_ids)
            and expected_rejected.issubset(rejected_ids),
            "最终 evidence 包含双路线、7 个正向创新和 6 个负结果",
            {
                "route_count": len(final_evidence.get("routes", [])),
                "innovation_ids": sorted(innovation_ids),
                "rejected_ids": sorted(rejected_ids),
            },
        ),
        check(
            "evidence_index_paths_are_present",
            len(evidence_rows) >= 36 and not evidence_missing,
            "总梳理证据索引中的工件均存在",
            {"evidence_rows": len(evidence_rows), "missing": evidence_missing[:10]},
        ),
        check(
            "timeline_csv_is_ready_for_process_writing",
            len(timeline_rows) >= 30,
            "阶段日志 CSV 足够支撑实验过程撰写",
            {"timeline_rows": len(timeline_rows)},
        ),
        check(
            "final_delivery_audit_passed",
            final_audit.get("status") == "pass" and final_audit.get("passed_checks") == final_audit.get("total_checks"),
            "最终交付审计通过",
            {
                "status": final_audit.get("status"),
                "passed": final_audit.get("passed_checks"),
                "total": final_audit.get("total_checks"),
            },
        ),
        check(
            "compendium_json_cross_references_archive_and_blueprint",
            compendium_json.get("archive_artifact_count", 0) >= 1000
            and compendium_json.get("evidence_count", 0) >= 36
            and "delivery_writing_blueprint.md" in compendium,
            "总梳理 JSON 和正文均引用交付档案和写作蓝图",
            {
                "archive_artifact_count": compendium_json.get("archive_artifact_count", 0),
                "evidence_count": compendium_json.get("evidence_count", 0),
            },
        ),
        check(
            "public_materials_do_not_mention_non_main_model",
            no_disallowed_public_terms(compendium)
            and no_disallowed_public_terms(archive)
            and no_disallowed_public_terms(blueprint)
            and all(not any(term in json.dumps(row, ensure_ascii=False) for term in DISALLOWED_PUBLIC_TERMS) for row in evidence_rows + claim_rows + timeline_rows),
            "正式交付材料不再提及非主线模型",
            {
                "checked_files": [
                    args.compendium_md,
                    args.archive_md,
                    args.blueprint_md,
                    args.evidence_csv,
                    args.claim_csv,
                    args.timeline_csv,
                ]
            },
        ),
    ]


def build_markdown(checks: List[Dict[str, Any]], status: str) -> List[str]:
    lines = [
        "# 材料完成度审计",
        "",
        f"生成时间：{time.strftime('%F %T')}",
        "",
        f"总体状态：`{status}`",
        "",
        "| Check | Passed | Message | Details |",
        "|---|---|---|---|",
    ]
    for row in checks:
        lines.append(table_line([row["name"], row["passed"], row["message"], json.dumps(row["details"], ensure_ascii=False)]))
    return lines


def main() -> None:
    args = parse_args()
    checks = build_checks(args)
    status = "pass" if all(row["passed"] for row in checks) else "fail"
    summary = {
        "timestamp": time.strftime("%F %T"),
        "status": status,
        "passed_checks": sum(1 for row in checks if row["passed"]),
        "total_checks": len(checks),
        "checks": checks,
    }

    write_text(args.out_md, build_markdown(checks, status))
    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"materials audit md: {args.out_md}")
    print(f"materials audit json: {args.out_json}")
    print(f"status: {status} {summary['passed_checks']}/{summary['total_checks']}")


if __name__ == "__main__":
    main()

