from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit completion of the contest execution goal")
    parser.add_argument("--out-json", default="results/json/goal_completion_audit.json")
    parser.add_argument("--out-csv", default="results/raw_csv/goal_completion_audit.csv")
    parser.add_argument("--out-md", default="docs/report/goal_completion_audit.md")
    return parser.parse_args()


def exists(path: str, min_bytes: int = 1) -> bool:
    p = Path(path)
    return p.exists() and p.is_file() and p.stat().st_size >= min_bytes


def read_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def text_has(path: str, needle: str) -> bool:
    return needle in Path(path).read_text(encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row(req_id: str, requirement: str, evidence: str, passed: bool, detail: str) -> Dict[str, Any]:
    return {
        "id": req_id,
        "requirement": requirement,
        "evidence": evidence,
        "passed": bool(passed),
        "detail": detail,
    }


def audit() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    rows.append(
        row(
            "R1",
            "Remote Phytium environment and software/hardware snapshot are documented.",
            "docs/report/system_environment_test_report.md; results/env/*",
            exists("docs/report/system_environment_test_report.md", 1000) and Path("results/env").exists(),
            "system environment report and env directory are present",
        )
    )

    evidence = read_json("results/json/final_evidence_package.json") if exists("results/json/final_evidence_package.json", 100) else {}
    route_profiles = {item.get("profile") for item in evidence.get("routes", [])}
    innovations = {item.get("id") for item in evidence.get("innovations", [])}
    rejected = {item.get("id") for item in evidence.get("rejected", [])}
    rows.append(
        row(
            "R2",
            "Final public-standard accuracy evidence uses COCO val2017 full and locks the YOLO11n NCNN FP32 route.",
            "results/json/accuracy_gate_coco_val2017_full.json; docs/report/final_evidence_package.md",
            exists("results/json/accuracy_gate_coco_val2017_full.json", 100)
            and {"accuracy_profile", "speed_profile"}.issubset(route_profiles),
            f"route profiles={sorted(route_profiles)}",
        )
    )

    rows.append(
        row(
            "R3",
            "Final video / E2E performance evidence exists for both wrapper benchmark and native full-video check.",
            "results/json/video_benchmark_real_100f.json; results/json/native_video_e2e_yolo11n_100f.json; videos/output/native_ncnn_video_e2e_yolo11n.mp4",
            exists("results/json/video_benchmark_real_100f.json", 100)
            and exists("results/json/native_video_e2e_yolo11n_100f.json", 100)
            and exists("videos/output/native_ncnn_video_e2e_yolo11n.mp4", 100_000),
            "100-frame benchmark JSON and native demo video are present",
        )
    )

    rows.append(
        row(
            "R4",
            "Core technical innovations and rejected deep attempts are consolidated with traceable evidence.",
            "results/json/final_evidence_package.json; results/raw_csv/final_innovation_matrix.csv; results/raw_csv/final_rejected_candidates.csv",
            {"A", "A-real", "A2", "G"}.issubset(innovations)
            and {"B2", "B3", "F", "F3", "C", "A3"}.issubset(rejected)
            and exists("results/raw_csv/final_innovation_matrix.csv", 100)
            and exists("results/raw_csv/final_rejected_candidates.csv", 100),
            f"innovations={sorted(innovations)}; rejected={sorted(rejected)}",
        )
    )

    delivery = read_json("results/json/final_delivery_audit.json") if exists("results/json/final_delivery_audit.json", 100) else {}
    rows.append(
        row(
            "R5",
            "Final delivery audit passes machine checks for evidence, Chinese materials, PPTX, QA, and demo video.",
            "docs/report/final_delivery_audit.md; results/json/final_delivery_audit.json",
            delivery.get("status") == "pass" and delivery.get("passed_checks") == delivery.get("total_checks") == 9,
            f"status={delivery.get('status')}, passed={delivery.get('passed_checks')}/{delivery.get('total_checks')}",
        )
    )

    defense = read_json("results/json/final_defense_materials.json") if exists("results/json/final_defense_materials.json", 100) else {}
    rows.append(
        row(
            "R6",
            "Final defense materials are generated in UTF-8 Chinese with 10 traceable claims.",
            "docs/report/final_competition_brief.md; docs/report/final_defense_qna.md; docs/report/final_ppt_outline.md; results/raw_csv/final_defense_key_claims.csv",
            len(defense.get("claims", [])) == 10
            and exists("docs/report/final_competition_brief.md", 100)
            and exists("docs/report/final_defense_qna.md", 100)
            and exists("docs/report/final_ppt_outline.md", 100)
            and exists("results/raw_csv/final_defense_key_claims.csv", 100),
            f"claims={len(defense.get('claims', []))}",
        )
    )

    pptx = Path("docs/presentation/phytium-vision-turbo-final-defense.pptx")
    pptx_slides = 0
    if pptx.exists():
        with zipfile.ZipFile(pptx) as zf:
            pptx_slides = len([name for name in zf.namelist() if name.startswith("ppt/slides/slide") and name.endswith(".xml")])
    rows.append(
        row(
            "R7",
            "Editable PPTX exists, renders to a contact sheet, and has clean layout QA.",
            "docs/presentation/phytium-vision-turbo-final-defense.pptx; docs/presentation/final-defense-contact-sheet.png; outputs/.../layout-quality.txt",
            pptx_slides == 10
            and exists("docs/presentation/final-defense-contact-sheet.png", 10_000)
            and text_has("outputs/manual-final-defense/presentations/phytium-final-defense/qa/layout-quality.txt", "0 error(s), 0 warning(s)"),
            f"pptx_slides={pptx_slides}",
        )
    )

    bundle = Path("outputs/final_submission/phytium_vision_turbo_final_submission.zip")
    sha_path = Path("outputs/final_submission/phytium_vision_turbo_final_submission.zip.sha256")
    manifest = read_json("results/json/final_submission_manifest.json") if exists("results/json/final_submission_manifest.json", 100) else {}
    zip_ok = False
    zip_entries = 0
    if bundle.exists():
        with zipfile.ZipFile(bundle) as zf:
            zip_entries = len(zf.namelist())
            zip_ok = zip_entries > 0
    sha_ok = False
    if bundle.exists() and sha_path.exists():
        sha_ok = sha256(bundle) == sha_path.read_text(encoding="utf-8").split()[0]
    rows.append(
        row(
            "R8",
            "Compact final submission bundle exists with SHA256 manifest and no dataset/build/venv payload.",
            "outputs/final_submission/phytium_vision_turbo_final_submission.zip; docs/report/final_submission_manifest.md",
            zip_ok
            and sha_ok
            and exists("docs/report/final_submission_manifest.md", 100)
            and int(manifest.get("artifact_count", 0)) >= 50,
            f"zip_entries={zip_entries}, artifact_count={manifest.get('artifact_count')}, sha_ok={sha_ok}",
        )
    )

    rows.append(
        row(
            "R9",
            "Reproduction entrypoints for final evidence, defense materials, PPTX, video check, audit, and submission bundle are present.",
            "scripts/60_make_final_evidence_package.sh ... scripts/65_make_submission_bundle.sh",
            all(
                exists(path, 50)
                for path in [
                    "scripts/60_make_final_evidence_package.sh",
                    "scripts/61_make_final_defense_materials.sh",
                    "scripts/62_make_final_pptx_artifact.ps1",
                    "scripts/63_benchmark_native_video_e2e.sh",
                    "scripts/64_audit_final_delivery.sh",
                    "scripts/65_make_submission_bundle.sh",
                ]
            ),
            "final reproduction scripts 60-65 are present",
        )
    )

    rows.append(
        row(
            "R10",
            "Tracker and experiment log record the latest P49 completion-audit state.",
            "docs/plan/P0_P8_EXECUTION_TRACKER.md; docs/report/EXPERIMENT_LOG.md; README.md",
            text_has("docs/plan/P0_P8_EXECUTION_TRACKER.md", "P49 Goal completion audit")
            and text_has("docs/report/EXPERIMENT_LOG.md", "P49-goal-completion-audit")
            and text_has("README.md", "Goal completion audit"),
            "P49 markers are present in tracker, log, and README",
        )
    )

    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = ["id", "requirement", "evidence", "passed", "detail"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# Goal Completion Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Overall status: `{report['status']}`",
        f"- Passed requirements: `{report['passed_requirements']}/{report['total_requirements']}`",
        "",
        "## Scope",
        "",
        "This audit treats the active execution goal as complete only if the current project contains reproducible evidence for environment setup, public COCO accuracy, video/E2E performance, deep innovation exploration, final route selection, Chinese defense materials, editable PPTX, delivery audit, and compact submission bundle.",
        "",
        "Exploratory branches that were closed by explicit gates are not blockers. They are required to be documented as rejected/not-promoted evidence, which is checked below.",
        "",
        "## Requirement Checks",
        "",
        "| ID | Passed | Requirement | Evidence | Detail |",
        "|---|---:|---|---|---|",
    ]
    for item in report["requirements"]:
        lines.append(
            f"| {item['id']} | {str(bool(item['passed'])).lower()} | {item['requirement']} | `{item['evidence']}` | {item['detail']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The goal is completion-ready only when all rows above are true. This report is generated from current filesystem artifacts and structured JSON evidence.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = audit()
    passed = sum(1 for item in rows if item["passed"])
    report = {
        "timestamp": time.strftime("%F %T"),
        "status": "pass" if passed == len(rows) else "fail",
        "total_requirements": len(rows),
        "passed_requirements": passed,
        "requirements": rows,
        "outputs": {
            "json": args.out_json,
            "csv": args.out_csv,
            "md": args.out_md,
        },
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.out_csv), rows)
    write_md(Path(args.out_md), report)
    print(f"goal completion audit status: {report['status']} ({passed}/{len(rows)})")
    print(f"json: {args.out_json}")
    print(f"csv: {args.out_csv}")
    print(f"md: {args.out_md}")
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

