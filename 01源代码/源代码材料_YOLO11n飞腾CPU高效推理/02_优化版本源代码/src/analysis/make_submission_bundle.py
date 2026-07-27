from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a compact final submission bundle with SHA256 manifest")
    parser.add_argument("--out-dir", default="outputs/final_submission")
    parser.add_argument("--zip", default="outputs/final_submission/phytium_vision_turbo_final_submission.zip")
    parser.add_argument("--manifest-json", default="results/json/final_submission_manifest.json")
    parser.add_argument("--manifest-csv", default="results/raw_csv/final_submission_manifest.csv")
    parser.add_argument("--manifest-md", default="docs/report/final_submission_manifest.md")
    parser.add_argument("--zip-prefix", default="phytium_vision_turbo_final_submission")
    return parser.parse_args()


DELIVERY_ENTRIES = [
    # Top-level index
    ("index", "README.md", True),
    # Plans and logs
    ("tracking", "docs/plan/P0_P8_EXECUTION_TRACKER.md", True),
    ("tracking", "docs/report/EXPERIMENT_LOG.md", True),
    # Final reports and defense materials
    ("report", "docs/report/final_evidence_package.md", True),
    ("report", "docs/report/final_competition_brief.md", True),
    ("report", "docs/report/final_defense_qna.md", True),
    ("report", "docs/report/final_ppt_outline.md", True),
    ("report", "docs/report/final_delivery_audit.md", True),
    ("report", "docs/report/goal_completion_audit.md", True),
    ("report", "docs/report/final_pptx_build_report.md", True),
    ("report", "docs/report/core_innovation_summary.md", True),
    ("report", "docs/report/final_route_profiles.md", True),
    ("report", "docs/report/public_dataset_accuracy.generated_full.md", False),
    ("report", "docs/report/public_dataset_accuracy.md", True),
    ("report", "docs/report/size_specific_ncnn_export.md", True),
    ("report", "docs/report/native_video_e2e.md", True),
    ("report", "docs/report/ncnn_runtime_options_video_tensors.md", True),
    ("report", "docs/report/fastsilu_lut_operator.md", True),
    ("report", "docs/report/ncnn_mixed_precision_search.md", True),
    ("report", "docs/report/attention_ablation_exploration.md", True),
    ("report", "docs/report/system_environment_test_report.md", True),
    # Presentation and visual evidence
    ("presentation", "docs/presentation/phytium-vision-turbo-final-defense.pptx", True),
    ("presentation", "docs/presentation/final-defense-contact-sheet.png", True),
    ("presentation", "docs/presentation/artifact-build-manifest.json", True),
    ("figure", "results/figures/final_evidence/*.png", True),
    # Demo output
    ("demo", "videos/output/native_ncnn_video_e2e_yolo11n.mp4", True),
    # Structured evidence
    ("json", "results/json/final_evidence_package.json", True),
    ("json", "results/json/final_defense_materials.json", True),
    ("json", "results/json/final_delivery_audit.json", True),
    ("json", "results/json/goal_completion_audit.json", True),
    ("json", "results/json/final_route_profiles.json", True),
    ("json", "results/json/accuracy_gate_coco_val2017_full.json", True),
    ("json", "results/json/native_video_e2e_yolo11n_100f.json", True),
    ("json", "results/json/ncnn_runtime_options_yolo11n_video_tensors.json", True),
    ("json", "results/json/size_specific_ncnn_export_summary.json", True),
    ("csv", "results/raw_csv/final_route_comparison.csv", True),
    ("csv", "results/raw_csv/final_innovation_matrix.csv", True),
    ("csv", "results/raw_csv/final_rejected_candidates.csv", True),
    ("csv", "results/raw_csv/final_defense_key_claims.csv", True),
    ("csv", "results/raw_csv/final_delivery_artifact_manifest.csv", True),
    ("csv", "results/raw_csv/goal_completion_audit.csv", True),
    ("csv", "results/raw_csv/native_video_e2e_yolo11n_100f.csv", True),
    ("csv", "results/raw_csv/val_coco2017_matrix.csv", True),
    ("csv", "results/raw_csv/video_benchmark_real_100f.csv", True),
    # Reproduction scripts and core source
    ("script", "scripts/48_run_size_specific_ncnn.sh", True),
    ("script", "scripts/60_make_final_evidence_package.sh", True),
    ("script", "scripts/61_make_final_defense_materials.sh", True),
    ("script", "scripts/62_make_final_pptx_artifact.ps1", True),
    ("script", "scripts/63_benchmark_native_video_e2e.sh", True),
    ("script", "scripts/64_audit_final_delivery.sh", True),
    ("script", "scripts/65_make_submission_bundle.sh", False),
    ("script", "scripts/66_goal_completion_audit.sh", False),
    ("source", "src/analysis/final_evidence_package.py", True),
    ("source", "src/analysis/final_defense_materials.py", True),
    ("source", "src/analysis/final_delivery_audit.py", True),
    ("source", "src/analysis/make_submission_bundle.py", False),
    ("source", "src/analysis/goal_completion_audit.py", False),
    ("source", "src/analysis/native_video_e2e_matrix.py", True),
    ("source", "src/analysis/final_route_profiles.py", True),
    ("source", "src/ncnn/ncnn_video_e2e.cpp", True),
    ("source", "src/ncnn/ncnn_tensor_e2e.cpp", True),
    ("source", "src/ncnn/CMakeLists.txt", True),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expand_entries(entries: Iterable[tuple[str, str, bool]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen = set()
    missing_required: List[str] = []
    for category, pattern, required in entries:
        matches = sorted(Path(".").glob(pattern)) if any(ch in pattern for ch in "*?[") else [Path(pattern)]
        existing = [p for p in matches if p.exists() and p.is_file()]
        if required and not existing:
            missing_required.append(pattern)
        for path in existing:
            rel = path.as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            rows.append(
                {
                    "category": category,
                    "path": rel,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "required": required,
                }
            )
    if missing_required:
        raise FileNotFoundError("missing required submission artifacts: " + ", ".join(missing_required))
    return rows


def write_manifest_json(path: Path, rows: List[Dict[str, Any]], zip_path: Path) -> Dict[str, Any]:
    total_bytes = sum(int(row["bytes"]) for row in rows)
    report = {
        "timestamp": time.strftime("%F %T"),
        "artifact_count": len(rows),
        "total_source_bytes": total_bytes,
        "zip_path": zip_path.as_posix(),
        "artifacts": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def write_manifest_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = ["category", "path", "bytes", "sha256", "required"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_manifest_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["artifacts"]
    lines = [
        "# Final Submission Manifest",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Artifact count: `{report['artifact_count']}`",
        f"- Total source bytes: `{report['total_source_bytes']}`",
        f"- ZIP path: `{report['zip_path']}`",
        "",
        "## Included Artifacts",
        "",
        "| Category | Bytes | SHA256 | Path |",
        "|---|---:|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['category']} | {row['bytes']} | `{row['sha256']}` | `{row['path']}` |")
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/65_make_submission_bundle.sh",
            "```",
            "",
            "The ZIP is a compact evidence package. It intentionally excludes large datasets, raw model weights, virtual environments, and build directories.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def create_zip(zip_path: Path, rows: List[Dict[str, Any]], extra_files: List[Path], prefix: str) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for row in rows:
            src = Path(row["path"])
            zf.write(src, f"{prefix}/{row['path']}")
        for src in extra_files:
            zf.write(src, f"{prefix}/{src.as_posix()}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(args.zip)
    manifest_json = Path(args.manifest_json)
    manifest_csv = Path(args.manifest_csv)
    manifest_md = Path(args.manifest_md)

    rows = expand_entries(DELIVERY_ENTRIES)
    report = write_manifest_json(manifest_json, rows, zip_path)
    write_manifest_csv(manifest_csv, rows)
    write_manifest_md(manifest_md, report)

    extra_files = [manifest_json, manifest_csv, manifest_md]
    create_zip(zip_path, rows, extra_files, args.zip_prefix)
    zip_sha = sha256_file(zip_path)
    sha_path = zip_path.with_suffix(zip_path.suffix + ".sha256")
    sha_path.write_text(f"{zip_sha}  {zip_path.name}\n", encoding="utf-8")

    print(f"submission zip: {zip_path}")
    print(f"submission zip sha256: {zip_sha}")
    print(f"manifest json: {manifest_json}")
    print(f"manifest csv: {manifest_csv}")
    print(f"manifest md: {manifest_md}")
    print(f"artifact count: {len(rows)}")


if __name__ == "__main__":
    main()

