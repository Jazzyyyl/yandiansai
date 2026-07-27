from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MOJIBAKE_MARKERS = [
    "\u95ba?",
    "\u95b5?",
    "\u9420?",
    "\u7f01?",
    "\u95bf?",
    "锛",
    "銆",
    "鐨",
    "宲",
    "€",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit final contest delivery artifacts")
    parser.add_argument("--evidence-json", default="results/json/final_evidence_package.json")
    parser.add_argument("--defense-json", default="results/json/final_defense_materials.json")
    parser.add_argument("--brief-md", default="docs/report/final_competition_brief.md")
    parser.add_argument("--qna-md", default="docs/report/final_defense_qna.md")
    parser.add_argument("--slides-md", default="docs/report/final_ppt_outline.md")
    parser.add_argument("--pptx", default="docs/presentation/phytium-vision-turbo-final-defense.pptx")
    parser.add_argument("--contact-sheet", default="docs/presentation/final-defense-contact-sheet.png")
    parser.add_argument("--layout-qa", default="outputs/manual-final-defense/presentations/phytium-final-defense/qa/layout-quality.txt")
    parser.add_argument("--native-video-json", default="results/json/native_video_e2e_yolo11n_100f.json")
    parser.add_argument("--native-video", default="videos/output/native_ncnn_video_e2e_yolo11n.mp4")
    parser.add_argument("--winograd-n88-json", default="results/json/winograd_n88_delivery_candidate.json")
    parser.add_argument("--winograd-n88-md", default="docs/report/winograd_n88_delivery_candidate.md")
    parser.add_argument("--perlevel-yuv-json", default="results/json/perlevel_yuv_direct_video_gate_100f.json")
    parser.add_argument("--perlevel-yuv-md", default="docs/report/perlevel_yuv_direct_video_gate_100f.md")
    parser.add_argument("--perlevel-yuv-output-json", default="results/json/perlevel_yuv_direct_video_output_100f.json")
    parser.add_argument("--perlevel-yuv-output-md", default="docs/report/perlevel_yuv_direct_video_output_100f.md")
    parser.add_argument("--out-json", default="results/json/final_delivery_audit.json")
    parser.add_argument("--out-csv", default="results/raw_csv/final_delivery_artifact_manifest.csv")
    parser.add_argument("--out-md", default="docs/report/final_delivery_audit.md")
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: Any, fallback: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return fallback
        return float(value)
    except Exception:
        return fallback


def safe_read_text(path: Path) -> Tuple[str, str]:
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "gb18030"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-replace"


def check_file(path: Path, label: str, min_bytes: int = 1) -> Dict[str, Any]:
    exists = path.exists()
    size = path.stat().st_size if exists else 0
    passed = exists and size >= min_bytes
    return {
        "id": label,
        "path": path.as_posix(),
        "exists": exists,
        "bytes": size,
        "passed": passed,
        "message": "ok" if passed else f"missing or smaller than {min_bytes} bytes",
    }


def check_evidence(path: Path) -> Dict[str, Any]:
    row = check_file(path, "evidence_json", 100)
    if not row["passed"]:
        return row
    data = read_json(path)
    route_profiles = {r.get("profile") for r in data.get("routes", [])}
    innovation_ids = {r.get("id") for r in data.get("innovations", [])}
    rejected_ids = {r.get("id") for r in data.get("rejected", [])}
    required_routes = {"accuracy_profile", "speed_profile"}
    required_innovations = {"A", "A-real", "A2", "G", "H", "I", "I-output"}
    required_rejected = {"B2", "B3", "F", "F3", "C", "A3"}
    missing = {
        "routes": sorted(required_routes - route_profiles),
        "innovations": sorted(required_innovations - innovation_ids),
        "rejected": sorted(required_rejected - rejected_ids),
    }
    passed = not any(missing.values())
    row.update(
        {
            "passed": passed,
            "details": {
                "routes": sorted(route_profiles),
                "innovations": sorted(innovation_ids),
                "rejected": sorted(rejected_ids),
                "missing": missing,
            },
            "message": "required evidence sections present" if passed else f"missing sections: {missing}",
        }
    )
    return row


def check_defense(path: Path) -> Dict[str, Any]:
    row = check_file(path, "defense_json", 100)
    if not row["passed"]:
        return row
    data = read_json(path)
    claims = data.get("claims", [])
    claim_ids = {c.get("claim_id") for c in claims}
    passed = len(claims) == 12 and {"C6", "C7", "C8", "C12"}.issubset(claim_ids)
    row.update(
        {
            "passed": passed,
            "details": {"claim_count": len(claims), "claim_ids": sorted(claim_ids)},
            "message": "12 claims present" if passed else "expected 12 claims including C6/C7/C8/C12",
        }
    )
    return row


def check_utf8_markers(path: Path, label: str) -> Dict[str, Any]:
    row = check_file(path, label, 50)
    if not row["passed"]:
        return row
    text, encoding = safe_read_text(path)
    marker_count = sum(text.count(marker) for marker in MOJIBAKE_MARKERS)
    passed = marker_count == 0
    row.update(
        {
            "passed": passed,
            "details": {"encoding": encoding, "mojibake_marker_count": marker_count, "chars": len(text)},
            "message": "utf text has no mojibake markers" if passed else f"found {marker_count} mojibake markers",
        }
    )
    return row


def check_pptx(path: Path) -> Dict[str, Any]:
    row = check_file(path, "pptx", 10_000)
    if not row["passed"]:
        return row
    try:
        with zipfile.ZipFile(path) as zf:
            slides = [n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")]
    except Exception as exc:
        row.update({"passed": False, "message": f"not a valid pptx zip: {exc}"})
        return row
    passed = len(slides) == 10
    row.update(
        {
            "passed": passed,
            "details": {"slide_xml_count": len(slides)},
            "message": "pptx has 10 slide XML files" if passed else f"expected 10 slides, got {len(slides)}",
        }
    )
    return row


def check_layout_qa(path: Path) -> Dict[str, Any]:
    row = check_file(path, "layout_qa", 10)
    if not row["passed"]:
        return row
    text, encoding = safe_read_text(path)
    passed = "0 error(s), 0 warning(s)" in text
    row.update(
        {
            "passed": passed,
            "details": {"encoding": encoding, "text": text.strip()},
            "message": "layout QA is clean" if passed else "layout QA is not clean",
        }
    )
    return row


def ffprobe_video(path: Path) -> Optional[Dict[str, Any]]:
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,duration,avg_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        streams = json.loads(raw).get("streams", [])
        return streams[0] if streams else None
    except Exception:
        return None


def check_native_video(video_path: Path, json_path: Path) -> Dict[str, Any]:
    row = check_file(video_path, "native_video", 100_000)
    if not row["passed"]:
        return row
    meta = ffprobe_video(video_path)
    data = read_json(json_path) if json_path.exists() else {}
    best = data.get("best", {}) if isinstance(data.get("best"), dict) else {}
    expected_frames = int(float(best.get("frames", 0) or 0))
    probed_frames = int(float((meta or {}).get("nb_frames", 0) or 0))
    passed = True
    messages = []
    if meta is None:
        messages.append("ffprobe unavailable; checked file size only")
    else:
        if probed_frames != 100:
            passed = False
            messages.append(f"expected 100 frames, got {probed_frames}")
        if int((meta or {}).get("width", 0) or 0) <= 0 or int((meta or {}).get("height", 0) or 0) <= 0:
            passed = False
            messages.append("invalid video dimensions")
    if expected_frames and expected_frames != 100:
        passed = False
        messages.append(f"native video json best.frames expected 100, got {expected_frames}")
    row.update(
        {
            "passed": passed,
            "details": {"ffprobe": meta, "json_best": best},
            "message": "; ".join(messages) if messages else "native video has expected 100-frame evidence",
        }
    )
    return row


def check_winograd_n88(json_path: Path, md_path: Path) -> Dict[str, Any]:
    row = check_file(json_path, "winograd_n88_json", 100)
    md_row = check_file(md_path, "winograd_n88_md", 100)
    if not row["passed"]:
        return row
    data = read_json(json_path)
    passed = (
        data.get("decision") in {"mainline_source_candidate_relaxed_gate", "mainline_source_candidate_strict_gate"}
        and bool(data.get("exact_output"))
        and bool(data.get("relaxed_pass"))
        and fnum(data.get("tensor_speedup")) >= fnum(data.get("relaxed_gate"), 1.015)
        and md_row["passed"]
    )
    row.update(
        {
            "passed": passed,
            "details": {
                "decision": data.get("decision"),
                "tensor_speedup": data.get("tensor_speedup"),
                "video_total_speedup": data.get("video_total_speedup"),
                "exact_output": data.get("exact_output"),
                "relaxed_pass": data.get("relaxed_pass"),
                "md_exists": md_row["exists"],
                "md_bytes": md_row["bytes"],
            },
            "message": (
                "Winograd-N88 relaxed-gate evidence is present"
                if passed
                else "Winograd-N88 evidence missing or below relaxed gate"
            ),
        }
    )
    return row


def check_perlevel_yuv(json_path: Path, md_path: Path) -> Dict[str, Any]:
    row = check_file(json_path, "perlevel_yuv_json", 100)
    md_row = check_file(md_path, "perlevel_yuv_md", 100)
    if not row["passed"]:
        return row
    data = read_json(json_path)
    rows = data.get("rows", [])
    baseline = next((r for r in rows if str(r.get("name", "")).startswith("baseline")), rows[0] if rows else {})
    candidate = next((r for r in rows if "candidate" in str(r.get("name", ""))), rows[-1] if rows else {})
    baseline_ms = fnum(baseline.get("total_ms"))
    candidate_ms = fnum(candidate.get("total_ms"))
    speedup = fnum(candidate.get("speedup_vs_baseline"))
    if speedup <= 0.0 and baseline_ms > 0.0 and candidate_ms > 0.0:
        speedup = baseline_ms / candidate_ms
    passed = (
        data.get("decision") == "promote_combo_candidate"
        and speedup >= 1.02
        and candidate_ms > 0.0
        and baseline_ms > candidate_ms
        and md_row["passed"]
    )
    row.update(
        {
            "passed": passed,
            "details": {
                "decision": data.get("decision"),
                "baseline_ms": baseline_ms,
                "candidate_ms": candidate_ms,
                "speedup": speedup,
                "frames": candidate.get("frames"),
                "md_exists": md_row["exists"],
                "md_bytes": md_row["bytes"],
            },
            "message": (
                "Per-level tail + YUV direct video-chain evidence is present"
                if passed
                else "Per-level tail + YUV direct evidence missing or below gate"
            ),
        }
    )
    return row


def check_perlevel_yuv_output(json_path: Path, md_path: Path) -> Dict[str, Any]:
    row = check_perlevel_yuv(json_path, md_path)
    row["id"] = "perlevel_yuv_output_json"
    if not row.get("passed"):
        return row
    data = read_json(json_path)
    rows = data.get("rows", [])
    videos = [Path(str(r.get("output_video", ""))) for r in rows if r.get("output_video")]
    video_details = []
    passed = row["passed"] and data.get("scope") == "output-video" and bool(data.get("draw_enabled")) and len(videos) >= 2
    messages = []
    for video in videos:
        file_row = check_file(video, f"video:{video.name}", 100_000)
        meta = ffprobe_video(video) if file_row["passed"] else None
        frames = int(float((meta or {}).get("nb_frames", 0) or 0))
        dims_ok = int((meta or {}).get("width", 0) or 0) > 0 and int((meta or {}).get("height", 0) or 0) > 0
        ok = file_row["passed"] and frames == 100 and dims_ok
        if not ok:
            passed = False
            messages.append(f"{video.as_posix()} invalid output-video evidence")
        video_details.append(
            {
                "path": video.as_posix(),
                "exists": file_row["exists"],
                "bytes": file_row["bytes"],
                "ffprobe": meta,
                "passed": ok,
            }
        )
    details = dict(row.get("details", {}))
    details.update({"scope": data.get("scope"), "draw_enabled": data.get("draw_enabled"), "videos": video_details})
    row.update(
        {
            "passed": passed,
            "details": details,
            "message": (
                "Per-level YUV direct output-video gate and MP4 evidence are present"
                if passed
                else "; ".join(messages) or "Per-level YUV direct output-video gate missing required scope/draw/videos"
            ),
        }
    )
    return row


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = ["id", "path", "exists", "bytes", "passed", "message"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# Final Delivery Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Overall status: `{report['status']}`",
        f"- Passed checks: `{report['passed_checks']}/{report['total_checks']}`",
        "",
        "## Checks",
        "",
        "| ID | Passed | Artifact | Message |",
        "|---|---:|---|---|",
    ]
    for row in report["checks"]:
        lines.append(
            f"| {row['id']} | {str(bool(row['passed'])).lower()} | `{row.get('path', '')}` | {row.get('message', '')} |"
        )
    lines.extend(
        [
            "",
            "## Key Delivery Files",
            "",
            "- `docs/report/final_evidence_package.md`",
            "- `docs/report/final_competition_brief.md`",
            "- `docs/report/final_defense_qna.md`",
            "- `docs/report/final_ppt_outline.md`",
            "- `docs/presentation/phytium-vision-turbo-final-defense.pptx`",
            "- `videos/output/native_ncnn_video_e2e_yolo11n.mp4`",
            "- `docs/report/winograd_n88_delivery_candidate.md`",
            "- `docs/report/perlevel_yuv_direct_video_gate_100f.md`",
            "- `docs/report/perlevel_yuv_direct_video_output_100f.md`",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/64_audit_final_delivery.sh",
            "```",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    checks = [
        check_evidence(Path(args.evidence_json)),
        check_defense(Path(args.defense_json)),
        check_utf8_markers(Path(args.brief_md), "brief_md"),
        check_utf8_markers(Path(args.qna_md), "qna_md"),
        check_utf8_markers(Path(args.slides_md), "slides_md"),
        check_pptx(Path(args.pptx)),
        check_file(Path(args.contact_sheet), "contact_sheet", 10_000),
        check_layout_qa(Path(args.layout_qa)),
        check_native_video(Path(args.native_video), Path(args.native_video_json)),
        check_winograd_n88(Path(args.winograd_n88_json), Path(args.winograd_n88_md)),
        check_perlevel_yuv(Path(args.perlevel_yuv_json), Path(args.perlevel_yuv_md)),
        check_perlevel_yuv_output(Path(args.perlevel_yuv_output_json), Path(args.perlevel_yuv_output_md)),
    ]
    passed_checks = sum(1 for row in checks if row.get("passed"))
    report = {
        "timestamp": time.strftime("%F %T"),
        "status": "pass" if passed_checks == len(checks) else "fail",
        "total_checks": len(checks),
        "passed_checks": passed_checks,
        "checks": checks,
        "outputs": {
            "json": args.out_json,
            "csv": args.out_csv,
            "md": args.out_md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.out_csv), checks)
    write_md(Path(args.out_md), report)
    print(f"final delivery audit status: {report['status']} ({passed_checks}/{len(checks)})")
    print(f"json: {args.out_json}")
    print(f"csv: {args.out_csv}")
    print(f"md: {args.out_md}")
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

