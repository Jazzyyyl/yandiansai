from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize size-specific NCNN export accuracy and native E2E speed")
    parser.add_argument("--sizes", default="576,512")
    parser.add_argument("--baseline-val-json", default="results/json/val_coco_val2017_500_yolo11n_ncnn_fp32.json")
    parser.add_argument("--baseline-e2e-json", default="results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json")
    parser.add_argument("--val-json-template", default="results/json/val_coco_val2017_500_yolo11n_ncnn_img{size}_specific.json")
    parser.add_argument("--e2e-json-template", default="results/json/size_specific_yolo11n_ncnn_img{size}_native_e2e_100f.json")
    parser.add_argument("--json", default="results/json/size_specific_ncnn_export_summary.json")
    parser.add_argument("--md", default="docs/report/size_specific_ncnn_export.md")
    parser.add_argument("--map50-loss-gate", type=float, default=0.015)
    parser.add_argument("--map5095-loss-gate", type=float, default=0.020)
    parser.add_argument("--speedup-gate", type=float, default=1.12)
    return parser.parse_args()


def parse_sizes(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: Any, fallback: float = 0.0) -> float:
    try:
        if value == "" or value is None:
            return fallback
        return float(value)
    except Exception:
        return fallback


def best_total_ms(data: Dict[str, Any]) -> float:
    if not data:
        return 0.0
    best = data.get("best", data)
    return fnum(best.get("total_mean_ms") or best.get("timing", {}).get("total", {}).get("mean_ms"))


def best_fps(data: Dict[str, Any]) -> float:
    if not data:
        return 0.0
    best = data.get("best", data)
    return fnum(best.get("fps_mean"))


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    baseline_val = read_json(Path(args.baseline_val_json))
    baseline_e2e = read_json(Path(args.baseline_e2e_json))
    base_map50 = fnum(baseline_val.get("map50"))
    base_map5095 = fnum(baseline_val.get("map5095"))
    base_total = best_total_ms(baseline_e2e)
    rows: List[Dict[str, Any]] = []
    for size in parse_sizes(args.sizes):
        val_path = Path(args.val_json_template.format(size=size))
        e2e_path = Path(args.e2e_json_template.format(size=size))
        val = read_json(val_path)
        e2e = read_json(e2e_path)
        total = best_total_ms(e2e)
        map50 = fnum(val.get("map50"))
        map5095 = fnum(val.get("map5095"))
        map50_loss = base_map50 - map50 if val else 0.0
        map5095_loss = base_map5095 - map5095 if val else 0.0
        speedup = base_total / total if base_total > 0.0 and total > 0.0 else 0.0
        passed = bool(
            val
            and e2e
            and map50_loss <= args.map50_loss_gate
            and map5095_loss <= args.map5095_loss_gate
            and speedup >= args.speedup_gate
        )
        rows.append(
            {
                "size": size,
                "status": "measured" if val and e2e else "missing_or_failed",
                "val_json": str(val_path),
                "e2e_json": str(e2e_path),
                "map50": map50,
                "map5095": map5095,
                "map50_loss": map50_loss,
                "map5095_loss": map5095_loss,
                "total_ms": total,
                "fps": best_fps(e2e),
                "speedup_vs_640_native": speedup,
                "mean_candidates": fnum(e2e.get("best", {}).get("mean_candidates")),
                "mean_kept": fnum(e2e.get("best", {}).get("mean_kept")),
                "gate": "pass" if passed else "fail",
            }
        )
    viable = [r for r in rows if r["gate"] == "pass"]
    return {
        "timestamp": time.strftime("%F %T"),
        "baseline_val_json": args.baseline_val_json,
        "baseline_e2e_json": args.baseline_e2e_json,
        "baseline": {
            "size": 640,
            "map50": base_map50,
            "map5095": base_map5095,
            "total_ms": base_total,
            "fps": best_fps(baseline_e2e),
        },
        "gates": {
            "map50_loss_gate": args.map50_loss_gate,
            "map5095_loss_gate": args.map5095_loss_gate,
            "speedup_gate": args.speedup_gate,
        },
        "rows": rows,
        "decision": "candidate_size_specific_route" if viable else "reject_size_specific_ncnn_route",
        "decision_reason": (
            "At least one size-specific NCNN export passed accuracy and native E2E speed gates."
            if viable
            else "No size-specific export passed both accuracy preservation and >=12% native E2E speedup gates."
        ),
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    base = report["baseline"]
    lines = [
        "# Size-Specific NCNN Export Exploration",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Baseline",
        "",
        f"- 640 NCNN subset mAP50: `{base['map50']:.6f}`",
        f"- 640 NCNN subset mAP50-95: `{base['map5095']:.6f}`",
        f"- 640 native tensor E2E: `{base['total_ms']:.3f}` ms/frame, `{base['fps']:.2f}` FPS",
        "",
        "## Gates",
        "",
        f"- mAP50 loss <= `{report['gates']['map50_loss_gate']:.4f}`",
        f"- mAP50-95 loss <= `{report['gates']['map5095_loss_gate']:.4f}`",
        f"- native E2E speedup >= `{report['gates']['speedup_gate']:.2f}x`",
        "",
        "## Results",
        "",
        "| Size | Status | mAP50 | mAP50-95 | Loss mAP50 | Loss mAP50-95 | Total ms | FPS | Speedup | Candidates | Kept | Gate |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['size']} | {row['status']} | {row['map50']:.6f} | {row['map5095']:.6f} | "
            f"{row['map50_loss']:.6f} | {row['map5095_loss']:.6f} | "
            f"{row['total_ms']:.3f} | {row['fps']:.2f} | {row['speedup_vs_640_native']:.3f}x | "
            f"{row['mean_candidates']:.2f} | {row['mean_kept']:.2f} | {row['gate']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{report['decision']}`.",
            f"- Reason: {report['decision_reason']}",
            "- This is a size-specific export test. It does not reuse the failed fixed-640 model at non-640 input sizes.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), report)
    print(f"size-specific json: {args.json}")
    print(f"size-specific md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

