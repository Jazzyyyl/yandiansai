from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU PyTorch COCO validation for D3 structural candidates")
    parser.add_argument("--mode", choices=["per_level", "dfl"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--profile", default="pl_c", help="Per-level profile for mode=per_level")
    parser.add_argument("--regmax", type=int, default=12, help="Global RegMax for mode=dfl")
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument(
        "--perlevel-rp-ranges",
        default="",
        help="Optional decoded DFL range per detection level for mode=per_level, e.g. 0,15,15.",
    )
    parser.add_argument("--dfl-centers", default="")
    parser.add_argument("--name", default="")
    parser.add_argument("--project", default="results/val_runs/d3_gpu_candidates")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_gpu_candidate_val.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def configure_runtime(args: argparse.Namespace) -> Dict[str, Any]:
    if args.mode == "per_level":
        from src.analysis.d3_per_level_regmax_probe import (
            install_per_level_detect_patch,
            parse_perlevel_rp_ranges,
            parse_regmaxes,
            set_per_level_env,
        )

        regs = parse_regmaxes(args.profile)
        rp_ranges = parse_perlevel_rp_ranges(args.perlevel_rp_ranges, regs, args.rp_range)
        set_per_level_env(regs, args.rp_range, rp_ranges)
        install_per_level_detect_patch(regs)
        return {
            "regmaxes": "/".join(str(x) for x in regs),
            "perlevel_rp_ranges": ",".join(f"{x:g}" for x in rp_ranges),
        }

    os.environ["YOLO_DFL_REG_MAX"] = str(args.regmax)
    if args.dfl_centers.strip():
        centers = [x for x in args.dfl_centers.replace(",", " ").split() if x.strip()]
        if len(centers) != int(args.regmax):
            raise ValueError(f"--dfl-centers length {len(centers)} != regmax {args.regmax}")
        os.environ["YOLO_DFL_CENTERS"] = " ".join(centers)
    else:
        os.environ.pop("YOLO_DFL_CENTERS", None)
    if args.rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(args.rp_range)
    else:
        os.environ.pop("YOLO_DFL_RP_RANGE", None)

    from src.training.d3_regmax_train import ensure_regmax_patch, ensure_rpdfl_patch

    ensure_regmax_patch()
    if args.rp_range > 0 or args.dfl_centers.strip():
        ensure_rpdfl_patch()
    return {"regmax": args.regmax, "dfl_centers": args.dfl_centers}


def metric_value(obj: Any, *names: str, default: float = 0.0) -> float:
    cur = obj
    try:
        for name in names:
            cur = getattr(cur, name)
        return float(cur)
    except Exception:
        return default


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "name",
        "mode",
        "checkpoint",
        "data",
        "imgsz",
        "batch",
        "device",
        "profile",
        "rp_range",
        "perlevel_rp_ranges",
        "map50",
        "map50_95",
        "precision",
        "recall",
        "fitness",
        "elapsed_sec",
        "status",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    row = report["row"]
    lines = [
        "# D3 GPU Candidate COCO Validation",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Name: `{row['name']}`",
        f"- Mode: `{row['mode']}`",
        f"- Checkpoint: `{row['checkpoint']}`",
        f"- Data: `{row['data']}`",
        f"- ImgSz: `{row['imgsz']}`",
        f"- Batch: `{row['batch']}`",
        f"- Device: `{row['device']}`",
        f"- Profile: `{row.get('profile', '')}`",
        f"- RP ranges: `{report.get('runtime', {}).get('perlevel_rp_ranges', row.get('perlevel_rp_ranges', row.get('rp_range', '')))}`",
        f"- Status: `{row['status']}`",
        "",
        "## Metrics",
        "",
        f"- mAP50: `{row.get('map50', 0.0):.6f}`",
        f"- mAP50-95: `{row.get('map50_95', 0.0):.6f}`",
        f"- Precision: `{row.get('precision', 0.0):.6f}`",
        f"- Recall: `{row.get('recall', 0.0):.6f}`",
        f"- Fitness: `{row.get('fitness', 0.0):.6f}`",
    ]
    if row.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{row['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    name = args.name or f"{Path(args.checkpoint).stem}_{args.mode}_val"
    out_json = Path(args.json or f"results/json/d3_gpu_candidate_val_{name}.json")
    out_md = Path(args.md or f"docs/report/d3_gpu_candidate_val_{name}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "name": name,
        "mode": args.mode,
        "checkpoint": args.checkpoint,
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "profile": args.profile,
        "rp_range": args.rp_range,
        "perlevel_rp_ranges": args.perlevel_rp_ranges,
        "status": "pending",
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "args": vars(args), "row": row}
    started = time.perf_counter()
    try:
        runtime = configure_runtime(args)
        report["runtime"] = runtime
        from ultralytics import YOLO

        model = YOLO(args.checkpoint)
        metrics = model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=args.project,
            name=name,
            exist_ok=True,
            plots=False,
            save_json=False,
            verbose=False,
        )
        row.update(
            {
                "map50": metric_value(metrics, "box", "map50"),
                "map50_95": metric_value(metrics, "box", "map"),
                "precision": metric_value(metrics, "box", "mp"),
                "recall": metric_value(metrics, "box", "mr"),
                "fitness": metric_value(metrics, "fitness"),
                "elapsed_sec": time.perf_counter() - started,
                "status": "passed",
            }
        )
    except Exception as exc:
        row.update({"status": "failed", "error": repr(exc), "elapsed_sec": time.perf_counter() - started})
    write_json(out_json, report)
    append_csv(Path(args.csv), row)
    write_md(out_md, report)
    print(json.dumps({"status": row["status"], "json": str(out_json), "md": str(out_md), "map50": row.get("map50"), "map50_95": row.get("map50_95")}, ensure_ascii=False, indent=2))
    if row["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

