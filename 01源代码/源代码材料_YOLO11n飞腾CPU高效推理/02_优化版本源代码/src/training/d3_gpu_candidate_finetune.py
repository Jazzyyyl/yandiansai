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
    parser = argparse.ArgumentParser(description="Supervised fine-tune D3 candidate checkpoints on GPU")
    parser.add_argument("--mode", choices=["per_level", "dfl"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_10k.yaml")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--profile", default="pl_c")
    parser.add_argument("--regmax", type=int, default=12)
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument(
        "--perlevel-rp-ranges",
        default="",
        help="Optional decoded DFL range per detection level for mode=per_level, e.g. 0,15,15.",
    )
    parser.add_argument("--dfl-centers", default="")
    parser.add_argument("--project", default="outputs/d3_candidate_finetune")
    parser.add_argument("--name", required=True)
    parser.add_argument("--box", type=float, default=7.5)
    parser.add_argument("--cls", type=float, default=0.5)
    parser.add_argument("--dfl", type=float, default=1.5)
    parser.add_argument("--lr0", type=float, default=0.0, help="Optional initial LR override for low-disturb calibration fine-tune.")
    parser.add_argument("--lrf", type=float, default=0.0, help="Optional final LR fraction override.")
    parser.add_argument("--optimizer", default="", help="Optional Ultralytics optimizer override, e.g. AdamW or SGD.")
    parser.add_argument("--freeze", type=int, default=-1, help="Optional number of early layers to freeze; -1 keeps Ultralytics default.")
    parser.add_argument("--warmup-epochs", type=float, default=-1.0, help="Optional warmup epochs override.")
    parser.add_argument("--close-mosaic", type=int, default=-1, help="Optional close_mosaic override; -1 keeps Ultralytics default.")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_gpu_candidate_finetune.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def configure_runtime(args: argparse.Namespace) -> Dict[str, Any]:
    if args.mode == "per_level":
        from src.analysis.d3_per_level_regmax_probe import (
            install_per_level_detect_patch,
            install_per_level_loss_patch,
            parse_perlevel_rp_ranges,
            parse_regmaxes,
            set_per_level_env,
        )

        regs = parse_regmaxes(args.profile)
        rp_ranges = parse_perlevel_rp_ranges(args.perlevel_rp_ranges, regs, args.rp_range)
        set_per_level_env(regs, args.rp_range, rp_ranges)
        install_per_level_detect_patch(regs)
        install_per_level_loss_patch(regs, args.rp_range, rp_ranges)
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


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "name",
        "mode",
        "checkpoint",
        "data",
        "imgsz",
        "epochs",
        "batch",
        "device",
        "profile",
        "rp_range",
        "perlevel_rp_ranges",
        "lr0",
        "lrf",
        "optimizer",
        "freeze",
        "warmup_epochs",
        "close_mosaic",
        "status",
        "seconds",
        "best_pt",
        "last_pt",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_json(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def write_md(path: Path, report: Dict[str, Any]) -> None:
    row = report["row"]
    lines = [
        "# D3 GPU Candidate Supervised Fine-Tune",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Name: `{row['name']}`",
        f"- Mode: `{row['mode']}`",
        f"- Checkpoint: `{row['checkpoint']}`",
        f"- Data: `{row['data']}`",
        f"- Epochs: `{row['epochs']}`",
        f"- ImgSz: `{row['imgsz']}`",
        f"- Batch: `{row['batch']}`",
        f"- Profile: `{row.get('profile', '')}`",
        f"- RP ranges: `{report.get('runtime', {}).get('perlevel_rp_ranges', row.get('perlevel_rp_ranges', row.get('rp_range', '')))}`",
        f"- Status: `{row['status']}`",
        "",
        "## Artifacts",
        "",
        f"- Best checkpoint: `{row.get('best_pt', '')}`",
        f"- Last checkpoint: `{row.get('last_pt', '')}`",
    ]
    if row.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{row['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_json = Path(args.json or f"results/json/d3_gpu_candidate_finetune_{args.name}.json")
    out_md = Path(args.md or f"docs/report/d3_gpu_candidate_finetune_{args.name}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "name": args.name,
        "mode": args.mode,
        "checkpoint": args.checkpoint,
        "data": args.data,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "profile": args.profile,
        "rp_range": args.rp_range,
        "perlevel_rp_ranges": args.perlevel_rp_ranges,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "optimizer": args.optimizer,
        "freeze": args.freeze,
        "warmup_epochs": args.warmup_epochs,
        "close_mosaic": args.close_mosaic,
        "status": "pending",
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "args": vars(args), "row": row}
    started = time.perf_counter()
    try:
        runtime = configure_runtime(args)
        report["runtime"] = runtime
        from ultralytics import YOLO

        trainer = YOLO(args.checkpoint)
        train_kwargs = {
            "data": args.data,
            "imgsz": args.imgsz,
            "epochs": args.epochs,
            "batch": args.batch,
            "workers": args.workers,
            "device": args.device,
            "project": args.project,
            "name": args.name,
            "exist_ok": True,
            "pretrained": False,
            "val": False,
            "plots": False,
            "save": True,
            "seed": 20260610,
            "deterministic": True,
            "amp": True,
            "patience": 0,
            "box": args.box,
            "cls": args.cls,
            "dfl": args.dfl,
            "verbose": False,
        }
        if args.lr0 > 0:
            train_kwargs["lr0"] = args.lr0
        if args.lrf > 0:
            train_kwargs["lrf"] = args.lrf
        if args.optimizer.strip():
            train_kwargs["optimizer"] = args.optimizer.strip()
        if args.freeze >= 0:
            train_kwargs["freeze"] = args.freeze
        if args.warmup_epochs >= 0:
            train_kwargs["warmup_epochs"] = args.warmup_epochs
        if args.close_mosaic >= 0:
            train_kwargs["close_mosaic"] = args.close_mosaic
        trainer.train(
            **train_kwargs,
        )
        run_dir = Path(args.project) / args.name
        row.update(
            {
                "status": "passed",
                "seconds": time.perf_counter() - started,
                "best_pt": str(run_dir / "weights" / "best.pt"),
                "last_pt": str(run_dir / "weights" / "last.pt"),
            }
        )
    except Exception as exc:
        row.update({"status": "failed", "error": repr(exc), "seconds": time.perf_counter() - started})

    write_json(out_json, report)
    append_csv(Path(args.csv), row)
    write_md(out_md, report)
    print(json.dumps({"status": row["status"], "json": str(out_json), "md": str(out_md), "best_pt": row.get("best_pt")}, ensure_ascii=False, indent=2))
    if row["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

