from __future__ import annotations

import argparse
import csv
import json
import time
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.d3_per_level_regmax_probe import (
    install_per_level_detect_patch,
    load_per_level_weights,
    parse_regmaxes,
    profile_name,
    set_per_level_env,
    torch_device_name,
)
from src.common.d3_dfl_distill_utils import (
    StatAccumulator,
    forward_raw,
    gather_topk_alignment,
    image_batch,
    load_yolo_model,
    prediction_to_bcn,
    raw_level_expected_distance,
    resolve_split,
    save_json,
    select_images,
)
from src.training.d3_regmax_train import ensure_weights, make_variant_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label-free teacher/student audit for per-level RegMax prototypes")
    parser.add_argument("--profile", default="pl_c")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument("--student", default="", help="Optional per-level student checkpoint. Empty means warm-start probe.")
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_10k.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-images", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--topk", type=int, default=200)
    parser.add_argument("--device", default="0")
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_per_level_regmax_audit.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def chunks(items: Sequence[Path], size: int):
    for start in range(0, len(items), int(size)):
        yield list(items[start : start + int(size)])


def decoded_box_error(teacher_pred: Any, student_pred: Any):
    teacher = prediction_to_bcn(teacher_pred)
    student = prediction_to_bcn(student_pred)
    if teacher is None or student is None:
        return None
    n = min(teacher.shape[2], student.shape[2])
    return (student[:, :4, :n] - teacher[:, :4, :n]).abs()


def write_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "profile",
        "regmaxes",
        "images",
        "imgsz",
        "rp_range",
        "status",
        "dist_mae_mean",
        "decoded_box_l1_mean",
        "topk_box_l1_mean",
        "topk_box_iou_mean",
        "topk_score_l1_mean",
        "topk_class_agreement_mean",
        "elapsed_sec",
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
    summary = report["summary"]
    lines = [
        "# D3 Per-Level RegMax Teacher/Student Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Profile: `{row['profile']}`",
        f"- RegMaxes P3/P4/P5: `{row['regmaxes']}`",
        f"- Images: `{row['images']}`",
        f"- ImgSz: `{row['imgsz']}`",
        f"- RP range: `{row['rp_range']}`",
        f"- Status: `{row['status']}`",
        "",
        "## Aggregate Drift",
        "",
        "| Metric | Mean | P50 | P95 | Max |",
        "|---|---:|---:|---:|---:|",
        "| Raw DFL expected distance L1 | {dist_mae_mean:.6f} | {dist_mae_p50:.6f} | {dist_mae_p95:.6f} | {dist_mae_max:.6f} |".format(**summary),
        "| Decoded box L1 | {decoded_box_l1_mean:.6f} | {decoded_box_l1_p50:.6f} | {decoded_box_l1_p95:.6f} | {decoded_box_l1_max:.6f} |".format(**summary),
        "| Teacher top-k box L1 | {topk_box_l1_mean:.6f} | {topk_box_l1_p50:.6f} | {topk_box_l1_p95:.6f} | {topk_box_l1_max:.6f} |".format(**summary),
        "",
        "## Top-k Agreement",
        "",
        f"- Top-k box IoU mean: `{summary.get('topk_box_iou_mean', 0.0):.6f}`",
        f"- Top-k score L1 mean: `{summary.get('topk_score_l1_mean', 0.0):.6f}`",
        f"- Top-k class agreement mean: `{summary.get('topk_class_agreement_mean', 0.0):.6f}`",
        "",
        "## Per-Level Raw DFL Drift",
        "",
        "| Level | RegMax | Mean | P50 | P95 | Max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in report.get("per_level", []):
        lines.append(
            f"| {item['level']} | {item['regmax']} | {item['dist_mae_mean']:.6f} | "
            f"{item['dist_mae_p50']:.6f} | {item['dist_mae_p95']:.6f} | {item['dist_mae_max']:.6f} |"
        )
    if row.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{row['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    regs = parse_regmaxes(args.profile)
    name = profile_name(args.profile, regs)
    out_json = Path(args.json or f"results/json/d3_per_level_regmax_audit_{name}_img{args.imgsz}_n{args.max_images}.json")
    out_md = Path(args.md or f"docs/report/d3_per_level_regmax_audit_{name}_img{args.imgsz}_n{args.max_images}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "profile": name,
        "regmaxes": "/".join(str(x) for x in regs),
        "images": 0,
        "imgsz": args.imgsz,
        "rp_range": args.rp_range,
        "status": "pending",
        "elapsed_sec": 0.0,
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "args": vars(args), "row": row, "summary": {}, "per_level": []}
    try:
        import torch
        from ultralytics import YOLO

        paths = select_images(resolve_split(Path(args.data), args.split), args.max_images)
        if not paths:
            raise FileNotFoundError(f"no images found for {args.data}:{args.split}")
        row["images"] = len(paths)

        set_per_level_env(regs, args.rp_range)
        install_per_level_detect_patch(regs)
        weights = ensure_weights(Path(args.teacher))
        teacher = load_yolo_model(weights, args.device)

        if args.student:
            student = YOLO(str(args.student))
            report["transfer"] = {"source": args.student, "mode": "checkpoint"}
        else:
            yaml_path = make_variant_yaml(max(regs), Path(args.arch_dir))
            student = YOLO(str(yaml_path))
            transfer = load_per_level_weights(student, weights, regs, args.rp_range)
            report["transfer"] = transfer
        device = torch_device_name(args.device)
        student.model.to(device)
        student.model.eval()

        dist_acc = StatAccumulator()
        decoded_acc = StatAccumulator()
        topk_box_l1 = StatAccumulator()
        topk_box_iou = StatAccumulator()
        topk_score_l1 = StatAccumulator()
        topk_class_agreement = StatAccumulator()
        per_level_acc = [StatAccumulator() for _ in regs]

        with torch.no_grad():
            for batch_paths in chunks(paths, args.batch):
                images, _ = image_batch(batch_paths, args.imgsz, args.device)
                teacher_pred, teacher_levels = forward_raw(teacher, images)
                student_pred, student_levels = forward_raw(student, images)
                for idx, (teacher_level, student_level) in enumerate(zip(teacher_levels, student_levels)):
                    if teacher_level.shape[0] != student_level.shape[0] or teacher_level.shape[2:] != student_level.shape[2:]:
                        continue
                    teacher_dist = raw_level_expected_distance(teacher_level, 16, 0.0)
                    student_dist = raw_level_expected_distance(student_level, regs[idx], args.rp_range)
                    err = (student_dist - teacher_dist).abs()
                    dist_acc.add_tensor(err)
                    per_level_acc[idx].add_tensor(err)
                decoded_acc.add_tensor(decoded_box_error(teacher_pred, student_pred))
                aligned = gather_topk_alignment(teacher_pred, student_pred, args.topk)
                if aligned:
                    topk_box_l1.add_tensor(aligned.get("box_l1"))
                    topk_box_iou.add_tensor(aligned.get("box_iou"))
                    topk_score_l1.add_tensor(aligned.get("score_l1"))
                    topk_class_agreement.add_tensor(aligned.get("class_agreement"))

        summary: Dict[str, Any] = {}
        summary.update(dist_acc.summary("dist_mae"))
        summary.update(decoded_acc.summary("decoded_box_l1"))
        summary.update(topk_box_l1.summary("topk_box_l1"))
        summary.update(topk_box_iou.summary("topk_box_iou"))
        summary.update(topk_score_l1.summary("topk_score_l1"))
        summary.update(topk_class_agreement.summary("topk_class_agreement"))
        report["summary"] = summary
        per_level = []
        for idx, acc in enumerate(per_level_acc):
            item = {"level": f"P{idx + 3}", "regmax": regs[idx]}
            item.update(acc.summary("dist_mae"))
            per_level.append(item)
        report["per_level"] = per_level
        row.update({k: summary.get(k, 0.0) for k in [
            "dist_mae_mean",
            "decoded_box_l1_mean",
            "topk_box_l1_mean",
            "topk_box_iou_mean",
            "topk_score_l1_mean",
            "topk_class_agreement_mean",
        ]})
        row["status"] = "passed"
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = repr(exc)
        report["summary"] = {
            "dist_mae_mean": 0.0,
            "dist_mae_p50": 0.0,
            "dist_mae_p95": 0.0,
            "dist_mae_max": 0.0,
            "decoded_box_l1_mean": 0.0,
            "decoded_box_l1_p50": 0.0,
            "decoded_box_l1_p95": 0.0,
            "decoded_box_l1_max": 0.0,
            "topk_box_l1_mean": 0.0,
            "topk_box_l1_p50": 0.0,
            "topk_box_l1_p95": 0.0,
            "topk_box_l1_max": 0.0,
            "topk_box_iou_mean": 0.0,
            "topk_score_l1_mean": 0.0,
            "topk_class_agreement_mean": 0.0,
        }
    row["elapsed_sec"] = time.perf_counter() - started
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), row)
    write_md(out_md, report)
    print(json.dumps({"status": row["status"], "json": str(out_json), "md": str(out_md)}, ensure_ascii=False, indent=2))
    if row["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

