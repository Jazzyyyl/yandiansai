from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.d3_dfl_distill_utils import (
    StatAccumulator,
    forward_raw,
    gather_topk_alignment,
    image_batch,
    load_yolo_model,
    matched_distance_errors,
    prediction_to_bcn,
    resolve_split,
    save_json,
    select_images,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit teacher/student localization errors for D3 DFL-light candidates")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument("--student", required=True)
    parser.add_argument("--teacher-regmax", type=int, default=16)
    parser.add_argument("--student-regmax", type=int, required=True)
    parser.add_argument("--teacher-rp-range", type=float, default=0.0)
    parser.add_argument("--student-rp-range", type=float, default=0.0)
    parser.add_argument("--student-dfl-centers", default="")
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--max-images", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--topk", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def set_dfl_env(regmax: int, rp_range: float, dfl_centers: str = "") -> None:
    os.environ["YOLO_DFL_REG_MAX"] = str(regmax)
    if dfl_centers.strip():
        centers = [x for x in dfl_centers.replace(",", " ").split() if x.strip()]
        if len(centers) != int(regmax):
            raise ValueError(f"--student-dfl-centers length {len(centers)} != regmax {regmax}")
        os.environ["YOLO_DFL_CENTERS"] = " ".join(centers)
    else:
        os.environ.pop("YOLO_DFL_CENTERS", None)
    if rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(rp_range)
    else:
        os.environ.pop("YOLO_DFL_RP_RANGE", None)


def chunks(items: List[Path], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def decoded_box_error(teacher_pred: Any, student_pred: Any):
    teacher = prediction_to_bcn(teacher_pred)
    student = prediction_to_bcn(student_pred)
    if teacher is None or student is None:
        return None
    n = min(teacher.shape[2], student.shape[2])
    return (student[:, :4, :n] - teacher[:, :4, :n]).abs()


def write_md(path: Path, report: Dict[str, Any]) -> None:
    summary = report["summary"]
    lines = [
        "# D3 Teacher Student Error Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Teacher: `{report['teacher']}`",
        f"- Student: `{report['student']}`",
        f"- Data: `{report['data']}`",
        f"- Split: `{report['split']}`",
        f"- Images: `{report['images']}`",
        f"- ImgSz: `{report['imgsz']}`",
        f"- Student RegMax: `{report['student_regmax']}`",
        f"- Student RP range: `{report['student_rp_range']}`",
        f"- Student DFL centers: `{report.get('student_dfl_centers', '')}`",
        "",
        "## Localization Drift",
        "",
        "| Metric | Mean | P50 | P95 | Max |",
        "|---|---:|---:|---:|---:|",
        "| Raw DFL expected distance L1 | {dist_mae_mean:.6f} | {dist_mae_p50:.6f} | {dist_mae_p95:.6f} | {dist_mae_max:.6f} |".format(
            **summary
        ),
        "| Decoded box L1 | {decoded_box_l1_mean:.6f} | {decoded_box_l1_p50:.6f} | {decoded_box_l1_p95:.6f} | {decoded_box_l1_max:.6f} |".format(
            **summary
        ),
        "| Teacher top-k box L1 | {topk_box_l1_mean:.6f} | {topk_box_l1_p50:.6f} | {topk_box_l1_p95:.6f} | {topk_box_l1_max:.6f} |".format(
            **summary
        ),
        "",
        "## Top-k Agreement",
        "",
        f"- Top-k box IoU mean: `{summary.get('topk_box_iou_mean', 0.0):.6f}`",
        f"- Top-k score L1 mean: `{summary.get('topk_score_l1_mean', 0.0):.6f}`",
        f"- Top-k class agreement mean: `{summary.get('topk_class_agreement_mean', 0.0):.6f}`",
        "",
        "## Interpretation",
        "",
        "- High raw DFL expected-distance drift means the reduced distribution basis is not reproducing teacher localization.",
        "- Low top-k IoU or class agreement means the student is not preserving teacher high-confidence anchors, even before NMS.",
        "- This audit is label-free and should be run before expensive COCO mAP validation.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    paths = select_images(resolve_split(Path(args.data), args.split), args.max_images)
    if not paths:
        raise FileNotFoundError(f"no images found for {args.data}:{args.split}")

    set_dfl_env(args.teacher_regmax, args.teacher_rp_range)
    teacher = load_yolo_model(args.teacher, args.device)
    set_dfl_env(args.student_regmax, args.student_rp_range, args.student_dfl_centers)
    student = load_yolo_model(args.student, args.device)

    dist_acc = StatAccumulator()
    decoded_acc = StatAccumulator()
    topk_box_l1 = StatAccumulator()
    topk_box_iou = StatAccumulator()
    topk_score_l1 = StatAccumulator()
    topk_class_agreement = StatAccumulator()
    per_batch: List[Dict[str, Any]] = []

    import torch

    started = time.perf_counter()
    with torch.no_grad():
        for batch_id, batch_paths in enumerate(chunks(paths, args.batch), start=1):
            images, metas = image_batch(batch_paths, args.imgsz, args.device)
            teacher_pred, teacher_levels = forward_raw(teacher, images)
            student_pred, student_levels = forward_raw(student, images)
            for err in matched_distance_errors(
                teacher_levels,
                student_levels,
                args.teacher_regmax,
                args.student_regmax,
                args.teacher_rp_range,
                args.student_rp_range,
            ):
                dist_acc.add_tensor(err)
            decoded_acc.add_tensor(decoded_box_error(teacher_pred, student_pred))
            aligned = gather_topk_alignment(teacher_pred, student_pred, args.topk)
            if aligned:
                topk_box_l1.add_tensor(aligned.get("box_l1"))
                topk_box_iou.add_tensor(aligned.get("box_iou"))
                topk_score_l1.add_tensor(aligned.get("score_l1"))
                topk_class_agreement.add_tensor(aligned.get("class_agreement"))
            per_batch.append(
                {
                    "batch": batch_id,
                    "images": len(batch_paths),
                    "first_image": metas[0]["path"],
                    "teacher_levels": len(teacher_levels),
                    "student_levels": len(student_levels),
                }
            )

    name = Path(args.student).stem
    out_json = Path(args.json or f"results/json/d3_teacher_student_audit_{name}.json")
    out_csv = Path(args.csv or f"results/raw_csv/d3_teacher_student_audit_{name}.csv")
    out_md = Path(args.md or f"docs/report/d3_teacher_student_audit_{name}.md")
    summary: Dict[str, Any] = {}
    summary.update(dist_acc.summary("dist_mae"))
    summary.update(decoded_acc.summary("decoded_box_l1"))
    summary.update(topk_box_l1.summary("topk_box_l1"))
    summary.update(topk_box_iou.summary("topk_box_iou"))
    summary.update(topk_score_l1.summary("topk_score_l1"))
    summary.update(topk_class_agreement.summary("topk_class_agreement"))
    report = {
        "timestamp": time.strftime("%F %T"),
        "teacher": args.teacher,
        "student": args.student,
        "teacher_regmax": args.teacher_regmax,
        "student_regmax": args.student_regmax,
        "teacher_rp_range": args.teacher_rp_range,
        "student_rp_range": args.student_rp_range,
        "student_dfl_centers": args.student_dfl_centers,
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "images": len(paths),
        "batch": args.batch,
        "topk": args.topk,
        "device": args.device,
        "elapsed_sec": time.perf_counter() - started,
        "summary": summary,
        "batches": per_batch,
    }
    save_json(out_json, report)
    write_csv(out_csv, [{"timestamp": report["timestamp"], "student": args.student, **summary}])
    write_md(out_md, report)
    print({"status": "passed", "json": str(out_json), "csv": str(out_csv), "md": str(out_md)})


if __name__ == "__main__":
    main()

