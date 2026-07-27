from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare decoded detections from two Ultralytics export backends")
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--model-b", required=True)
    parser.add_argument("--label-a", default="model_a")
    parser.add_argument("--label-b", default="model_b")
    parser.add_argument("--image-list", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--json", default="results/json/compare_ultralytics_exports.json")
    parser.add_argument("--csv", default="results/raw_csv/compare_ultralytics_exports.csv")
    parser.add_argument("--md", default="docs/report/compare_ultralytics_exports.md")
    return parser.parse_args()


def load_images(path: Path, limit: int) -> List[Path]:
    images: List[Path] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        images.append(Path(raw))
        if len(images) >= limit:
            break
    return images


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def detections(model: Any, image: Path, args: argparse.Namespace) -> List[Dict[str, Any]]:
    result = model(str(image), imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False)[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    out: List[Dict[str, Any]] = []
    for xyxy, score, cls_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
        out.append({"xyxy": [float(v) for v in xyxy], "score": float(score), "class_id": int(cls_id)})
    out.sort(key=lambda row: row["score"], reverse=True)
    return out[: args.topk]


def compare(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> Dict[str, Any]:
    used: set[int] = set()
    ious: List[float] = []
    score_abs: List[float] = []
    class_matches = 0
    for da in a:
        best_idx = -1
        best_iou = -1.0
        for idx, db in enumerate(b):
            if idx in used:
                continue
            iou = box_iou(da["xyxy"], db["xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            db = b[best_idx]
            ious.append(best_iou)
            score_abs.append(abs(float(da["score"]) - float(db["score"])))
            if int(da["class_id"]) == int(db["class_id"]):
                class_matches += 1
    matched = len(ious)
    return {
        "count_a": len(a),
        "count_b": len(b),
        "count_delta": len(b) - len(a),
        "matched": matched,
        "mean_iou": sum(ious) / matched if matched else (1.0 if not a and not b else 0.0),
        "min_iou": min(ious) if ious else (1.0 if not a and not b else 0.0),
        "class_match_rate": class_matches / matched if matched else (1.0 if not a and not b else 0.0),
        "score_mae": sum(score_abs) / len(score_abs) if score_abs else 0.0,
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "image",
        "count_a",
        "count_b",
        "count_delta",
        "matched",
        "mean_iou",
        "min_iou",
        "class_match_rate",
        "score_mae",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    agg = report["aggregate"]
    lines = [
        "# Ultralytics Export Detection Consistency",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Model A: `{report['model_a']}`",
        f"- Model B: `{report['model_b']}`",
        f"- Images: `{report['image_list']}`",
        f"- Limit: `{report['limit']}`",
        f"- ImgSz / conf / IoU: `{report['imgsz']} / {report['conf']} / {report['iou']}`",
        "",
        "## Aggregate",
        "",
        f"- Mean IoU: `{agg['mean_iou']:.6f}`",
        f"- Min IoU: `{agg['min_iou']:.6f}`",
        f"- Class match rate: `{agg['class_match_rate']:.6f}`",
        f"- Score MAE: `{agg['score_mae']:.8f}`",
        f"- Mean count delta: `{agg['count_delta_mean']:.4f}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    images = load_images(Path(args.image_list), args.limit)
    model_a = YOLO(args.model_a)
    model_b = YOLO(args.model_b)
    rows: List[Dict[str, Any]] = []
    for image in images:
        da = detections(model_a, image, args)
        db = detections(model_b, image, args)
        row = {"image": str(image)}
        row.update(compare(da, db))
        rows.append(row)
    aggregate = {
        "mean_iou": mean(float(row["mean_iou"]) for row in rows),
        "min_iou": min((float(row["min_iou"]) for row in rows), default=0.0),
        "class_match_rate": mean(float(row["class_match_rate"]) for row in rows),
        "score_mae": mean(float(row["score_mae"]) for row in rows),
        "count_delta_mean": mean(float(row["count_delta"]) for row in rows),
    }
    report = {
        "timestamp": time.strftime("%F %T"),
        "model_a": args.model_a,
        "model_b": args.model_b,
        "label_a": args.label_a,
        "label_b": args.label_b,
        "image_list": args.image_list,
        "limit": len(images),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "aggregate": aggregate,
        "rows": rows,
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

