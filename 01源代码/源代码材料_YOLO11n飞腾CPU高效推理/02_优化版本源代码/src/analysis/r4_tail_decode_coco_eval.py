from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.analysis.adaptive_profile_policy import coco_eval_predictions, find_annotations, normalize_names, read_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs fast tail decode predictions with COCOeval")
    parser.add_argument("--pred-json", default="results/json/r4_tail_decode_predict_coco500_img640.json")
    parser.add_argument("--tensor-json", default="results/json/r4_coco500_img640_tensors.json")
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument("--baseline-coco-json", default="results/json/r4_baseline_predictions_coco500_img640.json")
    parser.add_argument("--fast-coco-json", default="results/json/r4_tail_decode_predictions_coco500_img640.json")
    parser.add_argument("--json", default="results/json/r4_tail_decode_coco_eval_500_img640.json")
    parser.add_argument("--csv", default="results/raw_csv/r4_tail_decode_coco_eval.csv")
    parser.add_argument("--md", default="docs/report/r4_tail_decode_coco_accuracy.md")
    return parser.parse_args()


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def yolo_to_category_from_data(data_yaml: Path, annotation_path: Path) -> Dict[int, int]:
    data = read_yaml(data_yaml)
    names = normalize_names(data.get("names", {}))
    coco = load_json(annotation_path)
    name_to_yolo = {name: idx for idx, name in enumerate(names)}
    mapping: Dict[int, int] = {}
    for cat in coco.get("categories", []):
        name = str(cat["name"])
        if name in name_to_yolo:
            mapping[name_to_yolo[name]] = int(cat["id"])
    return mapping


def to_coco(rows: Sequence[Dict[str, Any]], key: str, yolo_to_category: Dict[int, int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        image_id = int(row["image_id"])
        for det in row.get(key, []):
            cls_id = int(det["class_id"])
            if cls_id not in yolo_to_category:
                continue
            x1, y1, x2, y2 = [float(v) for v in det["xyxy"]]
            out.append(
                {
                    "image_id": image_id,
                    "category_id": int(yolo_to_category[cls_id]),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(det["score"]),
                }
            )
    return out


def append_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fields = [
        "timestamp",
        "route",
        "images",
        "prediction_count",
        "map50",
        "map5095",
        "map75",
        "baseline_mean_ms",
        "fast_mean_ms",
        "speedup_vs_baseline",
        "map50_loss_vs_baseline",
        "map5095_loss_vs_baseline",
        "gate",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    lines = [
        "# R4 Tail Decode COCO Accuracy",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Prediction JSON: `{report['pred_json']}`",
        f"- Annotation: `{report['annotation_path']}`",
        "",
        "| Route | Images | Predictions | mAP50 | mAP50-95 | mAP75 | Mean ms | Speedup | Loss50 | Loss50-95 | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['route']} | {row['images']} | {row['prediction_count']} | {row['map50']:.6f} | "
            f"{row['map5095']:.6f} | {row['map75']:.6f} | {row.get('mean_ms', 0.0):.4f} | "
            f"{row.get('speedup_vs_baseline', 1.0):.4f}x | {row.get('map50_loss_vs_baseline', 0.0):.6f} | "
            f"{row.get('map5095_loss_vs_baseline', 0.0):.6f} | {row['gate']} |"
        )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            "- Pass if mAP50 loss <= 0.010 and mAP50-95 loss <= 0.015 versus baseline-out0.",
            "- This is a native-runner COCOeval result, not an Ultralytics engine validation.",
            "",
            "## Artifacts",
            "",
            f"- Baseline COCO predictions: `{report['baseline_coco_json']}`",
            f"- Fast COCO predictions: `{report['fast_coco_json']}`",
            f"- Eval JSON: `{report['json_path']}`",
            f"- Eval CSV: `{report['csv_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    pred = load_json(args.pred_json)
    tensor = load_json(args.tensor_json)
    data_yaml = Path(args.data)
    data = read_yaml(data_yaml)
    annotation_path = Path(tensor.get("annotation_path") or find_annotations(data_yaml, data))
    yolo_to_category = yolo_to_category_from_data(data_yaml, annotation_path)
    rows = pred.get("rows", [])
    image_ids = [int(row["image_id"]) for row in rows]
    baseline_predictions = to_coco(rows, "baseline", yolo_to_category)
    fast_predictions = to_coco(rows, "fast", yolo_to_category)
    Path(args.baseline_coco_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.baseline_coco_json).write_text(json.dumps(baseline_predictions, ensure_ascii=False), encoding="utf-8")
    Path(args.fast_coco_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.fast_coco_json).write_text(json.dumps(fast_predictions, ensure_ascii=False), encoding="utf-8")

    baseline_metrics = coco_eval_predictions(str(annotation_path), image_ids, baseline_predictions)
    fast_metrics = coco_eval_predictions(str(annotation_path), image_ids, fast_predictions)
    if baseline_metrics is None or fast_metrics is None:
        raise SystemExit("pycocotools is required for COCOeval")

    baseline_ms = float(pred.get("baseline_mean_ms", 0.0))
    fast_ms = float(pred.get("fast_mean_ms", 0.0))
    loss50 = float(baseline_metrics["map50"]) - float(fast_metrics["map50"])
    loss95 = float(baseline_metrics["map5095"]) - float(fast_metrics["map5095"])
    speedup = baseline_ms / fast_ms if fast_ms > 0 else 0.0
    gate = "PASS" if loss50 <= 0.010 and loss95 <= 0.015 else "HOLD"
    timestamp = time.strftime("%F %T")
    eval_rows = [
        {
            "timestamp": timestamp,
            "route": "baseline_out0",
            "images": len(image_ids),
            "prediction_count": len(baseline_predictions),
            "map50": float(baseline_metrics["map50"]),
            "map5095": float(baseline_metrics["map5095"]),
            "map75": float(baseline_metrics["map75"]),
            "baseline_mean_ms": baseline_ms,
            "fast_mean_ms": fast_ms,
            "mean_ms": baseline_ms,
            "speedup_vs_baseline": 1.0,
            "map50_loss_vs_baseline": 0.0,
            "map5095_loss_vs_baseline": 0.0,
            "gate": "BASELINE",
        },
        {
            "timestamp": timestamp,
            "route": "fast_301",
            "images": len(image_ids),
            "prediction_count": len(fast_predictions),
            "map50": float(fast_metrics["map50"]),
            "map5095": float(fast_metrics["map5095"]),
            "map75": float(fast_metrics["map75"]),
            "baseline_mean_ms": baseline_ms,
            "fast_mean_ms": fast_ms,
            "mean_ms": fast_ms,
            "speedup_vs_baseline": speedup,
            "map50_loss_vs_baseline": loss50,
            "map5095_loss_vs_baseline": loss95,
            "gate": gate,
        },
    ]
    report = {
        "timestamp": timestamp,
        "pred_json": args.pred_json,
        "tensor_json": args.tensor_json,
        "annotation_path": str(annotation_path),
        "baseline_coco_json": args.baseline_coco_json,
        "fast_coco_json": args.fast_coco_json,
        "rows": eval_rows,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    append_csv(Path(args.csv), eval_rows)
    write_md(Path(args.md), report)
    print(f"eval json: {args.json}")
    print(f"eval csv: {args.csv}")
    print(f"eval md: {args.md}")
    print(f"fast gate: {gate}")


if __name__ == "__main__":
    main()

