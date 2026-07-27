from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.analysis.adaptive_profile_policy import coco_eval_predictions, find_annotations, normalize_names, read_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COCO gate for YUV420p direct preprocessing versus BGR baseline tensors")
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument("--baseline-pred-json", required=True)
    parser.add_argument("--candidate-pred-json", required=True)
    parser.add_argument("--baseline-tensor-json", required=True)
    parser.add_argument("--candidate-tensor-json", required=True)
    parser.add_argument("--baseline-coco-json", default="results/json/yuv420p_gate_baseline_coco_predictions.json")
    parser.add_argument("--candidate-coco-json", default="results/json/yuv420p_gate_candidate_coco_predictions.json")
    parser.add_argument("--json", default="results/json/yuv420p_direct_coco_gate.json")
    parser.add_argument("--csv", default="results/raw_csv/yuv420p_direct_coco_gate.csv")
    parser.add_argument("--md", default="docs/report/yuv420p_direct_coco_gate.md")
    parser.add_argument("--map50-loss-gate", type=float, default=0.010)
    parser.add_argument("--map5095-loss-gate", type=float, default=0.015)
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


def rows_to_coco(rows: Sequence[Dict[str, Any]], key: str, yolo_to_category: Dict[int, int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        image_id = int(row["image_id"])
        for det in row.get(key, []):
            cls_id = int(det["class_id"])
            if cls_id not in yolo_to_category:
                continue
            x1, y1, x2, y2 = [float(v) for v in det["xyxy"]]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            out.append(
                {
                    "image_id": image_id,
                    "category_id": int(yolo_to_category[cls_id]),
                    "bbox": [x1, y1, w, h],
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
        "map50_loss_vs_baseline",
        "map5095_loss_vs_baseline",
        "relative_prediction_count",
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
    lines = [
        "# YUV420p Direct COCO Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Data: `{report['data']}`",
        f"- Annotation: `{report['annotation_path']}`",
        f"- Baseline tensor JSON: `{report['baseline_tensor_json']}`",
        f"- Candidate tensor JSON: `{report['candidate_tensor_json']}`",
        "",
        "| Route | Images | Predictions | mAP50 | mAP50-95 | mAP75 | Loss50 | Loss50-95 | Pred count ratio | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['route']} | {row['images']} | {row['prediction_count']} | "
            f"{row['map50']:.6f} | {row['map5095']:.6f} | {row['map75']:.6f} | "
            f"{row['map50_loss_vs_baseline']:.6f} | {row['map5095_loss_vs_baseline']:.6f} | "
            f"{row['relative_prediction_count']:.4f} | {row['gate']} |"
        )
    lines += [
        "",
        "## Gate",
        "",
        f"- PASS if mAP50 loss <= `{report['map50_loss_gate']:.3f}` and mAP50-95 loss <= `{report['map5095_loss_gate']:.3f}`.",
        "- This evaluates preprocessing route risk only. Model weights, NCNN backend, output decode, confidence threshold and NMS are held constant.",
        "",
        "## Artifacts",
        "",
        f"- Baseline COCO predictions: `{report['baseline_coco_json']}`",
        f"- Candidate COCO predictions: `{report['candidate_coco_json']}`",
        f"- Eval JSON: `{report['json_path']}`",
        f"- Eval CSV: `{report['csv_path']}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = time.strftime("%F %T")
    data_yaml = Path(args.data)
    data = read_yaml(data_yaml)
    annotation_path = find_annotations(data_yaml, data)
    yolo_to_category = yolo_to_category_from_data(data_yaml, annotation_path)

    baseline_pred = load_json(args.baseline_pred_json)
    candidate_pred = load_json(args.candidate_pred_json)
    baseline_tensor = load_json(args.baseline_tensor_json)
    candidate_tensor = load_json(args.candidate_tensor_json)

    baseline_rows = baseline_pred.get("rows", [])
    candidate_rows = candidate_pred.get("rows", [])
    baseline_ids = [int(row["image_id"]) for row in baseline_rows]
    candidate_ids = [int(row["image_id"]) for row in candidate_rows]
    if baseline_ids != candidate_ids:
        raise SystemExit("baseline and candidate image_id sequences do not match")

    baseline_coco = rows_to_coco(baseline_rows, "baseline", yolo_to_category)
    candidate_coco = rows_to_coco(candidate_rows, "baseline", yolo_to_category)
    Path(args.baseline_coco_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.baseline_coco_json).write_text(json.dumps(baseline_coco, ensure_ascii=False), encoding="utf-8")
    Path(args.candidate_coco_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.candidate_coco_json).write_text(json.dumps(candidate_coco, ensure_ascii=False), encoding="utf-8")

    baseline_metrics = coco_eval_predictions(str(annotation_path), baseline_ids, baseline_coco)
    candidate_metrics = coco_eval_predictions(str(annotation_path), candidate_ids, candidate_coco)
    if baseline_metrics is None or candidate_metrics is None:
        raise SystemExit("pycocotools is required for COCOeval")

    loss50 = float(baseline_metrics["map50"]) - float(candidate_metrics["map50"])
    loss95 = float(baseline_metrics["map5095"]) - float(candidate_metrics["map5095"])
    pred_ratio = len(candidate_coco) / len(baseline_coco) if baseline_coco else 0.0
    gate = "PASS" if loss50 <= args.map50_loss_gate and loss95 <= args.map5095_loss_gate else "HOLD"
    rows = [
        {
            "timestamp": timestamp,
            "route": "baseline_bgr_letterbox",
            "images": len(baseline_ids),
            "prediction_count": len(baseline_coco),
            "map50": float(baseline_metrics["map50"]),
            "map5095": float(baseline_metrics["map5095"]),
            "map75": float(baseline_metrics["map75"]),
            "map50_loss_vs_baseline": 0.0,
            "map5095_loss_vs_baseline": 0.0,
            "relative_prediction_count": 1.0,
            "gate": "BASELINE",
        },
        {
            "timestamp": timestamp,
            "route": "candidate_yuv420p_direct_nearest_uv",
            "images": len(candidate_ids),
            "prediction_count": len(candidate_coco),
            "map50": float(candidate_metrics["map50"]),
            "map5095": float(candidate_metrics["map5095"]),
            "map75": float(candidate_metrics["map75"]),
            "map50_loss_vs_baseline": loss50,
            "map5095_loss_vs_baseline": loss95,
            "relative_prediction_count": pred_ratio,
            "gate": gate,
        },
    ]
    report = {
        "timestamp": timestamp,
        "data": args.data,
        "annotation_path": str(annotation_path),
        "baseline_pred_json": args.baseline_pred_json,
        "candidate_pred_json": args.candidate_pred_json,
        "baseline_tensor_json": args.baseline_tensor_json,
        "candidate_tensor_json": args.candidate_tensor_json,
        "baseline_preprocess": baseline_tensor.get("preprocess", ""),
        "candidate_preprocess": candidate_tensor.get("preprocess", ""),
        "baseline_coco_json": args.baseline_coco_json,
        "candidate_coco_json": args.candidate_coco_json,
        "map50_loss_gate": args.map50_loss_gate,
        "map5095_loss_gate": args.map5095_loss_gate,
        "rows": rows,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    append_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"gate: {gate}")
    print(f"baseline mAP50/mAP50-95: {rows[0]['map50']:.6f}/{rows[0]['map5095']:.6f}")
    print(f"candidate mAP50/mAP50-95: {rows[1]['map50']:.6f}/{rows[1]['map5095']:.6f}")
    print(f"loss mAP50/mAP50-95: {loss50:.6f}/{loss95:.6f}")
    print(f"eval json: {args.json}")
    print(f"eval md: {args.md}")


if __name__ == "__main__":
    main()

