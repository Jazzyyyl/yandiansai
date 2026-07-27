from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COCO80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]


@dataclass
class Candidate:
    name: str
    mode: str
    checkpoint: str
    regmax: int = 0
    rp_range: float = 0.0
    centers: str = ""
    profile: str = ""
    perlevel_rp_ranges: str = ""
    pred_json: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COCO slice error diagnosis for D3 RegMax candidates")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="name|checkpoint|regmax|rp_range|centers[|prediction_json]. Use checkpoint='-' to reuse prediction_json.",
    )
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument("--ann", default="")
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--project", default="results/val_runs/d3_coco_error_diagnosis")
    parser.add_argument("--json", default="results/json/d3_coco_error_diagnosis.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_coco_error_diagnosis.csv")
    parser.add_argument("--md", default="docs/report/d3_coco_error_diagnosis.md")
    return parser.parse_args()


def parse_candidate(raw: str) -> Candidate:
    parts = raw.split("|")
    if len(parts) in (6, 7) and parts[1] == "per_level":
        name, mode, checkpoint, profile, rp_range, perlevel = parts[:6]
        pred_json = parts[6] if len(parts) == 7 else ""
        return Candidate(
            name=name,
            mode=mode,
            checkpoint=checkpoint,
            profile=profile,
            regmax=0,
            rp_range=float(rp_range),
            centers="",
            perlevel_rp_ranges=perlevel,
            pred_json=pred_json,
        )
    if len(parts) in (6, 7) and parts[1] == "dfl":
        name, mode, checkpoint, regmax, rp_range, centers = parts[:6]
        pred_json = parts[6] if len(parts) == 7 else ""
        return Candidate(name=name, mode=mode, checkpoint=checkpoint, regmax=int(regmax), rp_range=float(rp_range), centers=centers, pred_json=pred_json)
    if len(parts) in (5, 6):
        name, checkpoint, regmax, rp_range, centers = parts[:5]
        pred_json = parts[5] if len(parts) == 6 else ""
        return Candidate(name=name, mode="dfl", checkpoint=checkpoint, regmax=int(regmax), rp_range=float(rp_range), centers=centers, pred_json=pred_json)
    raise ValueError(
        "invalid --candidate spec. Use old format name|checkpoint|regmax|rp_range|centers "
        "or name|per_level|checkpoint|profile|rp_range|perlevel_rp_ranges"
    )


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(raw: str, base: Path) -> Path:
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def resolve_data(data_yaml: Path, split: str) -> tuple[Path, List[int], Path]:
    data = load_yaml(data_yaml)
    root = resolve_path(str(data.get("path", data_yaml.parent)), data_yaml.parent)
    raw_split = data.get(split)
    if raw_split is None:
        raise KeyError(f"split {split!r} not found in {data_yaml}")
    split_path = resolve_path(str(raw_split), root)
    image_paths: List[Path] = []
    if split_path.is_file():
        for line in split_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if item:
                image_paths.append(resolve_path(item, root))
    elif split_path.is_dir():
        image_paths = sorted(p for p in split_path.rglob("*") if p.suffix.lower() in IMG_EXTS)
    else:
        raise FileNotFoundError(split_path)
    image_ids = [int(p.stem) for p in image_paths]
    ann = root / "annotations" / ("instances_train2017.json" if "train" in str(raw_split) else "instances_val2017.json")
    return root, image_ids, ann


def configure_runtime(candidate: Candidate) -> None:
    if candidate.mode == "per_level":
        from src.analysis.d3_per_level_regmax_probe import (
            install_per_level_detect_patch,
            install_per_level_loss_patch,
            parse_regmaxes,
            set_per_level_env,
        )

        regs = parse_regmaxes(candidate.profile)
        set_per_level_env(regs, candidate.rp_range, candidate.perlevel_rp_ranges)
        install_per_level_detect_patch(regs)
        install_per_level_loss_patch(regs, candidate.rp_range, candidate.perlevel_rp_ranges)
        return

    os.environ["YOLO_DFL_REG_MAX"] = str(candidate.regmax)
    if candidate.centers.strip():
        centers = [x for x in candidate.centers.replace(",", " ").split() if x.strip()]
        if len(centers) != candidate.regmax:
            raise ValueError(f"{candidate.name}: centers length {len(centers)} != regmax {candidate.regmax}")
        os.environ["YOLO_DFL_CENTERS"] = " ".join(centers)
    else:
        os.environ.pop("YOLO_DFL_CENTERS", None)
    if candidate.rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(candidate.rp_range)
    else:
        os.environ.pop("YOLO_DFL_RP_RANGE", None)
    from src.training.d3_regmax_train import ensure_regmax_patch, ensure_rpdfl_patch

    ensure_regmax_patch()
    if candidate.rp_range > 0 or candidate.centers.strip():
        ensure_rpdfl_patch()


def locate_prediction_json(save_dir: Path) -> Path:
    names = ["predictions.json", "predictions.json".lower()]
    for name in names:
        path = save_dir / name
        if path.exists():
            return path
    matches = sorted(save_dir.rglob("*predictions*.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"prediction json not found under {save_dir}")


def run_candidate_val(candidate: Candidate, args: argparse.Namespace) -> Path:
    if candidate.pred_json:
        path = Path(candidate.pred_json)
        if path.exists():
            return path
        if candidate.checkpoint == "-":
            raise FileNotFoundError(path)
    if candidate.checkpoint == "-":
        raise ValueError(f"{candidate.name}: checkpoint is '-' but prediction json is missing")
    configure_runtime(candidate)
    from ultralytics import YOLO

    model = YOLO(candidate.checkpoint)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=candidate.name,
        exist_ok=True,
        plots=False,
        save_json=True,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        verbose=False,
    )
    pred = locate_prediction_json(Path(getattr(metrics, "save_dir", Path(args.project) / candidate.name)))
    stable = Path("results/predictions") / f"d3_diag_{candidate.name}_predictions.json"
    stable.parent.mkdir(parents=True, exist_ok=True)
    stable.write_text(pred.read_text(encoding="utf-8"), encoding="utf-8")
    return stable


def load_predictions(path: Path, image_ids: Sequence[int]) -> List[Dict[str, Any]]:
    allowed = set(int(x) for x in image_ids)
    data = json.loads(path.read_text(encoding="utf-8"))
    needs_coco91 = any(int(p.get("category_id", -1)) == 0 for p in data[:1000])
    out = []
    for pred in data:
        if int(pred.get("image_id", -1)) not in allowed:
            continue
        item = dict(pred)
        cat = int(item.get("category_id", -1))
        if needs_coco91 and 0 <= cat < len(COCO80_TO_91):
            item["category_id"] = COCO80_TO_91[cat]
        out.append(item)
    return out


def coco_eval(ann_path: Path, predictions: List[Dict[str, Any]], image_ids: Sequence[int]) -> tuple[Any, Dict[str, float]]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(ann_path))
    coco_dt = coco_gt.loadRes(predictions) if predictions else coco_gt.loadRes([])
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = list(image_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = [float(x) for x in evaluator.stats]
    return evaluator, {
        "map5095": stats[0],
        "map50": stats[1],
        "map75": stats[2],
        "map_small": stats[3],
        "map_medium": stats[4],
        "map_large": stats[5],
        "ar100": stats[8],
    }


def mean_valid(values: Any) -> float:
    import numpy as np

    arr = np.asarray(values)
    arr = arr[arr > -1]
    return float(arr.mean()) if arr.size else 0.0


def iou_threshold_ap(evaluator: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    precision = evaluator.eval["precision"]
    for idx, thr in enumerate(evaluator.params.iouThrs):
        if abs(float(thr) - 0.50) < 1e-6 or abs(float(thr) - 0.75) < 1e-6 or abs(float(thr) - 0.90) < 1e-6:
            out[f"ap_iou_{float(thr):.2f}"] = mean_valid(precision[idx, :, :, 0, -1])
    return out


def class_ap(evaluator: Any) -> Dict[int, Dict[str, float]]:
    precision = evaluator.eval["precision"]
    out: Dict[int, Dict[str, float]] = {}
    for k, cat_id in enumerate(evaluator.params.catIds):
        out[int(cat_id)] = {
            "ap": mean_valid(precision[:, :, k, 0, -1]),
            "ap50": mean_valid(precision[0, :, k, 0, -1]),
        }
    return out


def ann_template(coco_gt: Any, image_ids: Sequence[int], anns: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    images = [coco_gt.imgs[i] for i in image_ids if i in coco_gt.imgs]
    return {
        "info": getattr(coco_gt.dataset, "info", {}) if not isinstance(coco_gt.dataset, dict) else coco_gt.dataset.get("info", {}),
        "licenses": coco_gt.dataset.get("licenses", []),
        "images": images,
        "annotations": list(anns),
        "categories": list(coco_gt.cats.values()),
    }


def eval_filtered(
    coco_gt: Any,
    predictions: List[Dict[str, Any]],
    image_ids: Sequence[int],
    predicate: Callable[[Dict[str, Any], Dict[str, Any]], bool],
) -> Dict[str, float]:
    anns = []
    for ann in coco_gt.dataset.get("annotations", []):
        image = coco_gt.imgs.get(int(ann["image_id"]), {})
        if int(ann["image_id"]) in set(image_ids) and predicate(ann, image):
            anns.append(dict(ann))
    if not anns:
        return {"map5095": 0.0, "map50": 0.0, "annotations": 0}
    bucket_image_ids = sorted({int(a["image_id"]) for a in anns})
    allowed = set(bucket_image_ids)
    bucket_predictions = [p for p in predictions if int(p.get("image_id", -1)) in allowed]
    dataset = ann_template(coco_gt, bucket_image_ids, anns)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(dataset, f)
        tmp = Path(f.name)
    try:
        _, metrics = coco_eval(tmp, bucket_predictions, bucket_image_ids)
    finally:
        tmp.unlink(missing_ok=True)
    metrics["annotations"] = len(anns)
    return metrics


def aspect_bucket(name: str) -> Callable[[Dict[str, Any], Dict[str, Any]], bool]:
    def ratio(ann: Dict[str, Any]) -> float:
        _, _, w, h = ann["bbox"]
        return max(float(w) / max(float(h), 1e-6), float(h) / max(float(w), 1e-6))

    if name == "square_le1p5":
        return lambda ann, image: ratio(ann) <= 1.5
    if name == "moderate_1p5_3":
        return lambda ann, image: 1.5 < ratio(ann) <= 3.0
    if name == "elongated_gt3":
        return lambda ann, image: ratio(ann) > 3.0
    raise KeyError(name)


def estimated_dfl_distance(ann: Dict[str, Any], image: Dict[str, Any], imgsz: int) -> float:
    _, _, w, h = ann["bbox"]
    iw = max(float(image.get("width", 1.0)), 1.0)
    ih = max(float(image.get("height", 1.0)), 1.0)
    gain = min(float(imgsz) / iw, float(imgsz) / ih)
    sw = float(w) * gain
    sh = float(h) * gain
    max_side = max(sw, sh)
    stride = 8.0 if max_side <= 64.0 else 16.0 if max_side <= 192.0 else 32.0
    return max_side / (2.0 * stride)


def dfl_bucket(lo: float, hi: float | None, imgsz: int) -> Callable[[Dict[str, Any], Dict[str, Any]], bool]:
    def pred(ann: Dict[str, Any], image: Dict[str, Any]) -> bool:
        value = estimated_dfl_distance(ann, image, imgsz)
        return value > lo and (hi is None or value <= hi)

    return pred


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 COCO Error Diagnosis",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Data: `{report['data']}`",
        f"- Annotation: `{report['ann']}`",
        f"- Images: `{report['images']}`",
        f"- ImgSz: `{report['imgsz']}`",
        "",
        "## Overall",
        "",
        "| Candidate | mAP50 | mAP50-95 | AP small | AP medium | AP large | AP@0.90 | Prediction JSON |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["candidates"]:
        m = item["metrics"]
        lines.append(
            f"| `{item['name']}` | {m['map50']:.6f} | {m['map5095']:.6f} | "
            f"{m['map_small']:.6f} | {m['map_medium']:.6f} | {m['map_large']:.6f} | "
            f"{item['iou_ap'].get('ap_iou_0.90', 0.0):.6f} | `{item['prediction_json']}` |"
        )
    lines.extend(["", "## Diagnostic Slices", ""])
    for slice_type in ["area", "aspect", "dfl_distance"]:
        lines.extend([f"### {slice_type}", "", "| Candidate | Slice | Annotations | mAP50 | mAP50-95 |", "|---|---|---:|---:|---:|"])
        for item in report["candidates"]:
            for name, metrics in item["slices"].get(slice_type, {}).items():
                lines.append(
                    f"| `{item['name']}` | `{name}` | {int(metrics.get('annotations', 0))} | "
                    f"{metrics.get('map50', 0.0):.6f} | {metrics.get('map5095', 0.0):.6f} |"
                )
        lines.append("")
    if report.get("class_drops"):
        lines.extend(["## Largest Class Drops", "", "| Candidate | Category | Ref AP | Candidate AP | Drop |", "|---|---|---:|---:|---:|"])
        for row in report["class_drops"][:20]:
            lines.append(
                f"| `{row['candidate']}` | `{row['category_name']}` | {row['reference_ap']:.6f} | "
                f"{row['candidate_ap']:.6f} | {row['drop']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Aspect and DFL-distance slices are GT-filtered diagnostic evaluations; they are for locating failure modes, not final contest mAP.",
            "- DFL distance is estimated from resized GT box extent and a stride heuristic. It is intended to reveal likely distance-range pressure.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    candidates = [parse_candidate(raw) for raw in args.candidate]
    _, image_ids, default_ann = resolve_data(Path(args.data), args.split)
    ann_path = Path(args.ann) if args.ann else default_ann
    from pycocotools.coco import COCO

    coco_gt = COCO(str(ann_path))
    rows: List[Dict[str, Any]] = []
    reports: List[Dict[str, Any]] = []
    for candidate in candidates:
        pred_json = run_candidate_val(candidate, args)
        predictions = load_predictions(pred_json, image_ids)
        evaluator, metrics = coco_eval(ann_path, predictions, image_ids)
        slices = {
            "area": {
                "small_lt32sq": eval_filtered(coco_gt, predictions, image_ids, lambda ann, image: float(ann.get("area", 0.0)) < 32.0**2),
                "medium_32_96sq": eval_filtered(coco_gt, predictions, image_ids, lambda ann, image: 32.0**2 <= float(ann.get("area", 0.0)) < 96.0**2),
                "large_ge96sq": eval_filtered(coco_gt, predictions, image_ids, lambda ann, image: float(ann.get("area", 0.0)) >= 96.0**2),
            },
            "aspect": {
                name: eval_filtered(coco_gt, predictions, image_ids, aspect_bucket(name))
                for name in ["square_le1p5", "moderate_1p5_3", "elongated_gt3"]
            },
            "dfl_distance": {
                "dfl_0_4": eval_filtered(coco_gt, predictions, image_ids, dfl_bucket(0.0, 4.0, args.imgsz)),
                "dfl_4_7": eval_filtered(coco_gt, predictions, image_ids, dfl_bucket(4.0, 7.0, args.imgsz)),
                "dfl_7_9": eval_filtered(coco_gt, predictions, image_ids, dfl_bucket(7.0, 9.0, args.imgsz)),
                "dfl_9_12": eval_filtered(coco_gt, predictions, image_ids, dfl_bucket(9.0, 12.0, args.imgsz)),
                "dfl_12_15": eval_filtered(coco_gt, predictions, image_ids, dfl_bucket(12.0, 15.0, args.imgsz)),
                "dfl_gt15": eval_filtered(coco_gt, predictions, image_ids, dfl_bucket(15.0, None, args.imgsz)),
            },
        }
        item = {
            "name": candidate.name,
            "mode": candidate.mode,
            "checkpoint": candidate.checkpoint,
            "regmax": candidate.regmax,
            "rp_range": candidate.rp_range,
            "centers": candidate.centers,
            "profile": candidate.profile,
            "perlevel_rp_ranges": candidate.perlevel_rp_ranges,
            "prediction_json": str(pred_json),
            "predictions": len(predictions),
            "metrics": metrics,
            "iou_ap": iou_threshold_ap(evaluator),
            "class_ap": class_ap(evaluator),
            "slices": slices,
        }
        reports.append(item)
        for metric, value in {**metrics, **item["iou_ap"]}.items():
            rows.append({"candidate": candidate.name, "slice_type": "overall", "slice": "all", "metric": metric, "value": value})
        for slice_type, table in slices.items():
            for name, metric_table in table.items():
                for metric, value in metric_table.items():
                    rows.append({"candidate": candidate.name, "slice_type": slice_type, "slice": name, "metric": metric, "value": value})

    class_drops: List[Dict[str, Any]] = []
    if len(reports) >= 2:
        ref = reports[0]
        for other in reports[1:]:
            for cat_id, ref_metrics in ref["class_ap"].items():
                other_metrics = other["class_ap"].get(cat_id, {"ap": 0.0})
                drop = float(ref_metrics["ap"]) - float(other_metrics["ap"])
                class_drops.append(
                    {
                        "candidate": other["name"],
                        "category_id": cat_id,
                        "category_name": coco_gt.cats.get(cat_id, {}).get("name", str(cat_id)),
                        "reference_ap": float(ref_metrics["ap"]),
                        "candidate_ap": float(other_metrics["ap"]),
                        "drop": drop,
                    }
                )
        class_drops.sort(key=lambda r: r["drop"], reverse=True)

    report = {
        "timestamp": time.strftime("%F %T"),
        "data": args.data,
        "ann": str(ann_path),
        "split": args.split,
        "images": len(image_ids),
        "imgsz": args.imgsz,
        "candidates": reports,
        "class_drops": class_drops,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(json.dumps({"status": "passed", "json": args.json, "csv": args.csv, "md": args.md}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

