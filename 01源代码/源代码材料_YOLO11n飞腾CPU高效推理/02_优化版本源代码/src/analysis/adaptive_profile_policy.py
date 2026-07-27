from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build per-image multi-profile predictions and simulate adaptive YOLO/NCNN profile policies."
    )
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument(
        "--profile",
        action="append",
        required=True,
        help="Profile spec: name=model_path:imgsz:native_ms. Example: p576=models/ncnn/x:576:28.681",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit image count for smoke tests; 0 means all images.")
    parser.add_argument("--conf", type=float, default=0.001, help="Low threshold used to export detections for COCO AP.")
    parser.add_argument("--iou", type=float, default=0.70, help="NMS IoU used during prediction before COCO AP.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0, help="Reserved for compatibility; prediction is sequential.")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--cache-json", default="results/json/adaptive_profile_cache_coco_val2017_500.json")
    parser.add_argument("--json", default="results/json/adaptive_profile_policy_coco_val2017_500.json")
    parser.add_argument("--csv", default="results/raw_csv/adaptive_profile_policy_coco_val2017_500.csv")
    parser.add_argument("--md", default="docs/report/adaptive_profile_policy_coco_val2017_500.md")
    parser.add_argument("--project", default="results/predict_runs/adaptive_profile")
    return parser.parse_args()


@dataclass(frozen=True)
class Profile:
    name: str
    model: str
    imgsz: int
    native_ms: float


def parse_profile(spec: str) -> Profile:
    if "=" not in spec:
        raise ValueError(f"profile must contain '=': {spec}")
    name, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 2)
    if len(parts) != 3:
        raise ValueError(f"profile must be name=model:imgsz:native_ms: {spec}")
    model, imgsz, native_ms = parts
    return Profile(name=name.strip(), model=model.strip(), imgsz=int(imgsz), native_ms=float(native_ms))


def read_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as exc:  # pragma: no cover - dependency exists in the target venv
        raise RuntimeError("PyYAML is required to parse dataset yaml files") from exc
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"dataset yaml must be a mapping: {path}")
    return payload


def resolve_dataset_path(value: str, data_yaml: Path, root_value: str = "") -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    if root_value:
        root = Path(root_value)
        if not root.is_absolute():
            cwd_candidate = root.resolve()
            yaml_candidate = (data_yaml.parent / root).resolve()
            root = cwd_candidate if cwd_candidate.exists() else yaml_candidate
        return (root / p).resolve()
    cwd_candidate = p.resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (data_yaml.parent / p).resolve()


def list_images(data_yaml: Path, limit: int) -> Tuple[List[Path], Dict[str, Any]]:
    data = read_yaml(data_yaml)
    root_value = str(data.get("path", "") or "")
    val_value = str(data.get("val", "") or "")
    if not val_value:
        raise ValueError(f"missing val field in dataset yaml: {data_yaml}")
    val_path = resolve_dataset_path(val_value, data_yaml, root_value)
    if val_path.is_file():
        lines = [line.strip() for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        images = [resolve_dataset_path(line, data_yaml, root_value) for line in lines]
    elif val_path.is_dir():
        suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images = sorted(p for p in val_path.rglob("*") if p.suffix.lower() in suffixes)
    else:
        raise FileNotFoundError(f"could not resolve val images/list from {data_yaml}: {val_path}")
    if limit > 0:
        images = images[:limit]
    if not images:
        raise RuntimeError(f"no images found from dataset yaml: {data_yaml}")
    return images, data


def find_annotations(data_yaml: Path, data: Dict[str, Any]) -> Path:
    for key in ("annotations", "annotation", "ann", "instances"):
        if key in data:
            candidate = resolve_dataset_path(str(data[key]), data_yaml, str(data.get("path", "") or ""))
            if candidate.is_file():
                return candidate
    root_value = str(data.get("path", "") or "")
    root = Path(root_value)
    if not root.is_absolute():
        if root_value:
            cwd_candidate = root.resolve()
            yaml_candidate = (data_yaml.parent / root).resolve()
            root = cwd_candidate if cwd_candidate.exists() else yaml_candidate
        else:
            root = data_yaml.parent
    candidates = [
        root / "annotations" / "instances_val2017.json",
        data_yaml.parent / "annotations" / "instances_val2017.json",
        data_yaml.parent / "instances_val2017.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "could not find COCO instances annotations. Add `annotations: annotations/instances_val2017.json` to the yaml."
    )


def normalize_names(names: Any) -> List[str]:
    if isinstance(names, list):
        return [str(x) for x in names]
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    raise ValueError("dataset yaml must contain names as list or dict")


def load_coco_metadata(annotation_path: Path, images: Sequence[Path], yaml_names: List[str]) -> Dict[str, Any]:
    with annotation_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    categories = coco.get("categories", [])
    id_to_name = {int(c["id"]): str(c["name"]) for c in categories}
    name_to_yolo = {name: idx for idx, name in enumerate(yaml_names)}
    yolo_to_category = {}
    category_to_yolo = {}
    for cat_id, name in id_to_name.items():
        if name in name_to_yolo:
            category_to_yolo[cat_id] = name_to_yolo[name]
            yolo_to_category[name_to_yolo[name]] = cat_id
    file_to_image = {str(item["file_name"]): item for item in coco.get("images", [])}
    stem_to_image = {Path(str(item["file_name"])).name: item for item in coco.get("images", [])}
    wanted_ids = set()
    image_records = []
    for path in images:
        record = file_to_image.get(path.name) or stem_to_image.get(path.name)
        if record is None:
            # COCO file_name is often val2017/000000xxxxxx.jpg in custom lists.
            suffix_matches = [item for key, item in file_to_image.items() if key.endswith(path.name)]
            record = suffix_matches[0] if suffix_matches else None
        if record is None:
            raise KeyError(f"image not found in COCO annotations: {path}")
        image_id = int(record["id"])
        wanted_ids.add(image_id)
        image_records.append({"path": str(path), "image_id": image_id, "file_name": str(record.get("file_name", path.name))})
    gt_by_image: Dict[int, List[Dict[str, Any]]] = {image_id: [] for image_id in wanted_ids}
    for ann in coco.get("annotations", []):
        image_id = int(ann.get("image_id", -1))
        if image_id not in wanted_ids or int(ann.get("iscrowd", 0)) == 1:
            continue
        cat_id = int(ann["category_id"])
        if cat_id not in category_to_yolo:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        gt_by_image[image_id].append(
            {
                "category_id": cat_id,
                "class_id": int(category_to_yolo[cat_id]),
                "bbox_xyxy": [x, y, x + w, y + h],
                "area": float(ann.get("area", max(0.0, w) * max(0.0, h))),
            }
        )
    return {
        "annotation_path": str(annotation_path),
        "yaml_names": yaml_names,
        "category_to_yolo": category_to_yolo,
        "yolo_to_category": yolo_to_category,
        "images": image_records,
        "gt_by_image": gt_by_image,
    }


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def match_iou50(detections: Sequence[Dict[str, Any]], gts: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    ordered = sorted(detections, key=lambda x: float(x["score"]), reverse=True)
    matched_gt: set[int] = set()
    tp = 0
    for det in ordered:
        best_iou = 0.0
        best_idx = -1
        cls_id = int(det["class_id"])
        for idx, gt in enumerate(gts):
            if idx in matched_gt or int(gt["class_id"]) != cls_id:
                continue
            iou = bbox_iou(det["xyxy"], gt["bbox_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= 0.5:
            matched_gt.add(best_idx)
            tp += 1
    fp = max(0, len(ordered) - tp)
    fn = max(0, len(gts) - tp)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(len(gts), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"tp50": tp, "fp50": fp, "fn50": fn, "precision50": precision, "recall50": recall, "f1_50": f1}


def detection_features(detections: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    scores = [float(d["score"]) for d in detections]
    areas = []
    for det in detections:
        x1, y1, x2, y2 = [float(v) for v in det["xyxy"]]
        areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1))
    return {
        "det_count": float(len(detections)),
        "max_conf": max(scores) if scores else 0.0,
        "mean_conf": statistics.fmean(scores) if scores else 0.0,
        "mean_area": statistics.fmean(areas) if areas else 0.0,
    }


def run_predictions(
    profiles: Sequence[Profile],
    images: Sequence[Dict[str, Any]],
    gt_by_image: Dict[int, List[Dict[str, Any]]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    cache = {
        "created_at": time.strftime("%F %T"),
        "data": args.data,
        "limit": args.limit,
        "conf": args.conf,
        "iou": args.iou,
        "profiles": [profile.__dict__ for profile in profiles],
        "images": images,
        "predictions": {},
    }
    for profile in profiles:
        model = YOLO(profile.model)
        profile_predictions: Dict[str, Any] = {}
        for idx, image in enumerate(images):
            path = image["path"]
            result = model.predict(
                path,
                imgsz=profile.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
                project=args.project,
                name=f"{profile.name}_predict",
                exist_ok=True,
            )[0]
            detections = []
            boxes = result.boxes
            if boxes is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                conf = boxes.conf.cpu().numpy()
                cls = boxes.cls.cpu().numpy()
                for box, score, cls_id in zip(xyxy, conf, cls):
                    detections.append(
                        {
                            "xyxy": [float(v) for v in box],
                            "score": float(score),
                            "class_id": int(cls_id),
                        }
                    )
            image_id = int(image["image_id"])
            gts = gt_by_image.get(image_id, [])
            row = {
                "image_id": image_id,
                "path": path,
                "detections": detections,
                "features": detection_features(detections),
                "proxy": match_iou50(detections, gts),
                "gt_count": len(gts),
            }
            profile_predictions[str(image_id)] = row
            if (idx + 1) % 50 == 0:
                print(f"{profile.name}: predicted {idx + 1}/{len(images)} images", flush=True)
        cache["predictions"][profile.name] = profile_predictions
    return cache


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_csv(path: str | Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def should_repair(features: Dict[str, float], conf_thr: float, min_det: int) -> bool:
    return features["max_conf"] < conf_thr or features["det_count"] <= min_det


def policy_static(profile: Profile, image_id: int, cache: Dict[str, Any]) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    pred = cache["predictions"][profile.name][str(image_id)]
    return profile.name, [profile.name], pred["detections"]


def policy_repair(
    first: Profile,
    fallback: Profile,
    image_id: int,
    cache: Dict[str, Any],
    conf_thr: float,
    min_det: int,
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    first_pred = cache["predictions"][first.name][str(image_id)]
    if should_repair(first_pred["features"], conf_thr, min_det):
        final = cache["predictions"][fallback.name][str(image_id)]
        return fallback.name, [first.name, fallback.name], final["detections"]
    return first.name, [first.name], first_pred["detections"]


def policy_three_stage(
    low: Profile,
    mid: Profile,
    high: Profile,
    image_id: int,
    cache: Dict[str, Any],
    low_conf_thr: float,
    mid_conf_thr: float,
    min_det: int,
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    low_pred = cache["predictions"][low.name][str(image_id)]
    if not should_repair(low_pred["features"], low_conf_thr, min_det):
        return low.name, [low.name], low_pred["detections"]
    mid_pred = cache["predictions"][mid.name][str(image_id)]
    if not should_repair(mid_pred["features"], mid_conf_thr, min_det):
        return mid.name, [low.name, mid.name], mid_pred["detections"]
    high_pred = cache["predictions"][high.name][str(image_id)]
    return high.name, [low.name, mid.name, high.name], high_pred["detections"]


def coco_eval_predictions(
    annotation_path: str,
    image_ids: Sequence[int],
    predictions: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, float]]:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except Exception:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(annotation_path)
        if predictions:
            coco_dt = coco_gt.loadRes(list(predictions))
        else:
            # COCO.loadRes cannot load an empty list from memory in some versions.
            return {
                "map5095": 0.0,
                "map50": 0.0,
                "map75": 0.0,
                "map_small": 0.0,
                "map_medium": 0.0,
                "map_large": 0.0,
            }
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = list(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    return {
        "map5095": float(stats[0]),
        "map50": float(stats[1]),
        "map75": float(stats[2]),
        "map_small": float(stats[3]),
        "map_medium": float(stats[4]),
        "map_large": float(stats[5]),
    }


def to_coco_predictions(
    selected: Dict[int, List[Dict[str, Any]]],
    yolo_to_category: Dict[int, int],
) -> List[Dict[str, Any]]:
    rows = []
    for image_id, detections in selected.items():
        for det in detections:
            cls_id = int(det["class_id"])
            if cls_id not in yolo_to_category:
                continue
            x1, y1, x2, y2 = [float(v) for v in det["xyxy"]]
            rows.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(yolo_to_category[cls_id]),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(det["score"]),
                }
            )
    return rows


def aggregate_proxy(selected: Dict[int, List[Dict[str, Any]]], gt_by_image: Dict[int, List[Dict[str, Any]]]) -> Dict[str, float]:
    totals = {"tp50": 0.0, "fp50": 0.0, "fn50": 0.0, "gt": 0.0, "det": 0.0}
    for image_id, detections in selected.items():
        gts = gt_by_image.get(image_id, [])
        proxy = match_iou50(detections, gts)
        totals["tp50"] += proxy["tp50"]
        totals["fp50"] += proxy["fp50"]
        totals["fn50"] += proxy["fn50"]
        totals["gt"] += len(gts)
        totals["det"] += len(detections)
    precision = totals["tp50"] / max(totals["tp50"] + totals["fp50"], 1.0)
    recall = totals["tp50"] / max(totals["gt"], 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision50_proxy": precision, "recall50_proxy": recall, "f1_50_proxy": f1, **totals}


def profile_by_name(profiles: Sequence[Profile]) -> Dict[str, Profile]:
    return {profile.name: profile for profile in profiles}


def generate_policy_specs(profiles: Sequence[Profile]) -> List[Dict[str, Any]]:
    ordered = sorted(profiles, key=lambda p: p.imgsz)
    specs: List[Dict[str, Any]] = [{"kind": "static", "name": f"static_{p.name}", "profiles": [p.name]} for p in profiles]
    by_size = {p.imgsz: p for p in profiles}
    conf_thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80]
    min_dets = [0, 1, 2, 3]
    if 576 in by_size and 640 in by_size:
        for conf_thr in conf_thresholds:
            for min_det in min_dets:
                specs.append(
                    {
                        "kind": "repair2",
                        "name": f"repair_{by_size[576].name}_to_{by_size[640].name}_conf{conf_thr:.2f}_det{min_det}",
                        "first": by_size[576].name,
                        "fallback": by_size[640].name,
                        "conf_thr": conf_thr,
                        "min_det": min_det,
                    }
                )
    if 512 in by_size and 576 in by_size:
        for conf_thr in conf_thresholds:
            for min_det in min_dets:
                specs.append(
                    {
                        "kind": "repair2",
                        "name": f"repair_{by_size[512].name}_to_{by_size[576].name}_conf{conf_thr:.2f}_det{min_det}",
                        "first": by_size[512].name,
                        "fallback": by_size[576].name,
                        "conf_thr": conf_thr,
                        "min_det": min_det,
                    }
                )
    if 512 in by_size and 576 in by_size and 640 in by_size:
        for low_thr in [0.35, 0.40, 0.45]:
            for mid_thr in [0.35, 0.40, 0.45]:
                for min_det in min_dets:
                    specs.append(
                        {
                            "kind": "repair3",
                            "name": f"repair_{by_size[512].name}_{by_size[576].name}_{by_size[640].name}_conf{low_thr:.2f}_{mid_thr:.2f}_det{min_det}",
                            "low": by_size[512].name,
                            "mid": by_size[576].name,
                            "high": by_size[640].name,
                            "low_conf_thr": low_thr,
                            "mid_conf_thr": mid_thr,
                            "min_det": min_det,
                        }
                    )
    return specs


def evaluate_policy(
    spec: Dict[str, Any],
    profiles: Sequence[Profile],
    cache: Dict[str, Any],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    profiles_by_name = profile_by_name(profiles)
    image_ids = [int(item["image_id"]) for item in metadata["images"]]
    selected: Dict[int, List[Dict[str, Any]]] = {}
    final_counts = {profile.name: 0 for profile in profiles}
    attempted_counts = {profile.name: 0 for profile in profiles}
    latencies = []
    attempts_per_image = []
    for image_id in image_ids:
        if spec["kind"] == "static":
            p = profiles_by_name[spec["profiles"][0]]
            final_name, attempted, detections = policy_static(p, image_id, cache)
        elif spec["kind"] == "repair2":
            final_name, attempted, detections = policy_repair(
                profiles_by_name[spec["first"]],
                profiles_by_name[spec["fallback"]],
                image_id,
                cache,
                float(spec["conf_thr"]),
                int(spec["min_det"]),
            )
        elif spec["kind"] == "repair3":
            final_name, attempted, detections = policy_three_stage(
                profiles_by_name[spec["low"]],
                profiles_by_name[spec["mid"]],
                profiles_by_name[spec["high"]],
                image_id,
                cache,
                float(spec["low_conf_thr"]),
                float(spec["mid_conf_thr"]),
                int(spec["min_det"]),
            )
        else:
            raise ValueError(f"unknown policy kind: {spec['kind']}")
        selected[image_id] = detections
        final_counts[final_name] += 1
        for name in attempted:
            attempted_counts[name] += 1
        latencies.append(sum(profiles_by_name[name].native_ms for name in attempted))
        attempts_per_image.append(len(attempted))
    coco_predictions = to_coco_predictions(selected, {int(k): int(v) for k, v in metadata["yolo_to_category"].items()})
    coco_metrics = coco_eval_predictions(metadata["annotation_path"], image_ids, coco_predictions)
    proxy = aggregate_proxy(selected, {int(k): v for k, v in metadata["gt_by_image"].items()})
    mean_ms = statistics.fmean(latencies) if latencies else 0.0
    p95_ms = sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)] if latencies else 0.0
    return {
        "name": spec["name"],
        "kind": spec["kind"],
        "spec": spec,
        "images": len(image_ids),
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
        "mean_attempts": statistics.fmean(attempts_per_image) if attempts_per_image else 0.0,
        "final_counts": final_counts,
        "attempted_counts": attempted_counts,
        "coco": coco_metrics,
        "proxy": proxy,
        "coco_prediction_count": len(coco_predictions),
    }


def annotate_decisions(results: List[Dict[str, Any]], profiles: Sequence[Profile]) -> None:
    static_640 = next((row for row in results if row["name"] in {"static_p640", "static_640"}), None)
    if static_640 is None:
        static_640 = max((row for row in results if row["kind"] == "static"), key=lambda r: r["mean_ms"], default=None)
    if static_640 is None:
        return
    base_map50 = (static_640.get("coco") or {}).get("map50")
    base_map5095 = (static_640.get("coco") or {}).get("map5095")
    base_ms = static_640["mean_ms"]
    for row in results:
        coco = row.get("coco") or {}
        row["speedup_vs_640"] = base_ms / row["mean_ms"] if row["mean_ms"] > 0 else 0.0
        if base_map50 is not None and "map50" in coco:
            row["map50_loss_vs_640"] = float(base_map50) - float(coco["map50"])
        else:
            row["map50_loss_vs_640"] = None
        if base_map5095 is not None and "map5095" in coco:
            row["map5095_loss_vs_640"] = float(base_map5095) - float(coco["map5095"])
        else:
            row["map5095_loss_vs_640"] = None
        loss50 = row["map50_loss_vs_640"]
        loss95 = row["map5095_loss_vs_640"]
        speedup = row["speedup_vs_640"]
        if loss50 is None or loss95 is None:
            row["gate"] = "proxy_only"
        elif loss50 <= 0.010 and loss95 <= 0.015 and speedup >= 1.25:
            row["gate"] = "pass_strict"
        elif loss50 <= 0.015 and loss95 <= 0.015 and speedup >= 1.35:
            row["gate"] = "pass_speed_tradeoff"
        else:
            row["gate"] = "fail"


def select_top(results: List[Dict[str, Any]], n: int = 12) -> List[Dict[str, Any]]:
    gate_rank = {"pass_strict": 0, "pass_speed_tradeoff": 1, "proxy_only": 2, "fail": 3}
    static_rows = sorted([row for row in results if row["kind"] == "static"], key=lambda r: r["mean_ms"], reverse=True)
    ranked = sorted(
        results,
        key=lambda r: (
            gate_rank.get(str(r.get("gate")), 9),
            -(r.get("speedup_vs_640") or 0.0),
            r.get("map50_loss_vs_640") if r.get("map50_loss_vs_640") is not None else 999.0,
        ),
    )
    selected: List[Dict[str, Any]] = []
    seen = set()
    for row in static_rows + ranked:
        if row["name"] in seen:
            continue
        selected.append(row)
        seen.add(row["name"])
        if len(selected) >= n:
            break
    return selected


def render_markdown(args: argparse.Namespace, profiles: Sequence[Profile], top_rows: Sequence[Dict[str, Any]], all_rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "# Adaptive Multi-Profile Policy Exploration",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Scope",
        "",
        f"- Dataset: `{args.data}`",
        f"- Limit: `{args.limit if args.limit else 'all'}`",
        f"- Prediction confidence threshold for COCO AP export: `{args.conf}`",
        f"- Prediction NMS IoU threshold: `{args.iou}`",
        "",
        "## Profiles",
        "",
        "| Profile | Model | Image Size | Native ms/frame |",
        "|---|---|---:|---:|",
    ]
    for profile in profiles:
        lines.append(f"| {profile.name} | `{profile.model}` | {profile.imgsz} | {profile.native_ms:.3f} |")
    lines.extend(
        [
            "",
            "## Top Policies",
            "",
            "| Policy | Gate | mAP50 | mAP50-95 | Loss mAP50 | Loss mAP50-95 | Mean ms | FPS | Speedup vs 640 | Mean attempts | Final profile counts |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in top_rows:
        coco = row.get("coco") or {}
        final_counts = ", ".join(f"{k}:{v}" for k, v in row["final_counts"].items() if v)
        lines.append(
            "| {name} | {gate} | {map50:.4f} | {map5095:.4f} | {loss50} | {loss95} | {mean_ms:.3f} | {fps:.2f} | {speedup:.3f}x | {attempts:.2f} | {counts} |".format(
                name=row["name"],
                gate=row.get("gate", ""),
                map50=float(coco.get("map50", 0.0)),
                map5095=float(coco.get("map5095", 0.0)),
                loss50="-" if row.get("map50_loss_vs_640") is None else f"{row['map50_loss_vs_640']:.4f}",
                loss95="-" if row.get("map5095_loss_vs_640") is None else f"{row['map5095_loss_vs_640']:.4f}",
                mean_ms=row["mean_ms"],
                fps=row["fps"],
                speedup=row.get("speedup_vs_640", 0.0),
                attempts=row["mean_attempts"],
                counts=final_counts or "-",
            )
        )
    gates = {}
    for row in all_rows:
        gates[row.get("gate", "unknown")] = gates.get(row.get("gate", "unknown"), 0) + 1
    lines.extend(
        [
            "",
            "## Decision Readout",
            "",
            f"- Policies evaluated: `{len(all_rows)}`.",
            f"- Gate distribution: `{gates}`.",
            "- `pass_strict` means mAP50 loss <= 0.010, mAP50-95 loss <= 0.015, and speedup vs 640 >= 1.25x.",
            "- `pass_speed_tradeoff` means mAP50 loss <= 0.015, mAP50-95 loss <= 0.015, and speedup vs 640 >= 1.35x.",
            "",
            "## Evidence",
            "",
            f"- Cache JSON: `{args.cache_json}`",
            f"- Policy JSON: `{args.json}`",
            f"- Policy CSV: `{args.csv}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    profiles = [parse_profile(spec) for spec in args.profile]
    images, data = list_images(data_yaml, args.limit)
    yaml_names = normalize_names(data.get("names"))
    annotation_path = find_annotations(data_yaml, data)
    metadata = load_coco_metadata(annotation_path, images, yaml_names)

    cache_path = Path(args.cache_json)
    if args.reuse_cache and cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        cache = run_predictions(profiles, metadata["images"], metadata["gt_by_image"], args)
        write_json(cache_path, cache)

    specs = generate_policy_specs(profiles)
    results = [evaluate_policy(spec, profiles, cache, metadata) for spec in specs]
    annotate_decisions(results, profiles)
    top_rows = select_top(results)
    output = {
        "created_at": time.strftime("%F %T"),
        "data": args.data,
        "limit": args.limit,
        "profiles": [profile.__dict__ for profile in profiles],
        "policies_evaluated": len(results),
        "top_policies": top_rows,
        "all_policies": sorted(results, key=lambda r: r["name"]),
        "cache_json": args.cache_json,
        "csv": args.csv,
        "md": args.md,
    }
    write_json(args.json, output)
    csv_rows = []
    for row in results:
        coco = row.get("coco") or {}
        proxy = row.get("proxy") or {}
        csv_rows.append(
            {
                "policy": row["name"],
                "kind": row["kind"],
                "gate": row.get("gate", ""),
                "map50": coco.get("map50", ""),
                "map5095": coco.get("map5095", ""),
                "map50_loss_vs_640": row.get("map50_loss_vs_640", ""),
                "map5095_loss_vs_640": row.get("map5095_loss_vs_640", ""),
                "mean_ms": row["mean_ms"],
                "p95_ms": row["p95_ms"],
                "fps": row["fps"],
                "speedup_vs_640": row.get("speedup_vs_640", ""),
                "mean_attempts": row["mean_attempts"],
                "final_counts": json.dumps(row["final_counts"], ensure_ascii=False),
                "attempted_counts": json.dumps(row["attempted_counts"], ensure_ascii=False),
                "precision50_proxy": proxy.get("precision50_proxy", ""),
                "recall50_proxy": proxy.get("recall50_proxy", ""),
                "f1_50_proxy": proxy.get("f1_50_proxy", ""),
                "coco_prediction_count": row["coco_prediction_count"],
            }
        )
    append_csv(args.csv, sorted(csv_rows, key=lambda r: (str(r["gate"]), -float(r["speedup_vs_640"] or 0.0))))
    md = render_markdown(args, profiles, top_rows, results)
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text(md, encoding="utf-8")
    print(f"images: {len(metadata['images'])}")
    print(f"policies: {len(results)}")
    print(f"wrote cache: {args.cache_json}")
    print(f"wrote json: {args.json}")
    print(f"wrote csv: {args.csv}")
    print(f"wrote md: {args.md}")


if __name__ == "__main__":
    main()

