from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
import yaml

from src.common.metrics import append_csv, environment_snapshot, model_size_mb, now_id, write_json


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COCO80_TO_91 = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stable direct ONNX COCO evaluator for D3 exported YOLO artifacts")
    parser.add_argument("--model", required=True, help="ONNX model path")
    parser.add_argument("--data", required=True, help="COCO-style Ultralytics data yaml")
    parser.add_argument("--ann", default="", help="COCO instances json; default: <data path>/annotations/instances_val2017.json")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--split", default="val")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="Optional max images for smoke tests")
    parser.add_argument("--providers", default="CPUExecutionProvider")
    parser.add_argument("--intra-op-threads", type=int, default=1)
    parser.add_argument("--inter-op-threads", type=int, default=1)
    parser.add_argument("--progress", type=int, default=100)
    parser.add_argument("--name", default="")
    parser.add_argument("--pred-json", default="")
    parser.add_argument("--json", default="results/json/d3_export_coco_eval.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_export_coco_eval.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def as_path(value: str, base: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else base / p


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_images(data_yaml: Path, split: str, limit: int = 0) -> Tuple[Path, List[Path]]:
    data = load_yaml(data_yaml)
    root = as_path(str(data.get("path", data_yaml.parent)), data_yaml.parent)
    raw_split = data.get(split)
    if raw_split is None:
        raise KeyError(f"split {split!r} not found in {data_yaml}")
    split_path = as_path(str(raw_split), root)

    if split_path.is_file():
        images: List[Path] = []
        with split_path.open("r", encoding="utf-8") as f:
            for line in f:
                item = line.strip()
                if not item:
                    continue
                images.append(as_path(item, root))
    elif split_path.is_dir():
        images = sorted(p for p in split_path.rglob("*") if p.suffix.lower() in IMG_EXTS)
    else:
        raise FileNotFoundError(f"cannot resolve split path: {split_path}")

    if limit > 0:
        images = images[:limit]
    return root, images


def default_ann_path(root: Path) -> Path:
    return root / "annotations" / "instances_val2017.json"


def image_id_from_path(path: Path) -> int:
    return int(path.stem)


def letterbox(
    image: np.ndarray,
    new_shape: int,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    shape = image.shape[:2]  # h, w
    ratio = min(float(new_shape) / shape[0], float(new_shape) / shape[1])
    new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (shape[1], shape[0]) != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, ratio, (dw, dh)


def preprocess(image_bgr: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    padded, ratio, pad = letterbox(image_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return chw[None], ratio, pad


def scale_xyxy_to_original(
    boxes: np.ndarray,
    ratio: float,
    pad: Tuple[float, float],
    orig_shape: Tuple[int, int],
) -> np.ndarray:
    boxes = boxes.copy()
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes[:, :4] /= ratio
    h, w = orig_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    return out


def create_session(model: Path, providers: Sequence[str], intra: int, inter: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra
    options.inter_op_num_threads = inter
    available = set(ort.get_available_providers())
    selected = [p for p in providers if p in available]
    if not selected:
        selected = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model), sess_options=options, providers=selected)


def run_nms(output: np.ndarray, conf: float, iou: float, max_det: int) -> np.ndarray:
    import torch
    from ultralytics.utils.ops import non_max_suppression

    pred = output
    if pred.ndim != 3:
        raise ValueError(f"expected ONNX output rank 3, got {pred.shape}")
    if pred.shape[1] != 84 and pred.shape[2] == 84:
        pred = pred.transpose(0, 2, 1)
    tensor = torch.from_numpy(pred.astype(np.float32, copy=False))
    det = non_max_suppression(
        tensor,
        conf_thres=conf,
        iou_thres=iou,
        nc=80,
        multi_label=True,
        agnostic=False,
        max_det=max_det,
        max_time_img=10.0,
    )[0]
    return det.cpu().numpy() if len(det) else np.zeros((0, 6), dtype=np.float32)


def coco_results_for_image(
    image_path: Path,
    session: Any,
    input_name: str,
    output_name: str | None,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    start_read = time.perf_counter()
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"failed to read image: {image_path}")
    read_ms = (time.perf_counter() - start_read) * 1000.0
    orig_shape = image.shape[:2]

    start_pre = time.perf_counter()
    batch, ratio, pad = preprocess(image, imgsz)
    pre_ms = (time.perf_counter() - start_pre) * 1000.0

    start_inf = time.perf_counter()
    outputs = session.run([output_name] if output_name else None, {input_name: batch})
    inf_ms = (time.perf_counter() - start_inf) * 1000.0

    start_post = time.perf_counter()
    det = run_nms(outputs[0], conf=conf, iou=iou, max_det=max_det)
    results: List[Dict[str, Any]] = []
    if len(det):
        boxes = scale_xyxy_to_original(det[:, :4], ratio, pad, orig_shape)
        boxes_xywh = xyxy_to_xywh(boxes)
        image_id = image_id_from_path(image_path)
        for box, score, cls in zip(boxes_xywh, det[:, 4], det[:, 5]):
            w = float(box[2])
            h = float(box[3])
            if w <= 0 or h <= 0:
                continue
            cls_idx = int(cls)
            if not 0 <= cls_idx < len(COCO80_TO_91):
                continue
            results.append(
                {
                    "image_id": image_id,
                    "category_id": COCO80_TO_91[cls_idx],
                    "bbox": [round(float(box[0]), 3), round(float(box[1]), 3), round(w, 3), round(h, 3)],
                    "score": round(float(score), 6),
                }
            )
    post_ms = (time.perf_counter() - start_post) * 1000.0
    return results, {"read": read_ms, "preprocess": pre_ms, "inference": inf_ms, "postprocess": post_ms}


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return float(sum(vals) / len(vals)) if vals else 0.0


def evaluate_coco(ann_path: Path, predictions: List[Dict[str, Any]], image_ids: List[int]) -> Dict[str, Any]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(ann_path))
    if not predictions:
        return {"map5095": 0.0, "map50": 0.0, "map75": 0.0, "ar100": 0.0, "stats": [0.0] * 12}
    coco_dt = coco_gt.loadRes(predictions)
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = [float(x) for x in evaluator.stats]
    return {
        "map5095": stats[0],
        "map50": stats[1],
        "map75": stats[2],
        "ar100": stats[8],
        "stats": stats,
    }


def write_prediction_json(path: Path, predictions: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 Direct Export COCO Evaluation",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Model: `{report['model']}`",
        f"- Data: `{report['data']}`",
        f"- Annotation: `{report['ann']}`",
        f"- Images: `{report['images']}`",
        f"- ImgSz: `{report['imgsz']}`",
        f"- Conf / IoU / max_det: `{report['conf']}` / `{report['iou']}` / `{report['max_det']}`",
        "",
        "## Metrics",
        "",
        f"- mAP50: `{report['map50']:.6f}`",
        f"- mAP50-95: `{report['map5095']:.6f}`",
        f"- mAP75: `{report['map75']:.6f}`",
        f"- AR100: `{report['ar100']:.6f}`",
        "",
        "## Speed",
        "",
        f"- Preprocess ms/image: `{report['speed']['preprocess']:.4f}`",
        f"- Inference ms/image: `{report['speed']['inference']:.4f}`",
        f"- Postprocess ms/image: `{report['speed']['postprocess']:.4f}`",
        f"- Total ms/image: `{report['speed']['total']:.4f}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    run_id = now_id()
    data_yaml = Path(args.data)
    root, images = resolve_images(data_yaml, args.split, args.limit)
    ann_path = Path(args.ann) if args.ann else default_ann_path(root)
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    session = create_session(Path(args.model), providers, args.intra_op_threads, args.inter_op_threads)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name if session.get_outputs() else None

    all_predictions: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, float]] = []
    for idx, image_path in enumerate(images, start=1):
        preds, timing = coco_results_for_image(
            image_path,
            session,
            input_name,
            output_name,
            args.imgsz,
            args.conf,
            args.iou,
            args.max_det,
        )
        all_predictions.extend(preds)
        timing_rows.append(timing)
        if args.progress > 0 and (idx % args.progress == 0 or idx == len(images)):
            print(f"processed {idx}/{len(images)} images, predictions={len(all_predictions)}")

    image_ids = [image_id_from_path(p) for p in images]
    metrics = evaluate_coco(ann_path, all_predictions, image_ids)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    speed = {
        "read": mean(row["read"] for row in timing_rows),
        "preprocess": mean(row["preprocess"] for row in timing_rows),
        "inference": mean(row["inference"] for row in timing_rows),
        "postprocess": mean(row["postprocess"] for row in timing_rows),
    }
    speed["total"] = speed["preprocess"] + speed["inference"] + speed["postprocess"]
    name = args.name or Path(args.model).stem
    pred_json = Path(args.pred_json or f"results/predictions/{name}_coco_predictions.json")
    write_prediction_json(pred_json, all_predictions)

    report = {
        "timestamp": time.strftime("%F %T"),
        "run_id": run_id,
        "name": name,
        "model": args.model,
        "engine": "onnxruntime_direct",
        "data": args.data,
        "ann": str(ann_path),
        "split": args.split,
        "images": len(images),
        "predictions": len(all_predictions),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "providers": session.get_providers(),
        "input_name": input_name,
        "output_name": output_name,
        "map50": metrics["map50"],
        "map5095": metrics["map5095"],
        "map75": metrics["map75"],
        "ar100": metrics["ar100"],
        "coco_stats": metrics["stats"],
        "speed": speed,
        "elapsed_ms": elapsed_ms,
        "prediction_json": str(pred_json),
        "environment": environment_snapshot(),
    }
    write_json(args.json, report)
    if args.md:
        write_md(Path(args.md), report)

    append_csv(
        args.csv,
        [
            {
                "run_id": run_id,
                "timestamp": report["timestamp"],
                "model": args.model,
                "engine": "onnxruntime_direct",
                "precision": "fp32",
                "input_size": args.imgsz,
                "source": args.data,
                "threads": args.intra_op_threads,
                "affinity": "",
                "warmup": "",
                "iterations": len(images),
                "decode_ms": 0.0,
                "preprocess_ms": speed["preprocess"],
                "inference_ms": speed["inference"],
                "postprocess_ms": speed["postprocess"],
                "draw_ms": 0.0,
                "total_ms": speed["total"],
                "fps": 1000.0 / speed["total"] if speed["total"] > 0 else 0.0,
                "p50_ms": "",
                "p95_ms": "",
                "p99_ms": "",
                "map50": report["map50"],
                "map5095": report["map5095"],
                "model_size_mb": model_size_mb(args.model),
                "peak_mem_mb": "",
                "cpu_avg": "",
                "cpu_max": "",
                "notes": f"direct evaluator;predictions={len(all_predictions)};ann={ann_path}",
            }
        ],
    )
    print(f"mAP50: {report['map50']:.6f}")
    print(f"mAP50-95: {report['map5095']:.6f}")
    print(f"predictions: {len(all_predictions)}")
    print(f"wrote json: {args.json}")
    print(f"wrote csv: {args.csv}")


if __name__ == "__main__":
    main()

