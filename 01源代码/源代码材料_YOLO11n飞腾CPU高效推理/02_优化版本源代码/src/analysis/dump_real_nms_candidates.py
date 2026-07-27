from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from src.pipeline.video_pipeline import OrtRunner, letterbox_meta, scale_boxes, to_nchw_rgb, xywh_to_xyxy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump real YOLO NMS candidates from ORT raw outputs")
    parser.add_argument("--model", default="models/onnx/yolo11n_640.onnx")
    parser.add_argument("--image-list", default="datasets/coco2017/subsets/val2017_500.txt")
    parser.add_argument("--image-glob", default="datasets/coco2017/images/val2017/*.jpg")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--topk", type=int, default=1200)
    parser.add_argument("--out-bin", default="results/ablation/real_nms_candidates.bin")
    parser.add_argument("--json", default="results/json/real_nms_candidates.json")
    return parser.parse_args()


def load_images(image_list: str, image_glob: str, limit: int) -> List[Path]:
    p = Path(image_list)
    images: List[Path] = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ip = Path(line)
            if not ip.exists():
                ip = p.parent / line
            if ip.exists():
                images.append(ip)
            if limit and len(images) >= limit:
                break
    if not images:
        images = sorted(Path(".").glob(image_glob))[: limit if limit else None]
    if not images:
        raise FileNotFoundError(f"no images found from {image_list} or {image_glob}")
    return images[:limit] if limit else images


def candidates_from_output(
    output: np.ndarray,
    orig_shape: Tuple[int, int],
    gain: float,
    pad_x: float,
    pad_y: float,
    conf: float,
    topk: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = np.squeeze(np.asarray(output, dtype=np.float32))
    if pred.ndim != 2:
        raise ValueError(f"unexpected output shape: {pred.shape}")
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    boxes = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids].astype(np.float32)
    mask = scores >= conf
    boxes = boxes[mask].astype(np.float32, copy=True)
    scores = scores[mask]
    class_ids = class_ids[mask]
    if scores.size > topk:
        keep = np.argpartition(-scores, topk - 1)[:topk]
        order = keep[np.argsort(-scores[keep])]
        boxes = boxes[order]
        scores = scores[order]
        class_ids = class_ids[order]
    else:
        order = np.argsort(-scores)
        boxes = boxes[order]
        scores = scores[order]
        class_ids = class_ids[order]
    boxes = xywh_to_xyxy(boxes)
    boxes = scale_boxes(boxes, orig_shape, gain, pad_x, pad_y)
    return boxes.astype(np.float32), scores.astype(np.float32), class_ids.astype(np.int32)


def write_binary(path: Path, samples: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<II", 0x504E4D53, len(samples)))  # PNMS
        for sample in samples:
            boxes = sample["boxes"]
            scores = sample["scores"]
            classes = sample["classes"]
            n = int(scores.shape[0])
            f.write(struct.pack("<I", n))
            f.write(np.ascontiguousarray(boxes, dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(scores, dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(classes, dtype=np.int32).tobytes())


def main() -> None:
    args = parse_args()
    images = load_images(args.image_list, args.image_glob, args.limit)
    runner = OrtRunner(args.model, args.threads)
    samples: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    for image_path in images:
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        letterboxed, gain, pad_x, pad_y = letterbox_meta(frame, args.imgsz)
        outputs = runner.infer(to_nchw_rgb(letterboxed))
        boxes, scores, classes = candidates_from_output(outputs[0], frame.shape[:2], gain, pad_x, pad_y, args.conf, args.topk)
        samples.append({"image": str(image_path), "boxes": boxes, "scores": scores, "classes": classes})
        rows.append(
            {
                "image": str(image_path),
                "candidates": int(scores.shape[0]),
                "score_max": float(scores.max()) if scores.size else 0.0,
                "score_min": float(scores.min()) if scores.size else 0.0,
            }
        )
    write_binary(Path(args.out_bin), samples)
    report = {
        "timestamp": time.strftime("%F %T"),
        "model": args.model,
        "images": len(samples),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "topk": args.topk,
        "out_bin": args.out_bin,
        "candidate_mean": float(np.mean([r["candidates"] for r in rows])) if rows else 0.0,
        "candidate_max": max([r["candidates"] for r in rows], default=0),
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"candidate bin: {args.out_bin}")
    print(f"candidate json: {args.json}")
    print(f"images: {report['images']}, mean candidates: {report['candidate_mean']:.1f}")


if __name__ == "__main__":
    main()

