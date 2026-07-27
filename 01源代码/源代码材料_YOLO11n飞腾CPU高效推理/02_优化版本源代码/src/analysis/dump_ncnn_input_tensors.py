from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from src.pipeline.video_pipeline import letterbox_meta, to_nchw_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump real preprocessed image/video tensors for native NCNN benchmarks")
    parser.add_argument("--source-video", default="")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--image-list", default="datasets/coco2017/subsets/val2017_500.txt")
    parser.add_argument("--image-glob", default="datasets/coco2017/images/val2017/*.jpg")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-bin", default="results/ablation/ncnn_real_input_tensors.bin")
    parser.add_argument("--json", default="results/json/ncnn_real_input_tensors.json")
    return parser.parse_args()


def load_images(image_list: str, image_glob: str, limit: int) -> List[Path]:
    list_path = Path(image_list)
    images: List[Path] = []
    if list_path.exists():
        for line in list_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            if not p.exists():
                p = list_path.parent / line
            if p.exists():
                images.append(p)
            if limit and len(images) >= limit:
                break
    if not images:
        images = sorted(Path(".").glob(image_glob))[: limit if limit else None]
    if not images:
        raise FileNotFoundError(f"no images found from {image_list} or {image_glob}")
    return images[:limit] if limit else images


def load_video_frames(source: str, limit: int, stride: int) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {source}")
    frames: List[Dict[str, Any]] = []
    frame_id = 0
    stride = max(1, stride)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id % stride == 0:
            frames.append({"frame_id": frame_id, "frame": frame})
            if limit and len(frames) >= limit:
                break
        frame_id += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {source}")
    return frames


def append_tensor(tensors: List[np.ndarray], rows: List[Dict[str, Any]], frame: np.ndarray, source: str, args: argparse.Namespace, extra: Dict[str, Any]) -> None:
    letterboxed, gain, pad_x, pad_y = letterbox_meta(frame, args.imgsz)
    tensor = to_nchw_rgb(letterboxed)[0].astype(np.float32, copy=False)
    tensors.append(np.ascontiguousarray(tensor))
    row = {
        "source": source,
        "orig_h": int(frame.shape[0]),
        "orig_w": int(frame.shape[1]),
        "gain": float(gain),
        "pad_x": float(pad_x),
        "pad_y": float(pad_y),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "mean": float(tensor.mean()),
    }
    row.update(extra)
    rows.append(row)


def main() -> None:
    args = parse_args()
    tensors: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []
    mode = "video" if args.source_video else "image"
    if args.source_video:
        for item in load_video_frames(args.source_video, args.limit, args.frame_stride):
            append_tensor(tensors, rows, item["frame"], args.source_video, args, {"frame_id": int(item["frame_id"])})
    else:
        images = load_images(args.image_list, args.image_glob, args.limit)
        for image in images:
            frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            append_tensor(tensors, rows, frame, str(image), args, {"image": str(image)})
    out_path = Path(args.out_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<IIIII", 0x4E54454E, len(tensors), args.imgsz, args.imgsz, 3))  # NTEN
        for tensor in tensors:
            f.write(tensor.tobytes())
    report = {
        "timestamp": time.strftime("%F %T"),
        "mode": mode,
        "images": len(tensors),
        "source_video": args.source_video,
        "frame_stride": args.frame_stride,
        "imgsz": args.imgsz,
        "out_bin": str(out_path),
        "tensor_shape": [3, args.imgsz, args.imgsz],
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"tensor bin: {args.out_bin}")
    print(f"tensor json: {args.json}")
    print(f"images: {len(tensors)}")


if __name__ == "__main__":
    main()

