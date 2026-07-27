from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.analysis.adaptive_profile_policy import find_annotations, list_images, normalize_names, read_yaml
from src.pipeline.video_pipeline import letterbox_meta, to_nchw_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump COCO image tensors and image_id metadata for native NCNN prediction")
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--preprocess",
        choices=["bgr_letterbox", "yuv420p_direct_nearest_uv"],
        default="bgr_letterbox",
        help="Tensor preprocessing path. yuv420p_direct_nearest_uv mirrors the native video YUV420p direct candidate.",
    )
    parser.add_argument("--out-bin", default="results/ablation/r4_coco500_img640_tensors.bin")
    parser.add_argument("--json", default="results/json/r4_coco500_img640_tensors.json")
    return parser.parse_args()


def load_coco_records(annotation_path: Path, image_paths: Sequence[Path]) -> Dict[Path, Dict[str, Any]]:
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    by_name = {Path(str(item["file_name"])).name: item for item in coco.get("images", [])}
    out: Dict[Path, Dict[str, Any]] = {}
    for path in image_paths:
        record = by_name.get(path.name)
        if record is None:
            raise KeyError(f"image not found in COCO annotations: {path}")
        out[path] = record
    return out


def dump_tensor_bgr_letterbox(frame: np.ndarray, size: int) -> Tuple[np.ndarray, Dict[str, float]]:
    letterboxed, gain, pad_x, pad_y = letterbox_meta(frame, size)
    tensor = to_nchw_rgb(letterboxed)[0].astype(np.float32, copy=False)
    meta = {
        "orig_h": int(frame.shape[0]),
        "orig_w": int(frame.shape[1]),
        "gain": float(gain),
        "pad_x": float(pad_x),
        "pad_y": float(pad_y),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "mean": float(tensor.mean()),
    }
    return np.ascontiguousarray(tensor), meta


def _resize_plan(width: int, height: int, size: int) -> Dict[str, Any]:
    gain = min(float(size) / float(height), float(size) / float(width))
    new_w = int(round(width * gain))
    new_h = int(round(height * gain))
    pad_x = (size - new_w) / 2.0
    pad_y = (size - new_h) / 2.0
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))
    scale_x = float(width) / float(new_w)
    scale_y = float(height) / float(new_h)
    xs = []
    ys = []
    for x in range(new_w):
        src_x = (float(x) + 0.5) * scale_x - 0.5
        src_x = min(max(src_x, 0.0), float(width - 1))
        x0 = int(np.floor(src_x))
        xs.append((x0, min(x0 + 1, width - 1), float(src_x - x0)))
    for y in range(new_h):
        src_y = (float(y) + 0.5) * scale_y - 0.5
        src_y = min(max(src_y, 0.0), float(height - 1))
        y0 = int(np.floor(src_y))
        ys.append((y0, min(y0 + 1, height - 1), float(src_y - y0)))
    return {
        "gain": gain,
        "new_w": new_w,
        "new_h": new_h,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "left": left,
        "top": top,
        "xs": xs,
        "ys": ys,
    }


def _i420_planes_from_bgr(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = frame.shape[:2]
    even_h = h if h % 2 == 0 else h + 1
    even_w = w if w % 2 == 0 else w + 1
    if even_h != h or even_w != w:
        padded = np.empty((even_h, even_w, 3), dtype=np.uint8)
        padded[:h, :w] = frame
        if even_h != h:
            padded[h:, :w] = frame[h - 1 : h, :]
        if even_w != w:
            padded[:, w:] = padded[:, w - 1 : w]
        frame = padded
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y_count = even_h * even_w
    uv_count = (even_h // 2) * (even_w // 2)
    y_plane = yuv[:y_count].reshape(even_h, even_w)
    u_plane = yuv[y_count : y_count + uv_count].reshape(even_h // 2, even_w // 2)
    v_plane = yuv[y_count + uv_count : y_count + uv_count * 2].reshape(even_h // 2, even_w // 2)
    return y_plane, u_plane, v_plane


def dump_tensor_yuv420p_direct_nearest_uv(frame: np.ndarray, size: int) -> Tuple[np.ndarray, Dict[str, float]]:
    height, width = frame.shape[:2]
    plan = _resize_plan(width, height, size)
    y_plane, u_plane, v_plane = _i420_planes_from_bgr(frame)
    uv_h, uv_w = u_plane.shape
    tensor = np.full((3, size, size), 114.0 / 255.0, dtype=np.float32)

    new_w = int(plan["new_w"])
    new_h = int(plan["new_h"])
    y_roi = cv2.resize(y_plane[:height, :width], (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    x0 = np.asarray([item[0] for item in plan["xs"]], dtype=np.int32)
    y0 = np.asarray([item[0] for item in plan["ys"]], dtype=np.int32)
    uv_x = np.clip(x0 >> 1, 0, uv_w - 1)
    uv_y = np.clip(y0 >> 1, 0, uv_h - 1)
    u_roi = u_plane[uv_y[:, None], uv_x[None, :]].astype(np.float32)
    v_roi = v_plane[uv_y[:, None], uv_x[None, :]].astype(np.float32)

    uu = u_roi - 128.0
    vv = v_roi - 128.0
    y_scaled = 1.16438356 * (y_roi - 16.0)
    r = np.clip(y_scaled + 1.59602678 * vv, 0.0, 255.0)
    g = np.clip(y_scaled - 0.39176229 * uu - 0.81296765 * vv, 0.0, 255.0)
    b = np.clip(y_scaled + 2.01723214 * uu, 0.0, 255.0)
    top = int(plan["top"])
    left = int(plan["left"])
    tensor[0, top : top + new_h, left : left + new_w] = r / 255.0
    tensor[1, top : top + new_h, left : left + new_w] = g / 255.0
    tensor[2, top : top + new_h, left : left + new_w] = b / 255.0

    meta = {
        "orig_h": int(height),
        "orig_w": int(width),
        "gain": float(plan["gain"]),
        "pad_x": float(plan["pad_x"]),
        "pad_y": float(plan["pad_y"]),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "mean": float(tensor.mean()),
    }
    return np.ascontiguousarray(tensor), meta


def dump_tensor(frame: np.ndarray, size: int, preprocess: str) -> Tuple[np.ndarray, Dict[str, float]]:
    if preprocess == "bgr_letterbox":
        return dump_tensor_bgr_letterbox(frame, size)
    if preprocess == "yuv420p_direct_nearest_uv":
        return dump_tensor_yuv420p_direct_nearest_uv(frame, size)
    raise ValueError(f"unsupported preprocess: {preprocess}")


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    images, data = list_images(data_yaml, args.limit)
    names = normalize_names(data.get("names", {}))
    annotation_path = find_annotations(data_yaml, data)
    records = load_coco_records(annotation_path, images)

    rows: List[Dict[str, Any]] = []
    out_bin = Path(args.out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        f.write(struct.pack("<IIIII", 0x4E54454E, len(images), args.imgsz, args.imgsz, 3))
        for index, image in enumerate(images):
            frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(f"could not read image: {image}")
            tensor, meta = dump_tensor(frame, args.imgsz, args.preprocess)
            record = records[image]
            f.write(tensor.tobytes())
            rows.append(
                {
                    "index": index,
                    "image": str(image),
                    "source": str(image),
                    "image_id": int(record["id"]),
                    "file_name": str(record.get("file_name", image.name)),
                    **meta,
                }
            )
            if (index + 1) % 500 == 0:
                print(f"dumped {index + 1}/{len(images)}")

    report = {
        "timestamp": time.strftime("%F %T"),
        "data": str(data_yaml),
        "annotation_path": str(annotation_path),
        "imgsz": args.imgsz,
        "preprocess": args.preprocess,
        "images": len(rows),
        "out_bin": str(out_bin),
        "tensor_shape": [3, args.imgsz, args.imgsz],
        "names": names,
        "rows": rows,
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"coco tensor bin: {out_bin}")
    print(f"coco tensor json: {out_json}")
    print(f"images: {len(rows)}")


if __name__ == "__main__":
    main()

