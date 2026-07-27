from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.common.metrics import append_csv, latency_summary, model_size_mb, now_id, write_json


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end image/video pipeline benchmark")
    parser.add_argument("--engine", choices=["pytorch", "ort", "ncnn"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--nms-backend", choices=["numpy", "cpp"], default="numpy")
    parser.add_argument("--csv", default="results/raw_csv/pipeline_benchmark.csv")
    parser.add_argument("--json", default="results/json/pipeline_benchmark.json")
    parser.add_argument("--save-annotated", default="")
    return parser.parse_args()


def letterbox_meta(frame: np.ndarray, size: int) -> Tuple[np.ndarray, float, float, float]:
    h, w = frame.shape[:2]
    gain = min(size / h, size / w)
    new_w, new_h = int(round(w * gain)), int(round(h * gain))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - new_w) / 2.0
    pad_y = (size - new_h) / 2.0
    left, top = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, gain, pad_x, pad_y


def to_nchw_rgb(image: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def scale_boxes(boxes: np.ndarray, shape: Tuple[int, int], gain: float, pad_x: float, pad_y: float) -> np.ndarray:
    h, w = shape
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / gain
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
    return boxes


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-7
        order = rest[inter / union <= iou_thr]
    return keep


def postprocess_yolo_detect(
    outputs: Sequence[np.ndarray],
    orig_shape: Tuple[int, int],
    gain: float,
    pad_x: float,
    pad_y: float,
    conf_thr: float,
    iou_thr: float,
    nms_backend: str = "numpy",
) -> List[Dict[str, Any]]:
    pred = np.asarray(outputs[0])
    pred = np.squeeze(pred)
    if pred.ndim != 2:
        raise ValueError(f"unexpected YOLO output rank: {pred.shape}")
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    boxes = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    mask = scores >= conf_thr
    if not np.any(mask):
        return []
    boxes = xywh_to_xyxy(boxes[mask].astype(np.float32, copy=True))
    boxes = scale_boxes(boxes, orig_shape, gain, pad_x, pad_y)
    scores = scores[mask].astype(np.float32)
    class_ids = class_ids[mask].astype(np.int32)
    if nms_backend == "cpp":
        from src.cpp_postprocess.fast_nms import nms_cpp

        keep = nms_cpp(boxes, scores, iou_thr)
    else:
        keep = nms_numpy(boxes, scores, iou_thr)
    detections = []
    for i in keep:
        detections.append(
            {
                "xyxy": [float(v) for v in boxes[i]],
                "score": float(scores[i]),
                "class_id": int(class_ids[i]),
            }
        )
    return detections


def draw_detections(frame: np.ndarray, detections: Sequence[Dict[str, Any]]) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        label = f"{det['class_id']} {det['score']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (32, 180, 60), 2)
        cv2.putText(out, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (32, 180, 60), 1)
    return out


class OrtRunner:
    def __init__(self, model: str, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def warmup(self, tensor: np.ndarray, count: int) -> None:
        for _ in range(count):
            self.session.run(self.output_names, {self.input_name: tensor})

    def infer(self, tensor: np.ndarray) -> Sequence[np.ndarray]:
        return self.session.run(self.output_names, {self.input_name: tensor})


class UltralyticsRunner:
    def __init__(self, model: str, engine: str):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.engine = engine

    def warmup(self, frame: np.ndarray, imgsz: int, count: int) -> None:
        for _ in range(count):
            self.model.predict(frame, imgsz=imgsz, verbose=False, device="cpu")

    def infer(self, frame: np.ndarray, imgsz: int, conf: float, iou: float) -> List[Dict[str, Any]]:
        result = self.model.predict(frame, imgsz=imgsz, conf=conf, iou=iou, verbose=False, device="cpu")[0]
        detections = []
        boxes = result.boxes
        if boxes is None:
            return detections
        for xyxy, score, cls_id in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
            detections.append({"xyxy": [float(v) for v in xyxy], "score": float(score), "class_id": int(cls_id)})
        return detections


def open_writer(path: str, first_frame: np.ndarray, fps: float) -> Optional[cv2.VideoWriter]:
    if not path:
        return None
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in IMAGE_SUFFIXES:
        return None
    h, w = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(p), fourcc, fps if fps > 0 else 25.0, (w, h))


def source_is_image(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def main() -> None:
    args = parse_args()
    run_id = now_id()
    source = Path(args.source)
    rows: List[Dict[str, Any]] = []
    totals: List[float] = []
    infer_values: List[float] = []
    processed = 0
    last_detections: List[Dict[str, Any]] = []
    writer: Optional[cv2.VideoWriter] = None
    annotated_image: Optional[np.ndarray] = None

    if args.engine == "ort":
        runner: Any = OrtRunner(args.model, args.threads)
    else:
        runner = UltralyticsRunner(args.model, args.engine)

    if source_is_image(str(source)):
        frame = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"could not read image: {source}")
        frames = [(0.0, frame)]
        fps = 0.0
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"could not open video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            decode_ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                break
            frames.append((decode_ms, frame))
            if args.max_frames and len(frames) >= args.max_frames:
                break
        cap.release()

    if not frames:
        raise RuntimeError(f"no frames decoded from {source}")

    if args.engine == "ort":
        warm_frame = frames[0][1]
        warm_input, _, _, _ = letterbox_meta(warm_frame, args.imgsz)
        runner.warmup(to_nchw_rgb(warm_input), args.warmup)
    else:
        runner.warmup(frames[0][1], args.imgsz, args.warmup)

    for frame_id, (decode_ms, frame) in enumerate(frames):
        total_start = time.perf_counter()
        if args.engine == "ort":
            pre_start = time.perf_counter()
            letterboxed, gain, pad_x, pad_y = letterbox_meta(frame, args.imgsz)
            tensor = to_nchw_rgb(letterboxed)
            preprocess_ms = (time.perf_counter() - pre_start) * 1000.0
        else:
            preprocess_ms = 0.0

        infer_start = time.perf_counter()
        if args.engine == "ort":
            raw_outputs = runner.infer(tensor)
            inference_ms = (time.perf_counter() - infer_start) * 1000.0
            post_start = time.perf_counter()
            detections = postprocess_yolo_detect(
                raw_outputs,
                frame.shape[:2],
                gain,
                pad_x,
                pad_y,
                args.conf,
                args.iou,
                args.nms_backend,
            )
            postprocess_ms = (time.perf_counter() - post_start) * 1000.0
        else:
            detections = runner.infer(frame, args.imgsz, args.conf, args.iou)
            inference_ms = (time.perf_counter() - infer_start) * 1000.0
            postprocess_ms = 0.0

        draw_start = time.perf_counter()
        annotated = draw_detections(frame, detections)
        draw_ms = (time.perf_counter() - draw_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0 + decode_ms

        if writer is None and args.save_annotated and not source_is_image(args.save_annotated):
            writer = open_writer(args.save_annotated, annotated, fps)
        if writer is not None:
            writer.write(annotated)
        annotated_image = annotated
        last_detections = detections

        totals.append(total_ms)
        infer_values.append(inference_ms)
        processed += 1
        rows.append(
            {
                "run_id": run_id,
                "timestamp": time.strftime("%F %T"),
                "model": args.model,
                "engine": f"{args.engine}_pipeline",
                "precision": "fp32_or_model_defined",
                "input_size": args.imgsz,
                "source": str(source),
                "threads": args.threads,
                "affinity": "",
                "warmup": args.warmup,
                "iterations": len(frames),
                "decode_ms": decode_ms,
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "postprocess_ms": postprocess_ms,
                "draw_ms": draw_ms,
                "total_ms": total_ms,
                "fps": 1000.0 / total_ms if total_ms > 0 else 0.0,
                "model_size_mb": model_size_mb(args.model),
                "notes": f"frame={frame_id};detections={len(detections)};nms={args.nms_backend}",
            }
        )

    if writer is not None:
        writer.release()
    if args.save_annotated and source_is_image(args.save_annotated) and annotated_image is not None:
        p = Path(args.save_annotated)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), annotated_image)

    total_summary = latency_summary(totals)
    infer_summary = latency_summary(infer_values)
    for row in rows:
        row["p50_ms"] = total_summary["p50"]
        row["p95_ms"] = total_summary["p95"]
        row["p99_ms"] = total_summary["p99"]
    append_csv(args.csv, rows)
    report = {
        "run_id": run_id,
        "engine": args.engine,
        "model": args.model,
        "source": str(source),
        "imgsz": args.imgsz,
        "threads": args.threads,
        "nms_backend": args.nms_backend,
        "frames": processed,
        "total_ms": total_summary,
        "inference_ms": infer_summary,
        "fps_mean": 1000.0 / total_summary["mean"] if total_summary["mean"] else 0.0,
        "last_detections": last_detections,
        "csv": args.csv,
        "save_annotated": args.save_annotated,
    }
    write_json(args.json, report)
    print(f"frames: {processed}")
    print(f"wrote csv: {args.csv}")
    print(f"wrote json: {args.json}")
    if args.save_annotated:
        print(f"wrote annotated: {args.save_annotated}")
    print(f"mean total: {total_summary['mean']:.2f} ms/frame, fps: {report['fps_mean']:.2f}")


if __name__ == "__main__":
    main()

