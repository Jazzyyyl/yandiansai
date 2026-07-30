#!/usr/bin/env python3
"""Full-video PyTorch/ONNX Runtime route runner for the five-route audit.

The runner deliberately reports three separate latency boundaries:

1. backend forward only;
2. backend forward plus detection post-processing;
3. complete per-frame video chain (read through encoder pipe write).

Model loading, warm-up and encoder finalization are excluded from per-frame
latency and retained in the process-wall record produced by the orchestrator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one complete PyTorch/ORT video route")
    parser.add_argument("--engine", choices=("pytorch", "ort"), required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output-video", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--encoder-log", required=True)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-keep", type=int, default=300)
    parser.add_argument("--draw", type=int, choices=(0, 1), default=1)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    return parser.parse_args()


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def latency_summary(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": percentile(values, 50.0),
        "p95_ms": percentile(values, 95.0),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def letterbox(frame: np.ndarray, size: int) -> Tuple[np.ndarray, float, float, float]:
    height, width = frame.shape[:2]
    gain = min(size / float(height), size / float(width))
    resized_width = int(round(width * gain))
    resized_height = int(round(height * gain))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - resized_width) / 2.0
    pad_y = (size - resized_height) / 2.0
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas, gain, pad_x, pad_y


def to_nchw_rgb(image: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / np.float32(255.0)
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    output = np.empty_like(boxes)
    output[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    output[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    output[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    output[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return output


def scale_boxes(
    boxes: np.ndarray,
    original_shape: Tuple[int, int],
    gain: float,
    pad_x: float,
    pad_y: float,
) -> np.ndarray:
    height, width = original_shape
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / gain
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, max(0, width - 1))
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, max(0, height - 1))
    return boxes


def nms_one_class(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    kept: List[int] = []
    while order.size:
        index = int(order[0])
        kept.append(index)
        if order.size == 1:
            break
        remainder = order[1:]
        xx1 = np.maximum(x1[index], x1[remainder])
        yy1 = np.maximum(y1[index], y1[remainder])
        xx2 = np.minimum(x2[index], x2[remainder])
        yy2 = np.minimum(y2[index], y2[remainder])
        intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[index] + areas[remainder] - intersection + 1.0e-7
        order = remainder[intersection / union <= iou_threshold]
    return kept


def postprocess_ort(
    outputs: Sequence[np.ndarray],
    original_shape: Tuple[int, int],
    gain: float,
    pad_x: float,
    pad_y: float,
    confidence_threshold: float,
    iou_threshold: float,
    max_keep: int,
) -> Tuple[List[Dict[str, Any]], float, float, int]:
    decode_start = time.perf_counter()
    prediction = np.asarray(outputs[0])
    prediction = np.squeeze(prediction)
    if prediction.ndim != 2:
        raise RuntimeError("unexpected YOLO output rank: %s" % (prediction.shape,))
    if prediction.shape[0] < prediction.shape[1]:
        prediction = prediction.T
    raw_boxes = prediction[:, :4]
    class_scores = prediction[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    selected = scores >= confidence_threshold
    candidate_count = int(np.count_nonzero(selected))
    if not np.any(selected):
        return [], (time.perf_counter() - decode_start) * 1000.0, 0.0, 0
    boxes = xywh_to_xyxy(raw_boxes[selected].astype(np.float32, copy=True))
    boxes = scale_boxes(boxes, original_shape, gain, pad_x, pad_y)
    scores = scores[selected].astype(np.float32, copy=False)
    class_ids = class_ids[selected].astype(np.int32, copy=False)
    decode_ms = (time.perf_counter() - decode_start) * 1000.0

    nms_start = time.perf_counter()
    keep_global: List[int] = []
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        kept_local = nms_one_class(boxes[indices], scores[indices], iou_threshold)
        keep_global.extend(int(indices[index]) for index in kept_local)
    keep_global.sort(key=lambda index: float(scores[index]), reverse=True)
    keep_global = keep_global[:max_keep]
    nms_ms = (time.perf_counter() - nms_start) * 1000.0
    detections = [
        {
            "xyxy": [float(value) for value in boxes[index]],
            "score": float(scores[index]),
            "class_id": int(class_ids[index]),
        }
        for index in keep_global
    ]
    return detections, decode_ms, nms_ms, candidate_count


def materialize_pytorch(result: Any) -> List[Dict[str, Any]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    scores = boxes.conf.detach().cpu().numpy()
    class_ids = boxes.cls.detach().cpu().numpy()
    return [
        {
            "xyxy": [float(value) for value in coordinates],
            "score": float(score),
            "class_id": int(class_id),
        }
        for coordinates, score, class_id in zip(xyxy, scores, class_ids)
    ]


def draw_detections(frame: np.ndarray, detections: Sequence[Dict[str, Any]]) -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in detection["xyxy"]]
        label = "%d %.2f" % (int(detection["class_id"]), float(detection["score"]))
        cv2.rectangle(output, (x1, y1), (x2, y2), (32, 180, 60), 2)
        cv2.putText(
            output,
            label,
            (x1, max(12, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (32, 180, 60),
            1,
            cv2.LINE_AA,
        )
    return output


class FfmpegWriter:
    def __init__(self, path: str, width: int, height: int, fps: float, log_path: str):
        output = pathlib.Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        log = pathlib.Path(log_path)
        log.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = log.open("wb")
        self.command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s:v",
            "%dx%d" % (width, height),
            "-r",
            "%.9f" % fps,
            "-i",
            "-",
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "4",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ]
        self.process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._log_handle,
        )

    def write(self, frame: np.ndarray) -> None:
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> Tuple[int, float]:
        start = time.perf_counter()
        if self.process.stdin is not None:
            self.process.stdin.close()
        return_code = self.process.wait()
        finalize_ms = (time.perf_counter() - start) * 1000.0
        self._log_handle.close()
        return return_code, finalize_ms


def read_warm_frame(path: str) -> np.ndarray:
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError("could not open video for warm-up: %s" % path)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError("could not decode warm-up frame: %s" % path)
    return frame


def main() -> None:
    args = parse_args()
    process_start = time.perf_counter()
    output_json = pathlib.Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if args.threads <= 0:
        raise ValueError("--threads must be positive")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)

    warm_frame = read_warm_frame(args.video)
    if warm_frame.shape[1] != args.width or warm_frame.shape[0] != args.height:
        raise RuntimeError(
            "decoded geometry %dx%d does not match registered %dx%d"
            % (warm_frame.shape[1], warm_frame.shape[0], args.width, args.height)
        )

    environment: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "opencv": cv2.__version__,
        "opencv_threads": int(cv2.getNumThreads()),
        "numpy": np.__version__,
    }

    pytorch_model: Optional[Any] = None
    ort_session: Optional[Any] = None
    ort_input_name = ""
    ort_output_names: List[str] = []
    if args.engine == "pytorch":
        import torch
        import ultralytics
        from ultralytics import YOLO

        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(max(1, min(2, args.threads)))
        except RuntimeError:
            pass
        torch.set_grad_enabled(False)
        pytorch_model = YOLO(args.model)
        pytorch_model.to("cpu")
        if hasattr(pytorch_model, "model"):
            pytorch_model.model.float()
            pytorch_model.model.eval()
        environment.update(
            {
                "torch": torch.__version__,
                "ultralytics": ultralytics.__version__,
                "torch_threads": int(torch.get_num_threads()),
                "torch_interop_threads": int(torch.get_num_interop_threads()),
            }
        )
        for _ in range(args.warmup):
            pytorch_model.predict(
                warm_frame,
                imgsz=args.input_size,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_keep,
                device="cpu",
                half=False,
                verbose=False,
            )
    else:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        ort_session = ort.InferenceSession(args.model, sess_options=options, providers=["CPUExecutionProvider"])
        ort_input_name = ort_session.get_inputs()[0].name
        ort_output_names = [output.name for output in ort_session.get_outputs()]
        environment.update(
            {
                "onnxruntime": ort.__version__,
                "providers": ort_session.get_providers(),
                "intra_op_num_threads": args.threads,
                "inter_op_num_threads": 1,
                "execution_mode": "ORT_SEQUENTIAL",
                "graph_optimization": "ORT_ENABLE_ALL",
            }
        )
        warm_letterboxed, _, _, _ = letterbox(warm_frame, args.input_size)
        warm_tensor = to_nchw_rgb(warm_letterboxed)
        for _ in range(args.warmup):
            ort_session.run(ort_output_names, {ort_input_name: warm_tensor})

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError("could not open registered video: %s" % args.video)
    writer = FfmpegWriter(args.output_video, args.width, args.height, args.fps, args.encoder_log)

    timing_values: Dict[str, List[float]] = {
        "read": [],
        "preprocess": [],
        "inference": [],
        "decode": [],
        "nms": [],
        "postprocess": [],
        "orchestration": [],
        "model_post": [],
        "core": [],
        "draw": [],
        "encode": [],
        "total": [],
    }
    detection_counts: List[int] = []
    candidate_counts: List[int] = []
    frames = 0
    reader_status = 0

    while args.max_frames <= 0 or frames < args.max_frames:
        read_start = time.perf_counter()
        ok, frame = capture.read()
        read_ms = (time.perf_counter() - read_start) * 1000.0
        if not ok:
            break
        if frame is None or frame.shape[1] != args.width or frame.shape[0] != args.height:
            reader_status = 2
            break

        preprocess_ms = 0.0
        inference_ms = 0.0
        decode_ms = 0.0
        nms_ms = 0.0
        postprocess_ms = 0.0
        orchestration_ms = 0.0
        candidate_count = 0

        if args.engine == "pytorch":
            assert pytorch_model is not None
            predict_start = time.perf_counter()
            result = pytorch_model.predict(
                frame,
                imgsz=args.input_size,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_keep,
                device="cpu",
                half=False,
                verbose=False,
            )[0]
            predict_ms = (time.perf_counter() - predict_start) * 1000.0
            speed = dict(result.speed or {})
            preprocess_ms = float(speed.get("preprocess", 0.0) or 0.0)
            inference_ms = float(speed.get("inference", 0.0) or 0.0)
            reported_post_ms = float(speed.get("postprocess", 0.0) or 0.0)
            materialize_start = time.perf_counter()
            detections = materialize_pytorch(result)
            materialize_ms = (time.perf_counter() - materialize_start) * 1000.0
            postprocess_ms = reported_post_ms + materialize_ms
            decode_ms = postprocess_ms
            candidate_count = len(detections)
            orchestration_ms = predict_ms - preprocess_ms - inference_ms - reported_post_ms
            core_ms = predict_ms + materialize_ms
        else:
            assert ort_session is not None
            preprocess_start = time.perf_counter()
            letterboxed, gain, pad_x, pad_y = letterbox(frame, args.input_size)
            tensor = to_nchw_rgb(letterboxed)
            preprocess_ms = (time.perf_counter() - preprocess_start) * 1000.0
            inference_start = time.perf_counter()
            outputs = ort_session.run(ort_output_names, {ort_input_name: tensor})
            inference_ms = (time.perf_counter() - inference_start) * 1000.0
            detections, decode_ms, nms_ms, candidate_count = postprocess_ort(
                outputs,
                frame.shape[:2],
                gain,
                pad_x,
                pad_y,
                args.conf,
                args.iou,
                args.max_keep,
            )
            postprocess_ms = decode_ms + nms_ms
            core_ms = preprocess_ms + inference_ms + postprocess_ms

        model_post_ms = inference_ms + postprocess_ms
        draw_start = time.perf_counter()
        annotated = draw_detections(frame, detections) if args.draw else frame
        draw_ms = (time.perf_counter() - draw_start) * 1000.0
        encode_start = time.perf_counter()
        writer.write(annotated)
        encode_ms = (time.perf_counter() - encode_start) * 1000.0
        total_ms = read_ms + core_ms + draw_ms + encode_ms

        timing_values["read"].append(read_ms)
        timing_values["preprocess"].append(preprocess_ms)
        timing_values["inference"].append(inference_ms)
        timing_values["decode"].append(decode_ms)
        timing_values["nms"].append(nms_ms)
        timing_values["postprocess"].append(postprocess_ms)
        timing_values["orchestration"].append(orchestration_ms)
        timing_values["model_post"].append(model_post_ms)
        timing_values["core"].append(core_ms)
        timing_values["draw"].append(draw_ms)
        timing_values["encode"].append(encode_ms)
        timing_values["total"].append(total_ms)
        detection_counts.append(len(detections))
        candidate_counts.append(candidate_count)
        frames += 1

    capture.release()
    writer_status, encoder_finalize_ms = writer.close()
    process_wall_ms = (time.perf_counter() - process_start) * 1000.0

    expected_frames = args.expected_frames if args.max_frames <= 0 else min(args.expected_frames, args.max_frames)
    if frames != expected_frames:
        reader_status = reader_status or 3
    if writer_status != 0:
        raise RuntimeError("ffmpeg encoder failed with exit code %d" % writer_status)
    if reader_status != 0:
        raise RuntimeError("decoded %d frames, expected %d (reader_status=%d)" % (frames, expected_frames, reader_status))

    report = {
        "schema_version": 1,
        "route": args.route,
        "engine": args.engine,
        "model": args.model,
        "video": args.video,
        "output_video": args.output_video,
        "video_reader": "OpenCV VideoCapture",
        "write_command": " ".join(writer.command),
        "input_size": args.input_size,
        "width": args.width,
        "height": args.height,
        "source_fps": args.fps,
        "threads": args.threads,
        "warmup": args.warmup,
        "max_frames": args.max_frames,
        "frames": frames,
        "expected_frames": expected_frames,
        "conf": args.conf,
        "iou": args.iou,
        "max_keep": args.max_keep,
        "draw": bool(args.draw),
        "reader_status": reader_status,
        "writer_status": writer_status,
        "encoder_finalize_ms": encoder_finalize_ms,
        "process_wall_ms_including_model_load_warmup_finalize": process_wall_ms,
        "timing": {name: latency_summary(values) for name, values in timing_values.items()},
        "mean_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
        "p95_candidates": percentile(candidate_counts, 95.0),
        "mean_kept": float(np.mean(detection_counts)) if detection_counts else 0.0,
        "p95_kept": percentile(detection_counts, 95.0),
        "fps_mean": 1000.0 / latency_summary(timing_values["total"])["mean_ms"],
        "component_contract": {
            "read": "one sequential source-frame decode/read",
            "preprocess": "route-native letterbox/color/normalization",
            "inference": "backend model forward only",
            "postprocess": "decoded detections plus class-aware NMS and result materialization",
            "model_post": "inference + postprocess; excludes video read and input preprocessing",
            "core": "route call from input frame through materialized detections, including preprocessing",
            "draw": "common rectangle/text rendering",
            "encode": "blocking write of one BGR frame to the common ffmpeg encoder pipe",
            "total": "read + route core + draw + encoder-pipe write; excludes startup, warm-up and encoder finalization",
        },
        "environment": environment,
    }
    if not math.isfinite(report["fps_mean"]):
        raise RuntimeError("non-finite FPS result")
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "route": args.route,
                "frames": frames,
                "inference_ms": report["timing"]["inference"]["mean_ms"],
                "model_post_ms": report["timing"]["model_post"]["mean_ms"],
                "total_ms": report["timing"]["total"]["mean_ms"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
