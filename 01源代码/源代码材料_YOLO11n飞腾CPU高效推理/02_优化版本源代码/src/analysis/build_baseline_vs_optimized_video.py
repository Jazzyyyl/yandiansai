from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a time-synchronized baseline-vs-optimized demo video.")
    parser.add_argument("--source", required=True, help="Original input video, used for frame count/fallback frames.")
    parser.add_argument("--baseline-video", default="", help="Annotated baseline video from real PyTorch pipeline.")
    parser.add_argument("--optimized-video", default="", help="Annotated optimized video from real NCNN pipeline.")
    parser.add_argument("--baseline-json", default="", help="Pipeline JSON for baseline metrics.")
    parser.add_argument("--optimized-json", default="", help="Pipeline JSON for optimized metrics.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=float, default=18.0)
    parser.add_argument("--output-fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--baseline-label", default="Baseline: YOLO11n PyTorch FP32")
    parser.add_argument("--optimized-label", default="Optimized: YOLO11n + NCNN FP32 + 640")
    parser.add_argument("--baseline-ms", type=float, default=203.47)
    parser.add_argument("--baseline-fps", type=float, default=4.91)
    parser.add_argument("--optimized-ms", type=float, default=36.9476)
    parser.add_argument("--optimized-fps", type=float, default=27.0654)
    parser.add_argument("--attribution", default='Video: "Hanoi traffic" by Nick Nguyen, CC BY-SA 2.0, Wikimedia Commons')
    parser.add_argument("--json", default="results/json/open_video_baseline_vs_optimized_demo.json")
    parser.add_argument("--smoke-raw", action="store_true", help="Use raw source video for both sides if annotated videos are absent.")
    return parser.parse_args()


def read_metrics(path: str, fallback_ms: float, fallback_fps: float) -> tuple[float, float, int | None]:
    if not path:
        return fallback_ms, fallback_fps, None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except Exception:
        return fallback_ms, fallback_fps, None
    mean_ms = data.get("total_ms", {}).get("mean", fallback_ms)
    fps = data.get("fps_mean", 1000.0 / mean_ms if mean_ms else fallback_fps)
    frames = data.get("frames")
    try:
        return float(mean_ms), float(fps), int(frames) if frames is not None else None
    except Exception:
        return fallback_ms, fallback_fps, None


class VideoFrames:
    def __init__(self, path: str, target_size: tuple[int, int]):
        self.path = path
        self.target_size = target_size
        self.frames: list[np.ndarray] = []
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"could not open video: {path}")
        self.source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            self.frames.append(resize_cover(frame, target_size))
        cap.release()
        if not self.frames:
            raise RuntimeError(f"no frames decoded from {path}")

    def get(self, idx: int) -> np.ndarray:
        idx = max(0, min(idx, len(self.frames) - 1))
        return self.frames[idx].copy()

    @property
    def count(self) -> int:
        return len(self.frames)


def resize_cover(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tw, th = size
    h, w = frame.shape[:2]
    scale = max(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = max(0, (nw - tw) // 2)
    y = max(0, (nh - th) // 2)
    return resized[y : y + th, x : x + tw].copy()


def draw_box(img: np.ndarray, color: tuple[int, int, int], title: str) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), color, 3)
    cv2.rectangle(img, (0, 0), (img.shape[1], 48), (12, 16, 22), -1)
    cv2.putText(img, title, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)


def draw_metrics(
    img: np.ndarray,
    mean_ms: float,
    fps: float,
    processed: int,
    total_frames: int,
    wall_time: float,
    color: tuple[int, int, int],
) -> None:
    h, w = img.shape[:2]
    panel_y = h - 118
    overlay = img.copy()
    cv2.rectangle(overlay, (0, panel_y), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, img, 0.42, 0, img)
    lines = [
        f"{mean_ms:.2f} ms/frame | {fps:.2f} FPS",
        f"processed {min(processed, total_frames)}/{total_frames} frames | wall {wall_time:05.2f}s",
    ]
    for i, text in enumerate(lines):
        cv2.putText(img, text, (18, panel_y + 34 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (245, 245, 245), 2, cv2.LINE_AA)
    bar_x, bar_y, bar_w, bar_h = 18, h - 24, w - 36, 12
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 70), -1)
    ratio = min(1.0, max(0.0, processed / max(1, total_frames)))
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + int(bar_w * ratio), bar_y + bar_h), color, -1)


def draw_center_banner(canvas: np.ndarray, speedup: float) -> None:
    text = f"Same YOLO11n, same input, same Phytium CPU-only path | Optimized is {speedup:.2f}x faster"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 58), (16, 20, 26), -1)
    cv2.putText(canvas, text, (28, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)


def draw_footer(canvas: np.ndarray, text: str) -> None:
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, h - 30), (w, h), (16, 20, 26), -1)
    cv2.putText(canvas, text[:170], (24, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    baseline_ms, baseline_fps, baseline_json_frames = read_metrics(args.baseline_json, args.baseline_ms, args.baseline_fps)
    optimized_ms, optimized_fps, optimized_json_frames = read_metrics(args.optimized_json, args.optimized_ms, args.optimized_fps)
    speedup = baseline_ms / optimized_ms if optimized_ms > 0 else baseline_fps / max(1e-6, optimized_fps)

    side_w = args.width // 2
    banner_h = 58
    footer_h = 30
    side_h = args.height - banner_h - footer_h
    side_size = (side_w, side_h)

    source = VideoFrames(args.source, side_size)
    baseline_path = args.baseline_video or (args.source if args.smoke_raw else "")
    optimized_path = args.optimized_video or (args.source if args.smoke_raw else "")
    if not baseline_path or not optimized_path:
        raise ValueError("pass annotated --baseline-video and --optimized-video, or use --smoke-raw for layout smoke test")
    baseline_video = VideoFrames(baseline_path, side_size)
    optimized_video = VideoFrames(optimized_path, side_size)
    total_frames = min(
        source.count,
        baseline_json_frames or baseline_video.count,
        optimized_json_frames or optimized_video.count,
        baseline_video.count,
        optimized_video.count,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), args.output_fps, (args.width, args.height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open writer: {output}")

    total_out_frames = int(math.ceil(args.duration * args.output_fps))
    red = (60, 76, 235)
    green = (75, 190, 80)
    for out_idx in range(total_out_frames):
        t = out_idx / args.output_fps
        base_processed = int(math.floor(t * baseline_fps))
        opt_processed = int(math.floor(t * optimized_fps))
        base_frame = baseline_video.get(base_processed)
        opt_frame = optimized_video.get(opt_processed)
        draw_box(base_frame, red, args.baseline_label)
        draw_box(opt_frame, green, args.optimized_label)
        draw_metrics(base_frame, baseline_ms, baseline_fps, base_processed + 1, total_frames, t, red)
        draw_metrics(opt_frame, optimized_ms, optimized_fps, opt_processed + 1, total_frames, t, green)
        body = np.hstack([base_frame, opt_frame])
        canvas = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        canvas[banner_h : banner_h + side_h, :, :] = body
        draw_center_banner(canvas, speedup)
        draw_footer(canvas, args.attribution)
        writer.write(canvas)
    writer.release()

    report = {
        "source": args.source,
        "baseline_video": baseline_path,
        "optimized_video": optimized_path,
        "output": str(output),
        "duration": args.duration,
        "output_fps": args.output_fps,
        "frames_in_comparison": total_frames,
        "baseline_ms": baseline_ms,
        "baseline_fps": baseline_fps,
        "optimized_ms": optimized_ms,
        "optimized_fps": optimized_fps,
        "speedup_ms_ratio": speedup,
        "mode": "raw_smoke" if args.smoke_raw and not args.baseline_video and not args.optimized_video else "annotated_pipeline",
    }
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote comparison video: {output}")
    print(f"wrote report: {json_path}")


if __name__ == "__main__":
    main()

