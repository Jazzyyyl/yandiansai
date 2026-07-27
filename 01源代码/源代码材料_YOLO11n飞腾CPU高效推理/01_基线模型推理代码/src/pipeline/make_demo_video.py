from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a short deterministic demo video from one image")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {args.image}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, args.fps, (args.width, args.height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {output}")

    h, w = image.shape[:2]
    scale = max(args.width / w, args.height / h)
    resized = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
    rh, rw = resized.shape[:2]
    max_x = max(0, rw - args.width)
    max_y = max(0, rh - args.height)

    denom = max(1, args.frames - 1)
    for i in range(args.frames):
        alpha = i / denom
        x = int(round(max_x * alpha))
        y = int(round(max_y * (0.5 - 0.5 * np.cos(np.pi * alpha))))
        frame = resized[y : y + args.height, x : x + args.width].copy()
        writer.write(frame)
    writer.release()
    print(f"wrote video: {output}")


if __name__ == "__main__":
    main()

