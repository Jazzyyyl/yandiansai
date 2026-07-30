from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from src.halo_core.validate_ncnn_coco import COCO80_TO_91, decode_packed, nms, scale_boxes


STREAM_MAGIC = 0x48433234


def read_exact(handle, size: int) -> bytes:
    value = handle.read(size)
    if len(value) != size:
        raise RuntimeError("truncated NCNN output stream")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", required=True)
    parser.add_argument("--meta-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--topk", type=int, default=30000)
    parser.add_argument("--max-det", type=int, default=300)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rows = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))["rows"]
    predictions = []
    with Path(args.stream).open("rb") as handle:
        magic, count = struct.unpack("<II", read_exact(handle, 8))
        if magic != STREAM_MAGIC or count <= 0 or count > len(rows):
            raise ValueError("invalid NCNN output stream header")
        for ordinal in range(count):
            index, dims, width, height, depth, channels, elempack = struct.unpack(
                "<Iiiiiii", read_exact(handle, 28)
            )
            byte_count = struct.unpack("<Q", read_exact(handle, 8))[0]
            payload = read_exact(handle, byte_count)
            scalar_count = width * height * depth * channels * elempack
            if index != ordinal or dims != 1 or byte_count != scalar_count * 4:
                raise ValueError(f"unexpected output metadata at sample {ordinal}")
            packed = np.frombuffer(payload, dtype="<f4")
            boxes, scores, classes, level_ids, anchors, _ = decode_packed(
                packed, 640, args.conf, args.topk, True
            )
            keep = nms(boxes, scores, classes, level_ids, anchors, args.iou, args.max_det, False)
            row = rows[ordinal]
            scaled = scale_boxes(
                boxes[keep],
                float(row["gain"]),
                (float(row["pad_x"]), float(row["pad_y"])),
                (int(row["orig_h"]), int(row["orig_w"])),
            )
            for box, score, class_id in zip(scaled, scores[keep], classes[keep]):
                x1, y1, x2, y2 = map(float, box)
                box_width = max(0.0, x2 - x1)
                box_height = max(0.0, y2 - y1)
                if box_width > 0.0 and box_height > 0.0:
                    predictions.append(
                        {
                            "image_id": int(row["image_id"]),
                            "category_id": COCO80_TO_91[int(class_id)],
                            "bbox": [x1, y1, box_width, box_height],
                            "score": float(score),
                        }
                    )
        if handle.read(1):
            raise ValueError("unexpected trailing stream bytes")
    output.write_text(json.dumps(predictions, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"samples": count, "predictions": len(predictions)}))


if __name__ == "__main__":
    main()
