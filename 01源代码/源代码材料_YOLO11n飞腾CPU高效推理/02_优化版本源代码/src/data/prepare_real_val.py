from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COCO80 = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a real or proxy YOLO validation subset")
    parser.add_argument("--output", default="datasets/real_val")
    parser.add_argument("--video", action="append", default=[], help="Video file to sample. Repeatable.")
    parser.add_argument("--image-dir", action="append", default=[], help="Directory of existing validation images. Repeatable.")
    parser.add_argument("--labels-dir", default="", help="Optional YOLO label directory for copied images.")
    parser.add_argument("--frames", type=int, default=80, help="Maximum frames/images to add across all sources.")
    parser.add_argument("--stride", type=int, default=1, help="Video frame stride before the frame cap is applied.")
    parser.add_argument("--label-source", choices=["manual", "official", "pseudo", "empty"], default="manual")
    parser.add_argument("--model", default="", help="YOLO model used when --label-source pseudo.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--dataset-name", default="real_val")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def clean_output(output: Path) -> None:
    for rel in ["val/images", "val/labels"]:
        p = output / rel
        if p.exists():
            shutil.rmtree(p)


def ensure_layout(output: Path) -> Tuple[Path, Path]:
    image_dir = output / "val" / "images"
    label_dir = output / "val" / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    return image_dir, label_dir


def iter_images(paths: Sequence[str]) -> Iterable[Path]:
    for raw in paths:
        root = Path(raw)
        if root.is_file() and root.suffix.lower() in IMAGE_SUFFIXES:
            yield root
        elif root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.suffix.lower() in IMAGE_SUFFIXES:
                    yield p


def copy_images(paths: Sequence[str], image_dir: Path, labels_dir: str, label_dir: Path, limit: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    labels_root = Path(labels_dir) if labels_dir else None
    for src in iter_images(paths):
        if len(rows) >= limit:
            break
        dst_name = f"img_{len(rows):05d}_{src.stem}{src.suffix.lower()}"
        dst = image_dir / dst_name
        shutil.copy2(src, dst)
        label_status = "missing"
        if labels_root:
            candidate = labels_root / f"{src.stem}.txt"
            if candidate.exists():
                shutil.copy2(candidate, label_dir / f"{dst.stem}.txt")
                label_status = "copied"
        rows.append(
            {
                "image": str(dst),
                "label": str(label_dir / f"{dst.stem}.txt"),
                "source": str(src),
                "source_frame": "",
                "label_status": label_status,
            }
        )
    return rows


def extract_video_frames(videos: Sequence[str], image_dir: Path, limit: int, stride: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    stride = max(1, stride)
    for raw in videos:
        if len(rows) >= limit:
            break
        video = Path(raw)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"could not open video: {video}")
        frame_id = 0
        while len(rows) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_id % stride == 0:
                dst = image_dir / f"{video.stem}_f{frame_id:06d}.jpg"
                cv2.imwrite(str(dst), frame)
                rows.append(
                    {
                        "image": str(dst),
                        "label": "",
                        "source": str(video),
                        "source_frame": str(frame_id),
                        "label_status": "extracted",
                    }
                )
            frame_id += 1
        cap.release()
    return rows


def write_empty_labels(rows: List[Dict[str, str]], label_dir: Path, status: str) -> None:
    for row in rows:
        image = Path(row["image"])
        label = label_dir / f"{image.stem}.txt"
        label.write_text("", encoding="utf-8")
        row["label"] = str(label)
        row["label_status"] = status


def pseudo_label(rows: List[Dict[str, str]], label_dir: Path, model_path: str, imgsz: int, conf: float, iou: float) -> List[str]:
    from ultralytics import YOLO

    model = YOLO(model_path)
    names_obj = getattr(model, "names", None) or COCO80
    if isinstance(names_obj, dict):
        names = [str(names_obj[i]) for i in sorted(names_obj)]
    else:
        names = [str(v) for v in names_obj]

    for row in rows:
        image = Path(row["image"])
        label = label_dir / f"{image.stem}.txt"
        result = model.predict(str(image), imgsz=imgsz, conf=conf, iou=iou, device="cpu", verbose=False)[0]
        lines: List[str] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            for class_id, box in zip(cls, xywhn):
                cx, cy, w, h = [float(v) for v in box]
                lines.append(f"{int(class_id)} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}")
        label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        row["label"] = str(label)
        row["label_status"] = f"pseudo:{len(lines)}"
    return names


def write_data_yaml(output: Path, names: Sequence[str]) -> Path:
    dataset_path = output.resolve().as_posix()
    lines = [
        f"path: {dataset_path}",
        "train: val/images",
        "val: val/images",
        "names:",
    ]
    for idx, name in enumerate(names):
        safe_name = str(name).replace('"', '\\"')
        lines.append(f'  {idx}: "{safe_name}"')
    data_yaml = output / "data.yaml"
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_yaml


def write_manifest(output: Path, rows: List[Dict[str, str]], label_source: str) -> Path:
    path = output / "manifest.csv"
    fields = ["image", "label", "source", "source_frame", "label_source", "label_status"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["label_source"] = label_source
            writer.writerow({k: out.get(k, "") for k in fields})
    return path


def write_card(output: Path, args: argparse.Namespace, rows: List[Dict[str, str]], data_yaml: Path, manifest: Path) -> None:
    final_ready = args.label_source in {"official", "pseudo"}
    lines = [
        f"# {args.dataset_name} Dataset Card",
        "",
        f"- Updated: {time.strftime('%F %T')}",
        f"- Images: {len(rows)}",
        f"- Label source: `{args.label_source}`",
        f"- Data YAML: `{data_yaml}`",
        f"- Manifest: `{manifest}`",
        "",
        "## Usage",
        "",
        "```bash",
        "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/07_validate_map.sh \\",
        "  --model models/onnx/yolo11n_640.onnx \\",
        f"  --data {data_yaml.as_posix()} \\",
        "  --imgsz 640 --batch 1 --device cpu --workers 0",
        "```",
        "",
        "## Notes",
        "",
    ]
    if final_ready and args.label_source == "official":
        lines.append("- Labels are copied from an external official/manual YOLO label directory.")
    elif final_ready:
        lines.append("- Labels are pseudo labels generated by the configured bootstrap model. Use them for pipeline checks only, not final accuracy claims.")
    elif args.label_source == "manual":
        lines.append("- Label files are empty placeholders. Fill them manually before reporting mAP.")
    else:
        lines.append("- Empty labels are intended only for plumbing checks.")
    lines.extend(
        [
            "- Keep class names fixed across all model/backend comparisons.",
            "- Record any later manual correction in this file before rerunning validation.",
            "",
        ]
    )
    output.joinpath("DATASET_CARD.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if args.overwrite:
        clean_output(output)
    image_dir, label_dir = ensure_layout(output)

    rows: List[Dict[str, str]] = []
    if args.image_dir:
        rows.extend(copy_images(args.image_dir, image_dir, args.labels_dir, label_dir, args.frames))
    remaining = max(0, args.frames - len(rows))
    if args.video and remaining:
        rows.extend(extract_video_frames(args.video, image_dir, remaining, args.stride))
    if not rows:
        raise RuntimeError("no images were collected; pass --video or --image-dir")

    names: Sequence[str] = COCO80
    if args.label_source == "pseudo":
        if not args.model:
            raise ValueError("--model is required when --label-source pseudo")
        names = pseudo_label(rows, label_dir, args.model, args.imgsz, args.conf, args.iou)
    elif args.label_source == "official":
        missing = [row for row in rows if row.get("label_status") != "copied"]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images do not have copied official labels")
    elif args.label_source == "manual":
        write_empty_labels(rows, label_dir, "manual_required")
    else:
        write_empty_labels(rows, label_dir, "empty")

    data_yaml = write_data_yaml(output, names)
    manifest = write_manifest(output, rows, args.label_source)
    write_card(output, args, rows, data_yaml, manifest)
    print(f"images: {len(rows)}")
    print(f"data yaml: {data_yaml}")
    print(f"manifest: {manifest}")
    print(f"dataset card: {output / 'DATASET_CARD.md'}")


if __name__ == "__main__":
    main()

