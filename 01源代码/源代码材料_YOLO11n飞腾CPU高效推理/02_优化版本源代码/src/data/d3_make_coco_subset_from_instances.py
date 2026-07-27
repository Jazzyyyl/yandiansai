from __future__ import annotations

import argparse
import csv
import json
import random
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List


COCO_NAMES = [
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
    parser = argparse.ArgumentParser(description="Create D3 COCO train subset labels from instances_train2017.json")
    parser.add_argument("--instances", default="datasets/coco2017/annotations/instances_train2017.json")
    parser.add_argument("--output-root", default="outputs/d3_coco_subset/train2017_2k")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--image-url-root", default="http://images.cocodataset.org/train2017")
    return parser.parse_args()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def yolo_line(category: int, bbox: List[float], width: float, height: float) -> str | None:
    x, y, w, h = bbox
    if w <= 0 or h <= 0 or width <= 0 or height <= 0:
        return None
    xc = clamp((x + w / 2.0) / width, 0.0, 1.0)
    yc = clamp((y + h / 2.0) / height, 0.0, 1.0)
    wn = clamp(w / width, 0.0, 1.0)
    hn = clamp(h / height, 0.0, 1.0)
    if wn <= 0 or hn <= 0:
        return None
    return f"{category} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}"


def main() -> None:
    args = parse_args()
    instances = Path(args.instances)
    if not instances.exists():
        raise FileNotFoundError(instances)
    output_root = Path(args.output_root)
    labels_dir = output_root / "labels" / "train2017"
    labels_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(instances.read_text(encoding="utf-8"))
    name_to_index = {name: i for i, name in enumerate(COCO_NAMES)}
    cat_id_to_index = {cat["id"]: name_to_index[cat["name"]] for cat in data["categories"] if cat["name"] in name_to_index}
    images = {img["id"]: img for img in data["images"]}
    anns_by_image: Dict[int, List[Dict[str, Any]]] = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        if ann.get("category_id") not in cat_id_to_index:
            continue
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    eligible = [images[i] for i, anns in anns_by_image.items() if i in images and anns]
    if len(eligible) < args.count:
        raise ValueError(f"requested {args.count}, but only found {len(eligible)} annotated images")
    rng = random.Random(args.seed)
    selected = sorted(rng.sample(eligible, args.count), key=lambda item: item["file_name"])

    rows = []
    for img in selected:
        lines = []
        for ann in anns_by_image.get(img["id"], []):
            cls = cat_id_to_index[ann["category_id"]]
            line = yolo_line(cls, ann["bbox"], img["width"], img["height"])
            if line:
                lines.append(line)
        label_path = labels_dir / (Path(img["file_name"]).stem + ".txt")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append(
            {
                "image_id": img["id"],
                "file_name": img["file_name"],
                "width": img["width"],
                "height": img["height"],
                "labels": len(lines),
                "url": f"{args.image_url_root.rstrip('/')}/{img['file_name']}",
            }
        )

    manifest_csv = output_root / "manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "file_name", "width", "height", "labels", "url"])
        writer.writeheader()
        writer.writerows(rows)
    stems_txt = output_root / "stems.txt"
    stems_txt.write_text("\n".join(Path(row["file_name"]).stem for row in rows) + "\n", encoding="utf-8")
    urls_txt = output_root / "image_urls.txt"
    urls_txt.write_text("\n".join(row["url"] for row in rows) + "\n", encoding="utf-8")
    meta = {
        "timestamp": time.strftime("%F %T"),
        "instances": str(instances),
        "count": len(rows),
        "seed": args.seed,
        "labels_dir": str(labels_dir),
        "manifest_csv": str(manifest_csv),
    }
    meta_json = output_root / "meta.json"
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    zip_path = output_root.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in [manifest_csv, stems_txt, urls_txt, meta_json]:
            zf.write(path, path.relative_to(output_root))
        for label in labels_dir.glob("*.txt"):
            zf.write(label, label.relative_to(output_root))
    print(f"wrote labels: {labels_dir}")
    print(f"wrote manifest: {manifest_csv}")
    print(f"wrote zip: {zip_path}")
    print(f"images: {len(rows)}")


if __name__ == "__main__":
    main()

