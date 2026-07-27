from __future__ import annotations

import argparse
import csv
import json
import random
import socket
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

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
    parser = argparse.ArgumentParser(description="Prepare COCO val2017 in YOLO format")
    parser.add_argument("--root", default="datasets/coco2017")
    parser.add_argument("--subset-sizes", default="500,1000")
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--overwrite-labels", action="store_true")
    parser.add_argument("--val-url", default=VAL_IMAGES_URL)
    parser.add_argument("--ann-url", default=ANNOTATIONS_URL)
    return parser.parse_args()


def parse_subset_sizes(raw: str) -> List[int]:
    sizes: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            sizes.append(int(part))
    return sorted(set(sizes))


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"reuse download: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"download: {url}")
    max_attempts = 12
    chunk_size = 1024 * 1024
    for attempt in range(1, max_attempts + 1):
        resume_at = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "phytium-vision-turbo/1.0"}
        if resume_at > 0:
            headers["Range"] = f"bytes={resume_at}-"
        request = urllib.request.Request(url, headers=headers)
        mode = "ab" if resume_at > 0 else "wb"
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                status = getattr(response, "status", 200)
                if resume_at > 0 and status != 206:
                    print("server did not honor Range; restarting download")
                    mode = "wb"
                    resume_at = 0
                with tmp.open(mode) as f:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
            if tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dest)
                print(f"downloaded: {dest}")
                return
        except (TimeoutError, socket.timeout, OSError, urllib.error.URLError) as exc:
            print(f"download attempt {attempt}/{max_attempts} failed at {tmp.stat().st_size if tmp.exists() else 0} bytes: {exc}")
            if attempt == max_attempts:
                raise
            time.sleep(min(30, attempt * 3))


def extract(zip_path: Path, target: Path, marker: Path) -> None:
    marker_ready = marker.exists()
    if marker.is_dir():
        marker_ready = any(marker.iterdir())
    if marker_ready:
        print(f"reuse extracted: {marker}")
        return
    print(f"extract: {zip_path} -> {target}")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            dest = target / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)


def require_path(path: Path, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {path}. {hint}")


def yolo_line(ann: Dict[str, Any], image: Dict[str, Any], class_id: int) -> str:
    x, y, w, h = [float(v) for v in ann["bbox"]]
    img_w = float(image["width"])
    img_h = float(image["height"])
    x1 = max(0.0, min(img_w, x))
    y1 = max(0.0, min(img_h, y))
    x2 = max(0.0, min(img_w, x + w))
    y2 = max(0.0, min(img_h, y + h))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return ""
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return f"{class_id} {cx / img_w:.8f} {cy / img_h:.8f} {bw / img_w:.8f} {bh / img_h:.8f}"


def convert_annotations(root: Path, overwrite: bool) -> Dict[str, Any]:
    images_dir = root / "images" / "val2017"
    ann_path = root / "annotations" / "instances_val2017.json"
    labels_dir = root / "labels" / "val2017"
    manifest_path = root / "manifest_val2017.csv"

    require_path(images_dir, "Run without --skip-download, or place val2017 images under images/val2017.")
    require_path(ann_path, "Run without --skip-download, or place instances_val2017.json under annotations/.")
    image_files = sorted(images_dir.glob("*.jpg"))
    if len(image_files) != 5000:
        print(f"warning: expected 5000 COCO val images, found {len(image_files)}")

    if labels_dir.exists() and not overwrite and len(list(labels_dir.glob("*.txt"))) >= len(image_files):
        print(f"reuse labels: {labels_dir}")
    else:
        labels_dir.mkdir(parents=True, exist_ok=True)
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        images = {int(img["id"]): img for img in data["images"]}
        category_name = {int(cat["id"]): str(cat["name"]) for cat in data["categories"]}
        name_to_yolo = {name: idx for idx, name in enumerate(COCO80)}
        category_to_yolo = {
            cat_id: name_to_yolo[name]
            for cat_id, name in category_name.items()
            if name in name_to_yolo
        }
        labels: Dict[int, List[str]] = {image_id: [] for image_id in images}
        skipped = 0
        for ann in data["annotations"]:
            if int(ann.get("iscrowd", 0)) == 1:
                skipped += 1
                continue
            image_id = int(ann["image_id"])
            category_id = int(ann["category_id"])
            if image_id not in images or category_id not in category_to_yolo:
                skipped += 1
                continue
            line = yolo_line(ann, images[image_id], category_to_yolo[category_id])
            if line:
                labels[image_id].append(line)
            else:
                skipped += 1

        for image_id, image in images.items():
            label_path = labels_dir / f"{Path(image['file_name']).stem}.txt"
            lines = labels.get(image_id, [])
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"wrote labels: {labels_dir} (skipped annotations: {skipped})")

    rows = []
    for image_path in image_files:
        label_path = labels_dir / f"{image_path.stem}.txt"
        count = 0
        if label_path.exists():
            count = sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())
        rows.append({"image": str(image_path), "label": str(label_path), "objects": count})
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "label", "objects"])
        writer.writeheader()
        writer.writerows(rows)

    return {
        "images_dir": images_dir,
        "labels_dir": labels_dir,
        "annotations": ann_path,
        "manifest": manifest_path,
        "image_count": len(image_files),
        "label_count": len(list(labels_dir.glob("*.txt"))),
    }


def write_yaml(path: Path, root: Path, val: str, names: Sequence[str]) -> None:
    lines = [
        f"path: {root.resolve().as_posix()}",
        f"train: {val}",
        f"val: {val}",
        "names:",
    ]
    for idx, name in enumerate(names):
        lines.append(f'  {idx}: "{name}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_subsets(root: Path, image_files: Sequence[Path], sizes: Sequence[int], seed: int) -> List[Path]:
    subset_dir = root / "subsets"
    subset_dir.mkdir(parents=True, exist_ok=True)
    shuffled = list(image_files)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    yaml_paths: List[Path] = []
    for size in sizes:
        actual = min(size, len(shuffled))
        selected = sorted(shuffled[:actual])
        list_path = subset_dir / f"val2017_{actual}.txt"
        list_path.write_text("\n".join(p.resolve().as_posix() for p in selected) + "\n", encoding="utf-8")
        yaml_path = root / f"coco_val2017_{actual}.yaml"
        write_yaml(yaml_path, root, list_path.resolve().as_posix(), COCO80)
        yaml_paths.append(yaml_path)
        print(f"subset {actual}: {yaml_path}")
    return yaml_paths


def write_card(root: Path, meta: Dict[str, Any], subset_yamls: Sequence[Path], seed: int) -> None:
    lines = [
        "# COCO val2017 Dataset Card",
        "",
        f"- Updated: {time.strftime('%F %T')}",
        "- Purpose: public standard dataset for contest accuracy validation.",
        f"- Images: {meta['image_count']}",
        f"- Labels: {meta['label_count']}",
        f"- Annotation source: `{meta['annotations']}`",
        f"- Manifest: `{meta['manifest']}`",
        f"- Subset seed: `{seed}`",
        "",
        "## Data YAML",
        "",
        f"- Full: `{root / 'val2017.yaml'}`",
    ]
    for path in subset_yamls:
        lines.append(f"- Subset: `{path}`")
    lines.extend(
        [
            "",
            "## Reporting Policy",
            "",
            "- `val2017.yaml` is the final public-standard accuracy benchmark.",
            "- Fixed subsets are for fast iteration and candidate screening.",
            "- COCO8 and pseudo-label sets remain smoke tests only.",
            "",
        ]
    )
    (root / "DATASET_CARD.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    downloads = root / "downloads"
    val_zip = downloads / "val2017.zip"
    ann_zip = downloads / "annotations_trainval2017.zip"
    if not args.skip_download:
        download(args.val_url, val_zip)
        download(args.ann_url, ann_zip)
        extract(val_zip, root / "images", root / "images" / "val2017")
        extract(ann_zip, root, root / "annotations" / "instances_val2017.json")

    meta = convert_annotations(root, args.overwrite_labels)
    full_yaml = root / "val2017.yaml"
    write_yaml(full_yaml, root, "images/val2017", COCO80)
    image_files = sorted((root / "images" / "val2017").glob("*.jpg"))
    subset_yamls = write_subsets(root, image_files, parse_subset_sizes(args.subset_sizes), args.seed)
    write_card(root, meta, subset_yamls, args.seed)
    print(f"full yaml: {full_yaml}")
    print(f"dataset card: {root / 'DATASET_CARD.md'}")


if __name__ == "__main__":
    main()

