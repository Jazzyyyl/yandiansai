from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import shutil
import socket
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence


TRAIN_ZIP_URL = "http://images.cocodataset.org/zips/train2017.zip"
ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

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

QUIET_DOWNLOADS = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare/check full COCO train2017 for R7 recovery")
    parser.add_argument("--root", default="datasets/coco2017")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--download-zip", action="store_true", help="Download train2017.zip when images are incomplete")
    parser.add_argument("--download-missing", action="store_true", help="Download missing train images one by one from COCO")
    parser.add_argument("--max-downloads", type=int, default=0, help="Limit one-by-one downloads; 0 means all missing images")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--quiet-downloads", action="store_true", help="Suppress per-file download logs while keeping progress/failure logs")
    parser.add_argument("--overwrite-labels", action="store_true")
    parser.add_argument("--allow-partial", action="store_true", help="Write a YAML/list for existing images even when full train2017 is incomplete")
    parser.add_argument("--train-url", default=TRAIN_ZIP_URL)
    parser.add_argument("--ann-url", default=ANN_ZIP_URL)
    parser.add_argument("--json", default="results/json/d3_coco_train2017_full_prepare.json")
    return parser.parse_args()


def log_download(message: str, force: bool = False) -> None:
    if force or not QUIET_DOWNLOADS:
        print(message, flush=True)


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        log_download(f"reuse download: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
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
            log_download(f"download attempt {attempt}: {url} -> {dest} resume={resume_at}")
            with urllib.request.urlopen(request, timeout=300) as response:
                status = getattr(response, "status", 200)
                if resume_at > 0 and status != 206:
                    mode = "wb"
                with tmp.open(mode) as f:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
            tmp.replace(dest)
            return
        except (TimeoutError, socket.timeout, OSError, urllib.error.URLError) as exc:
            log_download(f"download failed {attempt}/{max_attempts}: {exc}", force=True)
            if attempt == max_attempts:
                raise
            time.sleep(min(30, attempt * 3))


def extract(zip_path: Path, target: Path, marker: Path) -> None:
    ready = marker.exists() and (not marker.is_dir() or any(marker.iterdir()))
    if ready:
        print(f"reuse extracted: {marker}", flush=True)
        return
    print(f"extract: {zip_path} -> {target}", flush=True)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            dest = target / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)


def ensure_annotations(root: Path, args: argparse.Namespace) -> Path:
    ann = root / "annotations" / "instances_train2017.json"
    if ann.exists():
        return ann
    if args.skip_download:
        raise FileNotFoundError(ann)
    zip_path = root / "downloads" / Path(args.ann_url).name
    download(args.ann_url, zip_path)
    extract(zip_path, root, ann)
    if not ann.exists():
        raise FileNotFoundError(ann)
    return ann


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


def convert_labels(root: Path, ann_path: Path, overwrite: bool) -> Dict[str, Any]:
    labels_dir = root / "labels" / "train2017"
    if labels_dir.exists() and not overwrite and len(list(labels_dir.glob("*.txt"))) >= 100000:
        return {"labels_dir": str(labels_dir), "label_count": len(list(labels_dir.glob("*.txt"))), "skipped": 0}
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    images = {int(img["id"]): img for img in data["images"]}
    name_to_yolo = {name: idx for idx, name in enumerate(COCO80)}
    category_to_yolo = {int(cat["id"]): name_to_yolo[str(cat["name"])] for cat in data["categories"] if str(cat["name"]) in name_to_yolo}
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
    labels_dir.mkdir(parents=True, exist_ok=True)
    for image_id, image in images.items():
        path = labels_dir / f"{Path(image['file_name']).stem}.txt"
        lines = labels.get(image_id, [])
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"labels_dir": str(labels_dir), "label_count": len(list(labels_dir.glob("*.txt"))), "skipped": skipped}


def download_one(file_name: str, image_dir: Path) -> tuple[str, bool, str]:
    dest = image_dir / Path(file_name).name
    if dest.exists() and dest.stat().st_size > 0:
        return file_name, True, "cached"
    url = f"http://images.cocodataset.org/train2017/{Path(file_name).name}"
    try:
        download(url, dest)
        return file_name, True, "downloaded"
    except Exception as exc:
        return file_name, False, repr(exc)


def ensure_images(root: Path, image_names: Sequence[str], args: argparse.Namespace) -> Dict[str, Any]:
    image_dir = root / "images" / "train2017"
    image_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in image_dir.glob("*.jpg")}
    missing = [name for name in image_names if Path(name).name not in existing]
    if missing and not args.skip_download and args.download_zip:
        zip_path = root / "downloads" / Path(args.train_url).name
        download(args.train_url, zip_path)
        extract(zip_path, root / "images", image_dir)
        existing = {p.name for p in image_dir.glob("*.jpg")}
        missing = [name for name in image_names if Path(name).name not in existing]
    if missing and not args.skip_download and args.download_missing:
        todo = missing[: args.max_downloads or None]
        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(download_one, name, image_dir) for name in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                name, ok, message = fut.result()
                if not ok:
                    failed.append((name, message))
                if i % 100 == 0 or i == len(futures):
                    print(f"missing-image download progress: {i}/{len(futures)} failed={len(failed)}", flush=True)
        if failed:
            sample = ", ".join(f"{name}:{message}" for name, message in failed[:5])
            raise RuntimeError(f"failed to download {len(failed)} train images; sample: {sample}")
    existing = {p.name for p in image_dir.glob("*.jpg")}
    missing = [name for name in image_names if Path(name).name not in existing]
    return {"images_dir": str(image_dir), "image_count": len(existing), "missing_count": len(missing), "missing_sample": missing[:20]}


def write_yaml(path: Path, root: Path, train_txt: Path) -> None:
    lines = [
        f"path: {root.resolve().as_posix()}",
        f"train: {train_txt.resolve().as_posix()}",
        "val: images/val2017",
        "test:",
        "names:",
    ]
    for idx, name in enumerate(COCO80):
        lines.append(f"  {idx}: {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    global QUIET_DOWNLOADS
    args = parse_args()
    QUIET_DOWNLOADS = bool(args.quiet_downloads)
    root = Path(args.root).resolve()
    ann_path = ensure_annotations(root, args)
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    image_names = sorted(str(img["file_name"]) for img in data["images"])
    label_report = convert_labels(root, ann_path, args.overwrite_labels)
    image_report = ensure_images(root, image_names, args)
    if image_report["missing_count"] and not args.allow_partial:
        raise FileNotFoundError(f"COCO train2017 incomplete: missing {image_report['missing_count']} images")

    image_dir = Path(image_report["images_dir"])
    full_txt = root / "subsets" / "train2017_full.txt"
    full_txt.parent.mkdir(parents=True, exist_ok=True)
    selected = []
    for name in image_names:
        path = image_dir / Path(name).name
        if path.exists():
            selected.append(path.resolve().as_posix())
    full_txt.write_text("\n".join(selected) + "\n", encoding="utf-8")
    yaml_path = root / "coco_train2017_full.yaml"
    write_yaml(yaml_path, root, full_txt)

    manifest = root / "manifest_train2017_full.csv"
    labels_dir = Path(label_report["labels_dir"])
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "label", "objects"])
        writer.writeheader()
        for raw in selected:
            image = Path(raw)
            label = labels_dir / f"{image.stem}.txt"
            objects = 0
            if label.exists():
                objects = sum(1 for line in label.read_text(encoding="utf-8").splitlines() if line.strip())
            writer.writerow({"image": image.as_posix(), "label": label.as_posix(), "objects": objects})

    report = {
        "timestamp": time.strftime("%F %T"),
        "root": str(root),
        "annotation": str(ann_path),
        "expected_images": len(image_names),
        "selected_images": len(selected),
        "yaml": str(yaml_path),
        "train_txt": str(full_txt),
        "manifest": str(manifest),
        "labels": label_report,
        "images": image_report,
        "full_ready": image_report["missing_count"] == 0,
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

