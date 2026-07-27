from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import random
import sys
import urllib.request
import zipfile
from pathlib import Path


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
    parser = argparse.ArgumentParser(description="Create fixed COCO train2017 subset YAML for D3 T1")
    parser.add_argument("--root", default="datasets/coco2017")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--name", default="train2017_2k")
    parser.add_argument("--labels-url", default="https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip")
    parser.add_argument("--segments-labels-url", default="https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-segments.zip")
    parser.add_argument("--image-url-root", default="http://images.cocodataset.org/train2017")
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"download: {url} -> {dest}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response, dest.open("wb") as f:
        shutil.copyfileobj(response, f)


def ensure_labels(root: Path, args: argparse.Namespace) -> Path:
    labels_dir = root / "labels" / "train2017"
    existing_count = len(list(labels_dir.glob("*.txt"))) if labels_dir.exists() else 0
    if existing_count >= args.count:
        return labels_dir
    if args.no_download:
        raise FileNotFoundError(f"COCO labels insufficient: {labels_dir} has {existing_count}, need {args.count}")
    if existing_count:
        print(f"COCO labels insufficient: found={existing_count}, need={args.count}; downloading full labels", flush=True)

    downloads = root / "downloads"
    zip_path = downloads / Path(args.labels_url).name
    try:
        download_file(args.labels_url, zip_path)
    except Exception as exc:
        print(f"box-label download failed, fallback to segments labels: {exc}", file=sys.stderr, flush=True)
        zip_path = downloads / Path(args.segments_labels_url).name
        download_file(args.segments_labels_url, zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root.parent)

    candidates = [
        root / "labels" / "train2017",
        root.parent / "coco" / "labels" / "train2017",
        root.parent / "coco2017" / "labels" / "train2017",
    ]
    for candidate in candidates:
        candidate_count = len(list(candidate.glob("*.txt"))) if candidate.exists() else 0
        if candidate_count >= args.count:
            if candidate.resolve() != labels_dir.resolve():
                labels_dir.parent.mkdir(parents=True, exist_ok=True)
                if labels_dir.exists():
                    shutil.rmtree(labels_dir)
                shutil.copytree(candidate, labels_dir)
            return labels_dir
    counts = ", ".join(f"{c}={len(list(c.glob('*.txt'))) if c.exists() else 0}" for c in candidates)
    raise FileNotFoundError(f"failed to locate enough extracted COCO train2017 labels; need {args.count}; {counts}")


def download_one_image(stem: str, image_dir: Path, url_root: str) -> tuple[str, bool, str]:
    dest = image_dir / f"{stem}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        return stem, True, "cached"
    url = f"{url_root.rstrip('/')}/{stem}.jpg"
    try:
        download_file(url, dest)
        return stem, True, "downloaded"
    except Exception as exc:
        return stem, False, repr(exc)


def ensure_images(stems: list[str], root: Path, args: argparse.Namespace) -> Path:
    image_dir = root / "images" / "train2017"
    image_dir.mkdir(parents=True, exist_ok=True)
    missing = [s for s in stems if not (image_dir / f"{s}.jpg").exists()]
    if missing and args.no_download:
        raise FileNotFoundError(f"{len(missing)} subset images missing under {image_dir}")
    if missing:
        print(f"download subset images: missing={len(missing)} workers={args.download_workers}", flush=True)
        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.download_workers)) as pool:
            futures = [pool.submit(download_one_image, stem, image_dir, args.image_url_root) for stem in missing]
            for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                stem, ok, message = fut.result()
                if not ok:
                    failed.append((stem, message))
                if i % 100 == 0 or i == len(futures):
                    print(f"image download progress: {i}/{len(futures)} failed={len(failed)}", flush=True)
        if failed:
            sample = ", ".join(f"{s}:{m}" for s, m in failed[:5])
            raise RuntimeError(f"failed to download {len(failed)} images; sample: {sample}")
    return image_dir


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    labels_dir = ensure_labels(root, args)
    labels = sorted([p for p in labels_dir.glob("*.txt")])
    if len(labels) < args.count:
        raise ValueError(f"requested {args.count}, but only found {len(labels)} label files in {labels_dir}")
    rng = random.Random(args.seed)
    selected_labels = sorted(rng.sample(labels, args.count))
    stems = [p.stem for p in selected_labels]
    image_dir = ensure_images(stems, root, args)
    subsets = root / "subsets"
    subsets.mkdir(parents=True, exist_ok=True)
    txt = subsets / f"{args.name}.txt"
    image_paths = [(image_dir / f"{stem}.jpg").resolve().as_posix() for stem in stems]
    txt.write_text("\n".join(image_paths) + "\n", encoding="utf-8")

    yaml = root / f"coco_{args.name}.yaml"
    lines = [
        f"path: {root.as_posix()}",
        f"train: {txt.as_posix()}",
        f"val: {txt.as_posix()}",
        "test:",
        "names:",
    ]
    for i, name in enumerate(COCO_NAMES):
        lines.append(f"  {i}: {name}")
    yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote subset txt: {txt}")
    print(f"wrote subset yaml: {yaml}")
    print(f"labels dir: {labels_dir}")
    print(f"images dir: {image_dir}")
    print(f"images: {len(image_paths)}")


if __name__ == "__main__":
    main()

