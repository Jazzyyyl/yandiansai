from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download COCO val2017 images one by one")
    parser.add_argument("--root", default="datasets/coco2017")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="0 means all images")
    return parser.parse_args()


def load_images(root: Path, limit: int) -> List[Dict[str, Any]]:
    ann_path = root / "annotations" / "instances_val2017.json"
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    images = sorted(data["images"], key=lambda item: str(item["file_name"]))
    if limit > 0:
        images = images[:limit]
    return images


def looks_like_jpeg(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    with path.open("rb") as f:
        head = f.read(2)
        f.seek(-2, 2)
        tail = f.read(2)
    return head == b"\xff\xd8" and tail == b"\xff\xd9"


def download_one(root: Path, image: Dict[str, Any], timeout: int, retries: int) -> Tuple[str, str, int]:
    out_dir = root / "images" / "val2017"
    out_dir.mkdir(parents=True, exist_ok=True)
    file_name = str(image["file_name"])
    dest = out_dir / file_name
    if looks_like_jpeg(dest):
        return file_name, "skipped", dest.stat().st_size

    url = str(image.get("coco_url") or f"http://images.cocodataset.org/val2017/{file_name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "phytium-vision-turbo/1.0"}
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as f:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
            if not looks_like_jpeg(dest):
                raise ValueError(f"downloaded file is not a complete jpeg: {dest}")
            return file_name, "downloaded", dest.stat().st_size
        except (OSError, TimeoutError, urllib.error.URLError, ValueError) as exc:
            last_error = repr(exc)
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
            time.sleep(min(10, attempt * 2))
    return file_name, f"failed:{last_error}", 0


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    images = load_images(root, args.limit)
    total = len(images)
    ok = 0
    failed: List[Tuple[str, str]] = []
    started = time.perf_counter()
    print(f"images={total} workers={args.workers}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(download_one, root, image, args.timeout, args.retries)
            for image in images
        ]
        for idx, future in enumerate(concurrent.futures.as_completed(futures), 1):
            file_name, status, size = future.result()
            if status in {"skipped", "downloaded"}:
                ok += 1
            else:
                failed.append((file_name, status))
            if idx % 100 == 0 or status.startswith("failed"):
                elapsed = time.perf_counter() - started
                print(f"progress {idx}/{total} ok={ok} failed={len(failed)} elapsed={elapsed:.1f}s last={file_name}:{status}:{size}", flush=True)

    elapsed = time.perf_counter() - started
    print(f"done total={total} ok={ok} failed={len(failed)} elapsed={elapsed:.1f}s")
    if failed:
        for file_name, status in failed[:50]:
            print(f"FAILED {file_name} {status}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

