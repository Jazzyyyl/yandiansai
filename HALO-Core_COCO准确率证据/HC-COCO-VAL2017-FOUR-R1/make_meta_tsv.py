from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    manifest_path = Path(args.manifest).resolve()
    if output.exists() or manifest_path.exists():
        raise FileExistsError("immutable metadata output already exists")
    value = json.loads(source.read_text(encoding="utf-8"))
    rows = value["rows"]
    if value.get("images") != 5000 or len(rows) != 5000:
        raise ValueError("COCO metadata must contain exactly 5000 rows")
    if value.get("imgsz") != 640 or value.get("tensor_shape") != [3, 640, 640]:
        raise ValueError("unexpected tensor shape")
    image_ids = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "image_id", "orig_h", "orig_w", "gain", "pad_x", "pad_y"])
        for expected_index, row in enumerate(rows):
            if int(row["index"]) != expected_index:
                raise ValueError(f"non-contiguous metadata index at {expected_index}")
            image_id = int(row["image_id"])
            image_ids.append(image_id)
            writer.writerow(
                [
                    expected_index,
                    image_id,
                    int(row["orig_h"]),
                    int(row["orig_w"]),
                    repr(float(row["gain"])),
                    repr(float(row["pad_x"])),
                    repr(float(row["pad_y"])),
                ]
            )
    image_ids_sha256 = hashlib.sha256(",".join(map(str, image_ids)).encode("ascii")).hexdigest()
    manifest = {
        "schema_version": 1,
        "source": {"path": str(source), "bytes": source.stat().st_size, "sha256": sha256(source)},
        "output": {"path": str(output), "bytes": output.stat().st_size, "sha256": sha256(output)},
        "rows": len(rows),
        "image_ids_sha256": image_ids_sha256,
        "first_image_id": image_ids[0],
        "last_image_id": image_ids[-1],
    }
    if image_ids_sha256 != "650f780b44aa5a9b65c66ecb0a7ea5345919bb427ea4e6ef8dd42bd3083351b8":
        raise ValueError("image ID sequence hash does not match the frozen full COCO val set")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
