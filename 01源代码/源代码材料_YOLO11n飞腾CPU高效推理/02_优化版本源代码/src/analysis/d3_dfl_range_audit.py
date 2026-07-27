from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit DFL distance range requirements for YOLO labels")
    parser.add_argument("--data", required=True, help="YOLO dataset yaml")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--strides", default="8,16,32")
    parser.add_argument("--regmax-values", default="4,8,12,16")
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--json", default="results/json/d3_dfl_range_audit.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_dfl_range_audit.csv")
    parser.add_argument("--md", default="docs/report/d3_dfl_range_audit.md")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_split(data_yaml: Path, data: Dict[str, Any], split: str) -> List[Path]:
    root = Path(str(data.get("path", data_yaml.parent))).expanduser()
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    raw = data.get(split)
    if not raw:
        raise ValueError(f"split {split!r} missing in {data_yaml}")
    split_path = Path(str(raw))
    if not split_path.is_absolute():
        split_path = (root / split_path).resolve()
    if split_path.suffix.lower() == ".txt":
        return [Path(line.strip()) for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split_path.is_dir():
        return sorted([p for p in split_path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    raise FileNotFoundError(split_path)


def label_path_for_image(image: Path) -> Path:
    parts = list(image.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def image_size(path: Path) -> Tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        import cv2

        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        h, w = img.shape[:2]
        return int(w), int(h)


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - k) + ordered[hi] * (k - lo)


def nominal_stride(max_side: float) -> int:
    if max_side <= 64:
        return 8
    if max_side <= 128:
        return 16
    return 32


def audit_objects(image_paths: List[Path], imgsz: int, strides: List[int], sample_limit: int) -> Dict[str, Any]:
    objects: List[Dict[str, float]] = []
    missing_labels = 0
    missing_images = 0
    for image_path in image_paths[: sample_limit or None]:
        if not image_path.exists():
            missing_images += 1
            continue
        label_path = label_path_for_image(image_path)
        if not label_path.exists():
            missing_labels += 1
            continue
        w_img, h_img = image_size(image_path)
        gain = min(imgsz / w_img, imgsz / h_img)
        for raw in label_path.read_text(encoding="utf-8").splitlines():
            parts = raw.split()
            if len(parts) != 5:
                continue
            _, _, _, bw_norm, bh_norm = parts
            bw = float(bw_norm) * w_img * gain
            bh = float(bh_norm) * h_img * gain
            max_side = max(bw, bh)
            nominal = nominal_stride(max_side)
            row: Dict[str, float] = {
                "box_w_px": bw,
                "box_h_px": bh,
                "max_side_px": max_side,
                "nominal_stride": float(nominal),
                "nominal_center_need": max_side / (2.0 * nominal),
                "nominal_full_need": max_side / nominal,
            }
            for stride in strides:
                row[f"s{stride}_center_need"] = max_side / (2.0 * stride)
                row[f"s{stride}_full_need"] = max_side / stride
            objects.append(row)
    return {
        "objects": objects,
        "missing_images": missing_images,
        "missing_labels": missing_labels,
    }


def summarize(objects: List[Dict[str, float]], strides: List[int], regmax_values: List[int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    nominal_values = [o["nominal_center_need"] for o in objects]
    for regmax in regmax_values:
        default_range = float(regmax - 1)
        rp_range = 15.0
        base: Dict[str, Any] = {
            "regmax": regmax,
            "objects": len(objects),
            "nominal_center_p50": percentile(nominal_values, 0.50),
            "nominal_center_p90": percentile(nominal_values, 0.90),
            "nominal_center_p95": percentile(nominal_values, 0.95),
            "nominal_center_p99": percentile(nominal_values, 0.99),
            "default_range": default_range,
            "rp_range": rp_range,
            "default_nominal_exceed_ratio": sum(v > default_range for v in nominal_values) / len(objects) if objects else 0.0,
            "rp_nominal_exceed_ratio": sum(v > rp_range for v in nominal_values) / len(objects) if objects else 0.0,
        }
        for stride in strides:
            values = [o[f"s{stride}_center_need"] for o in objects]
            base[f"s{stride}_center_p95"] = percentile(values, 0.95)
            base[f"s{stride}_default_exceed_ratio"] = sum(v > default_range for v in values) / len(objects) if objects else 0.0
            base[f"s{stride}_rp_exceed_ratio"] = sum(v > rp_range for v in values) / len(objects) if objects else 0.0
        rows.append(base)
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    lines = [
        "# D3 DFL Range Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Dataset",
        "",
        f"- Data: `{report['data']}`",
        f"- Split: `{report['split']}`",
        f"- Images: `{report['images']}`",
        f"- Objects: `{report['objects']}`",
        f"- ImgSz: `{report['imgsz']}`",
        "",
        "## Summary",
        "",
        "| RegMax | Default Range | RP Range | Nominal Exceed Default | Nominal Exceed RP | Nominal P95 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {regmax} | {default_range:.1f} | {rp_range:.1f} | {default_nominal_exceed_ratio:.4f} | {rp_nominal_exceed_ratio:.4f} | {nominal_center_p95:.3f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- `Default Range` is the ordinary DFL decoded distance maximum, `regmax - 1` grid cells.",
            "- `RP Range` is the proposed range-preserving decoded distance maximum, fixed to 15 grid cells.",
            "- `Nominal Exceed` approximates the share of objects whose center-anchor side distance exceeds the range at the object-size nominal FPN stride.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    data = load_yaml(data_yaml)
    image_paths = resolve_split(data_yaml, data, args.split)
    strides = parse_int_list(args.strides)
    regmax_values = parse_int_list(args.regmax_values)
    audited = audit_objects(image_paths, args.imgsz, strides, args.sample_limit)
    rows = summarize(audited["objects"], strides, regmax_values)
    report = {
        "timestamp": time.strftime("%F %T"),
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "strides": strides,
        "regmax_values": regmax_values,
        "images": len(image_paths[: args.sample_limit or None]),
        "objects": len(audited["objects"]),
        "missing_images": audited["missing_images"],
        "missing_labels": audited["missing_labels"],
        "rows": rows,
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report, rows)
    print(json.dumps({"status": "passed", "json": args.json, "csv": args.csv, "md": args.md}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

