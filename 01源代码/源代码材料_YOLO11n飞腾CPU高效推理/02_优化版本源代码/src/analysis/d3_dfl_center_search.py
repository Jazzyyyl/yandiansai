from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search non-uniform DFL bin centers against YOLO-label distance statistics"
    )
    parser.add_argument("--data", required=True, help="YOLO dataset yaml")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--strides", default="8,16,32")
    parser.add_argument("--regmax-values", default="8,12,16")
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--modes", default="linear,log,quantile,hybrid")
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--json", default="results/json/d3_dfl_center_search.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_dfl_center_search.csv")
    parser.add_argument("--md", default="docs/report/d3_dfl_center_search.md")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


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
    split_path = Path(str(raw)).expanduser()
    if not split_path.is_absolute():
        split_path = (root / split_path).resolve()
    if split_path.suffix.lower() == ".txt":
        return [Path(line.strip()) for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split_path.is_dir():
        return sorted([p for p in split_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES])
    if split_path.is_file() and split_path.suffix.lower() in IMAGE_SUFFIXES:
        return [split_path]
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


def scale_group(max_side: float) -> str:
    if max_side <= 64:
        return "small"
    if max_side <= 128:
        return "medium"
    return "large"


def collect_objects(image_paths: List[Path], imgsz: int, strides: List[int], sample_limit: int) -> Dict[str, Any]:
    objects: List[Dict[str, float | str]] = []
    missing_images = 0
    missing_labels = 0
    bad_labels = 0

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
                bad_labels += 1
                continue
            try:
                _, _, _, bw_norm, bh_norm = parts
                bw = float(bw_norm) * w_img * gain
                bh = float(bh_norm) * h_img * gain
            except ValueError:
                bad_labels += 1
                continue

            max_side = max(bw, bh)
            nominal = nominal_stride(max_side)
            row: Dict[str, float | str] = {
                "box_w_px": bw,
                "box_h_px": bh,
                "max_side_px": max_side,
                "scale_group": scale_group(max_side),
                "nominal_stride": float(nominal),
                "nominal_center_need": max_side / (2.0 * nominal),
            }
            for stride in strides:
                row[f"s{stride}_center_need"] = max_side / (2.0 * stride)
            objects.append(row)

    return {
        "objects": objects,
        "missing_images": missing_images,
        "missing_labels": missing_labels,
        "bad_labels": bad_labels,
    }


def linear_centers(regmax: int, rp_range: float) -> List[float]:
    if regmax <= 1:
        return [0.0]
    step = rp_range / float(regmax - 1)
    return [i * step for i in range(regmax)]


def log_centers(regmax: int, rp_range: float, alpha: float = 3.0) -> List[float]:
    if regmax <= 1:
        return [0.0]
    denom = alpha
    log_base = math.log1p(alpha)
    centers = []
    for i in range(regmax):
        t = i / float(regmax - 1)
        centers.append(rp_range * (math.exp(log_base * t) - 1.0) / denom)
    centers[-1] = rp_range
    return centers


def quantile_centers(values: List[float], regmax: int, rp_range: float) -> List[float]:
    if regmax <= 1:
        return [0.0]
    clamped = [min(max(v, 0.0), rp_range) for v in values]
    centers = [percentile(clamped, i / float(regmax - 1)) for i in range(regmax)]
    centers[0] = 0.0
    centers[-1] = rp_range
    for i in range(1, len(centers)):
        if centers[i] < centers[i - 1]:
            centers[i] = centers[i - 1]
    return centers


def hybrid_centers(regmax: int, rp_range: float) -> List[float]:
    if regmax <= 1:
        return [0.0]
    dense_count = max(2, int(math.ceil(regmax * 0.70)))
    sparse_count = regmax - dense_count + 1
    dense_limit = min(7.0, rp_range * 0.55)
    dense = linear_centers(dense_count, dense_limit)
    sparse = linear_centers(sparse_count, rp_range - dense_limit)
    shifted_sparse = [dense_limit + x for x in sparse[1:]]
    centers = dense + shifted_sparse
    centers[-1] = rp_range
    return centers[:regmax]


def make_centers(mode: str, values: List[float], regmax: int, rp_range: float) -> List[float]:
    if mode == "linear":
        return linear_centers(regmax, rp_range)
    if mode == "log":
        return log_centers(regmax, rp_range)
    if mode == "quantile":
        return quantile_centers(values, regmax, rp_range)
    if mode == "hybrid":
        return hybrid_centers(regmax, rp_range)
    raise ValueError(f"unknown center mode: {mode}")


def nearest_error(value: float, centers: List[float]) -> float:
    return min(abs(value - center) for center in centers)


def summarize_errors(values: List[float], centers: List[float], rp_range: float) -> Dict[str, float]:
    if not values:
        return {
            "count": 0,
            "exceed_ratio": 0.0,
            "mean_abs_error": 0.0,
            "p50_abs_error": 0.0,
            "p90_abs_error": 0.0,
            "p95_abs_error": 0.0,
            "p99_abs_error": 0.0,
            "max_abs_error": 0.0,
            "max_gap": 0.0,
        }
    errors = [nearest_error(min(max(v, 0.0), rp_range), centers) for v in values]
    gaps = [centers[i] - centers[i - 1] for i in range(1, len(centers))]
    return {
        "count": len(values),
        "exceed_ratio": sum(v > rp_range for v in values) / len(values),
        "mean_abs_error": sum(errors) / len(errors),
        "p50_abs_error": percentile(errors, 0.50),
        "p90_abs_error": percentile(errors, 0.90),
        "p95_abs_error": percentile(errors, 0.95),
        "p99_abs_error": percentile(errors, 0.99),
        "max_abs_error": max(errors),
        "max_gap": max(gaps) if gaps else 0.0,
    }


def center_string(centers: List[float]) -> str:
    return " ".join(f"{v:.4f}" for v in centers)


def build_rows(
    objects: List[Dict[str, float | str]],
    strides: List[int],
    regmax_values: List[int],
    modes: List[str],
    rp_range: float,
    metadata: Dict[str, Any],
) -> List[Dict[str, Any]]:
    target_values: Dict[Tuple[str, str], List[float]] = {("nominal", "all"): []}
    for group in ["small", "medium", "large"]:
        target_values[("nominal", group)] = []
    for stride in strides:
        target_values[(f"s{stride}", "all")] = []

    for obj in objects:
        group = str(obj["scale_group"])
        nominal = float(obj["nominal_center_need"])
        target_values[("nominal", "all")].append(nominal)
        target_values[("nominal", group)].append(nominal)
        for stride in strides:
            target_values[(f"s{stride}", "all")].append(float(obj[f"s{stride}_center_need"]))

    rows: List[Dict[str, Any]] = []
    for regmax in regmax_values:
        for (target, group), values in target_values.items():
            if not values:
                continue
            for mode in modes:
                centers = make_centers(mode, values, regmax, rp_range)
                summary = summarize_errors(values, centers, rp_range)
                rows.append(
                    {
                        **metadata,
                        "regmax": regmax,
                        "rp_range": rp_range,
                        "mode": mode,
                        "target": target,
                        "group": group,
                        **summary,
                        "centers": center_string(centers),
                    }
                )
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


def best_rows(rows: List[Dict[str, Any]], regmax: int, target: str = "nominal", group: str = "all") -> List[Dict[str, Any]]:
    subset = [r for r in rows if r["regmax"] == regmax and r["target"] == target and r["group"] == group]
    return sorted(subset, key=lambda r: (float(r["mean_abs_error"]), float(r["p95_abs_error"])))


def write_md(path: Path, report: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    regmax_values = report["regmax_values"]
    lines = [
        "# D3 Non-Uniform DFL Center Search",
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
        f"- RP range: `{report['rp_range']}`",
        "",
        "## Nominal Distance Search",
        "",
        "| RegMax | Rank | Mode | Mean Abs Err | P95 Abs Err | Max Gap | Exceed | Centers |",
        "|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for regmax in regmax_values:
        for rank, row in enumerate(best_rows(rows, regmax)[:4], 1):
            lines.append(
                "| {regmax} | {rank} | {mode} | {mean_abs_error:.4f} | {p95_abs_error:.4f} | {max_gap:.4f} | {exceed_ratio:.4f} | `{centers}` |".format(
                    rank=rank, **row
                )
            )

    lines.extend(
        [
            "",
            "## How To Read",
            "",
            "- `linear` is the current RP-DFL baseline with evenly spaced decoded distances.",
            "- `log` and `hybrid` intentionally allocate more resolution near short distances.",
            "- `quantile` places centers from the measured distance distribution and is the main data-driven candidate.",
            "- A candidate is worth training only if it reduces mean and p95 quantization error without creating a large max-gap tail.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    data = load_yaml(data_yaml)
    image_paths = resolve_split(data_yaml, data, args.split)
    strides = parse_int_list(args.strides)
    regmax_values = parse_int_list(args.regmax_values)
    modes = parse_str_list(args.modes)

    audited = collect_objects(image_paths, args.imgsz, strides, args.sample_limit)
    metadata = {
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "images": len(image_paths[: args.sample_limit or None]),
        "objects": len(audited["objects"]),
    }
    rows = build_rows(
        audited["objects"],
        strides=strides,
        regmax_values=regmax_values,
        modes=modes,
        rp_range=args.rp_range,
        metadata=metadata,
    )
    report = {
        "timestamp": time.strftime("%F %T"),
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "strides": strides,
        "regmax_values": regmax_values,
        "rp_range": args.rp_range,
        "modes": modes,
        "images": metadata["images"],
        "objects": metadata["objects"],
        "missing_images": audited["missing_images"],
        "missing_labels": audited["missing_labels"],
        "bad_labels": audited["bad_labels"],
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

