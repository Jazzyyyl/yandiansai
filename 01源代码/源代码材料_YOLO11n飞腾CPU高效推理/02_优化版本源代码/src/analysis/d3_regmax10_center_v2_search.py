from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.d3_decode_aware_dfl_center_search import (  # noqa: E402
    decoded_box_error,
    simulated_prediction,
)
from src.common.d3_dfl_distill_utils import (  # noqa: E402
    StatAccumulator,
    forward_raw,
    gather_topk_alignment,
    image_batch,
    load_yolo_model,
    resolve_split,
    select_images,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RegMax10 center search using label-distance and teacher-decode objectives")
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_10k.yaml")
    parser.add_argument("--ann", default="")
    parser.add_argument("--split", default="train")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--regmax", type=int, default=10)
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--max-label-images", type=int, default=10000)
    parser.add_argument("--max-teacher-images", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--strides", default="8,16,32")
    parser.add_argument("--topk", type=int, default=200)
    parser.add_argument("--label-weight", type=float, default=0.015)
    parser.add_argument("--json", default="results/json/d3_regmax10_center_v2_search.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_regmax10_center_v2_search.csv")
    parser.add_argument("--md", default="docs/report/d3_regmax10_center_v2_search.md")
    return parser.parse_args()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_root(data_yaml: Path) -> Path:
    data = load_yaml(data_yaml)
    root = Path(str(data.get("path", data_yaml.parent))).expanduser()
    return root if root.is_absolute() else (data_yaml.parent / root).resolve()


def image_paths_for_split(data_yaml: Path, split: str, limit: int) -> List[Path]:
    return select_images(resolve_split(data_yaml, split), limit)


def default_ann_path(root: Path, split: str) -> Path:
    name = "instances_train2017.json" if "train" in split else "instances_val2017.json"
    return root / "annotations" / name


def parse_ints(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.replace("/", ",").split(",") if x.strip()]


def linspace(regmax: int, end: float) -> List[float]:
    return [end * i / float(regmax - 1) for i in range(regmax)]


def fmt_centers(values: Sequence[float]) -> str:
    return " ".join(f"{float(v):.4f}".rstrip("0").rstrip(".") for v in values)


def unique_candidates(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for item in items:
        centers = [float(v) for v in item["centers"]]
        centers[0] = 0.0
        centers[-1] = float(centers[-1])
        key = tuple(round(v, 4) for v in centers)
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": item["name"], "centers": centers})
    return out


def log_centers(regmax: int, rp_range: float, alpha: float) -> List[float]:
    base = math.log1p(alpha)
    values = [rp_range * (math.exp(base * i / float(regmax - 1)) - 1.0) / alpha for i in range(regmax)]
    values[0] = 0.0
    values[-1] = rp_range
    return values


def power_centers(regmax: int, rp_range: float, gamma: float) -> List[float]:
    values = [rp_range * ((i / float(regmax - 1)) ** gamma) for i in range(regmax)]
    values[0] = 0.0
    values[-1] = rp_range
    return values


def hybrid_centers(regmax: int, rp_range: float, dense_count: int, dense_limit: float) -> List[float]:
    dense_count = max(2, min(regmax - 1, int(dense_count)))
    sparse_count = regmax - dense_count + 1
    dense = [dense_limit * i / float(dense_count - 1) for i in range(dense_count)]
    tail = [(rp_range - dense_limit) * i / float(sparse_count - 1) for i in range(sparse_count)]
    values = dense + [dense_limit + x for x in tail[1:]]
    values[0] = 0.0
    values[-1] = rp_range
    return values[:regmax]


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo))


def quantile_centers(values: Sequence[float], regmax: int, rp_range: float) -> List[float]:
    clamped = [min(max(float(v), 0.0), rp_range) for v in values]
    centers = [percentile(clamped, i / float(regmax - 1)) for i in range(regmax)]
    centers[0] = 0.0
    centers[-1] = rp_range
    for i in range(1, len(centers)):
        centers[i] = max(centers[i], centers[i - 1])
    return centers


def candidate_pool(regmax: int, rp_range: float, label_values: Sequence[float]) -> List[Dict[str, Any]]:
    fixed = [
        {"name": "r10_linear_rp15", "centers": linspace(regmax, rp_range)},
        {"name": "r10_dense_head_tail", "centers": [0, 1, 2, 3, 4, 5, 6, 8, 11, 15]},
        {"name": "r10_train_like", "centers": [0, 1, 2, 3, 4, 5, 6, 7, 10, 15]},
        {"name": "r10_old_linear0_9", "centers": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]},
    ]
    generated: List[Dict[str, Any]] = []
    for alpha in [1.5, 2.0, 3.0, 5.0, 8.0]:
        generated.append({"name": f"auto_log_a{alpha:g}", "centers": log_centers(regmax, rp_range, alpha)})
    for gamma in [0.65, 0.75, 0.9, 1.1, 1.25, 1.5, 1.8, 2.2]:
        generated.append({"name": f"auto_power_g{gamma:g}", "centers": power_centers(regmax, rp_range, gamma)})
    for dense_count in [6, 7, 8]:
        for dense_limit in [6.0, 7.0, 8.0, 9.0, 10.0]:
            generated.append({"name": f"auto_hybrid_d{dense_count}_l{dense_limit:g}", "centers": hybrid_centers(regmax, rp_range, dense_count, dense_limit)})
    if label_values:
        generated.append({"name": "auto_label_quantile", "centers": quantile_centers(label_values, regmax, rp_range)})
    return unique_candidates(fixed + generated)


def estimated_stride(max_side: float) -> float:
    return 8.0 if max_side <= 64.0 else 16.0 if max_side <= 192.0 else 32.0


def collect_label_distances(ann_path: Path, image_ids: Sequence[int], imgsz: int, rp_range: float) -> List[float]:
    dataset = json.loads(ann_path.read_text(encoding="utf-8"))
    images = {int(img["id"]): img for img in dataset.get("images", [])}
    allowed = set(int(i) for i in image_ids)
    values: List[float] = []
    for ann in dataset.get("annotations", []):
        image_id = int(ann.get("image_id", -1))
        if image_id not in allowed or int(ann.get("iscrowd", 0)):
            continue
        image = images.get(image_id, {})
        iw = max(float(image.get("width", 1.0)), 1.0)
        ih = max(float(image.get("height", 1.0)), 1.0)
        gain = min(float(imgsz) / iw, float(imgsz) / ih)
        _, _, w, h = ann["bbox"]
        sw = float(w) * gain
        sh = float(h) * gain
        stride = estimated_stride(max(sw, sh))
        values.extend([min(sw / (2.0 * stride), rp_range), min(sh / (2.0 * stride), rp_range)])
    return values


def yolo_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for idx, part in enumerate(parts):
        if part == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def collect_yolo_label_distances(image_paths: Sequence[Path], imgsz: int, rp_range: float) -> List[float]:
    from PIL import Image

    values: List[float] = []
    for image_path in image_paths:
        label_path = yolo_label_path(Path(image_path))
        if not label_path.exists():
            continue
        with Image.open(image_path) as im:
            iw, ih = im.size
        gain = min(float(imgsz) / max(float(iw), 1.0), float(imgsz) / max(float(ih), 1.0))
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.strip().split()
            if len(fields) < 5:
                continue
            try:
                w = float(fields[3]) * float(iw)
                h = float(fields[4]) * float(ih)
            except ValueError:
                continue
            sw = w * gain
            sh = h * gain
            stride = estimated_stride(max(sw, sh))
            values.extend([min(sw / (2.0 * stride), rp_range), min(sh / (2.0 * stride), rp_range)])
    return values


def nearest_abs_error(values: Sequence[float], centers: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"label_mae": 0.0, "label_p95": 0.0, "label_max_gap": 0.0}
    errors = [min(abs(float(v) - float(c)) for c in centers) for v in values]
    gaps = [float(centers[i]) - float(centers[i - 1]) for i in range(1, len(centers))]
    return {
        "label_mae": sum(errors) / len(errors),
        "label_p95": percentile(errors, 0.95),
        "label_max_gap": max(gaps) if gaps else 0.0,
    }


def teacher_decode_scores(args: argparse.Namespace, candidates: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    if args.max_teacher_images <= 0:
        return {item["name"]: {} for item in candidates}
    import torch

    paths = select_images(resolve_split(Path(args.data), args.split), args.max_teacher_images)
    teacher = load_yolo_model(args.teacher, args.device)
    strides = parse_ints(args.strides)
    accs = {
        item["name"]: {
            "decoded": StatAccumulator(),
            "topk_l1": StatAccumulator(),
            "topk_iou": StatAccumulator(),
            "topk_score": StatAccumulator(),
            "topk_class": StatAccumulator(),
        }
        for item in candidates
    }
    with torch.no_grad():
        for start in range(0, len(paths), args.batch):
            batch, _ = image_batch(paths[start : start + args.batch], args.imgsz, args.device)
            teacher_pred, teacher_levels = forward_raw(teacher, batch)
            for item in candidates:
                sim = simulated_prediction(teacher_levels, item["centers"], strides)
                aligned = gather_topk_alignment(teacher_pred, sim, args.topk)
                accs[item["name"]]["decoded"].add_tensor(decoded_box_error(teacher_pred, sim))
                if aligned:
                    accs[item["name"]]["topk_l1"].add_tensor(aligned.get("box_l1"))
                    accs[item["name"]]["topk_iou"].add_tensor(aligned.get("box_iou"))
                    accs[item["name"]]["topk_score"].add_tensor(aligned.get("score_l1"))
                    accs[item["name"]]["topk_class"].add_tensor(aligned.get("class_agreement"))
    out: Dict[str, Dict[str, float]] = {}
    for name, metrics in accs.items():
        row: Dict[str, float] = {}
        row.update(metrics["decoded"].summary("decoded_l1"))
        row.update(metrics["topk_l1"].summary("topk_l1"))
        row.update(metrics["topk_iou"].summary("topk_iou"))
        row.update(metrics["topk_score"].summary("topk_score_l1"))
        row.update(metrics["topk_class"].summary("topk_class_agreement"))
        out[name] = row
    return out


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 RegMax10 Center V2 Search",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Data: `{report['data']}`",
        f"- Annotation: `{report['ann']}`",
        f"- Label source: `{report['label_source']}`",
        f"- Label images: `{report['label_images']}`",
        f"- Teacher images: `{report['teacher_images']}`",
        f"- RegMax / range: `{report['regmax']}` / `{report['rp_range']}`",
        "",
        "## Top Candidates",
        "",
        "| Rank | Candidate | Score | Label MAE | Decoded L1 | Top-k IoU | Centers |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"][:16]:
        lines.append(
            f"| {row['rank']} | `{row['candidate']}` | {row['score']:.6f} | "
            f"{row['label_mae']:.6f} | {row.get('decoded_l1_mean', 0.0):.6f} | "
            f"{row.get('topk_iou_mean', 0.0):.6f} | `{row['centers']}` |"
        )
    lines.extend(
        [
            "",
            "## Decision Rule",
            "",
            "- Promote the best fixed candidate and the best auto candidate to short supervised training.",
            "- A candidate must improve label-distance MAE or teacher top-k IoU over `r10_old_linear0_9` before long KD.",
            "- Final promotion still requires COCO500/1000 and Phytium E2E gates.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    root = resolve_root(data_yaml)
    image_paths = image_paths_for_split(data_yaml, args.split, args.max_label_images)
    image_ids = [int(p.stem) for p in image_paths]
    ann_path = Path(args.ann) if args.ann else default_ann_path(root, args.split)
    if ann_path.exists():
        label_values = collect_label_distances(ann_path, image_ids, args.imgsz, args.rp_range)
        label_source = "coco_annotations"
    else:
        label_values = collect_yolo_label_distances(image_paths, args.imgsz, args.rp_range)
        label_source = "yolo_labels"
    candidates = candidate_pool(args.regmax, args.rp_range, label_values)
    teacher_scores = teacher_decode_scores(args, candidates)
    rows: List[Dict[str, Any]] = []
    for item in candidates:
        label = nearest_abs_error(label_values, item["centers"])
        teacher = teacher_scores.get(item["name"], {})
        topk_iou = float(teacher.get("topk_iou_mean", 0.0))
        topk_l1 = float(teacher.get("topk_l1_mean", 0.0))
        decoded_l1 = float(teacher.get("decoded_l1_mean", 0.0))
        score = topk_iou - 0.0025 * topk_l1 - 0.0005 * decoded_l1 - args.label_weight * label["label_mae"]
        row = {
            "candidate": item["name"],
            "regmax": args.regmax,
            "rp_range": args.rp_range,
            "centers": fmt_centers(item["centers"]),
            **label,
            **teacher,
            "score": score,
        }
        rows.append(row)
    rows.sort(key=lambda r: float(r["score"]), reverse=True)
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    report = {
        "timestamp": time.strftime("%F %T"),
        "data": args.data,
        "ann": str(ann_path),
        "label_source": label_source,
        "label_images": len(image_ids),
        "teacher_images": args.max_teacher_images,
        "label_distance_count": len(label_values),
        "regmax": args.regmax,
        "rp_range": args.rp_range,
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(json.dumps({"status": "passed", "json": args.json, "csv": args.csv, "md": args.md, "best": rows[0]["candidate"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

