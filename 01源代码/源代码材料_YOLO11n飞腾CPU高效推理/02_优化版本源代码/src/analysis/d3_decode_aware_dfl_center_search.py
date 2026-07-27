from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.d3_dfl_distill_utils import (  # noqa: E402
    StatAccumulator,
    forward_raw,
    gather_topk_alignment,
    image_batch,
    load_yolo_model,
    prediction_to_bcn,
    resolve_split,
    save_json,
    select_images,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode-aware DFL center search using teacher logits and decoded box consistency")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_10k.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--max-images", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--regmax", type=int, default=12)
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--strides", default="8,16,32")
    parser.add_argument("--topk", type=int, default=200)
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_decode_aware_dfl_center_search.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def parse_ints(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.replace("/", ",").split(",") if x.strip()]


def linear_centers(regmax: int, rp_range: float) -> List[float]:
    if regmax <= 1:
        return [0.0]
    return [rp_range * i / float(regmax - 1) for i in range(regmax)]


def log_centers(regmax: int, rp_range: float, alpha: float) -> List[float]:
    if regmax <= 1:
        return [0.0]
    base = math.log1p(alpha)
    values = [rp_range * (math.exp(base * i / float(regmax - 1)) - 1.0) / alpha for i in range(regmax)]
    values[0] = 0.0
    values[-1] = rp_range
    return values


def power_centers(regmax: int, rp_range: float, gamma: float) -> List[float]:
    if regmax <= 1:
        return [0.0]
    values = [rp_range * ((i / float(regmax - 1)) ** gamma) for i in range(regmax)]
    values[0] = 0.0
    values[-1] = rp_range
    return values


def hybrid_centers(regmax: int, rp_range: float, dense_frac: float, dense_limit: float) -> List[float]:
    if regmax <= 1:
        return [0.0]
    dense_count = max(2, min(regmax - 1, int(round(regmax * dense_frac))))
    sparse_count = regmax - dense_count + 1
    dense_limit = max(1.0, min(float(dense_limit), rp_range - 0.5))
    dense = linear_centers(dense_count, dense_limit)
    sparse = linear_centers(sparse_count, rp_range - dense_limit)
    values = dense + [dense_limit + x for x in sparse[1:]]
    values[0] = 0.0
    values[-1] = rp_range
    return values[:regmax]


def candidate_centers(regmax: int, rp_range: float) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    candidates.append({"name": "linear", "centers": linear_centers(regmax, rp_range)})
    for alpha in [1.5, 2.0, 3.0, 5.0, 8.0]:
        candidates.append({"name": f"log_a{alpha:g}", "centers": log_centers(regmax, rp_range, alpha)})
    for gamma in [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]:
        candidates.append({"name": f"power_g{gamma:g}", "centers": power_centers(regmax, rp_range, gamma)})
    for dense_frac in [0.55, 0.65, 0.70, 0.75, 0.85]:
        for dense_limit in [5.0, 6.0, 7.0, 8.0, 9.0]:
            candidates.append({"name": f"hybrid_f{dense_frac:g}_l{dense_limit:g}", "centers": hybrid_centers(regmax, rp_range, dense_frac, dense_limit)})

    unique: Dict[str, Dict[str, Any]] = {}
    seen = set()
    for item in candidates:
        key = tuple(round(float(v), 4) for v in item["centers"])
        if key in seen:
            continue
        seen.add(key)
        unique[item["name"]] = item
    return list(unique.values())


def center_string(values: Sequence[float]) -> str:
    return " ".join(f"{float(v):.4f}" for v in values)


def resampled_distance_from_teacher_level(level: Any, centers: Sequence[float], teacher_regmax: int = 16):
    import torch

    b, c, h, w = level.shape
    n = h * w
    box_logits = level[:, : 4 * teacher_regmax].reshape(b, 4, teacher_regmax, n)
    samples = []
    for raw_center in centers:
        center = max(0.0, min(float(raw_center), float(teacher_regmax - 1)))
        lo = int(math.floor(center))
        hi = int(math.ceil(center))
        if lo == hi:
            value = box_logits[:, :, lo, :]
        else:
            weight = center - lo
            value = box_logits[:, :, lo, :] * (1.0 - weight) + box_logits[:, :, hi, :] * weight
        samples.append(value)
    reduced = torch.stack(samples, dim=2)
    prob = reduced.softmax(dim=2)
    center_tensor = torch.tensor(list(centers), device=level.device, dtype=level.dtype).view(1, 1, len(centers), 1)
    return (prob * center_tensor).sum(dim=2)


def decode_ltrb_to_xywh(distance: Any, h: int, w: int, stride: int):
    import torch

    ys = torch.arange(h, device=distance.device, dtype=distance.dtype) + 0.5
    xs = torch.arange(w, device=distance.device, dtype=distance.dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    anchor_x = grid_x.reshape(1, 1, h * w)
    anchor_y = grid_y.reshape(1, 1, h * w)
    l = distance[:, 0:1, :]
    t = distance[:, 1:2, :]
    r = distance[:, 2:3, :]
    b = distance[:, 3:4, :]
    x1 = (anchor_x - l) * stride
    y1 = (anchor_y - t) * stride
    x2 = (anchor_x + r) * stride
    y2 = (anchor_y + b) * stride
    return torch.cat(((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1), dim=1)


def simulated_prediction(teacher_levels: Sequence[Any], centers: Sequence[float], strides: Sequence[int], nc: int = 80):
    import torch

    boxes = []
    classes = []
    for level, stride in zip(teacher_levels, strides):
        _, _, h, w = level.shape
        dist = resampled_distance_from_teacher_level(level, centers)
        boxes.append(decode_ltrb_to_xywh(dist, h, w, int(stride)))
        classes.append(level[:, 64 : 64 + nc].reshape(level.shape[0], nc, h * w).sigmoid())
    return torch.cat((torch.cat(boxes, dim=2), torch.cat(classes, dim=2)), dim=1)


def decoded_box_error(teacher_pred: Any, simulated_pred: Any):
    teacher = prediction_to_bcn(teacher_pred)
    student = prediction_to_bcn(simulated_pred)
    if teacher is None or student is None:
        return None
    n = min(teacher.shape[2], student.shape[2])
    return (student[:, :4, :n] - teacher[:, :4, :n]).abs()


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    fields = [
        "rank",
        "candidate",
        "regmax",
        "score",
        "decoded_box_l1_mean",
        "decoded_box_l1_p50",
        "decoded_box_l1_p95",
        "topk_box_l1_mean",
        "topk_box_iou_mean",
        "topk_box_iou_p50",
        "topk_score_l1_mean",
        "topk_class_agreement_mean",
        "centers",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 Decode-Aware DFL Center Search",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Teacher: `{report['teacher']}`",
        f"- Data: `{report['data']}`",
        f"- Images: `{report['images']}`",
        f"- RegMax: `{report['regmax']}`",
        f"- RP range: `{report['rp_range']}`",
        "",
        "## Top Candidates",
        "",
        "| Rank | Candidate | Score | Decoded L1 | Top-k L1 | Top-k IoU | Centers |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"][:12]:
        lines.append(
            f"| {row['rank']} | `{row['candidate']}` | {row['score']:.6f} | "
            f"{row['decoded_box_l1_mean']:.6f} | {row['topk_box_l1_mean']:.6f} | "
            f"{row['topk_box_iou_mean']:.6f} | `{row['centers']}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This search is decode-aware: candidates are ranked by decoded box and teacher top-k consistency, not by scalar label-distance quantization error.",
            "- A candidate is only useful if it improves top-k IoU or decoded L1 over the previous HybridDFL center layout.",
            "- The winning center layout should still be followed by real distillation and COCO validation.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    strides = parse_ints(args.strides)
    if len(strides) != 3:
        raise ValueError("--strides must contain 3 values")
    out_json = Path(args.json or f"results/json/d3_decode_aware_dfl_center_search_regmax{args.regmax}_img{args.imgsz}_n{args.max_images}.json")
    out_md = Path(args.md or f"docs/report/d3_decode_aware_dfl_center_search_regmax{args.regmax}_img{args.imgsz}_n{args.max_images}.md")

    import torch

    paths = select_images(resolve_split(Path(args.data), args.split), args.max_images)
    if not paths:
        raise FileNotFoundError(f"no images found for {args.data}:{args.split}")
    teacher = load_yolo_model(args.teacher, args.device)
    candidates = candidate_centers(args.regmax, args.rp_range)
    accs: Dict[str, Dict[str, StatAccumulator]] = {
        item["name"]: {
            "decoded": StatAccumulator(),
            "topk_l1": StatAccumulator(),
            "topk_iou": StatAccumulator(),
            "topk_score": StatAccumulator(),
            "topk_class": StatAccumulator(),
        }
        for item in candidates
    }

    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(paths), args.batch):
            batch_paths = paths[start : start + args.batch]
            images, _ = image_batch(batch_paths, args.imgsz, args.device)
            teacher_pred, teacher_levels = forward_raw(teacher, images)
            if len(teacher_levels) != 3:
                raise RuntimeError(f"expected 3 teacher levels, got {len(teacher_levels)}")
            for item in candidates:
                sim = simulated_prediction(teacher_levels, item["centers"], strides)
                aligned = gather_topk_alignment(teacher_pred, sim, args.topk)
                accs[item["name"]]["decoded"].add_tensor(decoded_box_error(teacher_pred, sim))
                if aligned:
                    accs[item["name"]]["topk_l1"].add_tensor(aligned.get("box_l1"))
                    accs[item["name"]]["topk_iou"].add_tensor(aligned.get("box_iou"))
                    accs[item["name"]]["topk_score"].add_tensor(aligned.get("score_l1"))
                    accs[item["name"]]["topk_class"].add_tensor(aligned.get("class_agreement"))

    rows: List[Dict[str, Any]] = []
    by_name = {item["name"]: item for item in candidates}
    for name, metrics in accs.items():
        row: Dict[str, Any] = {
            "candidate": name,
            "regmax": args.regmax,
            "centers": center_string(by_name[name]["centers"]),
        }
        row.update(metrics["decoded"].summary("decoded_box_l1"))
        row.update(metrics["topk_l1"].summary("topk_box_l1"))
        row.update(metrics["topk_iou"].summary("topk_box_iou"))
        row.update(metrics["topk_score"].summary("topk_score_l1"))
        row.update(metrics["topk_class"].summary("topk_class_agreement"))
        row["score"] = float(row.get("topk_box_iou_mean", 0.0)) - 0.0025 * float(row.get("topk_box_l1_mean", 0.0)) - 0.0005 * float(row.get("decoded_box_l1_mean", 0.0))
        rows.append(row)
    rows.sort(key=lambda r: (float(r["score"]), float(r.get("topk_box_iou_mean", 0.0))), reverse=True)
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    report = {
        "timestamp": time.strftime("%F %T"),
        "teacher": args.teacher,
        "data": args.data,
        "split": args.split,
        "images": len(paths),
        "imgsz": args.imgsz,
        "regmax": args.regmax,
        "rp_range": args.rp_range,
        "elapsed_sec": time.perf_counter() - started,
        "rows": rows,
    }
    save_json(out_json, report)
    write_csv(Path(args.csv), rows)
    write_md(out_md, report)
    print(json.dumps({"status": "passed", "json": str(out_json), "csv": args.csv, "md": str(out_md), "best": rows[0]["candidate"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

