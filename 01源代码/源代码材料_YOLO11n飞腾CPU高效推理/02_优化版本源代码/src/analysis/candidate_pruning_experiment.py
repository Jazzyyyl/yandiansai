from __future__ import annotations

import argparse
import csv
import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.common.metrics import latency_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark detection-head candidate pruning on real YOLO candidates")
    parser.add_argument("--candidate-bin", default="results/ablation/real_nms_candidates.bin")
    parser.add_argument("--candidate-json", default="results/json/real_nms_candidates.json")
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-keep", type=int, default=300)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--json", default="results/json/candidate_pruning_experiment.json")
    parser.add_argument("--csv", default="results/raw_csv/candidate_pruning_experiment.csv")
    parser.add_argument("--md", default="docs/report/candidate_pruning_exploration.md")
    return parser.parse_args()


def read_candidates(path: Path) -> List[Dict[str, np.ndarray]]:
    with path.open("rb") as f:
        magic, count = struct.unpack("<II", f.read(8))
        if magic != 0x504E4D53:
            raise ValueError(f"invalid candidate file: {path}")
        samples: List[Dict[str, np.ndarray]] = []
        for _ in range(count):
            (n,) = struct.unpack("<I", f.read(4))
            boxes = np.frombuffer(f.read(n * 4 * 4), dtype=np.float32).reshape(n, 4).copy()
            scores = np.frombuffer(f.read(n * 4), dtype=np.float32).copy()
            classes = np.frombuffer(f.read(n * 4), dtype=np.int32).copy()
            samples.append({"boxes": boxes, "scores": scores, "classes": classes})
    return samples


def class_aware_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float, max_keep: int) -> List[int]:
    if scores.size == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="mergesort")
    suppressed = np.zeros(scores.shape[0], dtype=bool)
    keep: List[int] = []
    for pos, idx in enumerate(order):
        idx_int = int(idx)
        if suppressed[idx_int]:
            continue
        keep.append(idx_int)
        if len(keep) >= max_keep:
            break
        rest = order[pos + 1 :]
        active = rest[(~suppressed[rest]) & (classes[rest] == classes[idx_int])]
        if active.size == 0:
            continue
        xx1 = np.maximum(x1[idx_int], x1[active])
        yy1 = np.maximum(y1[idx_int], y1[active])
        xx2 = np.minimum(x2[idx_int], x2[active])
        yy2 = np.minimum(y2[idx_int], y2[active])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx_int] + areas[active] - inter + 1e-7
        suppressed[active[inter / union > iou_thr]] = True
    return keep


def select_indices(scores: np.ndarray, classes: np.ndarray, strategy: str) -> np.ndarray:
    n = scores.size
    if n == 0 or strategy == "baseline":
        return np.arange(n, dtype=np.int64)
    if strategy.startswith("topk_"):
        k = min(n, int(strategy.split("_", 1)[1]))
        return np.argsort(-scores, kind="mergesort")[:k]
    if strategy.startswith("score_"):
        threshold = float(strategy.split("_", 1)[1])
        return np.flatnonzero(scores >= threshold)
    if strategy.startswith("dynamic_"):
        # dynamic_0.20_100_1000 keeps scores above max_score*0.20, then clips to [100, 1000].
        _, ratio_raw, min_raw, max_raw = strategy.split("_")
        ratio = float(ratio_raw)
        min_k = int(min_raw)
        max_k = int(max_raw)
        order = np.argsort(-scores, kind="mergesort")
        threshold = float(scores[order[0]]) * ratio if order.size else 1.0
        selected = order[scores[order] >= threshold]
        if selected.size < min_k:
            selected = order[: min(n, min_k)]
        if selected.size > max_k:
            selected = selected[:max_k]
        return selected
    if strategy.startswith("class_topk_"):
        k = int(strategy.split("_")[-1])
        pieces: List[np.ndarray] = []
        for cls_id in np.unique(classes):
            ids = np.flatnonzero(classes == cls_id)
            cls_order = ids[np.argsort(-scores[ids], kind="mergesort")[:k]]
            pieces.append(cls_order)
        if not pieces:
            return np.empty((0,), dtype=np.int64)
        selected = np.concatenate(pieces)
        return selected[np.argsort(-scores[selected], kind="mergesort")]
    raise ValueError(f"unknown strategy: {strategy}")


def run_strategy(
    samples: List[Dict[str, np.ndarray]],
    strategy: str,
    iou: float,
    max_keep: int,
    runs: int,
    baseline_keeps: List[set[int]] | None = None,
) -> Dict[str, Any]:
    latencies: List[float] = []
    pre_counts: List[int] = []
    keep_counts: List[int] = []
    retention_values: List[float] = []
    for _ in range(runs):
        for sample_id, sample in enumerate(samples):
            scores = sample["scores"]
            classes = sample["classes"]
            selected = select_indices(scores, classes, strategy)
            boxes_sel = sample["boxes"][selected]
            scores_sel = scores[selected]
            classes_sel = classes[selected]
            start = time.perf_counter()
            keep_local = class_aware_nms(boxes_sel, scores_sel, classes_sel, iou, max_keep)
            latencies.append((time.perf_counter() - start) * 1000.0)
            keep_original = {int(selected[i]) for i in keep_local}
            pre_counts.append(int(selected.size))
            keep_counts.append(len(keep_original))
            if baseline_keeps is not None:
                base = baseline_keeps[sample_id]
                retention_values.append(len(base & keep_original) / len(base) if base else 1.0)
    summary = latency_summary(latencies)
    return {
        "strategy": strategy,
        "samples": len(samples),
        "runs": runs,
        "pre_nms_mean": float(np.mean(pre_counts)) if pre_counts else 0.0,
        "pre_nms_max": int(max(pre_counts, default=0)),
        "keep_mean": float(np.mean(keep_counts)) if keep_counts else 0.0,
        "latency_mean_ms": summary["mean"],
        "latency_p50_ms": summary["p50"],
        "latency_p95_ms": summary["p95"],
        "baseline_keep_retention": float(np.mean(retention_values)) if retention_values else 1.0,
    }


def load_candidate_meta(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "strategy",
        "samples",
        "runs",
        "pre_nms_mean",
        "pre_nms_max",
        "keep_mean",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "baseline_keep_retention",
        "speedup_vs_baseline",
        "gate",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    lines = [
        "# Candidate Pruning Exploration",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        f"- Candidate binary: `{report['candidate_bin']}`",
        f"- Samples: `{report['samples']}`",
        f"- Runs: `{report['runs']}`",
        f"- IoU: `{report['iou']}`",
        f"- Max keep: `{report['max_keep']}`",
        "",
        "## Results",
        "",
        "| Strategy | Pre-NMS Mean | Keep Mean | Mean ms | p95 ms | Retention | Speedup | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['strategy']} | {float(row['pre_nms_mean']):.1f} | {float(row['keep_mean']):.1f} | "
            f"{float(row['latency_mean_ms']):.4f} | {float(row['latency_p95_ms']):.4f} | "
            f"{float(row['baseline_keep_retention']):.4f} | {float(row['speedup_vs_baseline']):.3f}x | {row['gate']} |"
        )
    lines.extend(
        [
            "",
            "## Decision Rule",
            "",
            "- A strategy is only a candidate for COCO validation if retention is at least 0.98 and NMS speedup is at least 1.20x.",
            "- This benchmark is not an mAP proof. Passing rows must still run COCO subset-500/1000.",
            "- If all rows fail retention or E2E contribution is small, keep candidate pruning as an ablation result.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    candidate_bin = Path(args.candidate_bin)
    if not candidate_bin.exists():
        raise FileNotFoundError(
            f"{candidate_bin} does not exist. Generate it with src.analysis.dump_real_nms_candidates first."
        )
    samples = read_candidates(candidate_bin)
    strategies = [
        "baseline",
        "topk_300",
        "topk_500",
        "topk_1000",
        "score_0.01",
        "score_0.05",
        "dynamic_0.20_100_1000",
        "dynamic_0.30_100_800",
        "class_topk_20",
    ]
    baseline_rows: List[set[int]] = []
    for sample in samples:
        keep = class_aware_nms(sample["boxes"], sample["scores"], sample["classes"], args.iou, args.max_keep)
        baseline_rows.append({int(i) for i in keep})
    rows: List[Dict[str, Any]] = []
    baseline: Dict[str, Any] | None = None
    for strategy in strategies:
        row = run_strategy(samples, strategy, args.iou, args.max_keep, args.runs, baseline_rows)
        if strategy == "baseline":
            baseline = row
        baseline_ms = float(baseline["latency_mean_ms"]) if baseline else float(row["latency_mean_ms"])
        row["speedup_vs_baseline"] = baseline_ms / float(row["latency_mean_ms"]) if row["latency_mean_ms"] else 0.0
        row["gate"] = (
            "candidate"
            if row["baseline_keep_retention"] >= 0.98 and row["speedup_vs_baseline"] >= 1.20
            else "ablation"
        )
        rows.append(row)
    report = {
        "timestamp": time.strftime("%F %T"),
        "candidate_bin": str(candidate_bin),
        "candidate_meta": load_candidate_meta(Path(args.candidate_json)),
        "samples": len(samples),
        "runs": args.runs,
        "iou": args.iou,
        "max_keep": args.max_keep,
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"candidate pruning json: {args.json}")
    print(f"candidate pruning csv: {args.csv}")
    print(f"candidate pruning md: {args.md}")


if __name__ == "__main__":
    main()

