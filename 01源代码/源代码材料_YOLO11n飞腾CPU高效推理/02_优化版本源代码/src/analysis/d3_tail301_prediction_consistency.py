from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare out0 and RegMax-aware tail301 decoded predictions")
    parser.add_argument("--pred-json", default="results/json/d3_decodeaware9_tail301_predict.json")
    parser.add_argument("--json", default="results/json/d3_decodeaware9_tail301_consistency.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_decodeaware9_tail301_consistency.csv")
    parser.add_argument("--md", default="docs/report/d3_decodeaware9_tail301_consistency.md")
    return parser.parse_args()


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / (area_a + area_b - inter + 1e-9)


def greedy_match(baseline: List[Dict[str, Any]], fast: List[Dict[str, Any]]) -> Tuple[List[Tuple[int, int, float]], int]:
    used_fast: set[int] = set()
    matches: List[Tuple[int, int, float]] = []
    class_mismatch_candidates = 0
    for bi, bdet in enumerate(baseline):
        best_i = -1
        best_iou = -1.0
        best_any_class = -1.0
        for fi, fdet in enumerate(fast):
            if fi in used_fast:
                continue
            iou = box_iou(bdet["xyxy"], fdet["xyxy"])
            best_any_class = max(best_any_class, iou)
            if int(bdet["class_id"]) != int(fdet["class_id"]):
                continue
            if iou > best_iou:
                best_iou = iou
                best_i = fi
        if best_i >= 0:
            used_fast.add(best_i)
            matches.append((bi, best_i, best_iou))
        elif best_any_class >= 0.5:
            class_mismatch_candidates += 1
    return matches, class_mismatch_candidates


def summarize(pred: Dict[str, Any]) -> Dict[str, Any]:
    rows = pred.get("rows", [])
    per_image: List[Dict[str, Any]] = []
    all_ious: List[float] = []
    score_errors: List[float] = []
    count_delta_abs: List[int] = []
    equal_count = 0
    class_mismatch_candidates = 0
    baseline_total = 0
    fast_total = 0
    matched_total = 0

    for row in rows:
        baseline = list(row.get("baseline", []))
        fast = list(row.get("fast", []))
        baseline_total += len(baseline)
        fast_total += len(fast)
        delta = len(fast) - len(baseline)
        count_delta_abs.append(abs(delta))
        if delta == 0:
            equal_count += 1
        matches, class_mismatch = greedy_match(baseline, fast)
        class_mismatch_candidates += class_mismatch
        matched_total += len(matches)
        image_ious: List[float] = []
        image_score_errors: List[float] = []
        for bi, fi, iou in matches:
            image_ious.append(iou)
            all_ious.append(iou)
            err = abs(float(baseline[bi]["score"]) - float(fast[fi]["score"]))
            image_score_errors.append(err)
            score_errors.append(err)
        per_image.append(
            {
                "index": row.get("index"),
                "image_id": row.get("image_id"),
                "baseline_count": len(baseline),
                "fast_count": len(fast),
                "count_delta": delta,
                "matched": len(matches),
                "mean_iou": mean(image_ious) if image_ious else math.nan,
                "min_iou": min(image_ious) if image_ious else math.nan,
                "score_mae": mean(image_score_errors) if image_score_errors else math.nan,
            }
        )

    min_total = sum(min(r["baseline_count"], r["fast_count"]) for r in per_image)
    return {
        "images": len(rows),
        "baseline_prediction_count": baseline_total,
        "fast_prediction_count": fast_total,
        "matched_prediction_count": matched_total,
        "match_ratio_vs_min_count": matched_total / min_total if min_total else 1.0,
        "equal_count_image_ratio": equal_count / len(rows) if rows else 1.0,
        "mean_abs_count_delta": mean(count_delta_abs) if count_delta_abs else 0.0,
        "max_abs_count_delta": max(count_delta_abs) if count_delta_abs else 0,
        "mean_iou": mean(all_ious) if all_ious else math.nan,
        "min_iou": min(all_ious) if all_ious else math.nan,
        "score_mae": mean(score_errors) if score_errors else math.nan,
        "class_mismatch_candidates": class_mismatch_candidates,
        "per_image": per_image,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "index",
        "image_id",
        "baseline_count",
        "fast_count",
        "count_delta",
        "matched",
        "mean_iou",
        "min_iou",
        "score_mae",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 6) -> str:
    try:
        v = float(value)
        if math.isnan(v):
            return "nan"
        return f"{v:.{digits}f}"
    except Exception:
        return str(value)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    s = report["summary"]
    centers = " ".join(fmt(v, 3).rstrip("0").rstrip(".") for v in report.get("dfl_effective_centers", []))
    lines = [
        "# DecodeAware9 Tail301 Prediction Consistency",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Prediction JSON: `{report['pred_json']}`",
        f"- DFL effective RegMax: `{report.get('dfl_effective_regmax')}`",
        f"- DFL effective centers: `{centers}`",
        "",
        "## Summary",
        "",
        f"- Images: `{s['images']}`",
        f"- Baseline / fast predictions: `{s['baseline_prediction_count']}` / `{s['fast_prediction_count']}`",
        f"- Equal-count image ratio: `{fmt(s['equal_count_image_ratio'])}`",
        f"- Mean / max abs count delta: `{fmt(s['mean_abs_count_delta'])}` / `{s['max_abs_count_delta']}`",
        f"- Match ratio vs min count: `{fmt(s['match_ratio_vs_min_count'])}`",
        f"- Mean / min matched IoU: `{fmt(s['mean_iou'])}` / `{fmt(s['min_iou'])}`",
        f"- Score MAE: `{fmt(s['score_mae'])}`",
        f"- Class-mismatch candidates: `{s['class_mismatch_candidates']}`",
        "",
        "## Decision",
        "",
        "- Treat the RegMax-aware `tail301_fast` path as numerically consistent if matched IoU is near 1.0, score MAE is near 0, and count deltas are negligible at the selected confidence/IoU thresholds.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    pred = json.loads(Path(args.pred_json).read_text(encoding="utf-8"))
    summary = summarize(pred)
    report = {
        "timestamp": time.strftime("%F %T"),
        "pred_json": args.pred_json,
        "dfl_effective_regmax": pred.get("dfl_effective_regmax"),
        "dfl_effective_centers": pred.get("dfl_effective_centers", []),
        "summary": {k: v for k, v in summary.items() if k != "per_image"},
        "per_image": summary["per_image"],
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    write_csv(Path(args.csv), summary["per_image"])
    write_md(Path(args.md), report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()

