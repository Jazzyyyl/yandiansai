from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize per-level DFL4 threshold sweep results")
    parser.add_argument("--prefix", default="d3_perlevel_dfl4_sweep")
    parser.add_argument("--result-dir", default="results/json")
    parser.add_argument("--json", default="results/json/d3_perlevel_dfl4_sweep_summary.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_perlevel_dfl4_sweep_summary.csv")
    parser.add_argument("--md", default="docs/report/d3_perlevel_dfl4_sweep_summary.md")
    parser.add_argument("--consistency-iou-gate", type=float, default=0.98)
    parser.add_argument("--e2e-speedup-gate", type=float, default=1.01)
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def label_from_path(path: Path, prefix: str, suffix: str) -> str:
    name = path.stem
    if name.startswith(prefix + "_"):
        name = name[len(prefix) + 1 :]
    if name.endswith(suffix):
        name = name[: -len(suffix)]
    return name.strip("_")


def case_rank(label: str) -> int:
    if "baseline" in label:
        return 0
    m = re.search(r"min(\d+)", label)
    if m:
        return int(m.group(1))
    return 99


def best_row(e2e: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(e2e.get("best"), dict) and e2e["best"]:
        return e2e["best"]
    rows = e2e.get("rows", [])
    if not rows:
        return {}
    return min(rows, key=lambda row: float(row.get("total_mean_ms", 1e18) or 1e18))


def maybe_summary(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    data = load_json(path)
    return data.get("summary", {}) if isinstance(data.get("summary"), dict) else {}


def iter_cases(result_dir: Path, prefix: str) -> Iterable[Dict[str, Any]]:
    for e2e_path in sorted(result_dir.glob(f"{prefix}_*_tensor_e2e.json")):
        label = label_from_path(e2e_path, prefix, "_tensor_e2e")
        e2e = load_json(e2e_path)
        row = best_row(e2e)
        consistency_path = result_dir / f"{prefix}_{label}_tail_consistency.json"
        summary = maybe_summary(consistency_path)
        yield {
            "label": label,
            "e2e_path": str(e2e_path),
            "consistency_path": str(consistency_path) if consistency_path.exists() else "",
            "dfl4_enabled": "dfl4" in label,
            "min_pass": int(re.search(r"min(\d+)", label).group(1)) if re.search(r"min(\d+)", label) else "",
            "inference_ms": float(row.get("inference_mean_ms", 0.0) or 0.0),
            "decode_ms": float(row.get("decode_mean_ms", 0.0) or 0.0),
            "postprocess_ms": float(row.get("postprocess_mean_ms", 0.0) or 0.0),
            "total_ms": float(row.get("total_mean_ms", 0.0) or 0.0),
            "fps": float(row.get("fps_mean", 0.0) or 0.0),
            "mean_candidates": float(row.get("mean_candidates", 0.0) or 0.0),
            "mean_kept": float(row.get("mean_kept", 0.0) or 0.0),
            "match_ratio": float(summary.get("match_ratio_vs_min_count", 0.0) or 0.0),
            "equal_count_image_ratio": float(summary.get("equal_count_image_ratio", 0.0) or 0.0),
            "mean_iou": float(summary.get("mean_iou", 0.0) or 0.0),
            "min_iou": float(summary.get("min_iou", 0.0) or 0.0),
            "class_mismatch": int(summary.get("class_mismatch_candidates", 0) or 0),
            "score_mae": float(summary.get("score_mae", 0.0) or 0.0),
        }


def decide(row: Dict[str, Any], baseline: Dict[str, Any], args: argparse.Namespace) -> str:
    if "baseline" in row["label"]:
        return "baseline"
    if row["class_mismatch"] != 0:
        return "reject_class_mismatch"
    if row["match_ratio"] < 0.999 or row["equal_count_image_ratio"] < 0.999:
        return "reject_count_or_match"
    if row["mean_iou"] < args.consistency_iou_gate:
        return "reject_iou_gate"
    if row["total_speedup_vs_baseline"] >= args.e2e_speedup_gate:
        return "candidate_needs_coco_gate"
    return "correct_but_not_promoted"


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "label",
        "dfl4_enabled",
        "min_pass",
        "inference_ms",
        "decode_ms",
        "postprocess_ms",
        "total_ms",
        "fps",
        "decode_speedup_vs_baseline",
        "post_speedup_vs_baseline",
        "total_speedup_vs_baseline",
        "match_ratio",
        "equal_count_image_ratio",
        "mean_iou",
        "min_iou",
        "class_mismatch",
        "score_mae",
        "decision",
        "e2e_path",
        "consistency_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: List[Dict[str, Any]], baseline: Dict[str, Any], args: argparse.Namespace) -> None:
    best = min(rows, key=lambda row: float(row["total_ms"])) if rows else {}
    lines = [
        "# D3 Per-Level DFL4 Threshold Sweep",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Purpose",
        "",
        "Evaluate whether the opt-in 4-anchor DFL softmax/expectation path should be promoted for the per-level RegMax native tail.",
        "",
        "## Gate",
        "",
        f"- Consistency: match ratio >= 0.999, equal-count ratio >= 0.999, class mismatch = 0, mean IoU >= {args.consistency_iou_gate:.3f}.",
        f"- Promotion candidate: tensor E2E speedup >= {args.e2e_speedup_gate:.3f}x versus baseline block4.",
        "- Any candidate still needs a COCO gate before becoming a mainline default.",
        "",
        "## Results",
        "",
        "| Case | Decode ms | Post ms | Total ms | FPS | Decode speedup | Total speedup | Match | Mean IoU | Class mismatch | Decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda r: case_rank(str(r["label"]))):
        lines.append(
            f"| `{row['label']}` | {row['decode_ms']:.6f} | {row['postprocess_ms']:.6f} | "
            f"{row['total_ms']:.6f} | {row['fps']:.3f} | "
            f"{row['decode_speedup_vs_baseline']:.4f}x | {row['total_speedup_vs_baseline']:.4f}x | "
            f"{row['match_ratio']:.4f} | {row['mean_iou']:.6f} | {row['class_mismatch']} | `{row['decision']}` |"
        )
    lines.extend(["", "## Decision", ""])
    if best:
        lines.append(
            f"- Best total latency case: `{best['label']}` at {best['total_ms']:.6f} ms/frame "
            f"({best['total_speedup_vs_baseline']:.4f}x vs baseline)."
        )
        if best["decision"] == "candidate_needs_coco_gate":
            lines.append("- This case is a promotion candidate only after COCO subset/full accuracy validation.")
        else:
            lines.append("- No DFL4 threshold currently satisfies the promotion rule; keep DFL4 opt-in.")
    if baseline:
        lines.append(
            f"- Baseline block4: decode {baseline['decode_ms']:.6f} ms, total {baseline['total_ms']:.6f} ms."
        )
    lines.extend(["", "## Source Files", ""])
    for row in sorted(rows, key=lambda r: case_rank(str(r["label"]))):
        lines.append(f"- `{row['label']}`: `{row['e2e_path']}` / `{row['consistency_path'] or '<missing consistency>'}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = list(iter_cases(Path(args.result_dir), args.prefix))
    rows.sort(key=lambda row: case_rank(str(row["label"])))
    if not rows:
        raise SystemExit(f"no sweep result files found for prefix {args.prefix!r}")
    baseline = next((row for row in rows if "baseline" in row["label"]), rows[0])
    for row in rows:
        row["decode_speedup_vs_baseline"] = baseline["decode_ms"] / row["decode_ms"] if row["decode_ms"] > 0 else 0.0
        row["post_speedup_vs_baseline"] = baseline["postprocess_ms"] / row["postprocess_ms"] if row["postprocess_ms"] > 0 else 0.0
        row["total_speedup_vs_baseline"] = baseline["total_ms"] / row["total_ms"] if row["total_ms"] > 0 else 0.0
        row["decision"] = decide(row, baseline, args)
    report = {
        "timestamp": time.strftime("%F %T"),
        "prefix": args.prefix,
        "baseline": baseline,
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, baseline, args)
    print(f"sweep json: {args.json}")
    print(f"sweep csv: {args.csv}")
    print(f"sweep md: {args.md}")


if __name__ == "__main__":
    main()

