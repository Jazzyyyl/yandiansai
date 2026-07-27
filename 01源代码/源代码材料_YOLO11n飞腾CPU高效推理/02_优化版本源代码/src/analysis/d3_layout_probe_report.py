from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize per-level export-layout probe results")
    parser.add_argument("--prefix", default="d3_perlevel_layout_probe")
    parser.add_argument("--result-dir", default="results/json")
    parser.add_argument("--json", default="results/json/d3_perlevel_layout_probe_summary.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_perlevel_layout_probe_summary.csv")
    parser.add_argument("--md", default="docs/report/d3_perlevel_layout_probe_summary.md")
    parser.add_argument("--e2e-speedup-gate", type=float, default=1.01)
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def best_row(e2e: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(e2e.get("best"), dict) and e2e["best"]:
        return e2e["best"]
    rows = e2e.get("rows", [])
    if not rows:
        return {}
    return min(rows, key=lambda row: float(row.get("total_mean_ms", 1e18) or 1e18))


def label_from_path(path: Path, prefix: str) -> str:
    name = path.stem
    if name.startswith(prefix + "_"):
        name = name[len(prefix) + 1 :]
    if name.endswith("_tensor_e2e"):
        name = name[: -len("_tensor_e2e")]
    return name


def case_rank(label: str) -> int:
    if label.startswith("raw"):
        return 0
    if label.startswith("reshape"):
        return 1
    if label.startswith("permuted"):
        return 2
    return 99


def collect_rows(result_dir: Path, prefix: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for e2e_path in sorted(result_dir.glob(f"{prefix}_*_tensor_e2e.json")):
        label = label_from_path(e2e_path, prefix)
        e2e = load_json(e2e_path)
        best = best_row(e2e)
        consistency_path = result_dir / f"{prefix}_{label}_tail_consistency.json"
        consistency = load_json(consistency_path).get("summary", {}) if consistency_path.exists() else {}
        rows.append(
            {
                "label": label,
                "box_outputs": str(best.get("perlevel_box_outputs", "")),
                "dfl_layout": str(best.get("dfl_layout", "")),
                "output_shape": json.dumps(best.get("output_shape", []), ensure_ascii=False),
                "inference_ms": float(best.get("inference_mean_ms", 0.0) or 0.0),
                "decode_ms": float(best.get("decode_mean_ms", 0.0) or 0.0),
                "postprocess_ms": float(best.get("postprocess_mean_ms", 0.0) or 0.0),
                "total_ms": float(best.get("total_mean_ms", 0.0) or 0.0),
                "fps": float(best.get("fps_mean", 0.0) or 0.0),
                "match_ratio": float(consistency.get("match_ratio_vs_min_count", 0.0) or 0.0),
                "equal_count_image_ratio": float(consistency.get("equal_count_image_ratio", 0.0) or 0.0),
                "mean_iou": float(consistency.get("mean_iou", 0.0) or 0.0),
                "min_iou": float(consistency.get("min_iou", 0.0) or 0.0),
                "class_mismatch": int(consistency.get("class_mismatch_candidates", 0) or 0),
                "score_mae": float(consistency.get("score_mae", 0.0) or 0.0),
                "e2e_path": str(e2e_path),
                "consistency_path": str(consistency_path) if consistency_path.exists() else "",
            }
        )
    rows.sort(key=lambda row: case_rank(str(row["label"])))
    return rows


def decide(row: Dict[str, Any], baseline: Dict[str, Any], gate: float) -> str:
    if row["label"] == baseline["label"]:
        return "baseline"
    if row["class_mismatch"] != 0:
        return "reject_class_mismatch"
    if row["match_ratio"] < 0.999 or row["equal_count_image_ratio"] < 0.999:
        return "reject_consistency"
    if row["total_speedup_vs_baseline"] >= gate:
        return "candidate_needs_coco_gate"
    return "correct_but_not_promoted"


def enrich(rows: List[Dict[str, Any]], gate: float) -> Dict[str, Any]:
    baseline = next((row for row in rows if row["label"].startswith("raw")), rows[0])
    for row in rows:
        row["decode_speedup_vs_baseline"] = baseline["decode_ms"] / row["decode_ms"] if row["decode_ms"] > 0 else 0.0
        row["inference_speedup_vs_baseline"] = baseline["inference_ms"] / row["inference_ms"] if row["inference_ms"] > 0 else 0.0
        row["total_speedup_vs_baseline"] = baseline["total_ms"] / row["total_ms"] if row["total_ms"] > 0 else 0.0
        row["decision"] = decide(row, baseline, gate)
    return baseline


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "label",
        "box_outputs",
        "dfl_layout",
        "output_shape",
        "inference_ms",
        "decode_ms",
        "postprocess_ms",
        "total_ms",
        "fps",
        "inference_speedup_vs_baseline",
        "decode_speedup_vs_baseline",
        "total_speedup_vs_baseline",
        "match_ratio",
        "equal_count_image_ratio",
        "mean_iou",
        "class_mismatch",
        "decision",
        "e2e_path",
        "consistency_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: List[Dict[str, Any]], baseline: Dict[str, Any], gate: float) -> None:
    lines = [
        "# D3 Per-Level Export Layout Probe",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Purpose",
        "",
        "Compare the current raw per-level DFL logits layout against two NCNN intermediate layouts: `Reshape` only and `Reshape -> Permute`.",
        "",
        "The goal is to test whether consuming layout-friendly blobs directly can improve native DFL decode enough to justify export-layout co-design, and whether a no-Permute `Reshape` layout can avoid graph-side overhead.",
        "",
        "## Gate",
        "",
        f"- Promotion candidate if tensor E2E speedup >= {gate:.3f}x and consistency passes.",
        "- Any promoted layout still needs COCO subset/full validation.",
        "",
        "## Results",
        "",
        "| Case | Box outputs | DFL layout | Shape | Inference ms | Decode ms | Total ms | Total speedup | Match | Mean IoU | Decision |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['label']}` | `{row['box_outputs']}` | `{row['dfl_layout']}` | `{row['output_shape']}` | "
            f"{row['inference_ms']:.6f} | {row['decode_ms']:.6f} | {row['total_ms']:.6f} | "
            f"{row['total_speedup_vs_baseline']:.4f}x | {row['match_ratio']:.4f} | {row['mean_iou']:.6f} | `{row['decision']}` |"
        )
    best = min(rows, key=lambda row: row["total_ms"])
    lines.extend(["", "## Decision", ""])
    lines.append(
        f"- Baseline raw layout: `{baseline['box_outputs']}`, total {baseline['total_ms']:.6f} ms, decode {baseline['decode_ms']:.6f} ms."
    )
    lines.append(
        f"- Best observed case: `{best['label']}`, total {best['total_ms']:.6f} ms "
        f"({best['total_speedup_vs_baseline']:.4f}x vs raw layout)."
    )
    if best["decision"] == "candidate_needs_coco_gate":
        lines.append("- This layout is a speed candidate and should proceed to COCO gate.")
    else:
        lines.append("- No layout variant passed the promotion gate; keep the raw per-level outputs as default.")
    reshape = next((row for row in rows if row["label"].startswith("reshape")), None)
    permuted = next((row for row in rows if row["label"].startswith("permuted")), None)
    if reshape and permuted:
        lines.extend(["", "## Layout Interpretation", ""])
        lines.append(
            f"- `reshape_coordbin3d` consumes the NCNN Reshape-only blobs and avoids the explicit Permute layer; "
            f"total speedup is {reshape['total_speedup_vs_baseline']:.4f}x vs raw."
        )
        lines.append(
            f"- `permuted_bincoord` consumes the already-permuted blobs; total speedup is "
            f"{permuted['total_speedup_vs_baseline']:.4f}x vs raw."
        )
        if reshape["total_speedup_vs_baseline"] > permuted["total_speedup_vs_baseline"]:
            lines.append("- The no-Permute layout is faster than consuming the graph Permute output, supporting native export/head layout co-design.")
        else:
            lines.append("- The no-Permute layout did not beat the graph Permute output; keep it as a negative layout probe.")
    lines.extend(["", "## Source Files", ""])
    for row in rows:
        lines.append(f"- `{row['label']}`: `{row['e2e_path']}` / `{row['consistency_path']}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = collect_rows(Path(args.result_dir), args.prefix)
    if not rows:
        raise SystemExit(f"no layout probe rows found for prefix {args.prefix!r}")
    baseline = enrich(rows, args.e2e_speedup_gate)
    report = {
        "timestamp": time.strftime("%F %T"),
        "prefix": args.prefix,
        "baseline": baseline,
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, baseline, args.e2e_speedup_gate)
    print(f"layout probe json: {args.json}")
    print(f"layout probe csv: {args.csv}")
    print(f"layout probe md: {args.md}")


if __name__ == "__main__":
    main()

