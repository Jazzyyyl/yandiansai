from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize AOR batch DFL + pre-DFL top-k fusion experiments.")
    parser.add_argument("--baseline", required=True, help="label=json for the compact exact baseline")
    parser.add_argument("--variant", action="append", default=[], help="label=json for a candidate variant")
    parser.add_argument("--json", default="results/json/aor_topk_fusion_gate.json")
    parser.add_argument("--csv", default="results/raw_csv/aor_topk_fusion_gate.csv")
    parser.add_argument("--md", default="docs/report/aor_topk_fusion_gate.md")
    parser.add_argument("--gate-speedup", type=float, default=1.01)
    parser.add_argument("--gate-postprocess-speedup", type=float, default=1.01)
    return parser.parse_args()


def split_label_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"expected label=path, got {value!r}")
    label, path = value.split("=", 1)
    return label, Path(path)


def load_best(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    best = data.get("best")
    if not isinstance(best, dict):
        rows = data.get("rows") or []
        if not rows:
            raise ValueError(f"no best/rows in {path}")
        best = rows[0]
    return best


def metric(best: dict[str, Any], name: str, default: float = 0.0) -> float:
    value = best.get(name)
    if isinstance(value, (int, float)):
        return float(value)
    timing = best.get("timing", {})
    short = name.replace("_mean_ms", "")
    try:
        return float(timing[short]["mean_ms"])
    except Exception:
        return default


def compare(
    label: str,
    path: Path,
    baseline: dict[str, Any],
    gate_speedup: float,
    gate_postprocess_speedup: float,
) -> dict[str, Any]:
    best = load_best(path)
    base_total = metric(baseline, "total_mean_ms")
    cand_total = metric(best, "total_mean_ms")
    base_decode = metric(baseline, "decode_mean_ms")
    cand_decode = metric(best, "decode_mean_ms")
    base_post = metric(baseline, "postprocess_mean_ms")
    cand_post = metric(best, "postprocess_mean_ms")
    base_candidates = float(baseline.get("mean_candidates", 0.0) or 0.0)
    cand_candidates = float(best.get("mean_candidates", 0.0) or 0.0)
    row = {
        "label": label,
        "path": str(path),
        "conf": float(best.get("conf", 0.0) or 0.0),
        "baseline_total_ms": base_total,
        "candidate_total_ms": cand_total,
        "total_speedup": base_total / cand_total if cand_total > 0 else 0.0,
        "baseline_decode_ms": base_decode,
        "candidate_decode_ms": cand_decode,
        "decode_speedup": base_decode / cand_decode if cand_decode > 0 else 0.0,
        "baseline_postprocess_ms": base_post,
        "candidate_postprocess_ms": cand_post,
        "postprocess_speedup": base_post / cand_post if cand_post > 0 else 0.0,
        "baseline_candidates": base_candidates,
        "candidate_candidates": cand_candidates,
        "candidate_reduction": (
            (base_candidates - cand_candidates) / base_candidates if base_candidates > 0 else 0.0
        ),
        "baseline_kept": float(baseline.get("mean_kept", 0.0) or 0.0),
        "candidate_kept": float(best.get("mean_kept", 0.0) or 0.0),
        "fps_mean": float(best.get("fps_mean", 0.0) or 0.0),
    }
    row["gate"] = (
        "PASS"
        if row["total_speedup"] >= gate_speedup and row["postprocess_speedup"] >= gate_postprocess_speedup
        else "HOLD"
    )
    return row


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "label",
        "conf",
        "baseline_total_ms",
        "candidate_total_ms",
        "total_speedup",
        "baseline_decode_ms",
        "candidate_decode_ms",
        "decode_speedup",
        "baseline_postprocess_ms",
        "candidate_postprocess_ms",
        "postprocess_speedup",
        "baseline_candidates",
        "candidate_candidates",
        "candidate_reduction",
        "baseline_kept",
        "candidate_kept",
        "fps_mean",
        "gate",
        "path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: dict[str, Any]) -> None:
    rows = report["rows"]
    lines = [
        "# AOR Batch DFL + Top-K Fusion Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        "- Model: Per-level RegMax12 detectcal clean, NCNN, input 576.",
        "- Baseline: compact exact DFL tail.",
        "- Candidates: batch AOR DFL with optional pre-DFL top-k, streaming top-k, heap maintenance, and anchor block8 scan.",
        f"- Promotion gate: total tensor E2E speedup >= `{report['gate_speedup']:.4f}x` and postprocess speedup >= `{report['gate_postprocess_speedup']:.4f}x`.",
        "",
        "## Results",
        "",
        "| Variant | Conf | Candidates | Decode ms | Post ms | Total ms | Decode speedup | Total speedup | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| `{label}` | {conf:.4f} | {baseline_candidates:.2f} -> {candidate_candidates:.2f} | "
            "{baseline_decode_ms:.6f} -> {candidate_decode_ms:.6f} | "
            "{baseline_postprocess_ms:.6f} -> {candidate_postprocess_ms:.6f} | "
            "{baseline_total_ms:.6f} -> {candidate_total_ms:.6f} | "
            "{decode_speedup:.4f}x | {total_speedup:.4f}x | `{gate}` |".format(**row)
        )
    best = max(rows, key=lambda r: r["total_speedup"], default=None)
    lines += [
        "",
        "## Decision",
        "",
    ]
    if best:
        lines.append(
            f"- Best variant: `{best['label']}` with total speedup `{best['total_speedup']:.4f}x` "
            f"and decode speedup `{best['decode_speedup']:.4f}x`."
        )
    if any(row["gate"] == "PASS" for row in rows):
        lines.append("- Decision: at least one variant passed the tensor E2E gate; run tail consistency and video E2E before promotion.")
    else:
        lines.append("- Decision: no variant passed the tensor E2E gate; keep this fusion route opt-in only.")
    lines.append("")
    lines.append("## Sources")
    lines.append("")
    for row in rows:
        lines.append(f"- `{row['label']}`: `{row['path']}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    baseline_label, baseline_path = split_label_path(args.baseline)
    baseline = load_best(baseline_path)
    rows = [
        compare(label, path, baseline, args.gate_speedup, args.gate_postprocess_speedup)
        for label, path in (split_label_path(item) for item in args.variant)
    ]
    report = {
        "timestamp": time.strftime("%F %T"),
        "baseline_label": baseline_label,
        "baseline_path": str(baseline_path),
        "gate_speedup": args.gate_speedup,
        "gate_postprocess_speedup": args.gate_postprocess_speedup,
        "overall_gate": "PASS" if any(row["gate"] == "PASS" for row in rows) else "HOLD",
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(json.dumps({"overall_gate": report["overall_gate"], "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

