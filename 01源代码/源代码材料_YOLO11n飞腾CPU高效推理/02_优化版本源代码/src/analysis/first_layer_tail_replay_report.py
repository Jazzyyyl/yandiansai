#!/usr/bin/env python3
"""Summarize the NCNN first-conv intermediate replay gate."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def classify(raw: dict[str, Any], gate_mean_abs: float, gate_max_abs: float, gate_cosine: float) -> str:
    diff = raw.get("replay_diff", {})
    if fnum(diff.get("mean_abs"), float("inf")) > gate_mean_abs:
        return "reject_replay_mean_abs"
    if fnum(diff.get("max_abs"), float("inf")) > gate_max_abs:
        return "reject_replay_max_abs"
    if fnum(diff.get("cosine")) < gate_cosine:
        return "reject_replay_cosine"
    return "pass_tail_replay_contract"


def write_csv(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "decision",
        "tail_mode",
        "tap_blob",
        "tail_param",
        "full_mean_ms",
        "head_mean_ms",
        "tail_replay_mean_ms",
        "head_plus_tail_ms",
        "replay_mean_abs",
        "replay_max_abs",
        "replay_cosine",
        "input_samples",
        "threads",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def write_md(path: Path, report: dict[str, Any]) -> None:
    row = report["row"]
    lines = [
        "# First-Conv Tail Replay Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`",
        f"- Tail mode: `{row['tail_mode']}`",
        f"- Tap blob: `{row['tap_blob']}`",
        f"- Tail param: `{row['tail_param']}`",
        f"- Replay diff: mean_abs `{row['replay_mean_abs']:.8f}`, max_abs `{row['replay_max_abs']:.8f}`, cosine `{row['replay_cosine']:.8f}`",
        "",
        "## Timing",
        "",
        "| Metric | Mean ms |",
        "|---|---:|",
        f"| Full model | {row['full_mean_ms']:.4f} |",
        f"| Head to tap blob | {row['head_mean_ms']:.4f} |",
        f"| Tail replay from tap blob | {row['tail_replay_mean_ms']:.4f} |",
        f"| Head + tail replay | {row['head_plus_tail_ms']:.4f} |",
        "",
        "## Interpretation",
        "",
        "- This gate verifies the engineering entry point for a future fused first-layer kernel.",
        "- If replay passes, a custom fused YUV->first-conv kernel can produce the tap blob and feed it back into the full NCNN graph with `Extractor.input(tap_blob, tensor)`.",
        "- This avoids rebuilding or trimming the NCNN `.bin`; the original model stays intact and only the runtime input boundary changes.",
        "",
        "## Artifacts",
        "",
        f"- Raw JSON: `{report['artifact_paths']['raw_json']}`",
        f"- Summary JSON: `{report['artifact_paths']['json']}`",
        f"- CSV: `{report['artifact_paths']['csv']}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-json", default="results/json/first_layer_tail_replay_raw.json")
    parser.add_argument("--out-json", default="results/json/first_layer_tail_replay.json")
    parser.add_argument("--csv", default="results/raw_csv/first_layer_tail_replay.csv")
    parser.add_argument("--md", default="docs/report/first_layer_tail_replay.md")
    parser.add_argument("--gate-mean-abs", type=float, default=1e-6)
    parser.add_argument("--gate-max-abs", type=float, default=1e-5)
    parser.add_argument("--gate-cosine", type=float, default=0.999999)
    args = parser.parse_args()

    raw = load_json(Path(args.raw_json))
    decision = classify(raw, args.gate_mean_abs, args.gate_max_abs, args.gate_cosine)
    full_ms = fnum(raw.get("full", {}).get("mean_ms"))
    head_ms = fnum(raw.get("head", {}).get("mean_ms"))
    tail_ms = fnum(raw.get("tail_replay", {}).get("mean_ms"))
    diff = raw.get("replay_diff", {})
    row = {
        "decision": decision,
        "tail_mode": raw.get("tail_mode", "full_graph_replay"),
        "tap_blob": raw.get("tap_blob", ""),
        "tail_param": raw.get("tail_param", ""),
        "full_mean_ms": full_ms,
        "head_mean_ms": head_ms,
        "tail_replay_mean_ms": tail_ms,
        "head_plus_tail_ms": head_ms + tail_ms,
        "replay_mean_abs": fnum(diff.get("mean_abs")),
        "replay_max_abs": fnum(diff.get("max_abs")),
        "replay_cosine": fnum(diff.get("cosine")),
        "input_samples": raw.get("input_samples", 0),
        "threads": raw.get("threads", 0),
    }
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "gates": {
            "mean_abs": args.gate_mean_abs,
            "max_abs": args.gate_max_abs,
            "cosine": args.gate_cosine,
        },
        "row": row,
        "raw": raw,
        "artifact_paths": {
            "raw_json": args.raw_json,
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), row)
    write_md(Path(args.md), report)
    print(f"decision={decision}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

