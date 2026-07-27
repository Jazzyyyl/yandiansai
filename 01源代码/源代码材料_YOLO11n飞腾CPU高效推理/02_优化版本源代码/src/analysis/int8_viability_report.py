from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize NCNN Conv FP32-vs-INT8 viability microbenchmarks.")
    parser.add_argument("--input-json", default="results/json/ncnn_conv_int8_viability.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_conv_int8_viability.csv")
    parser.add_argument("--md", default="docs/report/ncnn_int8_viability.md")
    parser.add_argument("--gate", type=float, default=1.15)
    parser.add_argument("--min-pass", type=int, default=2)
    return parser.parse_args()


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "status",
        "shape",
        "pack",
        "gmacs",
        "fp32_ms",
        "int8_float_input_ms",
        "int8_direct_input_ms",
        "speedup_int8_float_input",
        "speedup_int8_direct_input",
        "float_input_gate",
        "direct_input_gate",
    ]
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    payload = load_json(args.input_json)
    rows = payload.get("rows", [])
    for row in rows:
        row["float_input_gate"] = "pass" if float(row.get("speedup_int8_float_input", 0.0)) >= args.gate else "fail"
        row["direct_input_gate"] = "pass" if float(row.get("speedup_int8_direct_input", 0.0)) >= args.gate else "fail"
    pack4_rows = [row for row in rows if int(row.get("pack", 0)) == 4]
    pass_float = sum(1 for row in pack4_rows if row["float_input_gate"] == "pass")
    pass_direct = sum(1 for row in pack4_rows if row["direct_input_gate"] == "pass")
    decision = "continue_mixed_precision_search" if pass_float >= args.min_pass or pass_direct >= args.min_pass else "reject_mixed_precision_before_accuracy"
    payload["report_decision"] = decision
    payload["report_gate"] = args.gate
    payload["report_min_pass"] = args.min_pass
    payload["report_pack4_pass_float_input"] = pass_float
    payload["report_pack4_pass_direct_input"] = pass_direct

    write_csv(args.csv, rows)
    Path(args.input_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# NCNN INT8 Viability Microbenchmark",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Scope",
        "",
        "- Experiment: compare NCNN Convolution FP32 vs INT8 on YOLO11n top Conv shapes.",
        "- `int8_float_input` includes runtime input quantization from float to int8.",
        "- `int8_direct_input` uses pre-quantized int8 input and is the theoretical upper bound for an INT8 island.",
        "- `pack=4` means NCNN packing layout is enabled while the benchmark input remains a normal pack1 tensor; this avoids bypassing NCNN's internal packing pipeline.",
        f"- Viability gate: at least `{args.min_pass}` packing-enabled top Conv shapes must reach `{args.gate:.2f}x` speedup.",
        "",
        "## Results",
        "",
        "| Status | Shape | Pack | GMACs | FP32 ms | INT8 float-input ms | INT8 direct-input ms | Speedup float-input | Speedup direct-input | Float Gate | Direct Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.get('status', 'measured')} | {row['shape']} | {int(row['pack'])} | {float(row['gmacs']):.3f} | "
            f"{float(row['fp32_ms']):.4f} | {float(row['int8_float_input_ms']):.4f} | "
            f"{float(row['int8_direct_input_ms']):.4f} | "
            f"{float(row['speedup_int8_float_input']):.4f}x | {float(row['speedup_int8_direct_input']):.4f}x | "
            f"{row['float_input_gate']} | {row['direct_input_gate']} |"
        )
    failed_rows = [row for row in rows if row.get("status") not in (None, "measured")]
    if failed_rows:
        lines.extend(["", "## Failed Isolated Cases", ""])
        for row in failed_rows:
            failure = "; ".join(str(x) for x in row.get("failure", []))
            lines.append(f"- `{row['shape']}` pack `{row['pack']}` failed in isolated child process: {failure}")
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Packing-enabled float-input pass count: `{pass_float}`.",
            f"- Packing-enabled direct-input pass count: `{pass_direct}`.",
            f"- Decision: `{decision}`.",
        ]
    )
    if decision == "reject_mixed_precision_before_accuracy":
        lines.append("- Mixed precision is rejected before COCO accuracy validation because top Conv INT8 does not show enough low-level speed headroom.")
    else:
        lines.append("- Mixed precision may continue to protected-layer search, but it still requires subset mAP gates before promotion.")
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- Raw JSON: `{args.input_json}`",
            f"- CSV: `{args.csv}`",
        ]
    )
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"decision: {decision}")
    print(f"wrote csv: {args.csv}")
    print(f"wrote md: {args.md}")


if __name__ == "__main__":
    main()

