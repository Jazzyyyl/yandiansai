from __future__ import annotations

import argparse
import csv
import glob
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize R3 tail blob dump metadata")
    parser.add_argument("--glob", default="results/json/r3_tail_blob_dump_*.json")
    parser.add_argument("--json", default="results/json/r3_tail_blob_dump_summary.json")
    parser.add_argument("--csv", default="results/raw_csv/r3_tail_blob_dump_summary.csv")
    parser.add_argument("--md", default="docs/report/r3_tail_blob_dump_gate.md")
    return parser.parse_args()


def load_rows(pattern: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["json_path"] = path
        shape = data.get("shape", [])
        data["shape_text"] = "x".join(str(v) for v in shape)
        rows.append(data)
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = ["param", "input_size", "output", "shape_text", "count", "threads", "packing", "fill", "json_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    lines = [
        "# R3 Tail Blob Dump Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Purpose",
        "",
        "This gate verifies that the tail-decode branch can extract the internal NCNN blobs needed for a runner-side fast decode prototype.",
        "",
        "| Output Blob | Input Size | Shape | Count | Packing | JSON |",
        "|---|---:|---|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row.get('output', '')}` | {row.get('input_size', '')} | {row.get('shape_text', '')} | "
            f"{row.get('count', '')} | {row.get('packing', '')} | `{row.get('json_path', '')}` |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- If all configured blobs dump successfully, the next implementation can compare fast tail decode outputs against these fixed blob baselines.",
            "- This gate does not claim speedup; it only proves the internal data needed by the innovation branch is reachable and reproducible.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{report['json_path']}`",
            f"- CSV: `{report['csv_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.glob)
    if not rows:
        raise SystemExit(f"no tail blob dump json matched: {args.glob}")
    report = {
        "timestamp": time.strftime("%F %T"),
        "pattern": args.glob,
        "rows": rows,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"tail blob summary json: {args.json}")
    print(f"tail blob summary csv: {args.csv}")
    print(f"tail blob summary md: {args.md}")
    print(f"rows: {len(rows)}")


if __name__ == "__main__":
    main()

