from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def best_row(report: dict[str, Any]) -> dict[str, Any]:
    if isinstance(report.get("best"), dict):
        return report["best"]
    rows = report.get("rows", [])
    if not rows:
        return {}
    return min(rows, key=lambda row: float(row.get("total_mean_ms", 1e18) or 1e18))


def parse_route(raw: str) -> tuple[str, Path, Path, Path]:
    parts = raw.split("=", 3)
    if len(parts) != 4:
        raise ValueError("--route must be name=compact_exact_json=batch_exact_json=batch_aor_json")
    return parts[0], Path(parts[1]), Path(parts[2]), Path(parts[3])


def speedup(base: float, cand: float) -> float:
    return base / cand if base > 0.0 and cand > 0.0 else 0.0


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get(name, 0.0) or 0.0)


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "timestamp",
        "route",
        "compact_exact_total_ms",
        "batch_exact_total_ms",
        "batch_aor_total_ms",
        "batch_exact_vs_compact",
        "batch_aor_vs_batch_exact",
        "batch_aor_vs_compact",
        "compact_exact_decode_ms",
        "batch_exact_decode_ms",
        "batch_aor_decode_ms",
        "decode_batch_exact_vs_compact",
        "decode_batch_aor_vs_batch_exact",
        "decode_batch_aor_vs_compact",
        "gate",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# AOR Batch DFL Tail Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Results",
        "",
        "| Route | Compact exact | Batch exact | Batch AOR | AOR vs compact | AOR vs batch exact | Decode AOR vs compact | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| `{row['route']}` | "
            f"{fmt(row['compact_exact_total_ms'], 3)} | "
            f"{fmt(row['batch_exact_total_ms'], 3)} | "
            f"{fmt(row['batch_aor_total_ms'], 3)} | "
            f"{fmt(row['batch_aor_vs_compact'])}x | "
            f"{fmt(row['batch_aor_vs_batch_exact'])}x | "
            f"{fmt(row['decode_batch_aor_vs_compact'])}x | "
            f"`{row['gate']}` |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Overall gate: `{report['overall_gate']}`.",
            "- `compact_exact` is the scalar candidate-compact reference.",
            "- `batch_exact` enables the same gather/batch path but keeps exact exp/sigmoid.",
            "- `batch_aor` enables the gather/batch path plus AOR exp/sigmoid.",
            "- Promotion requires `batch_aor_vs_compact >= 1.01` on tensor or video E2E before running COCO mAP.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize AOR batch DFL gate")
    parser.add_argument("--route", action="append", default=[])
    parser.add_argument("--json", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    timestamp = time.strftime("%F %T")
    for raw in args.route:
        name, compact_path, batch_exact_path, batch_aor_path = parse_route(raw)
        compact = best_row(load_json(compact_path))
        batch_exact = best_row(load_json(batch_exact_path))
        batch_aor = best_row(load_json(batch_aor_path))
        compact_total = metric(compact, "total_mean_ms")
        batch_exact_total = metric(batch_exact, "total_mean_ms")
        batch_aor_total = metric(batch_aor, "total_mean_ms")
        compact_decode = metric(compact, "decode_mean_ms")
        batch_exact_decode = metric(batch_exact, "decode_mean_ms")
        batch_aor_decode = metric(batch_aor, "decode_mean_ms")
        final_speedup = speedup(compact_total, batch_aor_total)
        gate = "PASS" if final_speedup >= 1.01 else "HOLD"
        rows.append(
            {
                "timestamp": timestamp,
                "route": name,
                "compact_exact_total_ms": compact_total,
                "batch_exact_total_ms": batch_exact_total,
                "batch_aor_total_ms": batch_aor_total,
                "batch_exact_vs_compact": speedup(compact_total, batch_exact_total),
                "batch_aor_vs_batch_exact": speedup(batch_exact_total, batch_aor_total),
                "batch_aor_vs_compact": final_speedup,
                "compact_exact_decode_ms": compact_decode,
                "batch_exact_decode_ms": batch_exact_decode,
                "batch_aor_decode_ms": batch_aor_decode,
                "decode_batch_exact_vs_compact": speedup(compact_decode, batch_exact_decode),
                "decode_batch_aor_vs_batch_exact": speedup(batch_exact_decode, batch_aor_decode),
                "decode_batch_aor_vs_compact": speedup(compact_decode, batch_aor_decode),
                "gate": gate,
            }
        )

    report = {
        "timestamp": timestamp,
        "rows": rows,
        "overall_gate": "PASS" if any(row["gate"] == "PASS" for row in rows) else "HOLD",
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"aor batch dfl gate json: {args.json}")
    print(f"aor batch dfl gate csv: {args.csv}")
    print(f"aor batch dfl gate md: {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

