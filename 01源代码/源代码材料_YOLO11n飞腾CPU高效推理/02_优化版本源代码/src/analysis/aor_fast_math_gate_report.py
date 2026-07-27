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
    if "best" in report and isinstance(report["best"], dict):
        return report["best"]
    rows = report.get("rows", [])
    if not rows:
        return {}
    return min(rows, key=lambda row: float(row.get("total_mean_ms", 1e18) or 1e18))


def bench_ms(data: dict[str, Any], name: str) -> float:
    return float(data.get("benchmarks", {}).get(name, {}).get("mean_ms", 0.0) or 0.0)


def speedup(base: float, cand: float) -> float:
    return base / cand if base > 0.0 and cand > 0.0 else 0.0


def parse_pair(raw: str) -> tuple[str, Path, Path]:
    parts = raw.split("=", 2)
    if len(parts) != 3:
        raise ValueError("--pair must be name=exact_json=aor_json")
    return parts[0], Path(parts[1]), Path(parts[2])


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "timestamp",
        "route",
        "exact_total_ms",
        "aor_total_ms",
        "total_speedup",
        "exact_decode_ms",
        "aor_decode_ms",
        "decode_speedup",
        "exact_postprocess_ms",
        "aor_postprocess_ms",
        "postprocess_speedup",
        "gate",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: dict[str, Any]) -> None:
    micro = report["microbench"]
    rows = report["rows"]
    lines = [
        "# AOR Fast-Math DFL Decode Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Microbench",
        "",
        "| Benchmark | Baseline | Candidate | Speedup | Max abs error |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in micro:
        lines.append(
            f"| `{item['name']}` | {fmt(item['baseline_ms'], 6)} | {fmt(item['candidate_ms'], 6)} | "
            f"{fmt(item['speedup'])}x | {fmt(item.get('max_abs_error'), 8)} |"
        )
    lines.extend(
        [
            "",
            "## Tensor / Video E2E",
            "",
            "| Route | Exact total | AOR total | Total speedup | Exact decode | AOR decode | Decode speedup | Gate |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            f"| `{row['route']}` | {fmt(row['exact_total_ms'], 3)} | {fmt(row['aor_total_ms'], 3)} | "
            f"{fmt(row['total_speedup'])}x | {fmt(row['exact_decode_ms'], 3)} | {fmt(row['aor_decode_ms'], 3)} | "
            f"{fmt(row['decode_speedup'])}x | `{row['gate']}` |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Batch exp gate: `{report['batch_exp_gate']}`.",
            f"- DFL/tail E2E gate: `{report['e2e_gate']}`.",
            "- Passing the speed gate is not enough for final promotion; COCO subset/full mAP must remain within the accepted deployment tolerance.",
            "- Exact and AOR rows both enable the same anchor-block DFL path; this isolates the math backend rather than unrelated decoder switches.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize AOR fast-math gate results")
    parser.add_argument("--microbench-json", required=True)
    parser.add_argument("--pair", action="append", default=[], help="name=exact_json=aor_json")
    parser.add_argument("--json", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()

    microbench = load_json(args.microbench_json)
    benches = microbench.get("benchmarks", {})
    scalar_exp = bench_ms(microbench, "scalar_exp")
    scalar_sigmoid = bench_ms(microbench, "scalar_sigmoid")
    dfl_scalar = bench_ms(microbench, "dfl_expectation_scalar")
    micro_rows: list[dict[str, Any]] = []
    for name, baseline_name, baseline_ms in [
        ("bit_fast_exp_neg", "scalar_exp", scalar_exp),
        ("aor_advsimd_exp_neg", "scalar_exp", scalar_exp),
        ("fast_sigmoid_poly5", "scalar_sigmoid", scalar_sigmoid),
        ("aor_sigmoid", "scalar_sigmoid", scalar_sigmoid),
        ("dfl_expectation_aor_exp", "dfl_expectation_scalar", dfl_scalar),
    ]:
        bench = benches.get(name, {})
        candidate_ms = float(bench.get("mean_ms", 0.0) or 0.0)
        micro_rows.append(
            {
                "name": name,
                "baseline": baseline_name,
                "baseline_ms": baseline_ms,
                "candidate_ms": candidate_ms,
                "speedup": speedup(baseline_ms, candidate_ms),
                "max_abs_error": bench.get("max_abs_error"),
            }
        )

    rows: list[dict[str, Any]] = []
    for raw in args.pair:
        name, exact_path, aor_path = parse_pair(raw)
        exact = best_row(load_json(exact_path))
        aor = best_row(load_json(aor_path))
        exact_total = float(exact.get("total_mean_ms", 0.0) or 0.0)
        aor_total = float(aor.get("total_mean_ms", 0.0) or 0.0)
        exact_decode = float(exact.get("decode_mean_ms", 0.0) or 0.0)
        aor_decode = float(aor.get("decode_mean_ms", 0.0) or 0.0)
        exact_post = float(exact.get("postprocess_mean_ms", 0.0) or 0.0)
        aor_post = float(aor.get("postprocess_mean_ms", 0.0) or 0.0)
        total_su = speedup(exact_total, aor_total)
        decode_su = speedup(exact_decode, aor_decode)
        gate = "PASS" if total_su >= 1.01 else "HOLD"
        rows.append(
            {
                "timestamp": time.strftime("%F %T"),
                "route": name,
                "exact_total_ms": exact_total,
                "aor_total_ms": aor_total,
                "total_speedup": total_su,
                "exact_decode_ms": exact_decode,
                "aor_decode_ms": aor_decode,
                "decode_speedup": decode_su,
                "exact_postprocess_ms": exact_post,
                "aor_postprocess_ms": aor_post,
                "postprocess_speedup": speedup(exact_post, aor_post),
                "gate": gate,
            }
        )

    aor_exp_speedup = next((r["speedup"] for r in micro_rows if r["name"] == "aor_advsimd_exp_neg"), 0.0)
    batch_exp_gate = "PASS" if aor_exp_speedup >= 1.2 else "HOLD"
    e2e_gate = "PASS" if any(row["total_speedup"] >= 1.01 for row in rows) else "HOLD"
    report = {
        "timestamp": time.strftime("%F %T"),
        "microbench_json": args.microbench_json,
        "microbench": micro_rows,
        "rows": rows,
        "batch_exp_gate": batch_exp_gate,
        "e2e_gate": e2e_gate,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"aor fast math gate json: {args.json}")
    print(f"aor fast math gate csv: {args.csv}")
    print(f"aor fast math gate md: {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

