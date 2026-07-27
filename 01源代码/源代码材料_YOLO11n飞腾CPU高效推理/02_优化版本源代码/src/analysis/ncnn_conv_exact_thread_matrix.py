#!/usr/bin/env python3
"""Build a thread-sensitivity matrix from exact NCNN convolution profiles."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any


THREAD_RE = re.compile(r"t(\d+)")
OFFICIAL_THREAD_RE = re.compile(r"^ncnn_conv_exact_thread_t\d+$")


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def infer_thread(path: Path) -> int:
    match = THREAD_RE.search(path.stem)
    if not match:
        raise ValueError(f"cannot infer thread count from {path}")
    return int(match.group(1))


def exact_paths(root: Path, pattern: str) -> list[Path]:
    paths = [path for path in root.glob(pattern) if OFFICIAL_THREAD_RE.match(path.stem)]
    return sorted(paths, key=infer_thread)


def source_summary_for(exact_path: Path, source_dir: Path) -> Path | None:
    thread = infer_thread(exact_path)
    candidate = source_dir / f"ncnn_conv_exact_thread_t{thread}_summary.json"
    return candidate if candidate.exists() else None


def best_thread(rows: list[dict[str, Any]], metric: str) -> int | None:
    valid = [row for row in rows if fnum(row.get(metric), 0.0) > 0]
    if not valid:
        return None
    return int(min(valid, key=lambda row: fnum(row.get(metric))  or 1e99)["thread"])


def collect(root: Path, pattern: str, source_dir: Path) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    key_rows: dict[str, dict[int, dict[str, Any]]] = {}
    branch_rows: dict[str, dict[int, dict[str, Any]]] = {}

    for exact_path in exact_paths(root, pattern):
        thread = infer_thread(exact_path)
        exact = load_json(exact_path)
        source_path = source_summary_for(exact_path, source_dir)
        source = load_json(source_path) if source_path else {}
        bench = source.get("bench", {})

        coverage = exact.get("coverage", {})
        runs.append(
            {
                "thread": thread,
                "exact_json": str(exact_path),
                "source_summary_json": str(source_path) if source_path else "",
                "bench_mean_ms": fnum(bench.get("mean_ms")),
                "bench_p50_ms": fnum(bench.get("p50_ms")),
                "bench_p95_ms": fnum(bench.get("p95_ms")),
                "exact_ms": fnum(coverage.get("exact_ms")),
                "conv_forward_ms": fnum(coverage.get("conv_forward_ms")),
                "exact_over_conv": fnum(coverage.get("exact_over_conv")),
            }
        )

        for row in exact.get("by_branch", []):
            branch_rows.setdefault(str(row.get("branch")), {})[thread] = row
        for row in exact.get("rows", []):
            key_rows.setdefault(str(row.get("exact_key")), {})[thread] = row

    runs = sorted(runs, key=lambda row: row["thread"])
    return {"runs": runs, "branches": branch_rows, "keys": key_rows}


def summarize_keys(data: dict[str, Any], top_n: int, baseline_thread: int) -> list[dict[str, Any]]:
    key_rows: dict[str, dict[int, dict[str, Any]]] = data["keys"]
    # Rank by baseline total if available, otherwise by max total across threads.
    ranked: list[tuple[float, str]] = []
    for key, by_thread in key_rows.items():
        base = by_thread.get(baseline_thread)
        rank = fnum(base.get("total_ms")) if base else max(fnum(row.get("total_ms")) for row in by_thread.values())
        ranked.append((rank, key))
    ranked.sort(reverse=True)

    out: list[dict[str, Any]] = []
    for _, key in ranked[:top_n]:
        by_thread = key_rows[key]
        vals = {thread: fnum(row.get("mean_ms")) for thread, row in by_thread.items()}
        best_t = min(vals, key=lambda t: vals[t] if vals[t] > 0 else 1e99) if vals else None
        base_ms = vals.get(baseline_thread, 0.0)
        best_ms = vals.get(best_t, 0.0) if best_t is not None else 0.0
        any_row = next(iter(by_thread.values()))
        out.append(
            {
                "exact_key": key,
                "branch": any_row.get("branch"),
                "shape": any_row.get("shape"),
                "elempack": any_row.get("elempack"),
                "kw": any_row.get("kw"),
                "kh": any_row.get("kh"),
                "sw": any_row.get("sw"),
                "sh": any_row.get("sh"),
                "in": any_row.get("in"),
                "out": any_row.get("out"),
                "mean_ms_by_thread": vals,
                "best_thread": best_t,
                "best_mean_ms": best_ms,
                "baseline_mean_ms": base_ms,
                "speedup_vs_baseline": base_ms / best_ms if base_ms and best_ms else 0.0,
            }
        )
    return out


def summarize_branches(data: dict[str, Any], baseline_thread: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for branch, by_thread in data["branches"].items():
        vals = {thread: fnum(row.get("mean_ms")) for thread, row in by_thread.items()}
        totals = {thread: fnum(row.get("total_ms")) for thread, row in by_thread.items()}
        best_t = min(vals, key=lambda t: vals[t] if vals[t] > 0 else 1e99) if vals else None
        base_ms = vals.get(baseline_thread, 0.0)
        best_ms = vals.get(best_t, 0.0) if best_t is not None else 0.0
        out.append(
            {
                "branch": branch,
                "mean_ms_by_thread": vals,
                "total_ms_by_thread": totals,
                "best_thread": best_t,
                "best_mean_ms": best_ms,
                "baseline_mean_ms": base_ms,
                "speedup_vs_baseline": base_ms / best_ms if base_ms and best_ms else 0.0,
            }
        )
    return sorted(out, key=lambda row: max(row["total_ms_by_thread"].values() or [0.0]), reverse=True)


def decide(runs: list[dict[str, Any]], branch_summary: list[dict[str, Any]]) -> tuple[str, list[str]]:
    if not runs:
        return "rerun_exact_thread_matrix", ["no_thread_runs_found"]
    baseline = next((row for row in runs if row["thread"] == 8), runs[-1])
    best = min(runs, key=lambda row: fnum(row.get("bench_mean_ms")) or 1e99)
    bench_speedup = fnum(baseline.get("bench_mean_ms")) / fnum(best.get("bench_mean_ms")) if fnum(best.get("bench_mean_ms")) else 0.0
    sgemm = next((row for row in branch_summary if row["branch"] == "fp16sa_sgemm"), None)
    sgemm_speedup = fnum(sgemm.get("speedup_vs_baseline")) if sgemm else 0.0
    notes = [
        f"baseline_thread={baseline['thread']}",
        f"best_bench_thread={best['thread']}",
        f"bench_speedup_vs_baseline={bench_speedup:.4f}",
        f"sgemm_speedup_vs_baseline={sgemm_speedup:.4f}",
    ]
    if best["thread"] != baseline["thread"] and bench_speedup >= 1.02:
        return "promote_thread_setting_candidate", notes
    if sgemm and sgemm["best_thread"] != baseline["thread"] and sgemm_speedup >= 1.05:
        return "branch_specific_threading_or_tiling_probe", notes
    return "keep_default_threads_focus_source_or_model_structure", notes


def write_md(path: Path, runs: list[dict[str, Any]], branch_summary: list[dict[str, Any]], key_summary: list[dict[str, Any]], decision_name: str, notes: list[str], baseline_thread: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    threads = [row["thread"] for row in runs]
    lines = [
        "# NCNN Exact Conv Thread Matrix",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Decision",
        "",
        f"- Decision: `{decision_name}`",
    ]
    for note in notes:
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Run Summary",
            "",
            "| Threads | Bench mean ms | p50 ms | p95 ms | Exact ms | Conv forward ms | Exact/Conv |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in runs:
        lines.append(
            f"| {row['thread']} | {fmt(row.get('bench_mean_ms'))} | {fmt(row.get('bench_p50_ms'))} | "
            f"{fmt(row.get('bench_p95_ms'))} | {fmt(row.get('exact_ms'))} | {fmt(row.get('conv_forward_ms'))} | "
            f"{fmt(fnum(row.get('exact_over_conv')) * 100, 2)}% |"
        )

    lines.extend(
        [
            "",
            "## Branch Mean Latency By Thread",
            "",
            "| Branch | " + " | ".join(f"t{t} mean ms" for t in threads) + " | Best thread | Speedup vs t" + str(baseline_thread) + " |",
            "|---|" + "|".join(["---:" for _ in threads]) + "|---:|---:|",
        ]
    )
    for row in branch_summary:
        vals = row["mean_ms_by_thread"]
        cells = " | ".join(fmt(vals.get(t), 6) for t in threads)
        lines.append(f"| `{row['branch']}` | {cells} | {row.get('best_thread')} | {fmt(row.get('speedup_vs_baseline'), 3)} |")

    lines.extend(
        [
            "",
            "## Top Exact Shapes",
            "",
            "| Shape | Branch | Conv | " + " | ".join(f"t{t} mean ms" for t in threads) + " | Best thread | Speedup vs t" + str(baseline_thread) + " |",
            "|---|---|---|" + "|".join(["---:" for _ in threads]) + "|---:|---:|",
        ]
    )
    for row in key_summary:
        vals = row["mean_ms_by_thread"]
        conv = f"{row.get('kw')}x{row.get('kh')}/s{row.get('sw')} {row.get('in')}->{row.get('out')}"
        cells = " | ".join(fmt(vals.get(t), 6) for t in threads)
        lines.append(
            f"| `{row.get('shape')}`, pack{row.get('elempack')} | `{row.get('branch')}` | {conv} | "
            f"{cells} | {row.get('best_thread')} | {fmt(row.get('speedup_vs_baseline'), 3)} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If one global thread count beats the current baseline by >= 2%, promote it to tensor/video E2E gate.",
            "- If only one branch wins at a different thread count, do not change global thread count yet; use it as evidence for source-level tiling/thread partition experiments.",
            "- If thread changes do not move the needle, the next priority is NCNN source inspection for top exact shapes or model-structure compute reduction.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, runs: list[dict[str, Any]], branch_summary: list[dict[str, Any]], key_summary: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "name", "thread", "metric", "value"])
        for row in runs:
            thread = row["thread"]
            for metric in ["bench_mean_ms", "bench_p50_ms", "bench_p95_ms", "exact_ms", "conv_forward_ms", "exact_over_conv"]:
                writer.writerow(["run", "overall", thread, metric, row.get(metric)])
        for row in branch_summary:
            branch = row["branch"]
            for thread, value in sorted(row["mean_ms_by_thread"].items()):
                writer.writerow(["branch", branch, thread, "mean_ms", value])
            for thread, value in sorted(row["total_ms_by_thread"].items()):
                writer.writerow(["branch", branch, thread, "total_ms", value])
            writer.writerow(["branch", branch, row.get("best_thread"), "speedup_vs_baseline", row.get("speedup_vs_baseline")])
        for row in key_summary:
            name = f"{row.get('branch')}:{row.get('shape')}:pack{row.get('elempack')}:k{row.get('kw')}x{row.get('kh')}:s{row.get('sw')}"
            for thread, value in sorted(row["mean_ms_by_thread"].items()):
                writer.writerow(["shape", name, thread, "mean_ms", value])
            writer.writerow(["shape", name, row.get("best_thread"), "speedup_vs_baseline", row.get("speedup_vs_baseline")])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/json")
    parser.add_argument("--pattern", default="ncnn_conv_exact_thread_t*.json")
    parser.add_argument("--source-dir", default="results/json")
    parser.add_argument("--baseline-thread", type=int, default=8)
    parser.add_argument("--top-n", type=int, default=16)
    parser.add_argument("--json", default="results/json/ncnn_conv_exact_thread_matrix.json")
    parser.add_argument("--md", default="docs/report/ncnn_conv_exact_thread_matrix.md")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_conv_exact_thread_matrix.csv")
    args = parser.parse_args()

    data = collect(Path(args.root), args.pattern, Path(args.source_dir))
    branch_summary = summarize_branches(data, args.baseline_thread)
    key_summary = summarize_keys(data, args.top_n, args.baseline_thread)
    decision_name, notes = decide(data["runs"], branch_summary)
    out = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision_name,
        "notes": notes,
        "runs": data["runs"],
        "by_branch": branch_summary,
        "top_exact_shapes": key_summary,
        "artifact_paths": {"json": args.json, "md": args.md},
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), data["runs"], branch_summary, key_summary, decision_name, notes, args.baseline_thread)
    write_csv(Path(args.csv), data["runs"], branch_summary, key_summary)
    print(f"decision={decision_name}")
    print(f"json={args.json}")
    print(f"md={args.md}")
    print(f"csv={args.csv}")


if __name__ == "__main__":
    main()

