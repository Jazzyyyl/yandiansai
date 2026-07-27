from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize R3 innovation branches from graph audit and baseline evidence")
    parser.add_argument("--graph-json", action="append", default=[], help="R3 graph audit JSON; may be provided multiple times")
    parser.add_argument("--baseline-json", default="results/json/r3_baseline_ncnn_matrix.json")
    parser.add_argument("--silu-baseline-json", default="results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json")
    parser.add_argument("--silu-top4-json", default="results/json/fused_silu_top4_native_e2e_100f.json")
    parser.add_argument("--silu-top12-json", default="results/json/fused_silu_top12_native_e2e_100f.json")
    parser.add_argument("--silu-all-json", default="results/json/fused_silu_all_native_e2e_100f.json")
    parser.add_argument("--tail-blob-summary-json", default="results/json/r3_tail_blob_dump_summary.json")
    parser.add_argument("--json", default="results/json/r3_innovation_branch_report.json")
    parser.add_argument("--csv", default="results/raw_csv/r3_innovation_branch_report.csv")
    parser.add_argument("--md", default="docs/report/r3_innovation_branch_execution.md")
    return parser.parse_args()


def load_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def first_row(data: Dict[str, Any]) -> Dict[str, Any]:
    rows = data.get("rows", [])
    return rows[0] if rows else {}


def timing_total_ms(row: Dict[str, Any]) -> float:
    if "total_mean_ms" in row:
        return float(row["total_mean_ms"])
    timing = row.get("timing", {})
    total = timing.get("total", {})
    if "mean_ms" in total:
        return float(total["mean_ms"])
    if "mean_ms" in row:
        return float(row["mean_ms"])
    return 0.0


def speedup(base_ms: float, candidate_ms: float) -> float:
    if base_ms <= 0 or candidate_ms <= 0:
        return 0.0
    return base_ms / candidate_ms


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def summarize_graphs(paths: List[str]) -> Dict[str, Any]:
    graphs = [load_json(path) for path in paths]
    graphs = [g for g in graphs if g]
    if not graphs:
        return {}
    return {
        "profiles": [g.get("param", "") for g in graphs],
        "layout_share_mean": mean(float(g.get("layout_share", 0.0)) for g in graphs),
        "swish_share_mean": mean(float(g.get("swish_share", 0.0)) for g in graphs),
        "conv_share_mean": mean(float(g.get("conv_share", 0.0)) for g in graphs),
        "safe_conv_swish_count_min": min(int(g.get("safe_conv_swish_count", 0)) for g in graphs),
        "tail_decode_candidate_count_min": min(int(g.get("tail_decode_candidate_count", 0)) for g in graphs),
        "top_tail_candidates": [
            {
                "profile": g.get("input_size"),
                "layers": [
                    {
                        "layer": row.get("layer", ""),
                        "type": row.get("type", ""),
                        "shape": row.get("shape", ""),
                        "timer_ms": row.get("timer_ms", 0.0),
                    }
                    for row in g.get("layout_patterns", [])
                    if row.get("is_tail_decode_candidate")
                ][:8],
            }
            for g in graphs
        ],
        "top_conv_swish_candidates": [
            {
                "profile": g.get("input_size"),
                "layers": [
                    {
                        "conv": row.get("conv", ""),
                        "swish": row.get("swish", ""),
                        "shape": row.get("shape", ""),
                        "combined_timer_ms": row.get("combined_timer_ms", 0.0),
                    }
                    for row in g.get("conv_swish_patterns", [])
                ][:8],
            }
            for g in graphs
        ],
    }


def summarize_silu(args: argparse.Namespace) -> Dict[str, Any]:
    base = first_row(load_json(args.silu_baseline_json))
    base_ms = timing_total_ms(base)
    variants = []
    for label, path in [
        ("top4", args.silu_top4_json),
        ("top12", args.silu_top12_json),
        ("all", args.silu_all_json),
    ]:
        row = first_row(load_json(path))
        cand_ms = timing_total_ms(row)
        variants.append(
            {
                "variant": label,
                "json": path,
                "total_ms": cand_ms,
                "speedup_vs_silu_patch_baseline": speedup(base_ms, cand_ms),
            }
        )
    best = max(variants, key=lambda item: item["speedup_vs_silu_patch_baseline"]) if variants else {}
    return {
        "baseline_json": args.silu_baseline_json,
        "baseline_total_ms": base_ms,
        "variants": variants,
        "best": best,
        "passes_5pct_gate": bool(best and best["speedup_vs_silu_patch_baseline"] >= 1.05),
    }


def branch_rows(graph: Dict[str, Any], silu: Dict[str, Any]) -> List[Dict[str, Any]]:
    layout_share = float(graph.get("layout_share_mean", 0.0))
    swish_share = float(graph.get("swish_share_mean", 0.0))
    conv_share = float(graph.get("conv_share_mean", 0.0))
    exact_silu_speedup = float(silu.get("best", {}).get("speedup_vs_silu_patch_baseline", 0.0))
    return [
        {
            "branch": "A_tail_decode_layout_fusion",
            "evidence": f"layout_share_mean={pct(layout_share)}",
            "expected_ceiling": f"if half removable: {pct(layout_share * 0.5)}",
            "current_status": "ready_to_implement_prototype",
            "next_entry": "implement runner-side fast tail decode using R3 layout CSV candidates",
            "gate": "top-k detections consistent and tensor/video E2E speedup >= 5%",
            "decision": "primary",
        },
        {
            "branch": "B_conv_swish_micro_epilogue_or_approx",
            "evidence": f"swish_share_mean={pct(swish_share)}; exact_rewrite_best_speedup={exact_silu_speedup:.4f}x",
            "expected_ceiling": f"if half Swish traversal removable: {pct(swish_share * 0.5)}",
            "current_status": "exact_activation_type7_failed_speed_gate",
            "next_entry": "micro-epilogue benchmark or gated approximate activation, not old exact rewrite",
            "gate": "same-output or COCO subset gate plus E2E speedup >= 5%",
            "decision": "secondary",
        },
        {
            "branch": "C_shape_specific_conv_kernel",
            "evidence": f"conv_share_mean={pct(conv_share)} but NCNN ARM conv already optimized",
            "expected_ceiling": "high theoretical, high implementation risk",
            "current_status": "defer_until_A_B_results",
            "next_entry": "only Top 3 static shapes if A/B fail",
            "gate": "single-shape micro speedup >= 10% and no E2E regression",
            "decision": "backup",
        },
    ]


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = ["branch", "evidence", "expected_ceiling", "current_status", "next_entry", "gate", "decision"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["branches"]
    graph = report.get("graph_summary", {})
    silu = report.get("exact_silu_summary", {})
    tail_blob = report.get("tail_blob_summary", {})
    lines = [
        "# R3 Innovation Branch Execution Report",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Evidence Snapshot",
        "",
        f"- Mean layout share: `{pct(float(graph.get('layout_share_mean', 0.0)))}`",
        f"- Mean Swish share: `{pct(float(graph.get('swish_share_mean', 0.0)))}`",
        f"- Mean Conv/DW share: `{pct(float(graph.get('conv_share_mean', 0.0)))}`",
        f"- Exact Conv+SiLU best prior speedup: `{float(silu.get('best', {}).get('speedup_vs_silu_patch_baseline', 0.0)):.4f}x`",
        f"- Tail blob dump rows: `{int(tail_blob.get('rows_count', 0))}`",
        "",
        "## Branch Table",
        "",
        "| Branch | Evidence | Expected Ceiling | Status | Gate | Decision |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['branch']}` | {row['evidence']} | {row['expected_ceiling']} | "
            f"{row['current_status']} | {row['gate']} | **{row['decision']}** |"
        )
    lines.extend(
        [
            "",
            "## Concrete Next Implementation",
            "",
            "1. Implement runner-side tail decode prototype first. Use `results/raw_csv/ncnn_layout_tail_patterns_r3_640.csv` and 576 equivalent to identify `cat_17/cat_18/cat_19/cat_20/split_10/cat_22` style tail path.",
            "2. Do not re-run the old exact `activation_type=7` Conv+SiLU rewrite as a claimed innovation; it already failed speed gate.",
            "3. For Conv+Swish, only continue with a true epilogue/micro-kernel or approximate activation path, and force it through consistency plus COCO subset gate.",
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
    graph_paths = args.graph_json or [
        "results/json/ncnn_graph_patterns_yolo11n_r3_640.json",
        "results/json/ncnn_graph_patterns_yolo11n_r3_576.json",
    ]
    graph = summarize_graphs(graph_paths)
    silu = summarize_silu(args)
    tail_blob_data = load_json(args.tail_blob_summary_json)
    tail_blob_summary = {
        "json": args.tail_blob_summary_json,
        "rows_count": len(tail_blob_data.get("rows", [])) if tail_blob_data else 0,
    }
    rows = branch_rows(graph, silu)
    report = {
        "timestamp": time.strftime("%F %T"),
        "graph_json": graph_paths,
        "baseline_json": args.baseline_json,
        "graph_summary": graph,
        "exact_silu_summary": silu,
        "tail_blob_summary": tail_blob_summary,
        "branches": rows,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"R3 branch json: {args.json}")
    print(f"R3 branch csv: {args.csv}")
    print(f"R3 branch md: {args.md}")


if __name__ == "__main__":
    main()

