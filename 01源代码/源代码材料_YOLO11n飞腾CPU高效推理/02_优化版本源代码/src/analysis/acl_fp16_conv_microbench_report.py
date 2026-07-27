#!/usr/bin/env python3
"""Summarize ACL FP16 convolution microbench for NCNN hot convolution shapes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def fnum(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except Exception:
        return default


def fmt(value: Any, digits: int = 4) -> str:
    number = fnum(value)
    if number is None:
        return "-"
    return f"{number:.{digits}f}"


def load_branch_reference(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("branch_shape", "")
            calls = fnum(row.get("calls"), 0.0) or 0.0
            total = fnum(row.get("total_ms"), 0.0) or 0.0
            mean = total / calls if calls > 0 else None
            row["ncnn_branch_mean_ms"] = mean
            rows[key] = row
    return rows


def enrich_rows(raw: dict[str, Any], branch_ref: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in raw.get("rows", []):
        item = dict(row)
        ref = branch_ref.get(str(item.get("reference_branch_shape", "")), {})
        branch_mean = fnum(ref.get("ncnn_branch_mean_ms"))
        acl_mean = fnum(item.get("mean_ms"))
        item["ncnn_branch_total_ms"] = fnum(ref.get("total_ms"))
        item["ncnn_branch_calls"] = fnum(ref.get("calls"))
        item["ncnn_branch_mean_ms"] = branch_mean
        item["acl_vs_ncnn_branch"] = (acl_mean / branch_mean) if acl_mean and branch_mean else None
        item["ncnn_vs_acl_speedup"] = (branch_mean / acl_mean) if acl_mean and branch_mean else None
        out.append(item)
    return out


def best_by_case(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = sorted({str(row.get("name")) for row in rows})
    best: list[dict[str, Any]] = []
    for name in cases:
        group = [row for row in rows if row.get("name") == name]
        winner = min(group, key=lambda row: fnum(row.get("mean_ms"), 1e99) or 1e99)
        false_row = next((row for row in group if row.get("fast_math") is False), None)
        true_row = next((row for row in group if row.get("fast_math") is True), None)
        false_ms = fnum(false_row.get("mean_ms")) if false_row else None
        true_ms = fnum(true_row.get("mean_ms")) if true_row else None
        fast_math_speedup = (false_ms / true_ms) if false_ms and true_ms else None
        item = dict(winner)
        item["best_fast_math"] = winner.get("fast_math")
        item["fast_math_speedup"] = fast_math_speedup
        best.append(item)
    return best


def decide(best_rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    comparable = [row for row in best_rows if fnum(row.get("acl_vs_ncnn_branch")) is not None]
    likely_wins = [row for row in comparable if (fnum(row.get("acl_vs_ncnn_branch"), 99.0) or 99.0) <= 0.85]
    possible_wins = [row for row in comparable if (fnum(row.get("acl_vs_ncnn_branch"), 99.0) or 99.0) <= 0.95]
    fast_math_wins = [row for row in best_rows if (fnum(row.get("fast_math_speedup"), 0.0) or 0.0) >= 1.03]
    notes = [
        f"comparable_rows={len(comparable)}",
        f"likely_acl_wins_acl<=0.85*ncnn={len(likely_wins)}",
        f"possible_acl_wins_acl<=0.95*ncnn={len(possible_wins)}",
        f"fast_math_speedup>=1.03={len(fast_math_wins)}",
    ]
    if len(likely_wins) >= 3:
        return "promote_acl_layout_bridge_probe", notes
    if possible_wins:
        return "hold_acl_until_exact_kernel_shape_profile", notes
    return "reject_acl_as_general_conv_replacement_prioritize_ncnn_or_model_structure", notes


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "name",
        "reference_branch_shape",
        "method",
        "w",
        "h",
        "ifm",
        "ofm",
        "kernel",
        "stride",
        "pad",
        "fast_math",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "gflops",
        "ncnn_branch_mean_ms",
        "acl_vs_ncnn_branch",
        "ncnn_vs_acl_speedup",
        "fast_math_speedup",
        "checksum",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(
    raw: dict[str, Any],
    rows: list[dict[str, Any]],
    best_rows: list[dict[str, Any]],
    decision_name: str,
    notes: list[str],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ACL FP16 Convolution Microbench",
        "",
        "## 目的",
        "",
        "本实验只回答一个问题：在 NCNN branch profile 已经证明 `fp16sa_sgemm` 是最大卷积热区后，Arm Compute Library 的 F16 `NEConvolutionLayer` 是否值得作为卷积内核替换候选继续投入。",
        "",
        "注意：当前 profiling 只记录了 NCNN packed input shape，尚未记录精确 kernel/out channel/layer name。因此本轮是 top-shape 代表性筛选，不是整网替换结论。",
        "",
        "## 配置",
        "",
        "| Key | Value |",
        "|---|---:|",
        f"| backend | {raw.get('backend', '-') } |",
        f"| threads | {raw.get('threads', '-') } |",
        "",
        "## 判定",
        "",
        f"- Decision: `{decision_name}`",
    ]
    for note in notes:
        lines.append(f"- {note}")

    lines.extend(
        [
            "",
            "判定规则：只有 bare ACL 在至少 3 个代表热 shape 上达到 `ACL <= 0.85 * NCNN branch mean`，才进入 layout bridge/E2E 接入；否则不把 ACL 作为通用卷积替换主线。",
            "",
            "## 每个代表 Shape 的最佳 ACL 结果",
            "",
            "| Shape | Ref NCNN Branch | ACL method | Conv | Fast math | ACL mean ms | NCNN branch mean ms | ACL/NCNN | NCNN/ACL | GFLOPS |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in best_rows:
        conv = f"{row.get('w')}x{row.get('h')} {row.get('ifm')}->{row.get('ofm')} k{row.get('kernel')}s{row.get('stride')}"
        lines.append(
            f"| {row.get('name')} | `{row.get('reference_branch_shape')}` | {row.get('method')} | {conv} | {row.get('best_fast_math')} | "
            f"{fmt(row.get('mean_ms'), 4)} | {fmt(row.get('ncnn_branch_mean_ms'), 4)} | {fmt(row.get('acl_vs_ncnn_branch'), 3)} | "
            f"{fmt(row.get('ncnn_vs_acl_speedup'), 3)} | {fmt(row.get('gflops'), 2)} |"
        )

    lines.extend(
        [
            "",
            "## 全量行",
            "",
            "| Shape | method | fast_math | mean ms | p95 ms | GFLOPS | checksum |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row.get('name')} | {row.get('method')} | {row.get('fast_math')} | {fmt(row.get('mean_ms'), 4)} | "
            f"{fmt(row.get('p95_ms'), 4)} | {fmt(row.get('gflops'), 2)} | {row.get('checksum')} |"
        )

    lines.extend(
        [
            "",
            "## 对 Convolution Kernel 优化路线的含义",
            "",
            "- AOR 不是卷积库，不能作为 Convolution kernels 的替换路线；它只适合 DFL/softmax/sigmoid 等数学热区。",
            "- OpenBLAS 也不是优先路线，因为当前最大热区是 NCNN 的 FP16SA im2col/GEMM/packed conv，通用 FP32 BLAS 会引入 dtype/layout 成本。",
            "- ACL 只有在本报告显示 bare conv 明显占优后，才值得继续做 layout bridge；否则更应该继续深挖 NCNN branch 内部或模型结构减算。",
            "- 若要进一步严谨比较，下一步应扩展 NCNN branch timer，记录 layer name、kernel、stride、num_output，再跑 exact-shape ACL 对照。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-json", default="results/json/acl_fp16_conv_microbench_raw.json")
    parser.add_argument("--branch-csv", default="results/raw_csv/ncnn_conv_branch_profile_by_shape.csv")
    parser.add_argument("--out-json", default="results/json/acl_fp16_conv_microbench.json")
    parser.add_argument("--csv", default="results/raw_csv/acl_fp16_conv_microbench.csv")
    parser.add_argument("--md", default="docs/report/acl_fp16_conv_microbench.md")
    args = parser.parse_args()

    raw = json.loads(Path(args.raw_json).read_text(encoding="utf-8"))
    branch_ref = load_branch_reference(Path(args.branch_csv))
    rows = enrich_rows(raw, branch_ref)
    best_rows = best_by_case(rows)
    decision_name, notes = decide(best_rows)

    out = {
        "decision": decision_name,
        "notes": notes,
        "raw_json": args.raw_json,
        "branch_csv": args.branch_csv,
        "rows": rows,
        "best_rows": best_rows,
        "artifact_paths": {
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(rows, Path(args.csv))
    write_md(raw, rows, best_rows, decision_name, notes, Path(args.md))
    print(f"decision={decision_name}")
    print(f"json={args.out_json}")
    print(f"csv={args.csv}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

