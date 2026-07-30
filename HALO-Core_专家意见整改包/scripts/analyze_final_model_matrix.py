#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


ARMS = ["ncnn_original_total", "final_stock_total", "final_flags00_total", "final_flags10_total", "final_flags11_total"]


def metrics(path: Path) -> dict[str, float]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {name: float(report[name]) for name in ("mean_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")}


def aggregate(rows: list[dict[str, float]]) -> dict[str, float | int]:
    means = [row["mean_ms"] for row in rows]
    mean = statistics.fmean(means)
    return {
        "valid_restarts": len(rows),
        "restart_mean_ms": mean,
        "restart_median_ms": statistics.median(means),
        "restart_min_ms": min(means),
        "restart_max_ms": max(means),
        "restart_std_ms": statistics.pstdev(means),
        "restart_cv_percent": statistics.pstdev(means) / mean * 100.0,
        "mean_of_p50_ms": statistics.fmean(row["p50_ms"] for row in rows),
        "mean_of_p95_ms": statistics.fmean(row["p95_ms"] for row in rows),
    }


def delta(control: dict, candidate: dict) -> dict[str, float]:
    before = float(control["restart_mean_ms"])
    after = float(candidate["restart_mean_ms"])
    return {
        "control_ms": before,
        "candidate_ms": after,
        "saving_ms": before - after,
        "speedup": before / after,
        "reduction_percent": (before - after) / before * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-dir", type=Path, required=True)
    parser.add_argument("--accuracy-report", type=Path, required=True)
    parser.add_argument("--strict-report", type=Path, required=True)
    parser.add_argument("--transfer-dir", type=Path, required=True)
    args = parser.parse_args()

    with (args.formal_dir / "deployment" / "attempt_index.csv").open(newline="", encoding="utf-8") as handle:
        index = list(csv.DictReader(handle))
    attempts = [int(row["attempt"]) for row in index if row["status"] == "VALID"]
    arms: dict[str, dict] = {}
    for arm in ARMS:
        arms[arm] = aggregate([
            metrics(args.formal_dir / "deployment" / f"attempt{attempt:02d}" / f"{arm}.json")
            for attempt in attempts
        ])

    comparisons = {
        "model_architecture_and_tail_composite": delta(arms["ncnn_original_total"], arms["final_stock_total"]),
        "cumulative_runtime_same_final_model": delta(arms["final_stock_total"], arms["final_flags00_total"]),
        "hc39_isolated_same_final_model": delta(arms["final_flags00_total"], arms["final_flags10_total"]),
        "hc44_isolated_on_hc39_parent": delta(arms["final_flags10_total"], arms["final_flags11_total"]),
        "total_self_runtime_same_final_model": delta(arms["final_stock_total"], arms["final_flags11_total"]),
        "original_to_final_composite_endpoint": delta(arms["ncnn_original_total"], arms["final_flags11_total"]),
    }
    accuracy = json.loads(args.accuracy_report.read_text(encoding="utf-8"))
    strict = json.loads(args.strict_report.read_text(encoding="utf-8"))
    fixed100_hashes = {
        name: (args.transfer_dir / f"{name}.fixed100.sha256").read_text(encoding="utf-8").strip()
        for name in ("stock", "flags00", "flags10", "flags11")
    }
    gates = {
        "five_valid_restarts": len(attempts) == 5 and all(row["valid_restarts"] == 5 for row in arms.values()),
        "restart_cv_le_2_percent": all(float(row["restart_cv_percent"]) <= 2.0 for row in arms.values()),
        "default_precision_accuracy_pass": accuracy.get("status") == "PASS" and bool(accuracy.get("accuracy_gate", {}).get("passed")),
        "fixed100_all_runtime_routes_byte_exact": len(set(fixed100_hashes.values())) == 1,
        "strict_horizontal_matrix_pass": strict.get("decision") == "PASS_TIMING_MATRIX",
    }
    report = {
        "schema_version": 1,
        "experiment_id": "HC-REVIEW-R1-FINAL-MODEL-MATRIX",
        "decision": "PASS_FINAL_MODEL_MATRIX" if all(gates.values()) else "FAIL_FINAL_MODEL_MATRIX",
        "valid_attempts": attempts,
        "arms": arms,
        "comparisons": comparisons,
        "accuracy": {
            "default_map50_95": accuracy.get("metrics", {}).get("map50_95"),
            "strict_fp32_map50_95": accuracy.get("accuracy_gate", {}).get("reference_map50_95"),
            "delta_default_vs_strict": accuracy.get("accuracy_gate", {}).get("delta_map50_95"),
            "report": str(args.accuracy_report),
        },
        "fixed100_output_stream_sha256": fixed100_hashes,
        "gates": gates,
        "claim_boundary": {
            "framework": "Only the strict original-graph PyTorch/ORT/stock-NCNN matrix.",
            "model_composite": "Original NCNN total to final HALO HC-D4 total on stock NCNN; same detection-level boundary, different architecture/weights/tail.",
            "self_runtime": "Only final_stock_total->final_flags00_total->final_flags10_total->final_flags11_total adjacent same-model deltas.",
            "packing": "No contribution claimed; A4 numeric equivalence gate failed.",
        },
    }
    (args.formal_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fields = ["arm", "valid_restarts", "restart_mean_ms", "restart_median_ms", "restart_min_ms", "restart_max_ms",
              "restart_std_ms", "restart_cv_percent", "mean_of_p50_ms", "mean_of_p95_ms"]
    with (args.formal_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for arm, values in arms.items():
            writer.writerow({"arm": arm, **values})

    lines = [
        "# HC-REVIEW-R1 最终模型统一测速结果",
        "",
        f"结论：**{report['decision']}**。检测级总耗时与准确率均绑定到最终训练模型 790333…/e8357b…。",
        "",
        "| arm | mean ms | p50 ms | p95 ms | restart CV |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, row in arms.items():
        lines.append(f"| {arm} | {row['restart_mean_ms']:.6f} | {row['mean_of_p50_ms']:.6f} | {row['mean_of_p95_ms']:.6f} | {row['restart_cv_percent']:.3f}% |")
    lines += ["", "## 相邻收益拆分", "", "| comparison | saving ms | speedup | reduction |", "|---|---:|---:|---:|"]
    for name, row in comparisons.items():
        lines.append(f"| {name} | {row['saving_ms']:.6f} | {row['speedup']:.6f}× | {row['reduction_percent']:.3f}% |")
    lines += [
        "",
        f"默认部署精度 mAP50-95：{report['accuracy']['default_map50_95']}；严格 FP32 参考：{report['accuracy']['strict_fp32_map50_95']}。",
        "",
        "packing=0→1 未通过 A4 数值门槛，不计入优化贡献。",
    ]
    (args.formal_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report["decision"])


if __name__ == "__main__":
    main()
