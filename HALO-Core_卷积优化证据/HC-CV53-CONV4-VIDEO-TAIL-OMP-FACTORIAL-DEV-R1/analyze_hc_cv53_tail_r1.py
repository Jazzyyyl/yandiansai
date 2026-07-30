#!/usr/bin/env python3
"""Analyze the HC-CV53 same-binary video-tail diagnostic factorial."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path


VARIANTS = ("c0_default", "cand_default", "c0_passive", "cand_passive")
PHASE_RE = re.compile(r"input_ns=(\d+) gemm_output_ns=(\d+)")


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def describe(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    return {
        "n": len(values),
        "mean": mean,
        "median": statistics.median(values),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "min": min(values),
        "max": max(values),
        "cv_percent": 100.0 * statistics.stdev(values) / mean if len(values) > 1 and mean else 0.0,
    }


def paired(rows: list[dict], control: str, candidate: str, metric: str) -> dict:
    savings = [row[control][metric] - row[candidate][metric] for row in rows]
    result = describe(savings)
    result["wins"] = sum(value > 0 for value in savings)
    result["values"] = savings
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.out_dir

    rows: list[dict] = []
    correctness = []
    for block in range(1, 4):
        row: dict = {"block": block}
        for variant in VARIANTS:
            payload = json.loads((out / "raw" / f"block{block}_{variant}.json").read_text(encoding="utf-8"))
            timing = payload["timing"]["inference"]
            phase_matches = [tuple(map(int, match)) for match in PHASE_RE.findall(
                (out / "logs" / f"block{block}_{variant}.stderr.log").read_text(encoding="utf-8", errors="replace")
            )]
            if len(phase_matches) < 600:
                raise SystemExit(f"{variant} block {block}: only {len(phase_matches)} phase samples")
            phase_matches = phase_matches[-600:]
            input_ms = [item[0] / 1e6 for item in phase_matches]
            gemm_ms = [item[1] / 1e6 for item in phase_matches]
            total_ms = [a + b for a, b in zip(input_ms, gemm_ms)]
            sched_rows = [line.split(",") for line in (out / "schedstat" / f"block{block}_{variant}.csv").read_text().splitlines()[1:] if line]
            if not sched_rows:
                raise SystemExit(f"{variant} block {block}: missing schedstat samples")
            last = sched_rows[-1]
            row[variant] = {
                "inference_mean_ms": float(timing["mean_ms"]),
                "inference_p50_ms": float(timing["p50_ms"]),
                "inference_p95_ms": float(timing["p95_ms"]),
                "phase_input": describe(input_ms),
                "phase_gemm_output": describe(gemm_ms),
                "phase_total": describe(total_ms),
                "sched_threads": int(last[1]),
                "sched_run_ms": int(last[2]) / 1e6,
                "sched_wait_ms": int(last[3]) / 1e6,
                "sched_timeslices": int(last[4]),
            }
            video_hash = (out / "hashes" / f"block{block}_{variant}.sha256").read_text().split()[0]
            row[variant]["video_sha256"] = video_hash
        correctness.extend([
            row["c0_default"]["video_sha256"] == row["cand_default"]["video_sha256"],
            row["c0_passive"]["video_sha256"] == row["cand_passive"]["video_sha256"],
        ])
        rows.append(row)

    summary = {}
    for variant in VARIANTS:
        summary[variant] = {
            metric: describe([row[variant][metric] for row in rows])
            for metric in ("inference_mean_ms", "inference_p50_ms", "inference_p95_ms", "sched_wait_ms", "sched_timeslices")
        }
        for phase in ("phase_input", "phase_gemm_output", "phase_total"):
            summary[variant][phase] = {
                metric: describe([row[variant][phase][metric] for row in rows])
                for metric in ("mean", "median", "p95", "p99")
            }

    comparisons = {}
    for policy in ("default", "passive"):
        control, candidate = f"c0_{policy}", f"cand_{policy}"
        comparisons[policy] = {
            metric: paired(rows, control, candidate, metric)
            for metric in ("inference_mean_ms", "inference_p50_ms", "inference_p95_ms")
        }
        comparisons[policy]["phase_total_mean_ms"] = describe([
            row[control]["phase_total"]["mean"] - row[candidate]["phase_total"]["mean"] for row in rows
        ])
        comparisons[policy]["phase_total_p95_ms"] = describe([
            row[control]["phase_total"]["p95"] - row[candidate]["phase_total"]["p95"] for row in rows
        ])

    default_p95 = comparisons["default"]["inference_p95_ms"]["median"]
    passive_p95 = comparisons["passive"]["inference_p95_ms"]["median"]
    passive_mean = comparisons["passive"]["inference_mean_ms"]
    gates = {
        "same_binary_outputs_byte_identical": all(correctness),
        "all_runs_have_600_phase_samples": True,
        "passive_candidate_mean_saving_positive": passive_mean["median"] > 0,
        "passive_candidate_mean_wins_ge_2_of_3": passive_mean["wins"] >= 2,
        "passive_candidate_p95_wins_ge_2_of_3": comparisons["passive"]["inference_p95_ms"]["wins"] >= 2,
        "passive_improves_incremental_p95_by_ge_0_10ms": passive_p95 - default_p95 >= 0.10,
    }
    decision = (
        "SELECT_PASSIVE_WAIT_FOR_NEXT_SCREEN"
        if all(gates.values())
        else "REJECT_PASSIVE_WAIT_AS_TAIL_FIX"
    )
    report = {
        "schema_version": 1,
        "experiment_id": "HC-CV53-CONV4-VIDEO-TAIL-OMP-FACTORIAL-DEV-R1",
        "status": "DIAGNOSTIC_ONLY_NOT_A_PROMOTION_GATE",
        "decision": decision,
        "scene": "slovenska_street first 600 frames",
        "factors": {"conv4": ["C0", "T92+micro12+alloc-preserve"], "wait_policy": ["default", "PASSIVE/GOMP_SPINCOUNT=0"]},
        "summary": summary,
        "comparisons": comparisons,
        "gates": gates,
        "blocks": rows,
    }
    (out / "HC-CV53-CONV4-VIDEO-TAIL-OMP-FACTORIAL-R1.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# HC-CV53 conv4 video-tail OMP factorial diagnostic R1", "",
        f"- Decision: `{decision}`",
        "- Scope: diagnostic only; cannot promote or replace HC44.",
        "- Same frozen HC51-linked video binary for all four arms.", "",
        "| Policy | Mean save median | Mean wins | P50 save median | P95 save median | P95 wins | Local conv4 mean save | Local conv4 P95 save |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy in ("default", "passive"):
        item = comparisons[policy]
        lines.append(
            "| %s | %.6f ms | %d/3 | %.6f ms | %.6f ms | %d/3 | %.6f ms | %.6f ms |"
            % (policy, item["inference_mean_ms"]["median"], item["inference_mean_ms"]["wins"],
               item["inference_p50_ms"]["median"], item["inference_p95_ms"]["median"],
               item["inference_p95_ms"]["wins"], item["phase_total_mean_ms"]["median"],
               item["phase_total_p95_ms"]["median"])
        )
    lines += ["", "## Diagnostic gates", "", "| Gate | Result |", "|---|:---:|"]
    lines += [f"| {name} | {'PASS' if value else 'FAIL'} |" for name, value in gates.items()]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "decision.txt").write_text(decision + "\n", encoding="utf-8")
    print(decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
