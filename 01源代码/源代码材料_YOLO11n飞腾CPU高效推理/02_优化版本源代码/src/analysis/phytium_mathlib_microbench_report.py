#!/usr/bin/env python3
"""Create a markdown report for the Phytium math-library microbench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def speedup(base: float | None, other: float | None) -> float | None:
    if not base or not other:
        return None
    return base / other


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(data: dict[str, Any], path: Path) -> None:
    benches = data.get("benchmarks", {})
    vendor = data.get("vendor", {})
    config = data.get("config", {})

    scalar_exp = benches.get("scalar_exp", {}).get("mean_ms")
    scalar_sigmoid = benches.get("scalar_sigmoid", {}).get("mean_ms")
    dfl_scalar = benches.get("dfl_expectation_scalar", {}).get("mean_ms")

    rows: list[tuple[str, str, float | None, float | None, float | None, str]] = []
    for name, baseline in [
        ("scalar_exp", "reference"),
        ("bit_fast_exp_neg", "scalar_exp"),
        ("aor_advsimd_exp_neg", "scalar_exp"),
        ("vendor_exp", "scalar_exp"),
        ("scalar_sigmoid", "reference"),
        ("fast_sigmoid_tanh", "scalar_sigmoid"),
        ("fast_sigmoid_rank", "scalar_sigmoid"),
        ("fast_sigmoid_poly5", "scalar_sigmoid"),
        ("aor_sigmoid", "scalar_sigmoid"),
        ("vendor_sigmoid", "scalar_sigmoid"),
        ("dfl_expectation_scalar", "reference"),
        ("dfl_expectation_bit_fast_exp", "dfl_expectation_scalar"),
        ("dfl_expectation_aor_exp", "dfl_expectation_scalar"),
        ("dfl_expectation_vendor_exp", "dfl_expectation_scalar"),
    ]:
        bench = benches.get(name)
        if not bench:
            continue
        base_mean = {
            "scalar_exp": scalar_exp,
            "scalar_sigmoid": scalar_sigmoid,
            "dfl_expectation_scalar": dfl_scalar,
            "reference": None,
        }.get(baseline)
        rows.append(
            (
                name,
                baseline,
                bench.get("mean_ms"),
                bench.get("p95_ms"),
                speedup(base_mean, bench.get("mean_ms")),
                fmt(bench.get("max_abs_error"), 8),
            )
        )

    aor_exp_speedup = speedup(scalar_exp, benches.get("aor_advsimd_exp_neg", {}).get("mean_ms"))
    aor_dfl_speedup = speedup(dfl_scalar, benches.get("dfl_expectation_aor_exp", {}).get("mean_ms"))
    bit_exp_speedup = speedup(scalar_exp, benches.get("bit_fast_exp_neg", {}).get("mean_ms"))
    vendor_exp_speedup = speedup(scalar_exp, benches.get("vendor_exp", {}).get("mean_ms"))
    vendor_dfl_speedup = speedup(dfl_scalar, benches.get("dfl_expectation_vendor_exp", {}).get("mean_ms"))
    if aor_exp_speedup and aor_exp_speedup >= 1.2:
        vml_decision = "aor_advsimd_microbench_pass_exp"
    elif vendor.get("exp_available") and vendor_exp_speedup and vendor_exp_speedup >= 1.2:
        vml_decision = "vendor_microbench_pass_exp"
    elif aor_exp_speedup:
        vml_decision = "aor_available_but_speed_gate_failed"
    elif vendor.get("exp_available"):
        vml_decision = "vendor_available_but_speed_gate_failed"
    else:
        vml_decision = "blocked_no_vector_exp_backend"

    if aor_dfl_speedup and aor_dfl_speedup >= 1.01:
        dfl_decision = "aor_candidate_for_decode_integration"
    elif bit_exp_speedup and bit_exp_speedup >= 1.2:
        dfl_decision = "bit_fast_candidate_but_accuracy_gate_required"
    elif vendor.get("exp_available") and vendor_dfl_speedup and vendor_dfl_speedup >= 1.1:
        dfl_decision = "vendor_candidate_for_decode_integration"
    elif aor_dfl_speedup or vendor.get("exp_available"):
        dfl_decision = "do_not_integrate_yet"
    else:
        dfl_decision = "blocked_no_vector_exp_backend"

    lines = [
        "# Phytium VML/Math Microbench",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---:|",
    ]
    for key in ["n", "dfl_groups", "regmax", "warmup", "runs"]:
        lines.append(f"| {key} | {config.get(key, '-')} |")
    lines.extend(
        [
            "",
            "## Vendor Runtime",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| library | `{vendor.get('lib') or ''}` |",
            f"| load error | `{vendor.get('error') or ''}` |",
            f"| exp symbol | `{vendor.get('exp_symbol') or ''}` |",
            f"| sigmoid symbol | `{vendor.get('sigmoid_symbol') or ''}` |",
            f"| exp available | {vendor.get('exp_available')} |",
            f"| sigmoid available | {vendor.get('sigmoid_available')} |",
            "",
            "## Results",
            "",
            "| Benchmark | Baseline | Mean ms | p95 ms | Speedup | Max abs error |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for name, baseline, mean, p95, su, max_abs in rows:
        lines.append(f"| `{name}` | `{baseline}` | {fmt(mean)} | {fmt(p95)} | {fmt(su, 4)}x | {max_abs} |")

    lines.extend(
        [
            "",
            "## Gate Decision",
            "",
            f"- AOR/VML exp microbench decision: `{vml_decision}`.",
            f"- DFL integration decision: `{dfl_decision}`.",
            "- Promotion requires >=1.2x batch exp/sigmoid microbench, >=1% tail/video E2E gain after integration, and COCO mAP within the industrial tolerance.",
            "- AOR rows are compiled into the native binary; vendor rows require explicit PHYTIUM_VML_LIB linkage evidence and must not be claimed unless symbols are available.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    out = Path(args.md)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(data, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

