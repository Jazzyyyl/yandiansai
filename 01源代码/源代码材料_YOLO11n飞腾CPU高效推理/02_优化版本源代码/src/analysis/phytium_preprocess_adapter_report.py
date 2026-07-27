#!/usr/bin/env python3
"""Create a report for the Phytium VSIPL/preprocess adapter gate."""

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
    config = data.get("config", {})
    ne10 = data.get("ne10", {})
    adapter = data.get("adapter", {})
    benches = data.get("benchmarks", {})
    base = benches.get("precompute_map_reuse_pad", {})
    norm_base = benches.get("normalize_scalar_mulc", {})
    vendor = benches.get("vendor_preprocess_adapter", {})

    vendor_speedup = speedup(base.get("mean_ms"), vendor.get("mean_ms"))
    if not adapter.get("available"):
        decision = "blocked_no_vsipl_adapter"
    elif adapter.get("last_return") not in (0, None):
        decision = "adapter_return_failed"
    elif vendor.get("max_abs_diff", 999.0) > 1e-4:
        decision = "adapter_tensor_diff_failed"
    elif vendor_speedup and vendor_speedup >= 1.2:
        decision = "candidate_for_video_e2e_gate"
    else:
        decision = "available_but_speed_gate_failed"

    ne10_rows: list[tuple[str, dict[str, Any], float | None, str]] = []
    for name in [
        "ne10_resize_rgba_to_chw",
        "ne10_bgr_to_rgba_resize_to_chw",
    ]:
        row = benches.get(name, {})
        if not row:
            continue
        row_speedup = speedup(base.get("mean_ms"), row.get("mean_ms"))
        max_diff = float(row.get("max_abs_diff", 999.0) or 999.0)
        gate = "pass" if row_speedup and row_speedup >= 1.2 and max_diff <= 1e-4 else "fail"
        ne10_rows.append((name, row, row_speedup, gate))

    lines = [
        "# Phytium VSIPL/Preprocess Adapter Bench",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---:|",
    ]
    for key in ["width", "height", "input_size", "new_w", "new_h", "left", "top", "warmup", "runs"]:
        lines.append(f"| {key} | {config.get(key, '-')} |")

    lines.extend(
        [
            "",
            "## Ne10 Runtime",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| compiled | {ne10.get('compiled')} |",
            f"| available | {ne10.get('available')} |",
            f"| init return | {ne10.get('init_return')} |",
            "",
            "## Adapter Runtime",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| library | `{adapter.get('lib') or ''}` |",
            f"| symbol | `{adapter.get('symbol') or ''}` |",
            f"| load error | `{adapter.get('error') or ''}` |",
            f"| available | {adapter.get('available')} |",
            f"| last return | {adapter.get('last_return')} |",
            "",
            "## Results",
            "",
            "| Benchmark | Mean ms | p50 ms | p95 ms | Speedup vs baseline | Max abs diff | Mean abs diff | Gate |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
            (
                f"| `precompute_map_reuse_pad` | {fmt(base.get('mean_ms'))} | "
                f"{fmt(base.get('p50_ms'))} | {fmt(base.get('p95_ms'))} | 1.0000x | - | - | baseline |"
            ),
            (
                f"| `normalize_scalar_mulc` | {fmt(norm_base.get('mean_ms'))} | "
                f"{fmt(norm_base.get('p50_ms'))} | {fmt(norm_base.get('p95_ms'))} | 1.0000x | - | - | normalize baseline |"
            ),
        ]
    )
    if vendor:
        lines.append(
            f"| `vendor_preprocess_adapter` | {fmt(vendor.get('mean_ms'))} | "
            f"{fmt(vendor.get('p50_ms'))} | {fmt(vendor.get('p95_ms'))} | "
            f"{fmt(vendor_speedup, 4)}x | {fmt(vendor.get('max_abs_diff'), 8)} | "
            f"{fmt(vendor.get('mean_abs_diff'), 8)} | {decision} |"
        )
    for name, row, row_speedup, gate in ne10_rows:
        lines.append(
            f"| `{name}` | {fmt(row.get('mean_ms'))} | "
            f"{fmt(row.get('p50_ms'))} | {fmt(row.get('p95_ms'))} | "
            f"{fmt(row_speedup, 4)}x | {fmt(row.get('max_abs_diff'), 8)} | "
            f"{fmt(row.get('mean_abs_diff'), 8)} | {gate} |"
        )
    lines.extend(
        [
            "",
            "## Gate Decision",
            "",
            f"- Decision: `{decision}`.",
            f"- Ne10 compiled/available: `{ne10.get('compiled')}` / `{ne10.get('available')}`.",
            "- Ne10 resize candidates are promoted only if they beat `precompute_map_reuse_pad` by >=1.2x and tensor diff stays <=1e-4.",
            "- The installed Ne10 package exposes image resize/FFT symbols but not the math `mulc_float` symbols, so normalize is kept as a scalar baseline in this report.",
            "- The adapter ABI is `int fn(const unsigned char* bgr, int width, int height, int input_size, float* dst_chw)`.",
            "- Use `PHYTIUM_VSIPL_PREPROCESS_LIB` and `PHYTIUM_VSIPL_PREPROCESS_SYMBOL` to inject a VSIPL-backed wrapper.",
            "- Promotion requires bounded tensor diff, >=1.2x preprocess speedup or >=0.5 ms/frame saved, then video E2E >=2%-3%.",
            "- If no adapter is available, this report is negative evidence and should not be presented as VSIPL-FT usage.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    write_markdown(data, Path(args.md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

