from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate markdown report for real-candidate NMS benchmark")
    parser.add_argument("--bench-json", default="results/json/nms_real_bench.json")
    parser.add_argument("--candidate-json", default="results/json/real_nms_candidates.json")
    parser.add_argument("--md", default="docs/report/neon_postprocess_benchmark.md")
    return parser.parse_args()


def load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    bench = load_json(args.bench_json)
    cand = load_json(args.candidate_json)
    speedup = float(bench.get("speedup", 0.0) or 0.0)
    improvement = (speedup - 1.0) * 100.0 if speedup > 0 else 0.0
    lines = [
        "# NEON Postprocess Benchmark",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Scope",
        "",
        f"- Candidate source: `{cand.get('model')}`",
        f"- Images: {cand.get('images')}",
        f"- Confidence threshold for candidate dump: {cand.get('conf')}",
        f"- Top-k per image before NMS: {cand.get('topk')}",
        f"- Mean candidates/image: {float(cand.get('candidate_mean', 0.0)):.2f}",
        f"- Candidate binary: `{cand.get('out_bin')}`",
        "",
        "## Result",
        "",
        "| Variant | Mean ms | p50 | p95 | Keep total |",
        "|---|---:|---:|---:|---:|",
        f"| scalar class-aware NMS | {float(bench.get('scalar_mean_ms', 0.0)):.4f} | "
        f"{float(bench.get('scalar_p50_ms', 0.0)):.4f} | {float(bench.get('scalar_p95_ms', 0.0)):.4f} | "
        f"{bench.get('keep_scalar_total')} |",
        f"| NEON tile class-aware NMS | {float(bench.get('neon_mean_ms', 0.0)):.4f} | "
        f"{float(bench.get('neon_p50_ms', 0.0)):.4f} | {float(bench.get('neon_p95_ms', 0.0)):.4f} | "
        f"{bench.get('keep_neon_total')} |",
        "",
        "## Interpretation",
        "",
        f"- NEON compiled/enabled: `{bench.get('neon_enabled')}`",
        f"- Speedup: `{speedup:.3f}x` ({improvement:.1f}% over scalar).",
        f"- Mismatch samples: `{bench.get('mismatch_samples')}`",
        "",
    ]
    if int(bench.get("mismatch_samples", 0) or 0) == 0:
        lines.append("- Correctness gate: passed against scalar output.")
    else:
        lines.append("- Correctness gate: failed; do not use this variant as final route.")
    lines.extend(
        [
            "",
            "## Innovation Readout",
            "",
            "- This benchmark uses real YOLO candidates rather than random boxes.",
            "- If speedup is low, the next technical target should shift from NMS to decode/top-k fusion or native NCNN wrapper removal.",
            "- If speedup is high, integrate this path into the native video runner and rerun 100-frame E2E.",
        ]
    )
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines), encoding="utf-8")
    print(f"postprocess report: {args.md}")


if __name__ == "__main__":
    main()

