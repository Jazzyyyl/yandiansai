from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search FastSiLU approximation error on captured activation samples.")
    parser.add_argument("--stats-json", default="results/json/silu_activation_stats_yolo11n_subset64.json")
    parser.add_argument("--samples-npz", default="")
    parser.add_argument("--json", default="results/json/fastsilu_approx_search.json")
    parser.add_argument("--csv", default="results/raw_csv/fastsilu_approx_search.csv")
    parser.add_argument("--md", default="docs/report/fastsilu_approx_search.md")
    parser.add_argument("--poly-fit-limit", type=int, default=300000)
    parser.add_argument("--gate-p99-abs", type=float, default=0.005)
    parser.add_argument("--gate-max-abs", type=float, default=0.030)
    return parser.parse_args()


def sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def hardswish(x: np.ndarray) -> np.ndarray:
    return x * np.minimum(np.maximum(x + 3.0, 0.0), 6.0) / 6.0


def lut_interp(x: np.ndarray, lo: float, hi: float, nodes: int) -> np.ndarray:
    xp = np.linspace(lo, hi, nodes, dtype=np.float32)
    yp = silu(xp)
    core = np.interp(np.clip(x, lo, hi), xp, yp).astype(np.float32)
    core = np.where(x < lo, 0.0, core)
    core = np.where(x > hi, x, core)
    return core


def fit_poly(samples: np.ndarray, lo: float, hi: float, degree: int, limit: int) -> np.ndarray:
    core = samples[(samples >= lo) & (samples <= hi)]
    if core.size == 0:
        xs = np.linspace(lo, hi, min(limit, 10000), dtype=np.float32)
    else:
        step = max(1, core.size // limit)
        xs = core[::step][:limit]
    ys = silu(xs.astype(np.float32))
    return np.polyfit(xs.astype(np.float64), ys.astype(np.float64), degree).astype(np.float64)


def poly_approx(x: np.ndarray, lo: float, hi: float, coeffs: np.ndarray) -> np.ndarray:
    core = np.polyval(coeffs, np.clip(x, lo, hi).astype(np.float64)).astype(np.float32)
    core = np.where(x < lo, 0.0, core)
    core = np.where(x > hi, x, core)
    return core


def load_payload(stats_json: Path, samples_npz: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    payload = json.loads(stats_json.read_text(encoding="utf-8"))
    npz_path = Path(samples_npz or payload.get("samples_npz", ""))
    if not npz_path.exists():
        raise FileNotFoundError(f"samples npz not found: {npz_path}")
    loaded = np.load(npz_path)
    samples = {key: loaded[key].astype(np.float32, copy=False) for key in loaded.files}
    return payload, samples


def concat_samples(samples: Dict[str, np.ndarray]) -> np.ndarray:
    arrays = [v for v in samples.values() if v.size > 0]
    if not arrays:
        raise ValueError("no activation samples available")
    return np.concatenate(arrays).astype(np.float32, copy=False)


def candidate_specs(global_samples: np.ndarray, poly_limit: int) -> List[Tuple[str, str, Callable[[np.ndarray], np.ndarray]]]:
    specs: List[Tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = [
        ("hardswish", "reference_failed_accuracy", hardswish),
    ]
    for lo, hi in [(-4.0, 8.0), (-6.0, 8.0), (-8.0, 8.0), (-8.0, 12.0)]:
        for nodes in [17, 33, 65]:
            specs.append((f"pwl_{nodes - 1}_lo{lo:g}_hi{hi:g}", "piecewise_linear", lambda x, lo=lo, hi=hi, nodes=nodes: lut_interp(x, lo, hi, nodes)))
        for nodes in [256, 512]:
            specs.append((f"lut_{nodes}_lo{lo:g}_hi{hi:g}", "lut_linear_interp", lambda x, lo=lo, hi=hi, nodes=nodes: lut_interp(x, lo, hi, nodes)))
    for lo, hi in [(-4.0, 8.0), (-6.0, 8.0), (-8.0, 8.0)]:
        for degree in [3, 5, 7]:
            coeffs = fit_poly(global_samples, lo, hi, degree, poly_limit)
            specs.append(
                (
                    f"poly_d{degree}_lo{lo:g}_hi{hi:g}",
                    "polynomial_with_saturation",
                    lambda x, lo=lo, hi=hi, coeffs=coeffs: poly_approx(x, lo, hi, coeffs),
                )
            )
    return specs


def summarize_error(err: np.ndarray) -> Dict[str, float]:
    abs_err = np.abs(err)
    return {
        "mean_abs": float(abs_err.mean()),
        "p95_abs": float(np.percentile(abs_err, 95)),
        "p99_abs": float(np.percentile(abs_err, 99)),
        "p999_abs": float(np.percentile(abs_err, 99.9)),
        "max_abs": float(abs_err.max()),
        "rmse": float(np.sqrt(np.mean(err * err))),
    }


def evaluate_candidate(
    name: str,
    kind: str,
    fn: Callable[[np.ndarray], np.ndarray],
    payload: Dict[str, Any],
    samples: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    per_module: List[Dict[str, Any]] = []
    weighted_mean_abs_num = 0.0
    weighted_p99_abs_num = 0.0
    weighted_rmse_num = 0.0
    total_count = 0
    all_err: List[np.ndarray] = []
    by_key = {row["sample_key"]: row for row in payload.get("rows", [])}
    for key, values in samples.items():
        if values.size == 0:
            continue
        exact = silu(values)
        approx = fn(values)
        err = approx - exact
        metrics = summarize_error(err)
        row = by_key.get(key, {})
        count = int(row.get("count", values.size))
        weighted_mean_abs_num += metrics["mean_abs"] * count
        weighted_p99_abs_num += metrics["p99_abs"] * count
        weighted_rmse_num += metrics["rmse"] * count
        total_count += count
        per_module.append({"sample_key": key, "module": row.get("name", key), "count": count, **metrics})
        all_err.append(err)
    global_metrics = summarize_error(np.concatenate(all_err)) if all_err else {}
    if total_count:
        global_metrics["activation_count_weighted_mean_abs"] = weighted_mean_abs_num / total_count
        global_metrics["activation_count_weighted_p99_abs"] = weighted_p99_abs_num / total_count
        global_metrics["activation_count_weighted_rmse"] = weighted_rmse_num / total_count
    worst = sorted(per_module, key=lambda r: r["p99_abs"], reverse=True)[:8]
    return {
        "name": name,
        "kind": kind,
        **global_metrics,
        "worst_modules": worst,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "kind",
        "mean_abs",
        "p95_abs",
        "p99_abs",
        "p999_abs",
        "max_abs",
        "rmse",
        "activation_count_weighted_mean_abs",
        "activation_count_weighted_p99_abs",
        "activation_count_weighted_rmse",
        "gate",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    top = rows[:15]
    hard = next((row for row in rows if row["name"] == "hardswish"), None)
    lines = [
        "# FastSiLU Approximation Search",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        f"- Stats JSON: `{report['stats_json']}`",
        f"- Samples NPZ: `{report['samples_npz']}`",
        f"- Samples evaluated: `{report['sample_count']}`",
        f"- Gate: p99 abs error <= `{report['gate_p99_abs']}` and max abs error <= `{report['gate_max_abs']}`.",
        "- Outside each approximation core interval, negative values are saturated to 0 and large positive values use identity, matching SiLU asymptotes.",
        "",
        "## Top Candidates",
        "",
        "| Rank | Candidate | Kind | Mean Abs | P95 Abs | P99 Abs | P99.9 Abs | Max Abs | RMSE | Gate |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx, row in enumerate(top, 1):
        lines.append(
            f"| {idx} | `{row['name']}` | {row['kind']} | {row['mean_abs']:.8f} | {row['p95_abs']:.8f} | "
            f"{row['p99_abs']:.8f} | {row['p999_abs']:.8f} | {row['max_abs']:.8f} | {row['rmse']:.8f} | {row['gate']} |"
        )
    if hard:
        lines.extend(
            [
                "",
                "## HardSwish Reference",
                "",
                f"- HardSwish mean abs error: `{hard['mean_abs']:.8f}`",
                f"- HardSwish p99 abs error: `{hard['p99_abs']:.8f}`",
                f"- HardSwish max abs error: `{hard['max_abs']:.8f}`",
                "- HardSwish was already rejected by COCO subset accuracy, so a usable FastSiLU candidate must be much lower-error than this reference.",
            ]
        )
    best = rows[0] if rows else {}
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Best candidate: `{best.get('name', 'none')}`.",
            f"- Search decision: `{report['decision']}`.",
            "- Passing this activation-space gate is not a final route. The next required step is an NCNN patch plus subset-500 mAP and native E2E speed gates.",
            "",
            "## Evidence",
            "",
            f"- Raw JSON: `{report['json_path']}`",
            f"- CSV: `{report['csv_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    payload, samples = load_payload(Path(args.stats_json), args.samples_npz)
    global_samples = concat_samples(samples)
    rows = [
        evaluate_candidate(name, kind, fn, payload, samples)
        for name, kind, fn in candidate_specs(global_samples, args.poly_fit_limit)
    ]
    for row in rows:
        row["gate"] = "pass" if row["p99_abs"] <= args.gate_p99_abs and row["max_abs"] <= args.gate_max_abs else "fail"
    rows.sort(key=lambda r: (r["gate"] != "pass", r["p99_abs"], r["mean_abs"], r["max_abs"]))
    decision = "candidate_ready_for_ncnn_patch" if any(row["gate"] == "pass" for row in rows) else "no_activation_candidate_passed"
    report = {
        "timestamp": time.strftime("%F %T"),
        "stats_json": args.stats_json,
        "samples_npz": args.samples_npz or payload.get("samples_npz", ""),
        "sample_count": int(global_samples.size),
        "gate_p99_abs": args.gate_p99_abs,
        "gate_max_abs": args.gate_max_abs,
        "decision": decision,
        "rows": rows,
        "json_path": args.json,
        "csv_path": args.csv,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"FastSiLU search json: {args.json}")
    print(f"FastSiLU search csv: {args.csv}")
    print(f"FastSiLU search md: {args.md}")
    print(f"decision: {decision}")


if __name__ == "__main__":
    main()

