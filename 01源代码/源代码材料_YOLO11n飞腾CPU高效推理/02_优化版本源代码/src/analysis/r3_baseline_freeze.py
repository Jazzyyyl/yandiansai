from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_PROFILES = [
    {
        "name": "yolo11n_640",
        "param": "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param",
        "bin": "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin",
        "input_bin": "results/ablation/ncnn_video_input_tensors.bin",
        "input_size": 640,
    },
    {
        "name": "yolo11n_576",
        "param": "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param",
        "bin": "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.bin",
        "input_bin": "results/ablation/ncnn_video_input_tensors_img576.bin",
        "input_size": 576,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze R3 NCNN baseline with repeatable ncnn_infer_bench runs")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--profiles-json", default="", help="Optional JSON list overriding default profiles")
    parser.add_argument("--threads-list", default="8")
    parser.add_argument("--packing-list", default="1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--json", default="results/json/r3_baseline_ncnn_matrix.json")
    parser.add_argument("--csv", default="results/raw_csv/r3_baseline_ncnn_matrix.csv")
    parser.add_argument("--md", default="docs/report/r3_baseline_freeze.md")
    parser.add_argument("--per-profile-dir", default="results/json")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def load_profiles(path: str) -> List[Dict[str, Any]]:
    if not path:
        return [dict(item) for item in DEFAULT_PROFILES]
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_json_stdout(stdout: str) -> Dict[str, Any]:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"runner did not produce JSON: {stdout[:500]}")
    return json.loads(stdout[start : end + 1])


def run_one(
    runner: Path,
    profile: Dict[str, Any],
    threads: int,
    packing: int,
    runs: int,
    warmup: int,
) -> Dict[str, Any]:
    cmd = [
        str(runner),
        "--param",
        str(profile["param"]),
        "--bin",
        str(profile["bin"]),
        "--input-size",
        str(profile["input_size"]),
        "--threads",
        str(threads),
        "--packing",
        str(packing),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "--input-bin",
        str(profile["input_bin"]),
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    data = parse_json_stdout(completed.stdout)
    data.update(
        {
            "profile": profile["name"],
            "threads": threads,
            "packing": bool(packing),
            "runs": runs,
            "warmup": warmup,
            "command": " ".join(cmd),
        }
    )
    return data


def validate_profile(profile: Dict[str, Any]) -> List[str]:
    missing: List[str] = []
    for key in ["param", "bin", "input_bin"]:
        if not Path(str(profile[key])).exists():
            missing.append(str(profile[key]))
    return missing


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "profile",
        "input_size",
        "input_samples",
        "threads",
        "packing",
        "warmup",
        "runs",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "fps_mean",
        "output_shape",
        "param",
        "input_bin",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            item = dict(row)
            item["output_shape"] = "x".join(str(v) for v in row.get("output_shape", []))
            writer.writerow(item)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    skipped = report["skipped"]
    lines = [
        "# R3 NCNN Baseline Freeze",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        f"- Runner: `{report['runner']}`",
        f"- Threads list: `{report['threads_list']}`",
        f"- Packing list: `{report['packing_list']}`",
        f"- Runs / warmup: `{report['runs']}` / `{report['warmup']}`",
        "",
        "## Baseline Matrix",
        "",
        "| Profile | Size | Threads | Packing | Mean ms | P50 ms | P95 ms | FPS | Samples |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['profile']} | {row['input_size']} | {row['threads']} | {row['packing']} | "
            f"{float(row['mean_ms']):.4f} | {float(row['p50_ms']):.4f} | {float(row['p95_ms']):.4f} | "
            f"{float(row['fps_mean']):.4f} | {row['input_samples']} |"
        )
    if skipped:
        lines.extend(["", "## Skipped Profiles", "", "| Profile | Missing Files |", "|---|---|"])
        for item in skipped:
            lines.append(f"| {item['profile']} | `{'; '.join(item['missing'])}` |")
    lines.extend(
        [
            "",
            "## Usage",
            "",
            "- Treat this matrix as the same-run baseline for R3 optimization branches.",
            "- A branch must beat the matching `profile + threads + packing` row by at least 5% before entering accuracy gates.",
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
    runner = Path(args.runner)
    if not runner.exists():
        raise SystemExit(f"runner not found: {runner}")
    profiles = load_profiles(args.profiles_json)
    threads_list = parse_int_list(args.threads_list)
    packing_list = parse_int_list(args.packing_list)
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for profile in profiles:
        missing = validate_profile(profile)
        if missing:
            if args.allow_missing:
                skipped.append({"profile": profile["name"], "missing": missing})
                continue
            raise SystemExit(f"profile {profile['name']} missing files: {missing}")
        for threads in threads_list:
            for packing in packing_list:
                row = run_one(runner, profile, threads, packing, args.runs, args.warmup)
                rows.append(row)

    per_dir = Path(args.per_profile_dir)
    per_dir.mkdir(parents=True, exist_ok=True)
    for profile in profiles:
        profile_rows = [row for row in rows if row["profile"] == profile["name"]]
        if not profile_rows:
            continue
        (per_dir / f"r3_baseline_ncnn_{profile['name']}.json").write_text(
            json.dumps({"timestamp": time.strftime("%F %T"), "rows": profile_rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    report = {
        "timestamp": time.strftime("%F %T"),
        "runner": str(runner),
        "threads_list": args.threads_list,
        "packing_list": args.packing_list,
        "runs": args.runs,
        "warmup": args.warmup,
        "rows": rows,
        "skipped": skipped,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"baseline json: {args.json}")
    print(f"baseline csv: {args.csv}")
    print(f"baseline md: {args.md}")
    print(f"rows: {len(rows)} skipped: {len(skipped)}")


if __name__ == "__main__":
    main()

