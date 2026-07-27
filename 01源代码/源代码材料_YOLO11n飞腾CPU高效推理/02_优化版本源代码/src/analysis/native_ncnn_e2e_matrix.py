from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark native NCNN tensor-stream E2E decode/NMS path")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_tensor_e2e")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--input-bin", default="results/ablation/ncnn_video_input_tensors.bin")
    parser.add_argument("--meta-json", default="results/json/ncnn_video_input_tensors.json")
    parser.add_argument("--output", default="")
    parser.add_argument("--output-profile", default="out0_baseline")
    parser.add_argument("--perlevel-box-outputs", default="300,326,352")
    parser.add_argument("--perlevel-cls-outputs", default="301,327,353")
    parser.add_argument("--perlevel-strides", default="8,16,32")
    parser.add_argument("--perlevel-rp-ranges", default="")
    parser.add_argument("--dfl-layout", default="coord_bin")
    parser.add_argument("--dfl-regmax", type=int, default=0)
    parser.add_argument("--dfl-rp-range", type=float, default=0.0)
    parser.add_argument("--dfl-centers", default="")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--threads-list", default="1,2,4,6,8")
    parser.add_argument("--packing-list", default="1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-keep", type=int, default=300)
    parser.add_argument("--wrapper-csv", default="results/raw_csv/video_benchmark_real_100f.csv")
    parser.add_argument("--json", default="results/json/native_ncnn_tensor_e2e_yolo11n.json")
    parser.add_argument("--csv", default="results/raw_csv/native_ncnn_tensor_e2e_yolo11n.csv")
    parser.add_argument("--md", default="docs/report/native_ncnn_e2e.md")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def timing(row: Dict[str, Any], name: str, field: str = "mean_ms") -> float:
    return float(row.get("timing", {}).get(name, {}).get(field, 0.0) or 0.0)


def run_one(args: argparse.Namespace, threads: int, packing: int) -> Dict[str, Any]:
    command = [
        args.runner,
        "--param",
        args.param,
        "--bin",
        args.bin,
        "--input-bin",
        args.input_bin,
        "--meta-json",
        args.meta_json,
    ]
    if args.output:
        command.extend(["--output", args.output])
    command.extend(["--output-profile", args.output_profile, "--dfl-layout", args.dfl_layout])
    if args.output_profile in {"perlevel_tail", "perlevel_tail_fast", "multi_tail", "multi_level_tail"}:
        command.extend(
            [
                "--perlevel-box-outputs",
                args.perlevel_box_outputs,
                "--perlevel-cls-outputs",
                args.perlevel_cls_outputs,
                "--perlevel-strides",
                args.perlevel_strides,
                "--perlevel-rp-ranges",
                args.perlevel_rp_ranges,
            ]
        )
    command.extend(["--dfl-regmax", str(args.dfl_regmax), "--dfl-rp-range", str(args.dfl_rp_range)])
    if args.dfl_centers:
        command.extend(["--dfl-centers", args.dfl_centers])
    command.extend([
        "--input-size",
        str(args.input_size),
        "--threads",
        str(threads),
        "--packing",
        str(packing),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--conf",
        str(args.conf),
        "--iou",
        str(args.iou),
        "--max-keep",
        str(args.max_keep),
    ])
    raw = subprocess.check_output(command, text=True)
    data = json.loads(raw)
    data["command"] = " ".join(command)
    data["inference_mean_ms"] = timing(data, "inference")
    data["decode_mean_ms"] = timing(data, "decode")
    data["nms_mean_ms"] = timing(data, "nms")
    data["postprocess_mean_ms"] = timing(data, "postprocess")
    data["total_mean_ms"] = timing(data, "total")
    data["total_p50_ms"] = timing(data, "total", "p50_ms")
    data["total_p95_ms"] = timing(data, "total", "p95_ms")
    return data


def load_wrapper_baseline(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    summary_rows: List[Dict[str, Any]] = []
    frame_groups: Dict[tuple, List[float]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "candidate" in row:
                if row.get("candidate") != "yolo11n_ncnn_fp32":
                    continue
                try:
                    mean_ms = float(row.get("mean_ms") or row.get("mean_ms/frame") or 0.0)
                except ValueError:
                    continue
                if mean_ms > 0.0:
                    row["mean_ms_float"] = mean_ms
                    summary_rows.append(row)
                continue

            model = row.get("model", "")
            engine = row.get("engine", "")
            if "yolo11n" not in model or engine != "ncnn_pipeline":
                continue
            try:
                total_ms = float(row.get("total_ms") or 0.0)
            except ValueError:
                continue
            if total_ms <= 0.0:
                continue
            key = (row.get("run_id", ""), model, engine, row.get("threads", ""))
            frame_groups.setdefault(key, []).append(total_ms)

    rows: List[Dict[str, Any]] = list(summary_rows)
    for (run_id, model, engine, threads), values in frame_groups.items():
        if not values:
            continue
        mean_ms = sum(values) / len(values)
        rows.append(
            {
                "run_id": run_id,
                "model": model,
                "engine": engine,
                "threads": threads,
                "mean_ms_float": mean_ms,
                "frames": len(values),
            }
        )
    if not rows:
        return None
    best = min(rows, key=lambda r: float(r["mean_ms_float"]))
    return {
        "path": str(path),
        "candidate": best.get("candidate", "yolo11n_ncnn_fp32"),
        "model": best.get("model", ""),
        "engine": best.get("engine", ""),
        "threads": best.get("threads", ""),
        "mean_ms": float(best["mean_ms_float"]),
        "fps": 1000.0 / float(best["mean_ms_float"]),
        "frames": int(best.get("frames", 0) or 0),
    }


def write_csv(path: Path, rows: List[Dict[str, Any]], wrapper: Optional[Dict[str, Any]]) -> None:
    fields = [
        "param",
        "bin",
        "input_bin",
        "meta_json",
        "input_size",
        "output",
        "output_profile",
        "dfl_layout",
        "dfl_regmax_requested",
        "dfl_rp_range",
        "dfl_centers_arg",
        "perlevel_box_outputs",
        "perlevel_cls_outputs",
        "perlevel_strides",
        "perlevel_rp_ranges",
        "dfl_effective_regmax",
        "dfl_effective_centers",
        "input_samples",
        "threads",
        "packing",
        "warmup",
        "runs",
        "measurements",
        "conf",
        "iou",
        "max_keep",
        "inference_mean_ms",
        "decode_mean_ms",
        "nms_mean_ms",
        "postprocess_mean_ms",
        "total_mean_ms",
        "total_p50_ms",
        "total_p95_ms",
        "fps_mean",
        "mean_candidates",
        "p95_candidates",
        "mean_kept",
        "p95_kept",
        "speedup_vs_wrapper",
        "output_shape",
        "command",
    ]
    wrapper_ms = float(wrapper["mean_ms"]) if wrapper else 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            total_ms = float(out.get("total_mean_ms", 0.0) or 0.0)
            out["speedup_vs_wrapper"] = wrapper_ms / total_ms if wrapper_ms > 0.0 and total_ms > 0.0 else 0.0
            out["output_shape"] = json.dumps(out.get("output_shape", []))
            out["dfl_effective_centers"] = json.dumps(out.get("dfl_effective_centers", []))
            writer.writerow(out)


def write_md(path: Path, rows: List[Dict[str, Any]], args: argparse.Namespace, wrapper: Optional[Dict[str, Any]]) -> None:
    best = min(rows, key=lambda r: float(r.get("total_mean_ms", 1e18))) if rows else {}
    wrapper_ms = float(wrapper["mean_ms"]) if wrapper else 0.0
    lines = [
        "# Native NCNN Tensor E2E Benchmark",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        f"- Runner: `{args.runner}`",
        f"- Model: `{args.param}`",
        f"- Input tensors: `{args.input_bin}`",
        f"- Metadata: `{args.meta_json}`",
        f"- Output blob: `{args.output or '<first output>'}`",
        f"- Output profile: `{args.output_profile}`",
        f"- Per-level box/cls/strides: `{args.perlevel_box_outputs}` / `{args.perlevel_cls_outputs}` / `{args.perlevel_strides}`",
        f"- Per-level RP ranges: `{args.perlevel_rp_ranges or '<shared>'}`",
        f"- DFL layout: `{args.dfl_layout}`",
        f"- DFL regmax/rp-range/centers: `{args.dfl_regmax}` / `{args.dfl_rp_range}` / `{args.dfl_centers or '<auto>'}`",
        f"- Runs per row: `{args.runs}`",
        f"- Confidence / IoU: `{args.conf}` / `{args.iou}`",
        "- Scope: native C++ NCNN inference plus YOLO decode and class-agnostic NMS on preprocessed tensors.",
        "",
    ]
    if wrapper:
        lines.extend(
            [
                "## Wrapper Baseline",
                "",
                f"- Source CSV: `{wrapper['path']}`",
                f"- Best YOLO11n NCNN wrapper row: {wrapper['mean_ms']:.3f} ms/frame, {wrapper['fps']:.2f} FPS, threads={wrapper['threads']}.",
                "",
            ]
        )
    lines.extend(
        [
            "## Results",
            "",
            "| Packing | Threads | Inference ms | Decode ms | NMS ms | Post ms | Total ms | p95 total | FPS | Candidates | Kept | Speedup vs wrapper |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(rows, key=lambda r: (str(r.get("packing")), int(r.get("threads", 0)))):
        total_ms = float(row.get("total_mean_ms", 0.0) or 0.0)
        speedup = wrapper_ms / total_ms if wrapper_ms > 0.0 and total_ms > 0.0 else 0.0
        lines.append(
            f"| {row.get('packing')} | {row.get('threads')} | "
            f"{float(row.get('inference_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('decode_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('nms_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('postprocess_mean_ms', 0.0)):.3f} | "
            f"{total_ms:.3f} | "
            f"{float(row.get('total_p95_ms', 0.0)):.3f} | "
            f"{float(row.get('fps_mean', 0.0)):.2f} | "
            f"{float(row.get('mean_candidates', 0.0)):.1f} | "
            f"{float(row.get('mean_kept', 0.0)):.1f} | "
            f"{speedup:.3f}x |"
        )
    lines.extend(["", "## Decision", ""])
    if best:
        best_total = float(best.get("total_mean_ms", 0.0) or 0.0)
        lines.append(
            f"- Best native tensor E2E row: packing=`{best.get('packing')}`, threads=`{best.get('threads')}`, "
            f"{best_total:.3f} ms/frame ({float(best.get('fps_mean', 0.0)):.2f} FPS)."
        )
        if wrapper_ms > 0.0:
            speedup = wrapper_ms / best_total if best_total > 0.0 else 0.0
            gate = "passed" if speedup >= 1.05 else "not passed"
            lines.append(f"- Native-vs-wrapper 5% speed gate: `{gate}` ({speedup:.3f}x).")
    lines.extend(
        [
            "- This benchmark is the P19 measurement base for fused SiLU and mixed-precision experiments.",
            "- It does not replace full video decode/draw benchmarking; it isolates model output decode and NMS after preprocessing.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    for packing in parse_int_list(args.packing_list):
        for threads in parse_int_list(args.threads_list):
            rows.append(run_one(args, threads, packing))
    wrapper = load_wrapper_baseline(Path(args.wrapper_csv))
    report = {
        "timestamp": time.strftime("%F %T"),
        "rows": rows,
        "best": min(rows, key=lambda r: float(r.get("total_mean_ms", 1e18))) if rows else {},
        "wrapper_baseline": wrapper,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows, wrapper)
    write_md(Path(args.md), rows, args, wrapper)
    print(f"native e2e json: {args.json}")
    print(f"native e2e csv: {args.csv}")
    print(f"native e2e md: {args.md}")


if __name__ == "__main__":
    main()

