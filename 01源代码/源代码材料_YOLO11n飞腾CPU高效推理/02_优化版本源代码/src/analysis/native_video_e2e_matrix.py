from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark native NCNN full-video E2E path")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_video_e2e")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--video", default="videos/input/contest_desc_demo_150.mp4")
    parser.add_argument("--output-video", default="videos/output/native_ncnn_video_e2e_yolo11n.mp4")
    parser.add_argument("--output-blob", default="")
    parser.add_argument("--output-profile", default="out0_baseline")
    parser.add_argument("--perlevel-box-outputs", default="300,326,352")
    parser.add_argument("--perlevel-cls-outputs", default="301,327,353")
    parser.add_argument("--perlevel-strides", default="8,16,32")
    parser.add_argument("--perlevel-rp-ranges", default="")
    parser.add_argument("--dfl-layout", default="coord_bin")
    parser.add_argument("--dfl-regmax", type=int, default=0)
    parser.add_argument("--dfl-rp-range", type=float, default=0.0)
    parser.add_argument("--dfl-centers", default="")
    parser.add_argument("--preprocess-variant", default="current_scalar")
    parser.add_argument("--video-reader-list", default="pipe")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--fps", type=float, default=0.0)
    parser.add_argument("--threads-list", default="4,8")
    parser.add_argument("--packing-list", default="1")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-keep", type=int, default=300)
    parser.add_argument("--draw", type=int, default=1)
    parser.add_argument("--wrapper-csv", default="results/raw_csv/video_benchmark_real_100f.csv")
    parser.add_argument("--json", default="results/json/native_video_e2e_yolo11n_100f.json")
    parser.add_argument("--csv", default="results/raw_csv/native_video_e2e_yolo11n_100f.csv")
    parser.add_argument("--md", default="docs/report/native_video_e2e.md")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def ffprobe_video(path: Path) -> Tuple[int, int, float]:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(raw)
    stream = data.get("streams", [{}])[0]
    width = int(stream.get("width", 0) or 0)
    height = int(stream.get("height", 0) or 0)
    rate = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "25/1")
    fps = parse_fps(rate)
    if width <= 0 or height <= 0 or fps <= 0:
        raise RuntimeError(f"failed to probe video metadata: {path}")
    return width, height, fps


def parse_fps(raw: str) -> float:
    if "/" in raw:
        a, b = raw.split("/", 1)
        denom = float(b)
        return float(a) / denom if denom else 0.0
    return float(raw)


def timing(row: Dict[str, Any], name: str, field: str = "mean_ms") -> float:
    return float(row.get("timing", {}).get(name, {}).get(field, 0.0) or 0.0)


def safe_suffix(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def row_output_path(base: Path, threads: int, packing: int, video_reader: str, multi: bool) -> Path:
    if not multi:
        return base
    return base.with_name(f"{base.stem}_{safe_suffix(video_reader)}_t{threads}_p{packing}{base.suffix}")


def run_one(args: argparse.Namespace, width: int, height: int, fps: float, threads: int, packing: int, video_reader: str, output_video: Path) -> Dict[str, Any]:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    command = [
        args.runner,
        "--param",
        args.param,
        "--bin",
        args.bin,
        "--video",
        args.video,
        "--width",
        str(width),
        "--height",
        str(height),
        "--fps",
        f"{fps:.6f}",
        "--output-video",
        str(output_video),
        "--video-reader",
        video_reader,
        "--preprocess-variant",
        args.preprocess_variant,
        "--input-size",
        str(args.input_size),
        "--threads",
        str(threads),
        "--packing",
        str(packing),
        "--warmup",
        str(args.warmup),
        "--max-frames",
        str(args.max_frames),
        "--conf",
        str(args.conf),
        "--iou",
        str(args.iou),
        "--max-keep",
        str(args.max_keep),
        "--draw",
        str(args.draw),
    ]
    if args.output_blob:
        command.extend(["--output-blob", args.output_blob])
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
    raw = subprocess.check_output(command, text=True)
    data = json.loads(raw)
    data["command"] = " ".join(command)
    data["video_reader"] = data.get("video_reader", video_reader)
    data["preprocess_variant"] = data.get("preprocess_variant", args.preprocess_variant)
    data["read_mean_ms"] = timing(data, "read")
    data["preprocess_mean_ms"] = timing(data, "preprocess")
    data["inference_mean_ms"] = timing(data, "inference")
    data["decode_mean_ms"] = timing(data, "decode")
    data["nms_mean_ms"] = timing(data, "nms")
    data["postprocess_mean_ms"] = timing(data, "postprocess")
    data["draw_mean_ms"] = timing(data, "draw")
    data["encode_mean_ms"] = timing(data, "encode")
    data["total_mean_ms"] = timing(data, "total")
    data["total_p50_ms"] = timing(data, "total", "p50_ms")
    data["total_p95_ms"] = timing(data, "total", "p95_ms")
    return data


def load_wrapper_baseline(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    rows: List[Dict[str, Any]] = []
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
                    out = dict(row)
                    out["mean_ms_float"] = mean_ms
                    rows.append(out)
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

    for (run_id, model, engine, threads), values in frame_groups.items():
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
        "video",
        "output_video",
        "param",
        "bin",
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
        "video_reader",
        "preprocess_variant",
        "width",
        "height",
        "source_fps",
        "threads",
        "packing",
        "warmup",
        "max_frames",
        "frames",
        "conf",
        "iou",
        "max_keep",
        "read_mean_ms",
        "preprocess_mean_ms",
        "inference_mean_ms",
        "decode_mean_ms",
        "nms_mean_ms",
        "postprocess_mean_ms",
        "draw_mean_ms",
        "encode_mean_ms",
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
        "read_command",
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


def write_md(path: Path, rows: List[Dict[str, Any]], args: argparse.Namespace, wrapper: Optional[Dict[str, Any]], best_video: Path) -> None:
    best = min(rows, key=lambda r: float(r.get("total_mean_ms", 1e18))) if rows else {}
    wrapper_ms = float(wrapper["mean_ms"]) if wrapper else 0.0
    best_by_reader: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        reader = str(row.get("video_reader", "pipe"))
        current = best_by_reader.get(reader)
        if current is None or float(row.get("total_mean_ms", 1e18)) < float(current.get("total_mean_ms", 1e18)):
            best_by_reader[reader] = row
    lines = [
        "# Native NCNN Full-Video E2E Benchmark",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        f"- Runner: `{args.runner}`",
        f"- Model: `{args.param}`",
        f"- Source video: `{args.video}`",
        f"- Best output video: `{best_video}`",
        f"- Input size: `{args.input_size}`",
        f"- Output profile: `{args.output_profile}`",
        f"- Per-level box/cls/strides: `{args.perlevel_box_outputs}` / `{args.perlevel_cls_outputs}` / `{args.perlevel_strides}`",
        f"- Per-level RP ranges: `{args.perlevel_rp_ranges or '<shared>'}`",
        f"- DFL layout: `{args.dfl_layout}`",
        f"- DFL regmax/rp-range/centers: `{args.dfl_regmax}` / `{args.dfl_rp_range}` / `{args.dfl_centers or '<auto>'}`",
        f"- Video readers: `{args.video_reader_list}`",
        f"- Preprocess variant: `{args.preprocess_variant}`",
        f"- Max frames: `{args.max_frames}`",
        f"- Confidence / IoU: `{args.conf}` / `{args.iou}`",
        "- Scope: ffmpeg raw decode/read, native C++ letterbox, NCNN inference, YOLO decode, NMS, rectangle drawing, and ffmpeg encode/write.",
        "- Purpose: verify the end-to-end cost of a Python-free video loop. Accuracy evidence remains COCO validation, not this demo video.",
        "",
    ]
    if wrapper:
        lines.extend(
            [
                "## Python Wrapper Baseline",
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
            "| Reader | Preprocess | Packing | Threads | Read | Pre | Infer | Decode | NMS | Draw | Encode | Total | p95 total | FPS | Kept | Speedup vs wrapper | Output |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in sorted(rows, key=lambda r: (str(r.get("video_reader", "")), str(r.get("packing")), int(r.get("threads", 0)))):
        total_ms = float(row.get("total_mean_ms", 0.0) or 0.0)
        speedup = wrapper_ms / total_ms if wrapper_ms > 0.0 and total_ms > 0.0 else 0.0
        lines.append(
            f"| {row.get('video_reader', 'pipe')} | "
            f"{row.get('preprocess_variant', args.preprocess_variant)} | "
            f"{row.get('packing')} | {row.get('threads')} | "
            f"{float(row.get('read_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('preprocess_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('inference_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('decode_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('nms_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('draw_mean_ms', 0.0)):.3f} | "
            f"{float(row.get('encode_mean_ms', 0.0)):.3f} | "
            f"{total_ms:.3f} | "
            f"{float(row.get('total_p95_ms', 0.0)):.3f} | "
            f"{float(row.get('fps_mean', 0.0)):.2f} | "
            f"{float(row.get('mean_kept', 0.0)):.1f} | "
            f"{speedup:.3f}x | `{row.get('output_video')}` |"
        )
    lines.extend(["", "## Decision", ""])
    if best:
        best_total = float(best.get("total_mean_ms", 0.0) or 0.0)
        lines.append(
            f"- Best native full-video row: reader=`{best.get('video_reader', 'pipe')}`, packing=`{best.get('packing')}`, threads=`{best.get('threads')}`, "
            f"{best_total:.3f} ms/frame ({float(best.get('fps_mean', 0.0)):.2f} FPS)."
        )
        pipe_best = best_by_reader.get("pipe")
        linked_best = best_by_reader.get("ffmpeg_linked")
        if pipe_best and linked_best:
            pipe_ms = float(pipe_best.get("total_mean_ms", 0.0) or 0.0)
            linked_ms = float(linked_best.get("total_mean_ms", 0.0) or 0.0)
            linked_speedup = pipe_ms / linked_ms if linked_ms > 0.0 else 0.0
            gate = "passed" if linked_speedup >= 1.02 else "not passed"
            lines.append(f"- FFmpeg linked-vs-pipe E2E gate: `{gate}` ({linked_speedup:.3f}x, threshold 1.02x).")
        if wrapper_ms > 0.0:
            speedup = wrapper_ms / best_total if best_total > 0.0 else 0.0
            gate = "passed" if speedup >= 1.05 else "not passed"
            lines.append(f"- Native-vs-wrapper 5% speed gate: `{gate}` ({speedup:.3f}x).")
    lines.extend(
        [
            "- This runner is an engineering evidence item for replacing Python/OpenCV video orchestration.",
            "- It should be compared with COCO-backed route accuracy before changing the final default route.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    video = Path(args.video)
    width, height, fps = args.width, args.height, args.fps
    if width <= 0 or height <= 0 or fps <= 0.0:
        probed_w, probed_h, probed_fps = ffprobe_video(video)
        width = width if width > 0 else probed_w
        height = height if height > 0 else probed_h
        fps = fps if fps > 0.0 else probed_fps

    threads_values = parse_int_list(args.threads_list)
    packing_values = parse_int_list(args.packing_list)
    reader_values = parse_str_list(args.video_reader_list)
    multi = len(threads_values) * len(packing_values) * len(reader_values) > 1
    base_output = Path(args.output_video)
    rows: List[Dict[str, Any]] = []
    for video_reader in reader_values:
        for packing in packing_values:
            for threads in threads_values:
                out_video = row_output_path(base_output, threads, packing, video_reader, multi)
                rows.append(run_one(args, width, height, fps, threads, packing, video_reader, out_video))

    best = min(rows, key=lambda r: float(r.get("total_mean_ms", 1e18))) if rows else {}
    best_video = Path(str(best.get("output_video", base_output)))
    if multi and best_video.exists() and best_video != base_output:
        base_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_video, base_output)
        best["best_copied_to"] = str(base_output)
        best_video = base_output

    wrapper = load_wrapper_baseline(Path(args.wrapper_csv))
    report = {
        "timestamp": time.strftime("%F %T"),
        "video_probe": {"width": width, "height": height, "fps": fps},
        "rows": rows,
        "best": best,
        "best_output_video": str(best_video),
        "wrapper_baseline": wrapper,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows, wrapper)
    write_md(Path(args.md), rows, args, wrapper, best_video)
    print(f"native video e2e json: {args.json}")
    print(f"native video e2e csv: {args.csv}")
    print(f"native video e2e md: {args.md}")
    print(f"native video e2e best output: {best_video}")


if __name__ == "__main__":
    main()

