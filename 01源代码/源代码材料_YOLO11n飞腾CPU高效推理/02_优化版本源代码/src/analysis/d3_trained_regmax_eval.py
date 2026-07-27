from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and evaluate trained D3 RegMax checkpoints on Phytium")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--regmax", type=int, required=True)
    parser.add_argument("--rp-range", type=float, default=0.0)
    parser.add_argument("--dfl-centers", default="", help="Optional comma/space-separated decoded DFL centers")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--name", default="")
    parser.add_argument("--output-root", default="models/ncnn/d3_trained_regmax")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--data", default="")
    parser.add_argument("--val", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="results/val_runs/d3_trained_regmax")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_regmax_trained_eval.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def tail(text: str, limit: int = 3000) -> str:
    return text[-limit:] if len(text) > limit else text


def run_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["YOLO_DFL_REG_MAX"] = str(env.get("YOLO_DFL_REG_MAX", ""))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, env=env)


def export_ncnn(checkpoint: Path, imgsz: int, out_dir: Path) -> Dict[str, Any]:
    default_dir = checkpoint.with_name(checkpoint.stem + "_ncnn_model")
    if default_dir.exists():
        shutil.rmtree(default_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    code = f"""
from pathlib import Path
from ultralytics import YOLO
model = YOLO({str(checkpoint)!r})
exported = Path(model.export(format='ncnn', imgsz={imgsz}, device='cpu'))
print(exported)
"""
    start = time.perf_counter()
    completed = run_subprocess(code)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if completed.returncode != 0:
        raise RuntimeError(tail(completed.stdout) + tail(completed.stderr))
    export_dir = default_dir
    if not export_dir.exists():
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        for line in reversed(lines):
            p = Path(line)
            if p.exists() and p.is_dir():
                export_dir = p
                break
    if not export_dir.exists():
        raise FileNotFoundError(f"export dir not found for {checkpoint}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(export_dir, out_dir)
    return {
        "export_elapsed_ms": elapsed_ms,
        "export_dir": str(export_dir),
        "ncnn_dir": str(out_dir),
        "stdout_tail": tail(completed.stdout, 1200),
        "stderr_tail": tail(completed.stderr, 1200),
    }


def parse_runner_json(stdout: str) -> Dict[str, Any]:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end < start:
        raise ValueError(stdout[:500])
    return json.loads(stdout[start : end + 1])


def bench(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    cmd = [
        args.runner,
        "--param",
        str(out_dir / "model.ncnn.param"),
        "--bin",
        str(out_dir / "model.ncnn.bin"),
        "--input-size",
        str(args.imgsz),
        "--threads",
        str(args.threads),
        "--packing",
        str(args.packing),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
    ]
    completed = subprocess.run(cmd, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(tail(completed.stdout) + tail(completed.stderr))
    data = parse_runner_json(completed.stdout)
    data["command"] = " ".join(cmd)
    return data


def validate(args: argparse.Namespace, ncnn_dir: Path, name: str) -> Dict[str, Any]:
    if not args.val:
        return {}
    if not args.data:
        raise ValueError("--data is required when --val is set")
    code = f"""
from ultralytics import YOLO
model = YOLO({str(ncnn_dir)!r})
metrics = model.val(
    data={args.data!r},
    imgsz={args.imgsz},
    batch={args.batch},
    workers={args.workers},
    device={args.device!r},
    project={args.project!r},
    name={name!r},
    verbose=False,
)
box = metrics.box
print({{
    'map50': float(getattr(box, 'map50', 0.0)),
    'map5095': float(getattr(box, 'map', 0.0)),
    'mp': float(getattr(box, 'mp', 0.0)),
    'mr': float(getattr(box, 'mr', 0.0)),
    'save_dir': str(getattr(metrics, 'save_dir', '')),
    'speed': getattr(metrics, 'speed', {{}}),
}})
"""
    start = time.perf_counter()
    completed = run_subprocess(code)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if completed.returncode != 0:
        raise RuntimeError(tail(completed.stdout) + tail(completed.stderr))
    raw = completed.stdout.strip().splitlines()[-1]
    raw = raw.replace("'", '"')
    try:
        data = json.loads(raw)
    except Exception:
        data = {"raw_stdout": tail(completed.stdout)}
    data["val_elapsed_ms"] = elapsed_ms
    return data


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "name",
        "checkpoint",
        "regmax",
        "rp_range",
        "dfl_centers",
        "imgsz",
        "status",
        "export_elapsed_ms",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "fps_mean",
        "map50",
        "map5095",
        "mp",
        "mr",
        "ncnn_dir",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_md(path: Path, report: Dict[str, Any], args: argparse.Namespace) -> None:
    row = report["row"]
    lines = [
        "# D3 Trained RegMax Evaluation",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Result",
        "",
        f"- Name: `{row['name']}`",
        f"- Status: `{row['status']}`",
        f"- Checkpoint: `{row['checkpoint']}`",
        f"- RegMax: `{row['regmax']}`",
        f"- RP range: `{row.get('rp_range', 0.0)}`",
        f"- DFL centers: `{row.get('dfl_centers', '')}`",
        f"- ImgSz: `{row['imgsz']}`",
        f"- NCNN dir: `{row.get('ncnn_dir', '')}`",
        "",
        "## Latency",
        "",
        f"- Mean: `{fmt(row.get('mean_ms'))} ms`",
        f"- P50: `{fmt(row.get('p50_ms'))} ms`",
        f"- P95: `{fmt(row.get('p95_ms'))} ms`",
        f"- FPS: `{fmt(row.get('fps_mean'), 2)}`",
        "",
        "## Accuracy",
        "",
        f"- Validation enabled: `{bool(args.val)}`",
        f"- mAP50: `{fmt(row.get('map50'), 4)}`",
        f"- mAP50-95: `{fmt(row.get('map5095'), 4)}`",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{args.json}`",
        f"- CSV: `{args.csv}`",
    ]
    if row.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{row['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    os.environ["YOLO_DFL_REG_MAX"] = str(args.regmax)
    centers = [x for x in args.dfl_centers.replace(",", " ").split() if x.strip()]
    if centers:
        if len(centers) != int(args.regmax):
            raise ValueError(f"--dfl-centers length {len(centers)} != regmax {args.regmax}")
        os.environ["YOLO_DFL_CENTERS"] = " ".join(centers)
    else:
        os.environ.pop("YOLO_DFL_CENTERS", None)
    if args.rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(args.rp_range)
    else:
        os.environ.pop("YOLO_DFL_RP_RANGE", None)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    name = args.name or f"{checkpoint.stem}_regmax{args.regmax}_img{args.imgsz}"
    out_dir = Path(args.output_root) / f"{name}_ncnn_model"
    out_json = Path(args.json or f"results/json/d3_regmax_trained_eval_{name}.json")
    out_md = Path(args.md or f"docs/report/d3_regmax_trained_eval_{name}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "name": name,
        "checkpoint": str(checkpoint),
        "regmax": args.regmax,
        "rp_range": args.rp_range,
        "dfl_centers": " ".join(centers),
        "imgsz": args.imgsz,
        "status": "pending",
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "row": row, "export": {}, "bench": {}, "validation": {}}
    try:
        export = export_ncnn(checkpoint, args.imgsz, out_dir)
        bench_data = bench(args, out_dir)
        val_data = validate(args, out_dir, name)
        row.update(
            {
                "status": "passed",
                "export_elapsed_ms": export.get("export_elapsed_ms"),
                "mean_ms": bench_data.get("mean_ms"),
                "p50_ms": bench_data.get("p50_ms"),
                "p95_ms": bench_data.get("p95_ms"),
                "fps_mean": bench_data.get("fps_mean"),
                "map50": val_data.get("map50", ""),
                "map5095": val_data.get("map5095", ""),
                "mp": val_data.get("mp", ""),
                "mr": val_data.get("mr", ""),
                "ncnn_dir": str(out_dir),
            }
        )
        report.update({"export": export, "bench": bench_data, "validation": val_data})
    except Exception as exc:
        row.update({"status": "failed", "error": repr(exc), "ncnn_dir": str(out_dir)})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    append_csv(Path(args.csv), row)
    write_md(out_md, report, args)
    print(json.dumps({"status": row["status"], "json": str(out_json), "md": str(out_md)}, ensure_ascii=False, indent=2))
    if row["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

