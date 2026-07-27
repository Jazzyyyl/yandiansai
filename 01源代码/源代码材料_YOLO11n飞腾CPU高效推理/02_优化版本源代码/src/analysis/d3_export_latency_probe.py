from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export D3 architecture variants to NCNN and run no-training latency probes")
    parser.add_argument("--manifest", default="results/json/d3_arch_variants_manifest.json")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--output-root", default="models/ncnn/d3")
    parser.add_argument("--imgsz-list", default="640,576")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-variants", type=int, default=0)
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--baseline-json", default="results/json/d3_baseline_freeze.json")
    parser.add_argument("--json", default="results/json/d3_arch_latency_probe.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_arch_latency_probe.csv")
    parser.add_argument("--md", default="docs/report/d3_arch_latency_probe.md")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def parse_runner_json(stdout: str) -> Dict[str, Any]:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end < start:
        raise ValueError(stdout[:500])
    return json.loads(stdout[start : end + 1])


def baseline_ms(path: Path, imgsz: int) -> float:
    data = load_json(path)
    for row in data.get("rows", []):
        if imgsz == 640 and row.get("name") == "accuracy_profile":
            return fnum(row.get("native_tensor_ms"))
        if imgsz == 576 and row.get("name") == "speed_profile":
            return fnum(row.get("native_tensor_ms"))
    return 0.0


def export_ncnn(yaml_path: Path, output_dir: Path, imgsz: int, force: bool) -> Dict[str, Any]:
    required = [output_dir / "model.ncnn.param", output_dir / "model.ncnn.bin"]
    if not force and all(p.exists() for p in required):
        return {"status": "cached", "output_dir": str(output_dir)}

    from ultralytics import YOLO

    default_dir = yaml_path.with_name(yaml_path.stem + "_ncnn_model")
    if default_dir.exists():
        shutil.rmtree(default_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(yaml_path))
    exported = Path(model.export(format="ncnn", imgsz=imgsz, device="cpu"))
    export_dir = exported if exported.exists() else default_dir
    if not export_dir.exists():
        raise FileNotFoundError(f"Ultralytics export did not produce {export_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(export_dir, output_dir)
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"NCNN export missing in {output_dir}: {missing}")
    return {"status": "exported", "output_dir": str(output_dir), "ultralytics_export_dir": str(export_dir)}


def bench_variant(args: argparse.Namespace, output_dir: Path, imgsz: int) -> Dict[str, Any]:
    cmd = [
        args.runner,
        "--param",
        str(output_dir / "model.ncnn.param"),
        "--bin",
        str(output_dir / "model.ncnn.bin"),
        "--input-size",
        str(imgsz),
        "--threads",
        str(args.threads),
        "--packing",
        str(args.packing),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    data = parse_runner_json(completed.stdout)
    data["command"] = " ".join(cmd)
    return data


def run(args: argparse.Namespace) -> Dict[str, Any]:
    manifest = load_json(Path(args.manifest))
    variants = manifest.get("variants", [])
    if args.max_variants > 0:
        variants = variants[: args.max_variants]
    imgsz_values = parse_int_list(args.imgsz_list)
    rows: List[Dict[str, Any]] = []

    for variant in variants:
        yaml_path = Path(variant["yaml"])
        for imgsz in imgsz_values:
            out_dir = Path(args.output_root) / f"{variant['name']}_img{imgsz}_ncnn_model"
            row = {
                "variant": variant["name"],
                "kind": variant.get("kind", ""),
                "yaml": str(yaml_path),
                "imgsz": imgsz,
                "output_dir": str(out_dir),
                "status": "pending",
                "error": "",
            }
            try:
                export_info = export_ncnn(yaml_path, out_dir, imgsz, args.force_export)
                bench = bench_variant(args, out_dir, imgsz)
                base = baseline_ms(Path(args.baseline_json), imgsz)
                row.update(
                    {
                        "status": export_info["status"],
                        "mean_ms": bench.get("mean_ms"),
                        "p50_ms": bench.get("p50_ms"),
                        "p95_ms": bench.get("p95_ms"),
                        "fps_mean": bench.get("fps_mean"),
                        "output_shape": bench.get("output_shape", []),
                        "baseline_ms": base,
                        "speedup_vs_baseline": base / fnum(bench.get("mean_ms")) if base > 0 and fnum(bench.get("mean_ms")) > 0 else 0.0,
                        "command": bench.get("command", ""),
                    }
                )
            except Exception as exc:
                row.update({"status": "failed", "error": repr(exc)})
            rows.append(row)
    return {
        "timestamp": time.strftime("%F %T"),
        "manifest": args.manifest,
        "imgsz_list": imgsz_values,
        "rows": rows,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "variant",
        "kind",
        "imgsz",
        "status",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "fps_mean",
        "baseline_ms",
        "speedup_vs_baseline",
        "output_shape",
        "yaml",
        "output_dir",
        "error",
        "command",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["output_shape"] = json.dumps(out.get("output_shape", []))
            writer.writerow(out)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_md(path: Path, report: Dict[str, Any], args: argparse.Namespace) -> None:
    rows = report["rows"]
    lines = [
        "# D3 Architecture Latency Probe",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        "- These are no-training/random-weight export latency probes.",
        "- They are valid for exportability and NCNN speed potential only; they are not accuracy evidence.",
        "- A candidate must show enough latency headroom before entering training/distillation.",
        "",
        "## Results",
        "",
        "| Variant | Kind | Img | Status | Mean ms | Baseline ms | Speedup | FPS | Output shape |",
        "|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['variant']}` | `{row['kind']}` | {row['imgsz']} | `{row['status']}` | "
            f"{fmt(row.get('mean_ms'))} | {fmt(row.get('baseline_ms'))} | {fmt(row.get('speedup_vs_baseline'), 4)}x | "
            f"{fmt(row.get('fps_mean'), 2)} | `{row.get('output_shape', [])}` |"
        )
    lines.extend(["", "## Gate Readout", ""])
    passed = [
        r
        for r in rows
        if r.get("status") in {"exported", "cached"}
        and ((int(r.get("imgsz", 0)) == 640 and fnum(r.get("speedup_vs_baseline")) >= 1.10)
             or (int(r.get("imgsz", 0)) == 576 and fnum(r.get("speedup_vs_baseline")) >= 1.08))
    ]
    if passed:
        lines.append("- Latency-potential candidates:")
        for row in passed:
            lines.append(f"  - `{row['variant']}` img{row['imgsz']}: {fmt(row.get('speedup_vs_baseline'), 4)}x.")
    else:
        lines.append("- No variant passed the no-training latency-potential gate yet.")
    failed = [r for r in rows if r.get("status") == "failed"]
    if failed:
        lines.extend(["", "## Failures", "", "| Variant | Img | Error |", "|---|---:|---|"])
        for row in failed:
            lines.append(f"| `{row['variant']}` | {row['imgsz']} | `{row['error']}` |")
    lines.extend(["", "## Artifacts", "", f"- JSON: `{args.json}`", f"- CSV: `{args.csv}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = run(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), report["rows"])
    write_md(Path(args.md), report, args)
    print(f"d3 arch latency json: {args.json}")
    print(f"d3 arch latency csv: {args.csv}")
    print(f"d3 arch latency md: {args.md}")


if __name__ == "__main__":
    main()

