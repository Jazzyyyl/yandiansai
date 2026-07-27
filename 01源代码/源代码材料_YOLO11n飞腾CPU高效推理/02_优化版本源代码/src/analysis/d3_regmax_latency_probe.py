from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Temporarily patch Ultralytics Detect.reg_max and probe NCNN latency")
    parser.add_argument("--regmax-list", default="8,4")
    parser.add_argument("--imgsz-list", default="640,576")
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--output-root", default="models/ncnn/d3_regmax")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--baseline-json", default="results/json/d3_baseline_freeze.json")
    parser.add_argument("--json", default="results/json/d3_regmax_latency_probe.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_regmax_latency_probe.csv")
    parser.add_argument("--md", default="docs/report/d3_regmax_latency_probe.md")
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


def ultralytics_root() -> Path:
    spec = importlib.util.find_spec("ultralytics")
    if not spec or not spec.submodule_search_locations:
        raise ModuleNotFoundError("ultralytics")
    return Path(list(spec.submodule_search_locations)[0]).resolve()


def source_yaml() -> Path:
    path = ultralytics_root() / "cfg/models/11/yolo11.yaml"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def head_py() -> Path:
    path = ultralytics_root() / "nn/modules/head.py"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def make_variant_yaml(regmax: int, arch_dir: Path) -> Path:
    text = source_yaml().read_text(encoding="utf-8")
    if "\nscale:" not in text:
        text = text.replace("nc: 80 # number of classes", "nc: 80 # number of classes\nscale: n # D3 explicit nano scale", 1)
    path = arch_dir / f"d3_yolo11n_regmax{regmax}.yaml"
    arch_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def patch_head(regmax: int) -> tuple[Path, str]:
    path = head_py()
    original = path.read_text(encoding="utf-8")
    needle = "self.reg_max = 16  # DFL channels"
    if needle not in original:
        raise RuntimeError(f"reg_max needle not found in {path}")
    patched = original.replace(needle, f"self.reg_max = {regmax}  # DFL channels  # D3 temporary regmax probe", 1)
    path.write_text(patched, encoding="utf-8")
    pycache = path.parent / "__pycache__"
    if pycache.exists():
        for item in pycache.glob("head*.pyc"):
            item.unlink(missing_ok=True)
    return path, original


def restore_head(path: Path, original: str) -> None:
    path.write_text(original, encoding="utf-8")
    pycache = path.parent / "__pycache__"
    if pycache.exists():
        for item in pycache.glob("head*.pyc"):
            item.unlink(missing_ok=True)


def export_one(yaml_path: Path, regmax: int, imgsz: int, out_dir: Path) -> Dict[str, Any]:
    default_dir = yaml_path.with_name(yaml_path.stem + "_ncnn_model")
    if default_dir.exists():
        shutil.rmtree(default_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    code = f"""
from pathlib import Path
from ultralytics import YOLO
model = YOLO({str(yaml_path)!r})
exported = Path(model.export(format='ncnn', imgsz={imgsz}, device='cpu'))
print(exported)
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, env=env)
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout[-1000:] + completed.stderr[-2000:])
    export_dir = default_dir
    if not export_dir.exists():
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        for line in reversed(lines):
            p = Path(line)
            if p.exists() and p.is_dir():
                export_dir = p
                break
    if not export_dir.exists():
        raise FileNotFoundError(f"export dir not found for regmax={regmax} imgsz={imgsz}")
    shutil.copytree(export_dir, out_dir)
    return {"stdout_tail": completed.stdout[-2000:], "export_dir": str(export_dir)}


def parse_runner_json(stdout: str) -> Dict[str, Any]:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end < start:
        raise ValueError(stdout[:500])
    return json.loads(stdout[start : end + 1])


def bench(args: argparse.Namespace, out_dir: Path, imgsz: int) -> Dict[str, Any]:
    cmd = [
        args.runner,
        "--param",
        str(out_dir / "model.ncnn.param"),
        "--bin",
        str(out_dir / "model.ncnn.bin"),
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


def baseline_ms(path: Path, imgsz: int) -> float:
    data = load_json(path)
    for row in data.get("rows", []):
        if imgsz == 640 and row.get("name") == "accuracy_profile":
            return fnum(row.get("native_tensor_ms"))
        if imgsz == 576 and row.get("name") == "speed_profile":
            return fnum(row.get("native_tensor_ms"))
    return 0.0


def run(args: argparse.Namespace) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    arch_dir = Path(args.arch_dir)
    out_root = Path(args.output_root)
    for regmax in parse_int_list(args.regmax_list):
        yaml_path = make_variant_yaml(regmax, arch_dir)
        for imgsz in parse_int_list(args.imgsz_list):
            out_dir = out_root / f"d3_yolo11n_regmax{regmax}_img{imgsz}_ncnn_model"
            row: Dict[str, Any] = {
                "variant": f"d3_yolo11n_regmax{regmax}",
                "regmax": regmax,
                "imgsz": imgsz,
                "yaml": str(yaml_path),
                "output_dir": str(out_dir),
                "status": "pending",
                "error": "",
            }
            head_path: Path | None = None
            original = ""
            try:
                head_path, original = patch_head(regmax)
                export_one(yaml_path, regmax, imgsz, out_dir)
            except Exception as exc:
                row.update({"status": "failed_export", "error": repr(exc)})
            finally:
                if head_path is not None:
                    restore_head(head_path, original)
            if row["status"] == "pending":
                try:
                    data = bench(args, out_dir, imgsz)
                    base = baseline_ms(Path(args.baseline_json), imgsz)
                    row.update(
                        {
                            "status": "exported",
                            "mean_ms": data.get("mean_ms"),
                            "p50_ms": data.get("p50_ms"),
                            "p95_ms": data.get("p95_ms"),
                            "fps_mean": data.get("fps_mean"),
                            "output_shape": data.get("output_shape", []),
                            "baseline_ms": base,
                            "speedup_vs_baseline": base / fnum(data.get("mean_ms")) if base > 0 and fnum(data.get("mean_ms")) > 0 else 0.0,
                            "command": data.get("command", ""),
                        }
                    )
                except Exception as exc:
                    row.update({"status": "failed_bench", "error": repr(exc)})
            rows.append(row)
    return {"timestamp": time.strftime("%F %T"), "rows": rows, "head_py": str(head_py())}


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "variant",
        "regmax",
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
    lines = [
        "# D3 RegMax / DFL-Light Latency Probe",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        "- Temporarily patches Ultralytics `Detect.reg_max` during export, then restores `head.py` immediately.",
        "- These are no-training/random-weight latency probes only.",
        "- Passing this gate means the branch is worth implementing cleanly and training; it is not an accuracy result.",
        "",
        "## Results",
        "",
        "| Variant | Img | Status | Mean ms | Baseline ms | Speedup | FPS | Output shape |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| `{row['variant']}` | {row['imgsz']} | `{row['status']}` | {fmt(row.get('mean_ms'))} | "
            f"{fmt(row.get('baseline_ms'))} | {fmt(row.get('speedup_vs_baseline'), 4)}x | {fmt(row.get('fps_mean'), 2)} | "
            f"`{row.get('output_shape', [])}` |"
        )
    passed = [r for r in report["rows"] if fnum(r.get("speedup_vs_baseline")) >= (1.10 if int(r.get("imgsz", 0)) == 640 else 1.08)]
    lines.extend(["", "## Gate Readout", ""])
    if passed:
        lines.append("- RegMax candidates with sufficient latency potential:")
        for row in passed:
            lines.append(f"  - `{row['variant']}` img{row['imgsz']}: {fmt(row.get('speedup_vs_baseline'), 4)}x.")
    else:
        lines.append("- No RegMax candidate passed the latency-potential gate.")
    lines.extend(["", "## Safety", "", f"- Patched file restored after every export: `{report['head_py']}`", "", "## Artifacts", "", f"- JSON: `{args.json}`", f"- CSV: `{args.csv}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = run(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), report["rows"])
    write_md(Path(args.md), report, args)
    print(f"d3 regmax latency json: {args.json}")
    print(f"d3 regmax latency csv: {args.csv}")
    print(f"d3 regmax latency md: {args.md}")


if __name__ == "__main__":
    main()

