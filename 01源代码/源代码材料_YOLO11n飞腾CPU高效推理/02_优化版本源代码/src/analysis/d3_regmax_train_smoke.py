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
    parser = argparse.ArgumentParser(description="Run D3 RegMax training/export smoke tests")
    parser.add_argument("--regmax-list", default="4,8")
    parser.add_argument("--imgsz-list", default="576")
    parser.add_argument("--data", default="coco8.yaml")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--project", default="outputs/d3_regmax_t0")
    parser.add_argument("--output-root", default="models/ncnn/d3_regmax_t0")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", default="results/json/d3_regmax_train_smoke.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_regmax_train_smoke.csv")
    parser.add_argument("--md", default="docs/report/d3_regmax_train_smoke.md")
    parser.add_argument("--keep-runs", action="store_true")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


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
        text = text.replace(
            "nc: 80 # number of classes",
            "nc: 80 # number of classes\nscale: n # D3 explicit nano scale",
            1,
        )
    arch_dir.mkdir(parents=True, exist_ok=True)
    path = arch_dir / f"d3_yolo11n_regmax{regmax}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def clear_head_pycache(path: Path) -> None:
    pycache = path.parent / "__pycache__"
    if pycache.exists():
        for item in pycache.glob("head*.pyc"):
            item.unlink(missing_ok=True)


def patch_head(regmax: int) -> tuple[Path, str]:
    path = head_py()
    original = path.read_text(encoding="utf-8")
    needle = "self.reg_max = 16  # DFL channels"
    if needle not in original:
        raise RuntimeError(f"reg_max needle not found or already patched in {path}")
    patched = original.replace(
        needle,
        f"self.reg_max = {regmax}  # DFL channels  # D3 temporary regmax train smoke",
        1,
    )
    path.write_text(patched, encoding="utf-8")
    clear_head_pycache(path)
    return path, original


def restore_head(path: Path, original: str) -> None:
    path.write_text(original, encoding="utf-8")
    clear_head_pycache(path)


def run_subprocess(code: str, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("YOLO_VERBOSE", "False")
    return subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )


def tail(text: str, limit: int = 3000) -> str:
    return text[-limit:] if len(text) > limit else text


def train_one(args: argparse.Namespace, yaml_path: Path, regmax: int, imgsz: int, run_dir: Path) -> Dict[str, Any]:
    if run_dir.exists() and not args.keep_runs:
        shutil.rmtree(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    code = f"""
from pathlib import Path
from ultralytics import YOLO
model = YOLO({str(yaml_path)!r})
results = model.train(
    data={args.data!r},
    imgsz={imgsz},
    epochs={args.epochs},
    batch={args.batch},
    workers={args.workers},
    device={args.device!r},
    project={str(run_dir.parent)!r},
    name={run_dir.name!r},
    exist_ok=True,
    pretrained=False,
    val=False,
    plots=False,
    save=True,
    seed={args.seed},
    deterministic=True,
    verbose=False,
    amp=False,
)
print(getattr(results, 'save_dir', {str(run_dir)!r}))
"""
    started = time.perf_counter()
    completed = run_subprocess(code)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        raise RuntimeError(tail(completed.stdout) + tail(completed.stderr))
    last_pt = run_dir / "weights" / "last.pt"
    best_pt = run_dir / "weights" / "best.pt"
    if not last_pt.exists():
        raise FileNotFoundError(last_pt)
    return {
        "train_elapsed_ms": elapsed_ms,
        "last_pt": str(last_pt),
        "best_pt": str(best_pt) if best_pt.exists() else "",
        "train_stdout_tail": tail(completed.stdout, 1200),
        "train_stderr_tail": tail(completed.stderr, 1200),
    }


def export_one(weight_path: Path, imgsz: int, out_dir: Path) -> Dict[str, Any]:
    default_dir = weight_path.with_name(weight_path.stem + "_ncnn_model")
    if default_dir.exists():
        shutil.rmtree(default_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    code = f"""
from pathlib import Path
from ultralytics import YOLO
model = YOLO({str(weight_path)!r})
exported = Path(model.export(format='ncnn', imgsz={imgsz}, device='cpu'))
print(exported)
"""
    started = time.perf_counter()
    completed = run_subprocess(code)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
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
        raise FileNotFoundError(f"export dir not found for {weight_path}")
    shutil.copytree(export_dir, out_dir)
    return {
        "export_elapsed_ms": elapsed_ms,
        "export_dir": str(export_dir),
        "ncnn_dir": str(out_dir),
        "export_stdout_tail": tail(completed.stdout, 1200),
        "export_stderr_tail": tail(completed.stderr, 1200),
    }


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
    completed = subprocess.run(cmd, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(tail(completed.stdout) + tail(completed.stderr))
    data = parse_runner_json(completed.stdout)
    data["command"] = " ".join(cmd)
    return data


def run(args: argparse.Namespace) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    arch_dir = Path(args.arch_dir)
    project = Path(args.project)
    output_root = Path(args.output_root)
    for regmax in parse_int_list(args.regmax_list):
        yaml_path = make_variant_yaml(regmax, arch_dir)
        for imgsz in parse_int_list(args.imgsz_list):
            name = f"d3_regmax{regmax}_img{imgsz}_e{args.epochs}"
            run_dir = project / name
            ncnn_dir = output_root / f"{name}_ncnn_model"
            row: Dict[str, Any] = {
                "variant": f"d3_yolo11n_regmax{regmax}",
                "regmax": regmax,
                "imgsz": imgsz,
                "epochs": args.epochs,
                "data": args.data,
                "yaml": str(yaml_path),
                "run_dir": str(run_dir),
                "ncnn_dir": str(ncnn_dir),
                "status": "pending",
                "error": "",
            }
            head_path: Path | None = None
            original = ""
            try:
                head_path, original = patch_head(regmax)
                train_info = train_one(args, yaml_path, regmax, imgsz, run_dir)
                row.update(train_info)
            except Exception as exc:
                row.update({"status": "failed_train", "error": repr(exc)})
            finally:
                if head_path is not None:
                    restore_head(head_path, original)

            if row["status"] == "pending":
                try:
                    head_path, original = patch_head(regmax)
                    export_info = export_one(Path(row["last_pt"]), imgsz, ncnn_dir)
                    row.update(export_info)
                except Exception as exc:
                    row.update({"status": "failed_export", "error": repr(exc)})
                finally:
                    if head_path is not None:
                        restore_head(head_path, original)

            if row["status"] == "pending":
                try:
                    bench_info = bench(args, ncnn_dir, imgsz)
                    row.update(
                        {
                            "status": "passed",
                            "mean_ms": bench_info.get("mean_ms"),
                            "p50_ms": bench_info.get("p50_ms"),
                            "p95_ms": bench_info.get("p95_ms"),
                            "fps_mean": bench_info.get("fps_mean"),
                            "output_shape": bench_info.get("output_shape", []),
                            "bench_command": bench_info.get("command", ""),
                        }
                    )
                except Exception as exc:
                    row.update({"status": "failed_bench", "error": repr(exc)})
            rows.append(row)
    return {
        "timestamp": time.strftime("%F %T"),
        "scope": "T0 smoke: train from YAML, export NCNN, run native latency check",
        "head_py": str(head_py()),
        "rows": rows,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "variant",
        "regmax",
        "imgsz",
        "epochs",
        "data",
        "status",
        "train_elapsed_ms",
        "export_elapsed_ms",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "fps_mean",
        "output_shape",
        "yaml",
        "last_pt",
        "best_pt",
        "run_dir",
        "ncnn_dir",
        "error",
        "bench_command",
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
        "# D3 RegMax Training Smoke",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        "- T0 smoke only: train from YAML, save a checkpoint, export NCNN, and run native latency check.",
        "- Dataset is intentionally tiny; accuracy is not used as evidence here.",
        "- `Detect.reg_max` is patched only inside guarded train/export windows and restored afterwards.",
        "",
        "## Results",
        "",
        "| Variant | Img | Epochs | Status | Train s | Export s | NCNN ms | FPS | Artifact |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| `{row['variant']}` | {row['imgsz']} | {row['epochs']} | `{row['status']}` | "
            f"{fmt(float(row.get('train_elapsed_ms') or 0.0) / 1000.0, 1)} | "
            f"{fmt(float(row.get('export_elapsed_ms') or 0.0) / 1000.0, 1)} | "
            f"{fmt(row.get('mean_ms'))} | {fmt(row.get('fps_mean'), 2)} | `{row.get('last_pt', '')}` |"
        )
    passed = [row for row in report["rows"] if row.get("status") == "passed"]
    lines.extend(["", "## Readout", ""])
    if passed:
        lines.append("- T0 chain passed for:")
        for row in passed:
            lines.append(f"  - `{row['variant']}` img{row['imgsz']}: train/export/NCNN bench complete.")
    else:
        lines.append("- No candidate completed the full T0 chain.")
    lines.extend(
        [
            "",
            "## Next Gate",
            "",
            "- Successful T0 candidates should move to GPU-side T1 training with COCO train subset and distillation.",
            "- Phytium CPU remains the inference validation target after each trained checkpoint is exported.",
            "",
            "## Safety",
            "",
            f"- Patched file restored after every guarded window: `{report['head_py']}`",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{args.json}`",
            f"- CSV: `{args.csv}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = run(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), report["rows"])
    write_md(Path(args.md), report, args)
    print(f"d3 regmax training smoke json: {args.json}")
    print(f"d3 regmax training smoke csv: {args.csv}")
    print(f"d3 regmax training smoke md: {args.md}")


if __name__ == "__main__":
    main()

