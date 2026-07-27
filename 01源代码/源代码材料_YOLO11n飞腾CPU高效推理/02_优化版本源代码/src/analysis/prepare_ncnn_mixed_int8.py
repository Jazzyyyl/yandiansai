from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate protected mixed-INT8 NCNN model variants by filtering a calibration table.")
    parser.add_argument("--src-param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--src-bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--src-dir", default="models/ncnn/yolo11n_ultralytics_ncnn_model")
    parser.add_argument("--calibration-table", default="models/ncnn/yolo11n_int8_ncnn_kl_calib500/calibration.table")
    parser.add_argument("--ncnn2int8", default="/home/thtf/opt/ncnn_20240410/build-cpu/tools/quantize/ncnn2int8")
    parser.add_argument("--out-root", default="models/ncnn/mixed_int8")
    parser.add_argument(
        "--variants",
        default="conv9:conv_9;conv8_conv13:conv_8,conv_13;conv9_conv4:conv_9,conv_4;viable4:conv_9,conv_4,conv_8,conv_13",
        help="Semicolon-separated variants, e.g. name:conv_9,conv_4;other:conv_8",
    )
    parser.add_argument("--json", default="results/json/ncnn_mixed_int8_prepare.json")
    return parser.parse_args()


def parse_variants(raw: str) -> List[Tuple[str, List[str]]]:
    variants: List[Tuple[str, List[str]]] = []
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"invalid variant entry: {item}")
        name, layer_raw = item.split(":", 1)
        layers = [x.strip() for x in layer_raw.split(",") if x.strip()]
        if not name.strip() or not layers:
            raise ValueError(f"invalid variant entry: {item}")
        variants.append((name.strip(), layers))
    if not variants:
        raise ValueError("no variants configured")
    return variants


def read_table(path: Path) -> Dict[str, str]:
    rows: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        key = stripped.split()[0]
        rows[key] = stripped
    return rows


def count_quantized_convs(param_path: Path) -> int:
    count = 0
    for line in param_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("Convolution") and " 8=" in f" {line} ":
            count += 1
    return count


def copy_auxiliary_files(src_dir: Path, out_dir: Path) -> None:
    for name in ("metadata.yaml", "model_ncnn.py"):
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)


def write_filtered_table(rows: Dict[str, str], layers: Iterable[str], out_path: Path) -> List[str]:
    selected_lines: List[str] = []
    missing: List[str] = []
    for layer in layers:
        for key in (f"{layer}_param_0", layer):
            row = rows.get(key)
            if row is None:
                missing.append(key)
            else:
                selected_lines.append(row)
    if missing:
        raise KeyError(f"calibration table missing keys: {', '.join(missing)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(selected_lines) + "\n", encoding="utf-8")
    return selected_lines


def run_ncnn2int8(ncnn2int8: Path, src_param: Path, src_bin: Path, out_param: Path, out_bin: Path, table: Path) -> str:
    cmd = [str(ncnn2int8), str(src_param), str(src_bin), str(out_param), str(out_bin), str(table)]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "ncnn2int8 failed for "
            f"{out_param.parent}: rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout + proc.stderr


def main() -> None:
    args = parse_args()
    src_param = Path(args.src_param)
    src_bin = Path(args.src_bin)
    src_dir = Path(args.src_dir)
    table_path = Path(args.calibration_table)
    ncnn2int8 = Path(args.ncnn2int8)
    out_root = Path(args.out_root)

    for path in (src_param, src_bin, table_path, ncnn2int8):
        if not path.exists():
            raise FileNotFoundError(path)

    table_rows = read_table(table_path)
    variants = parse_variants(args.variants)
    rows: List[Dict[str, Any]] = []
    out_root.mkdir(parents=True, exist_ok=True)

    for name, layers in variants:
        out_dir = out_root / f"yolo11n_mixed_int8_{name}_ncnn_model"
        out_dir.mkdir(parents=True, exist_ok=True)
        filtered_table = out_dir / "calibration.filtered.table"
        selected_lines = write_filtered_table(table_rows, layers, filtered_table)
        out_param = out_dir / "model.ncnn.param"
        out_bin = out_dir / "model.ncnn.bin"
        log = run_ncnn2int8(ncnn2int8, src_param, src_bin, out_param, out_bin, filtered_table)
        copy_auxiliary_files(src_dir, out_dir)
        rows.append(
            {
                "variant": name,
                "layers": layers,
                "layer_count": len(layers),
                "selected_table_lines": len(selected_lines),
                "out_dir": str(out_dir),
                "out_param": str(out_param),
                "out_bin": str(out_bin),
                "filtered_table": str(filtered_table),
                "out_bin_bytes": out_bin.stat().st_size,
                "quantized_convolutions": count_quantized_convs(out_param),
                "ncnn2int8_log_tail": "\n".join(log.strip().splitlines()[-12:]),
            }
        )

    report = {
        "timestamp": time.strftime("%F %T"),
        "src_param": str(src_param),
        "src_bin": str(src_bin),
        "calibration_table": str(table_path),
        "ncnn2int8": str(ncnn2int8),
        "out_root": str(out_root),
        "variants": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"mixed int8 prepare json: {args.json}")
    for row in rows:
        print(f"{row['variant']}: {row['quantized_convolutions']} quantized convs -> {row['out_dir']}")


if __name__ == "__main__":
    main()

