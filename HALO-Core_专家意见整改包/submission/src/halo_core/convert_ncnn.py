from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Convert packed HALO TorchScript to NCNN and enforce FP32 numerics")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--torchscript", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--export-report", required=True)
    parser.add_argument("--pnnx", required=True)
    parser.add_argument("--dump-runner", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--affinity", default="0-7")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--fill", type=float, default=0.01)
    parser.add_argument("--expected-elements", type=int, default=1113600)
    parser.add_argument("--max-abs-error", type=float, default=1e-3)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def cpu_indices(specification: str):
    result = []
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            first, last = (int(value) for value in item.split("-", 1))
            result.extend(range(first, last + 1))
        else:
            result.append(int(item))
    return sorted(set(result))


def governors(cpus):
    result = {}
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
        result[str(cpu)] = path.read_text(encoding="utf-8").strip()
    return result


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def param_audit(path: Path):
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    layer_lines = lines[2:] if len(lines) >= 2 and lines[0] == "7767517" else lines
    layer_types = [line.split()[0] for line in layer_lines if line.split()]
    suspect = sorted(
        {
            layer
            for layer in layer_types
            if layer.startswith("pnnx.") or layer.startswith("prim::") or layer.startswith("aten::")
        }
    )
    return {
        "magic": lines[0] if lines else "",
        "declared_counts": lines[1] if len(lines) > 1 else "",
        "layer_count_parsed": len(layer_types),
        "unique_layer_types": sorted(set(layer_types)),
        "unsupported_custom_layers": suspect,
        "passed": not suspect,
    }


def run(command, cwd, timeout):
    started = time.perf_counter()
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr, time.perf_counter() - started
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout.decode(errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
        stderr = error.stderr.decode(errors="replace") if isinstance(error.stderr, bytes) else (error.stderr or "")
        return 124, stdout, stderr + f"\nTIMEOUT after {timeout} seconds\n", time.perf_counter() - started


def main():
    args = parse_args()
    source_paths = {
        "torchscript": Path(args.torchscript).resolve(),
        "reference": Path(args.reference).resolve(),
        "export_report": Path(args.export_report).resolve(),
        "pnnx": Path(args.pnnx).resolve(),
        "dump_runner": Path(args.dump_runner).resolve(),
    }
    for path in source_paths.values():
        if not path.exists():
            raise FileNotFoundError(path)
    for key in ("pnnx", "dump_runner"):
        if not os.access(source_paths[key], os.X_OK):
            raise PermissionError(f"not executable: {source_paths[key]}")
    taskset = shutil.which("taskset")
    if not taskset:
        raise FileNotFoundError("taskset")
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    if output_dir.exists():
        raise FileExistsError(f"immutable output directory already exists: {output_dir}")
    if report_path.exists():
        raise FileExistsError(f"immutable report already exists: {report_path}")
    output_dir.mkdir(parents=True)

    cpu_list = cpu_indices(args.affinity)
    governor_values = governors(cpu_list)
    preflight = {
        "schema_version": 1,
        "timestamp": time.strftime("%FT%T%z"),
        "experiment_id": args.experiment_id,
        "scope": args.scope,
        "status": "REGISTERED",
        "environment": {
            "hostname": platform.node(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "governors": governor_values,
        },
        "protocol": {
            "input_shape": [1, 3, 640, 640],
            "input_dtype": "float32",
            "fill": args.fill,
            "expected_elements": args.expected_elements,
            "precision": "fp32",
            "packing": bool(args.packing),
            "threads": args.threads,
            "affinity": args.affinity,
            "max_abs_error": args.max_abs_error,
        },
        "source_artifacts": {name: artifact(path) for name, path in source_paths.items()},
    }
    write_json(output_dir / f"{args.experiment_id}_protocol.json", preflight)
    if set(governor_values.values()) != {"performance"}:
        preflight.update({"status": "FAIL", "reason": "CPU governor gate failed"})
        write_json(report_path, preflight)
        raise SystemExit(2)

    local_torchscript = output_dir / "halo_packed_raw.torchscript"
    shutil.copy2(source_paths["torchscript"], local_torchscript)
    pnnx_command = [
        str(source_paths["pnnx"]),
        local_torchscript.name,
        "inputshape=[1,3,640,640]",
        "fp16=0",
        "optlevel=2",
        "device=cpu",
    ]
    pnnx_exit, pnnx_stdout, pnnx_stderr, pnnx_elapsed = run(
        pnnx_command, output_dir, args.timeout_seconds
    )
    (output_dir / "pnnx.stdout.log").write_text(pnnx_stdout, encoding="utf-8")
    (output_dir / "pnnx.stderr.log").write_text(pnnx_stderr, encoding="utf-8")
    (output_dir / "pnnx.exit").write_text(f"{pnnx_exit}\n", encoding="utf-8")
    param = output_dir / "halo_packed_raw.ncnn.param"
    weights = output_dir / "halo_packed_raw.ncnn.bin"
    if pnnx_exit != 0 or not param.exists() or not weights.exists():
        failure = {
            **preflight,
            "status": "FAIL",
            "reason": "PNNX conversion failed",
            "pnnx": {"exit_code": pnnx_exit, "elapsed_seconds": pnnx_elapsed, "command": pnnx_command},
        }
        write_json(report_path, failure)
        raise SystemExit(pnnx_exit or 1)

    graph_audit = param_audit(param)
    ncnn_output = output_dir / "packed_constant_ncnn_fp32.bin"
    ncnn_metadata = output_dir / "packed_constant_ncnn_fp32.json"
    dump_command = [
        taskset,
        "-c",
        args.affinity,
        str(source_paths["dump_runner"]),
        "--param",
        str(param),
        "--bin",
        str(weights),
        "--out-bin",
        str(ncnn_output),
        "--out-json",
        str(ncnn_metadata),
        "--output",
        "out0",
        "--input-size",
        "640",
        "--threads",
        str(args.threads),
        "--packing",
        str(args.packing),
        "--precision",
        "fp32",
        "--fill",
        str(args.fill),
    ]
    dump_exit, dump_stdout, dump_stderr, dump_elapsed = run(dump_command, output_dir, args.timeout_seconds)
    (output_dir / "dump.stdout.log").write_text(dump_stdout, encoding="utf-8")
    (output_dir / "dump.stderr.log").write_text(dump_stderr, encoding="utf-8")
    (output_dir / "dump.exit").write_text(f"{dump_exit}\n", encoding="utf-8")

    import numpy as np

    metadata = json.loads(ncnn_metadata.read_text(encoding="utf-8")) if ncnn_metadata.exists() else {}
    reference = np.fromfile(source_paths["reference"], dtype=np.float32)
    candidate = np.fromfile(ncnn_output, dtype=np.float32) if ncnn_output.exists() else np.array([], dtype=np.float32)
    count_passed = reference.size == args.expected_elements and candidate.size == args.expected_elements
    finite_passed = bool(np.isfinite(reference).all() and np.isfinite(candidate).all())
    if count_passed:
        absolute = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
        max_error = float(absolute.max(initial=0.0))
        mean_error = float(absolute.mean())
        p9999_error = float(np.percentile(absolute, 99.99))
        denominator = float(np.linalg.norm(reference.astype(np.float64)) * np.linalg.norm(candidate.astype(np.float64)))
        cosine = float(np.dot(reference.astype(np.float64), candidate.astype(np.float64)) / denominator) if denominator else 1.0
    else:
        max_error = None
        mean_error = None
        p9999_error = None
        cosine = None
    options = metadata.get("ncnn_options", {})
    strict_fp32 = metadata.get("precision") == "fp32" and all(
        options.get(key) is False
        for key in ("use_fp16_packed", "use_fp16_storage", "use_fp16_arithmetic", "use_bf16_storage")
    )
    passed = (
        pnnx_exit == 0
        and dump_exit == 0
        and graph_audit["passed"]
        and count_passed
        and finite_passed
        and strict_fp32
        and max_error is not None
        and max_error <= args.max_abs_error
    )
    report = {
        **preflight,
        "timestamp_completed": time.strftime("%FT%T%z"),
        "status": "PASS" if passed else "FAIL",
        "pnnx": {
            "exit_code": pnnx_exit,
            "elapsed_seconds": pnnx_elapsed,
            "command": pnnx_command,
            "graph_audit": graph_audit,
        },
        "ncnn_dump": {
            "exit_code": dump_exit,
            "elapsed_seconds": dump_elapsed,
            "command": dump_command,
            "metadata": metadata,
            "strict_fp32": strict_fp32,
        },
        "numerics": {
            "expected_elements": args.expected_elements,
            "reference_elements": int(reference.size),
            "candidate_elements": int(candidate.size),
            "count_passed": count_passed,
            "finite_passed": finite_passed,
            "max_abs_error": max_error,
            "mean_abs_error": mean_error,
            "p99_99_abs_error": p9999_error,
            "cosine_similarity": cosine,
            "threshold": args.max_abs_error,
            "passed": count_passed and finite_passed and max_error is not None and max_error <= args.max_abs_error,
        },
        "artifacts": {
            "torchscript_local": artifact(local_torchscript),
            "ncnn_param": artifact(param),
            "ncnn_bin": artifact(weights),
            "ncnn_constant_output": artifact(ncnn_output) if ncnn_output.exists() else None,
            "ncnn_constant_metadata": artifact(ncnn_metadata) if ncnn_metadata.exists() else None,
        },
    }
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
