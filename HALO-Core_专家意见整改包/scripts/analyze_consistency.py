#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ncnn(path: Path) -> np.ndarray:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size != int(meta["count"]):
        raise ValueError(f"{path}: expected {meta['count']} floats, found {raw.size}")
    w, h, c, dims = [int(v) for v in meta["shape"]]
    elempack = int(meta.get("elempack", 1))
    if elempack != 1:
        raise ValueError(f"{path}: unsupported final-output elempack={elempack}")
    if dims == 1:
        return raw.reshape(1, w)
    if dims == 2:
        return raw.reshape(1, h, w)
    if dims == 3:
        return raw.reshape(1, c, h, w)
    raise ValueError(f"{path}: unsupported dims={dims}")


def finite_stats(array: np.ndarray) -> dict:
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "nan_count": int(np.isnan(array).sum()),
        "inf_count": int(np.isinf(array).sum()),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array, dtype=np.float64)),
    }


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict:
    if reference.shape != candidate.shape:
        return {"shape_match": False, "reference_shape": list(reference.shape), "candidate_shape": list(candidate.shape)}
    ref = reference.astype(np.float64, copy=False).ravel()
    cur = candidate.astype(np.float64, copy=False).ravel()
    delta = cur - ref
    abs_delta = np.abs(delta)
    ref_norm = float(np.linalg.norm(ref))
    cur_norm = float(np.linalg.norm(cur))
    cosine = float(np.dot(ref, cur) / (ref_norm * cur_norm)) if ref_norm and cur_norm else 1.0
    exact = bool(np.array_equal(reference, candidate))
    return {
        "shape_match": True,
        "element_count": int(ref.size),
        "byte_exact": exact,
        "max_abs": float(abs_delta.max()) if abs_delta.size else 0.0,
        "mean_abs": float(abs_delta.mean()),
        "rmse": float(math.sqrt(np.mean(delta * delta))),
        "cosine_similarity": cosine,
        "allclose_atol1e-4_rtol1e-4": bool(np.allclose(reference, candidate, atol=1e-4, rtol=1e-4)),
        "allclose_atol1e-3_rtol1e-3": bool(np.allclose(reference, candidate, atol=1e-3, rtol=1e-3)),
        "allclose_atol1e-2_rtol1e-2": bool(np.allclose(reference, candidate, atol=1e-2, rtol=1e-2)),
        "mismatch_count_abs_gt_1e-3": int(np.count_nonzero(abs_delta > 1e-3)),
        "mismatch_fraction_abs_gt_1e-3": float(np.mean(abs_delta > 1e-3)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--consistency", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    pytorch_files = sorted((args.formal / "strict").glob("attempt*/pytorch.first.npy"))
    ort_files = sorted((args.formal / "strict").glob("attempt*/ort.first.npy"))
    if len(pytorch_files) != 5 or len(ort_files) != 5:
        raise RuntimeError("expected five valid PyTorch and ORT first-output files")
    pytorch_hashes = [sha256(path) for path in pytorch_files]
    ort_hashes = [sha256(path) for path in ort_files]
    pytorch = np.load(pytorch_files[0], allow_pickle=False).astype(np.float32, copy=False)
    ort = np.load(ort_files[0], allow_pickle=False).astype(np.float32, copy=False)

    ncnn = {
        name: load_ncnn(args.consistency / f"{name}.bin")
        for name in (
            "ncnn_stock_original_fp32",
            "ncnn_halo_runtime_original_fp32",
            "portable_stock_p0",
            "portable_stock_p1",
            "portable_flags00",
            "fused_stock_unsupported",
            "fused_flags00",
            "fused_flags10",
            "fused_flags11",
        )
    }

    artifacts = {
        "pytorch_first_output": finite_stats(pytorch),
        "ort_first_output": finite_stats(ort),
        **{name: finite_stats(value) for name, value in ncnn.items()},
    }
    comparisons = {
        "pytorch_vs_ort_original_graph_fp32": compare(pytorch, ort),
        "pytorch_vs_stock_ncnn_original_graph_fp32": compare(pytorch, ncnn["ncnn_stock_original_fp32"]),
        "ort_vs_stock_ncnn_original_graph_fp32": compare(ort, ncnn["ncnn_stock_original_fp32"]),
        "stock_vs_halo_runtime_original_graph_fp32": compare(
            ncnn["ncnn_stock_original_fp32"], ncnn["ncnn_halo_runtime_original_fp32"]
        ),
        "portable_stock_p0_vs_p1": compare(ncnn["portable_stock_p0"], ncnn["portable_stock_p1"]),
        "portable_stock_vs_cumulative_runtime_flags_off": compare(
            ncnn["portable_stock_p1"], ncnn["portable_flags00"]
        ),
        "portable_vs_fused_graph_on_same_runtime": compare(ncnn["portable_flags00"], ncnn["fused_flags00"]),
        "fused_graph_flags_off_vs_hc39": compare(ncnn["fused_flags00"], ncnn["fused_flags10"]),
        "fused_graph_hc39_vs_hc39_hc44": compare(ncnn["fused_flags10"], ncnn["fused_flags11"]),
        "unsupported_fused_graph_on_stock_vs_final": compare(
            ncnn["fused_stock_unsupported"], ncnn["fused_flags11"]
        ),
    }
    deterministic = {
        "pytorch_across_5_restarts": len(set(pytorch_hashes)) == 1,
        "ort_across_5_restarts": len(set(ort_hashes)) == 1,
        "pytorch_sha256_each_restart": pytorch_hashes,
        "ort_sha256_each_restart": ort_hashes,
    }
    exact_pairs = [
        "stock_vs_halo_runtime_original_graph_fp32",
        "portable_stock_vs_cumulative_runtime_flags_off",
        "portable_vs_fused_graph_on_same_runtime",
        "fused_graph_flags_off_vs_hc39",
        "fused_graph_hc39_vs_hc39_hc44",
    ]
    runtime_exact = all(comparisons[name].get("byte_exact", False) for name in exact_pairs)
    fixed100_names = ["portable_stock_p1", "portable_flags00", "fused_flags00", "fused_flags10", "fused_flags11"]
    fixed100_hashes = {
        name: (args.consistency / f"{name}.fixed100.sha256").read_text(encoding="utf-8").strip()
        for name in fixed100_names
    }
    fixed100_exact = len(set(fixed100_hashes.values())) == 1
    packing_comparison = comparisons["portable_stock_p0_vs_p1"]
    packing_numeric_gate = (
        packing_comparison.get("shape_match", False)
        and packing_comparison.get("cosine_similarity", 0.0) >= 0.9999
        and packing_comparison.get("mean_abs", float("inf")) <= 0.01
    )
    framework_numeric_gate = all(
        comparisons[name].get("allclose_atol1e-4_rtol1e-4", False)
        for name in (
            "pytorch_vs_ort_original_graph_fp32",
            "pytorch_vs_stock_ncnn_original_graph_fp32",
            "ort_vs_stock_ncnn_original_graph_fp32",
        )
    )
    no_nonfinite = all(value["nan_count"] == 0 and value["inf_count"] == 0 for value in artifacts.values())
    frameworks_deterministic = (
        deterministic["pytorch_across_5_restarts"] and deterministic["ort_across_5_restarts"]
    )
    status = "PASS" if all((runtime_exact, fixed100_exact, packing_numeric_gate, framework_numeric_gate,
                            no_nonfinite, frameworks_deterministic)) else "FAIL"
    report = {
        "experiment_id": "HC-REVIEW-R1-CONSISTENCY",
        "status": status,
        "input_sample_index": 0,
        "artifacts": artifacts,
        "determinism": deterministic,
        "fixed100_output_stream_sha256": fixed100_hashes,
        "comparisons": comparisons,
        "gates": {
            "no_nan_or_inf": no_nonfinite,
            "all_same_graph_runtime_pairs_byte_exact": runtime_exact,
            "all_5_portable_fused_runtime_routes_fixed100_byte_exact": fixed100_exact,
            "packing_p0_vs_p1_numeric_gate": packing_numeric_gate,
            "cross_framework_original_graph_allclose_1e-4": framework_numeric_gate,
            "framework_restarts_deterministic": frameworks_deterministic,
        },
        "interpretation": {
            "raw_cross_framework": "Conversion/backend differences are reported numerically; exact equality is not required across frameworks.",
            "same_graph_runtime": "Byte-exact equality is required for portable stock/patched, portable/fused and HC39/HC44 A/B pairs.",
            "unsupported_stock_arm": "The fused graph uses HALO activation_type=7 and is invalid on unmodified stock NCNN; retained only as negative evidence.",
        },
    }
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# HC-REVIEW-R1 数值一致性报告",
        "",
        f"结论：**{status}**。输入为 fixed100 的第 0 个真实预处理张量。",
        "",
        "| 对比 | 字节完全一致 | max abs | mean abs | cosine |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, value in comparisons.items():
        if not value.get("shape_match", False):
            lines.append(f"| {name} | shape mismatch | - | - | - |")
        else:
            lines.append(
                f"| {name} | {str(value['byte_exact']).lower()} | {value['max_abs']:.9g} | "
                f"{value['mean_abs']:.9g} | {value['cosine_similarity']:.10f} |"
            )
    lines += [
        "",
        "- PyTorch 与 ONNX Runtime 的 5 次独立进程输出分别必须确定性复现。",
        "- 跨框架转换只报告误差，不要求逐字节相等。",
        "- 可移植父图/融合终图/HC39/HC44 的五条有效路线在 fixed100 上必须整流逐字节一致。",
        "- fused_stock_unsupported 是负面对照，不进入任何速度收益计算。",
    ]
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
