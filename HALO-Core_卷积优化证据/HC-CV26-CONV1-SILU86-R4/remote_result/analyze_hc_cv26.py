#!/usr/bin/env python3
"""Analyze HC-CV26 correctness, profile, disassembly, and fixed-100 gates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path


EXPERIMENT_ID = "HC-CV26-CONV1-SILU86-R4"
VARIANTS = ("P", "C0", "F1")
FILL_TAGS = ("m1", "m025", "mzero", "pzero", "probe", "p025", "p1")
PROFILE_LINE = re.compile(r"^\S+\s+(\S+)\s+([0-9]+(?:\.[0-9]+)?)ms\b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_token(path: Path) -> str:
    return path.read_text(encoding="utf-8").split()[0]


def aggregate(values: list[float]) -> dict[str, float | int]:
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values)
    return {
        "count": len(values),
        "mean_ms": mean,
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "stdev_ms": stdev,
        "cv_percent": stdev / mean * 100.0,
    }


def trimmed_mean_9(values: list[float]) -> float:
    if len(values) != 9:
        raise ValueError(f"expected 9 paired values, got {len(values)}")
    return statistics.fmean(sorted(values)[1:-1])


def correctness_report(out_dir: Path) -> dict[str, object]:
    root = out_dir / "correctness"
    synthetic: dict[str, object] = {}
    all_synthetic = True
    for tag in FILL_TAGS:
        out0 = {v: sha256(root / "synthetic" / f"{tag}_out0_{v.lower()}.bin") for v in VARIANTS}
        blob2 = {
            v: sha256(root / "synthetic" / f"{tag}_2_{v.lower()}.bin")
            for v in ("C0", "F1")
        }
        checks = {
            "p_equals_c0_out0": out0["P"] == out0["C0"],
            "c0_equals_f1_out0": out0["C0"] == out0["F1"],
            "c0_equals_f1_blob2": blob2["C0"] == blob2["F1"],
        }
        all_synthetic = all_synthetic and all(checks.values())
        synthetic[tag] = {"out0_sha256": out0, "blob2_sha256": blob2, "checks": checks}

    fixed_out0 = {
        v: hash_token(root / f"fixed100_out0_{v.lower()}.sha256") for v in VARIANTS
    }
    fixed_blob2 = {
        v: hash_token(root / f"fixed100_2_{v.lower()}.sha256") for v in ("C0", "F1")
    }
    fixed_checks = {
        "p_equals_c0_out0": fixed_out0["P"] == fixed_out0["C0"],
        "c0_equals_f1_out0": fixed_out0["C0"] == fixed_out0["F1"],
        "c0_equals_f1_blob2": fixed_blob2["C0"] == fixed_blob2["F1"],
    }
    profile_checks = {}
    for variant in ("c0", "f1"):
        release = root / "synthetic" / f"probe_out0_{variant}.bin"
        profiled = root / "profile" / f"probe_out0_{variant}.bin"
        profile_checks[f"release_equals_profile_{variant}"] = sha256(release) == sha256(profiled)

    passed = all_synthetic and all(fixed_checks.values()) and all(profile_checks.values())
    return {
        "passed": passed,
        "synthetic": synthetic,
        "fixed100": {
            "out0_sha256": fixed_out0,
            "blob2_sha256": fixed_blob2,
            "checks": fixed_checks,
        },
        "release_profile_checks": profile_checks,
    }


def parse_profile(path: Path) -> dict[str, list[float]]:
    layers: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = PROFILE_LINE.match(line)
        if match:
            layers.setdefault(match.group(1), []).append(float(match.group(2)))
    return layers


def disassembly_report(out_dir: Path) -> dict[str, object]:
    dis_path = out_dir / "disassembly" / "convolution_arm_asimdhp.disassembly.txt"
    nm_path = out_dir / "disassembly" / "convolution_arm_asimdhp.nm.txt"
    lines = dis_path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = None
    for index, line in enumerate(lines):
        if "conv3x3s2_pack1to8_fp16sa_neon<true>" in line and line.rstrip().endswith(">:"):
            start = index
            break
    if start is None:
        raise ValueError("true specialization missing from disassembly")
    body = []
    symbol_header = re.compile(r"^[0-9a-f]+ <.*>:$")
    for line in lines[start + 1 :]:
        if symbol_header.match(line):
            break
        body.append(line)
    text = "\n".join(body)
    size = None
    for line in nm_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "conv3x3s2_pack1to8_fp16sa_neon<true>" in line:
            fields = line.split(maxsplit=3)
            if len(fields) >= 2:
                size = int(fields[1], 16)
            break
    report = {
        "true_specialization_symbol_found": True,
        "symbol_size_bytes": size,
        "lane_fmla_instruction_count": len(re.findall(r"\bfmla\b[^\n]*\.h\[", text)),
        "dup_instruction_count": len(re.findall(r"\bdup\b", text)),
        "fdiv_instruction_count": len(re.findall(r"\bfdiv\b", text)),
        "vector_stack_load_store_count": len(
            re.findall(r"\b(?:ldr|str|ldur|stur)\s+q\d+,\s*\[sp", text)
        ),
    }
    report["no_vector_stack_load_store"] = report["vector_stack_load_store_count"] == 0
    report["audit_passed"] = (
        report["lane_fmla_instruction_count"] >= 36
        and report["dup_instruction_count"] == 0
        and report["fdiv_instruction_count"] >= 4
    )
    return report


def profile_report(out_dir: Path) -> dict[str, object]:
    c0_layers = parse_profile(out_dir / "profile" / "c0.layer.log")
    f1_layers = parse_profile(out_dir / "profile" / "f1.layer.log")
    c0_conv = c0_layers.get("conv_1", [])
    c0_silu = c0_layers.get("silu_86", [])
    f1_conv = f1_layers.get("conv_1", [])
    f1_silu = f1_layers.get("silu_86", [])
    if len(c0_conv) != 300 or len(c0_silu) != 300 or len(f1_conv) != 300 or f1_silu:
        raise ValueError(
            "invalid profile counts "
            f"c0_conv={len(c0_conv)} c0_silu={len(c0_silu)} "
            f"f1_conv={len(f1_conv)} f1_silu={len(f1_silu)}"
        )
    c0_block = statistics.fmean(c0_conv) + statistics.fmean(c0_silu)
    f1_block = statistics.fmean(f1_conv)
    c0_net = json.loads((out_dir / "profile" / "c0.json").read_text(encoding="utf-8"))
    f1_net = json.loads((out_dir / "profile" / "f1.json").read_text(encoding="utf-8"))
    c0_trace = (out_dir / "trace" / "c0.stderr.log").read_text(
        encoding="utf-8", errors="replace"
    ).count("HC_CV26_FUSED_HIT")
    f1_trace = (out_dir / "trace" / "f1.stderr.log").read_text(
        encoding="utf-8", errors="replace"
    ).count("HC_CV26_FUSED_HIT")
    checks = {
        "c0_conv1_calls_300": len(c0_conv) == 300,
        "c0_silu86_calls_300": len(c0_silu) == 300,
        "f1_conv1_calls_300": len(f1_conv) == 300,
        "f1_silu86_absent": not f1_silu,
        "c0_new_branch_hits_zero": c0_trace == 0,
        "f1_new_branch_hits_one_in_single_trace": f1_trace == 1,
        "f1_block_regression_le_0_10_ms": f1_block - c0_block <= 0.10,
    }
    return {
        "c0": {
            "conv_1_mean_ms": statistics.fmean(c0_conv),
            "silu_86_mean_ms": statistics.fmean(c0_silu),
            "block_mean_ms": c0_block,
            "network_mean_ms": float(c0_net["mean_ms"]),
        },
        "f1": {
            "conv_1_fused_mean_ms": f1_block,
            "silu_86_calls": 0,
            "block_mean_ms": f1_block,
            "network_mean_ms": float(f1_net["mean_ms"]),
        },
        "f1_minus_c0_block_ms": f1_block - c0_block,
        "c0_minus_f1_network_ms": float(c0_net["mean_ms"]) - float(f1_net["mean_ms"]),
        "trace_hits": {"C0": c0_trace, "F1": f1_trace},
        "checks": checks,
        "passed": all(checks.values()),
    }


def write_profile(out_dir: Path) -> dict[str, object]:
    correctness = correctness_report(out_dir)
    profile = profile_report(out_dir)
    disassembly = disassembly_report(out_dir)
    passed = correctness["passed"] and profile["passed"] and disassembly["audit_passed"]
    decision = "PASS_PROFILE" if passed else (
        "DROP_CORRECTNESS" if not correctness["passed"] else "DROP_PROFILE_REGRESSION"
    )
    report = {
        "schema_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "stage": "PROFILE_GATE",
        "decision": decision,
        "correctness": correctness,
        "profile": profile,
        "disassembly": disassembly,
    }
    (out_dir / "HC-CV26-PROFILE-R1.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(decision)
    return report


def final_report(out_dir: Path) -> dict[str, object]:
    profile_gate = json.loads((out_dir / "HC-CV26-PROFILE-R1.json").read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    orders: list[list[str]] = []
    for restart in range(1, 10):
        round_rows = []
        for sequence in range(1, 4):
            matches = list((out_dir / "raw" / "fixed100").glob(f"rep{restart}_{sequence}_*.json"))
            if len(matches) != 1:
                raise ValueError(f"expected one result for rep={restart} sequence={sequence}")
            path = matches[0]
            variant = path.stem.split("_")[-1].upper()
            raw = json.loads(path.read_text(encoding="utf-8"))
            row = {
                "restart": restart,
                "sequence": sequence,
                "variant": variant,
                "mean_ms": float(raw["mean_ms"]),
                "p50_ms": float(raw["p50_ms"]),
                "p95_ms": float(raw["p95_ms"]),
                "min_ms": float(raw["min_ms"]),
                "max_ms": float(raw["max_ms"]),
                "raw_sha256": sha256(path),
            }
            rows.append(row)
            round_rows.append(variant)
        orders.append(round_rows)

    expected_orders = [
        ["P", "C0", "F1"], ["C0", "F1", "P"], ["F1", "P", "C0"],
        ["P", "C0", "F1"], ["C0", "F1", "P"], ["F1", "P", "C0"],
        ["P", "C0", "F1"], ["C0", "F1", "P"], ["F1", "P", "C0"],
    ]
    if orders != expected_orders:
        raise ValueError(f"Latin orders changed: {orders}")

    summaries = {
        variant: aggregate([float(row["mean_ms"]) for row in rows if row["variant"] == variant])
        for variant in VARIANTS
    }
    pairs = []
    for restart in range(1, 10):
        by_variant = {
            str(row["variant"]): row for row in rows if int(row["restart"]) == restart
        }
        p, c0, f1 = (by_variant[name] for name in VARIANTS)
        pairs.append(
            {
                "restart": restart,
                "p_mean_ms": p["mean_ms"],
                "c0_mean_ms": c0["mean_ms"],
                "f1_mean_ms": f1["mean_ms"],
                "c0_minus_f1_mean_save_ms": float(c0["mean_ms"]) - float(f1["mean_ms"]),
                "p_minus_f1_mean_save_ms": float(p["mean_ms"]) - float(f1["mean_ms"]),
                "c0_minus_p_mean_regression_ms": float(c0["mean_ms"]) - float(p["mean_ms"]),
                "c0_minus_f1_p50_save_ms": float(c0["p50_ms"]) - float(f1["p50_ms"]),
                "c0_minus_f1_p95_save_ms": float(c0["p95_ms"]) - float(f1["p95_ms"]),
                "f1_win": float(c0["mean_ms"]) > float(f1["mean_ms"]),
            }
        )
    c0_f1 = [float(pair["c0_minus_f1_mean_save_ms"]) for pair in pairs]
    p_f1 = [float(pair["p_minus_f1_mean_save_ms"]) for pair in pairs]
    c0_p = [float(pair["c0_minus_p_mean_regression_ms"]) for pair in pairs]
    p50_save = [float(pair["c0_minus_f1_p50_save_ms"]) for pair in pairs]
    p95_save = [float(pair["c0_minus_f1_p95_save_ms"]) for pair in pairs]
    paired_summary = {
        "c0_minus_f1_mean_save_ms": {
            "values": c0_f1,
            "mean": statistics.fmean(c0_f1),
            "median": statistics.median(c0_f1),
            "trimmed_mean": trimmed_mean_9(c0_f1),
        },
        "p_minus_f1_mean_save_ms": {
            "values": p_f1,
            "mean": statistics.fmean(p_f1),
            "median": statistics.median(p_f1),
            "trimmed_mean": trimmed_mean_9(p_f1),
        },
        "c0_minus_p_mean_regression_ms": {
            "values": c0_p,
            "median": statistics.median(c0_p),
        },
        "c0_minus_f1_p50_save_ms": {"values": p50_save, "median": statistics.median(p50_save)},
        "c0_minus_f1_p95_save_ms": {"values": p95_save, "median": statistics.median(p95_save)},
        "f1_wins": sum(bool(pair["f1_win"]) for pair in pairs),
    }
    gates = {
        "correctness_passed": bool(profile_gate["correctness"]["passed"]),
        "profile_passed": profile_gate["decision"] == "PASS_PROFILE",
        "c0_minus_f1_paired_median_ge_0_30_ms": statistics.median(c0_f1) >= 0.30,
        "c0_minus_f1_trimmed_mean_ge_0_30_ms": trimmed_mean_9(c0_f1) >= 0.30,
        "f1_wins_ge_8_of_9": paired_summary["f1_wins"] >= 8,
        "c0_cv_le_1_5_percent": float(summaries["C0"]["cv_percent"]) <= 1.5,
        "f1_cv_le_1_5_percent": float(summaries["F1"]["cv_percent"]) <= 1.5,
        "paired_median_p95_save_nonnegative": statistics.median(p95_save) >= 0.0,
        "c0_vs_p_median_regression_le_0_10_ms": statistics.median(c0_p) <= 0.10,
        "p_minus_f1_paired_median_ge_0_20_ms": statistics.median(p_f1) >= 0.20,
        "p_minus_f1_trimmed_mean_ge_0_20_ms": trimmed_mean_9(p_f1) >= 0.20,
    }
    magnitude_keys = (
        "c0_minus_f1_paired_median_ge_0_30_ms",
        "c0_minus_f1_trimmed_mean_ge_0_30_ms",
        "p_minus_f1_paired_median_ge_0_20_ms",
        "p_minus_f1_trimmed_mean_ge_0_20_ms",
    )
    if not gates["correctness_passed"]:
        decision = "DROP_CORRECTNESS"
    elif not gates["profile_passed"]:
        decision = "DROP_PROFILE_REGRESSION"
    elif not all(gates[key] for key in magnitude_keys):
        decision = "DROP_BELOW_THRESHOLD"
    elif not all(gates.values()):
        decision = "DROP_STABILITY"
    else:
        decision = "FIXED100_KEEP_PENDING_VIDEO"

    report = {
        "schema_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "status": "COMPLETED_FIXED100" if decision != "FIXED100_KEEP_PENDING_VIDEO" else "VIDEO_PENDING",
        "decision": decision,
        "protocol": {
            "fixed_tensors": 100,
            "threads": 8,
            "affinity": "0-7",
            "warmup": 10,
            "independent_restarts": 9,
            "orders": orders,
            "trimmed_mean": "drop one minimum and one maximum, average middle seven",
        },
        "profile_gate": profile_gate,
        "summaries": summaries,
        "paired_summary": paired_summary,
        "pairs": pairs,
        "gates": gates,
        "rows": rows,
    }
    (out_dir / "HC-CV26-SUMMARY-R1.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "HC-CV26-RAW-R1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "HC-CV26-PAIRED-R1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)

    c0f1 = paired_summary["c0_minus_f1_mean_save_ms"]
    pf1 = paired_summary["p_minus_f1_mean_save_ms"]
    readme = [
        "# HC-CV26 conv_1→silu_86 精确融合 R1",
        "",
        f"- 最终 fixed-100 决策：`{decision}`",
        f"- C0−F1 配对中位节省：`{c0f1['median']:.6f} ms/frame`",
        f"- C0−F1 20% 截尾均值节省：`{c0f1['trimmed_mean']:.6f} ms/frame`",
        f"- P−F1 配对中位节省：`{pf1['median']:.6f} ms/frame`",
        f"- F1 胜场：`{paired_summary['f1_wins']}/9`",
        f"- C0/F1 重启均值 CV：`{summaries['C0']['cv_percent']:.4f}% / {summaries['F1']['cv_percent']:.4f}%`",
        "",
        "| 门禁 | 结果 |",
        "|---|---|",
    ]
    readme.extend(f"| {key} | {'PASS' if value else 'FAIL'} |" for key, value in gates.items())
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(decision)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("profile", "final"))
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "profile":
        write_profile(args.out_dir)
    else:
        final_report(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
