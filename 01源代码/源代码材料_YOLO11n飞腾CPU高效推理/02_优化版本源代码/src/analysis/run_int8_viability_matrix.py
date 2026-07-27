from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


SHAPES = ["conv_9", "conv_14", "conv_4", "conv_24", "conv_8", "conv_13"]
PACKS = [1, 4]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run INT8 viability as isolated child processes per shape/pack.")
    parser.add_argument("--exe", default="build/ncnn_runner/ncnn_conv_int8_viability")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--gate", type=float, default=1.15)
    parser.add_argument("--int8-float", type=int, default=1)
    parser.add_argument("--direct-int8", type=int, default=1)
    parser.add_argument("--json", default="results/json/ncnn_conv_int8_viability.json")
    parser.add_argument("--timeout-sec", type=int, default=120)
    return parser.parse_args()


def failed_row(shape: str, pack: int, rc: int, stderr: str) -> Dict[str, Any]:
    return {
        "shape": shape,
        "pack": pack,
        "packing_layout": pack > 1,
        "input_pack": 1,
        "status": "failed",
        "returncode": rc,
        "failure": stderr.strip().splitlines()[-6:],
        "gmacs": 0.0,
        "fp32_ms": 0.0,
        "int8_float_input_ms": 0.0,
        "int8_direct_input_ms": 0.0,
        "speedup_int8_float_input": 0.0,
        "speedup_int8_direct_input": 0.0,
        "fp32_p95_ms": 0.0,
        "int8_float_input_p95_ms": 0.0,
        "int8_direct_input_p95_ms": 0.0,
    }


def run_one(args: argparse.Namespace, shape: str, pack: int) -> Dict[str, Any]:
    cmd = [
        str(Path(args.exe)),
        "--threads",
        str(args.threads),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--int8-float",
        str(args.int8_float),
        "--direct-int8",
        str(args.direct_int8),
        "--gate",
        str(args.gate),
        "--shape",
        shape,
        "--pack",
        str(pack),
    ]
    try:
        proc = subprocess.run(cmd, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=args.timeout_sec)
    except subprocess.TimeoutExpired as exc:
        return failed_row(shape, pack, -1, f"timeout after {args.timeout_sec}s\n{exc.stderr or ''}")
    if proc.returncode != 0:
        return failed_row(shape, pack, proc.returncode, proc.stderr)
    try:
        payload = json.loads(proc.stdout)
        rows = payload.get("rows", [])
    except Exception as exc:
        return failed_row(shape, pack, proc.returncode, f"json parse failed: {exc}\n{proc.stderr}")
    if not rows:
        return failed_row(shape, pack, proc.returncode, f"no rows emitted\n{proc.stderr}")
    row = rows[0]
    row["status"] = "measured"
    row["stderr_tail"] = proc.stderr.strip().splitlines()[-6:]
    return row


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    for shape in SHAPES:
        for pack in PACKS:
            print(f"run {shape} pack{pack}", flush=True)
            rows.append(run_one(args, shape, pack))
    pack4_rows = [row for row in rows if int(row.get("pack", 0)) == 4 and row.get("status") == "measured"]
    pass_float = sum(1 for row in pack4_rows if float(row.get("speedup_int8_float_input", 0.0)) >= args.gate)
    pass_direct = sum(1 for row in pack4_rows if float(row.get("speedup_int8_direct_input", 0.0)) >= args.gate)
    failed_pack4 = sum(1 for row in rows if int(row.get("pack", 0)) == 4 and row.get("status") != "measured")
    decision = "continue_mixed_precision_search" if pass_float >= 2 or pass_direct >= 2 else "reject_mixed_precision_before_accuracy"
    payload = {
        "timestamp": time.strftime("%F %T"),
        "runner": str(Path(args.exe)),
        "threads": args.threads,
        "warmup": args.warmup,
        "runs": args.runs,
        "gate": args.gate,
        "int8_float_enabled": bool(args.int8_float),
        "direct_int8_enabled": bool(args.direct_int8),
        "process_isolation": "one child process per shape/pack",
        "rows": rows,
        "pack4_pass_float_input_count": pass_float,
        "pack4_pass_int8_direct_count": pass_direct,
        "pack4_failed_count": failed_pack4,
        "decision": decision,
    }
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.json}")
    print(f"decision {decision}")


if __name__ == "__main__":
    main()

