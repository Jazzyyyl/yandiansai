from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union


CSV_FIELDS = [
    "run_id",
    "timestamp",
    "model",
    "engine",
    "precision",
    "input_size",
    "source",
    "threads",
    "affinity",
    "warmup",
    "iterations",
    "decode_ms",
    "preprocess_ms",
    "inference_ms",
    "postprocess_ms",
    "draw_ms",
    "total_ms",
    "fps",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "map50",
    "map5095",
    "model_size_mb",
    "peak_mem_mb",
    "cpu_avg",
    "cpu_max",
    "notes",
]


def now_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def ensure_parent(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def percentile(values: Iterable[float], p: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    k = (len(vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return vals[f]
    return vals[f] * (c - k) + vals[c] * (k - f)


def latency_summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": statistics.mean(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "min": min(values),
        "max": max(values),
    }


def append_csv(path: Union[str, Path], rows: List[Dict[str, Any]], fields: Optional[List[str]] = None) -> None:
    if not rows:
        return
    p = ensure_parent(path)
    header = fields or CSV_FIELDS
    exists = p.exists() and p.stat().st_size > 0
    with p.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in header})


def write_json(path: Union[str, Path], data: Dict[str, Any]) -> None:
    p = ensure_parent(path)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def shell_text(command: str) -> str:
    try:
        return subprocess.check_output(command, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def model_size_mb(path: Union[str, Path]) -> float:
    p = Path(path)
    return round(p.stat().st_size / (1024 * 1024), 3) if p.exists() else 0.0


def environment_snapshot() -> Dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_model": shell_text("lscpu | sed -n 's/^型号名称： *//p; s/^Model name: *//p' | head -n 1"),
        "affinity": shell_text("taskset -pc $$ 2>/dev/null"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
    }

