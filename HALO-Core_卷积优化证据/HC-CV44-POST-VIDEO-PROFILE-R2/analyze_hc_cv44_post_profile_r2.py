#!/usr/bin/env python3
"""Summarize the current HC-CV40 layer profile without making a speed claim."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


LAYER_RE = re.compile(
    r"^(?P<type>\S+)\s+(?P<name>\S+)\s+(?P<ms>[0-9]+(?:\.[0-9]+)?)ms\s+\|(?P<detail>.*)$"
)


def percentile(values: List[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(math.floor(pos))
    high = min(low + 1, len(ordered) - 1)
    fraction = pos - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def stats(values: Iterable[float]) -> Dict[str, Any]:
    data = list(values)
    mean = statistics.fmean(data) if data else 0.0
    spread = statistics.pstdev(data) if len(data) > 1 else 0.0
    return {
        "count": len(data),
        "mean_ms": mean,
        "median_ms": statistics.median(data) if data else 0.0,
        "p95_ms": percentile(data, 0.95) if data else 0.0,
        "min_ms": min(data) if data else 0.0,
        "max_ms": max(data) if data else 0.0,
        "stdev_ms": spread,
        "cv_percent": spread / mean * 100.0 if mean else 0.0,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_reference_profile(path: Path) -> Dict[str, Dict[str, Any]]:
    """Read either an exported layer CSV or the immutable raw NCNN profile log."""
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return {row["name"]: row for row in csv.DictReader(handle)}

    observations: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    unparsed: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = LAYER_RE.match(line)
        if match:
            observations[(match["type"], match["name"])].append(float(match["ms"]))
        elif line.strip():
            unparsed.append(line)
    if unparsed:
        raise ValueError("reference profile contains %d unparsed non-empty lines" % len(unparsed))
    return {
        name: {
            "type": layer_type,
            "name": name,
            "mean_ms": statistics.fmean(values),
            "count": len(values),
        }
        for (layer_type, name), values in observations.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--old-profile", required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    raw = out / "raw"

    release = [json.loads((raw / ("release_rep%d.json" % index)).read_text(encoding="utf-8")) for index in (1, 2, 3)]
    release_summary = stats(float(row["mean_ms"]) for row in release)
    layer_bench = json.loads((raw / "layer_bench.json").read_text(encoding="utf-8"))

    observations: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    unparsed: List[str] = []
    for line in (raw / "layer_profile.log").read_text(encoding="utf-8").splitlines():
        match = LAYER_RE.match(line)
        if match:
            observations[(match["type"], match["name"], match["detail"].strip())].append(float(match["ms"]))
        elif line.strip():
            unparsed.append(line)

    layer_rows: List[Dict[str, Any]] = []
    for (layer_type, name, detail), values in observations.items():
        row = {"type": layer_type, "name": name, "detail": detail}
        row.update(stats(values))
        layer_rows.append(row)
    layer_rows.sort(key=lambda row: float(row["mean_ms"]), reverse=True)

    profile_network_ms = float(layer_bench["mean_ms"])
    layer_sum_ms = sum(float(row["mean_ms"]) for row in layer_rows)
    for row in layer_rows:
        row["share_profile_network_percent"] = float(row["mean_ms"]) / profile_network_ms * 100.0
        row["share_layer_sum_percent"] = float(row["mean_ms"]) / layer_sum_ms * 100.0

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in layer_rows:
        grouped[str(row["type"])].append(row)
    group_rows: List[Dict[str, Any]] = []
    for layer_type, rows in grouped.items():
        total = sum(float(row["mean_ms"]) for row in rows)
        group_rows.append({
            "type": layer_type,
            "layers": len(rows),
            "mean_ms": total,
            "share_profile_network_percent": total / profile_network_ms * 100.0,
        })
    group_rows.sort(key=lambda row: float(row["mean_ms"]), reverse=True)

    old_rows = read_reference_profile(args.old_profile)
    current = {str(row["name"]): row for row in layer_rows}
    diff_rows: List[Dict[str, Any]] = []
    for name in sorted(set(old_rows) | set(current)):
        old_ms = float(old_rows[name]["mean_ms"]) if name in old_rows else 0.0
        new_ms = float(current[name]["mean_ms"]) if name in current else 0.0
        diff_rows.append({
            "name": name,
            "type": str(current.get(name, old_rows.get(name, {})).get("type", "")),
            "old_mean_ms": old_ms,
            "current_mean_ms": new_ms,
            "current_minus_old_ms": new_ms - old_ms,
        })
    diff_rows.sort(key=lambda row: abs(float(row["current_minus_old_ms"])), reverse=True)

    release_bin = out / "correctness" / "release.bin"
    profile_bin = out / "correctness" / "profile.bin"
    exact = sha256(release_bin) == sha256(profile_bin)
    all_300 = bool(layer_rows) and all(int(row["count"]) == 300 for row in layer_rows)
    conv_rows = [row for row in layer_rows if row["type"] == "Convolution"]
    watched = {name: current.get(name) for name in ("conv_2", "conv_4", "conv_6", "conv_7", "conv_12", "conv_44")}
    passed = exact and all_300 and not unparsed
    report = {
        "schema_version": 1,
        "experiment_id": "HC-CV44-POST-VIDEO-PROFILE-R2",
        "timestamp": time.strftime("%FT%T%z"),
        "status": "PASS" if passed else "FAIL",
        "decision": "PROFILE_ONLY_NO_SPEED_CLAIM",
        "release_control": release_summary,
        "profile_network_mean_ms": profile_network_ms,
        "profile_layer_sum_ms": layer_sum_ms,
        "profile_coverage_percent": layer_sum_ms / profile_network_ms * 100.0,
        "all_layers_have_300_calls": all_300,
        "unparsed_nonempty_lines": unparsed,
        "correctness": {
            "release_sha256": sha256(release_bin),
            "profile_sha256": sha256(profile_bin),
            "byte_identical": exact,
        },
        "groups": group_rows,
        "top_layers": layer_rows[:30],
        "top_convolutions": conv_rows[:15],
        "watched_convolutions": watched,
        "interpretation_limits": [
            "profile build timing is diagnostic and not an additive release claim",
            "old-to-current differences include instrumentation and run effects",
            "the next kernel requires its own same-binary paired gate",
        ],
    }
    write_csv(out / "HC-CV44-POST-CURRENT-LAYER-PROFILE-R2.csv", layer_rows)
    write_csv(out / "HC-CV44-POST-GROUP-SUMMARY-R2.csv", group_rows)
    write_csv(out / "HC-CV44-HC41-DIFF-DIAGNOSTIC-R2.csv", diff_rows)
    (out / "HC-CV44-POST-PROFILE-SUMMARY-R2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# HC-CV44 conv2 晋级后卷积热点重剖析",
        "",
        "- status: `%s`" % report["status"],
        "- decision: `PROFILE_ONLY_NO_SPEED_CLAIM`",
        "- release mean / CV: `%.6f ms / %.3f%%`" % (release_summary["mean_ms"], release_summary["cv_percent"]),
        "- profile network / layer coverage: `%.6f ms / %.2f%%`" % (profile_network_ms, report["profile_coverage_percent"]),
        "- release/profile output byte-identical: `%s`" % exact,
        "",
        "## Top convolutions",
        "",
        "| Rank | Layer | Mean | Profile share | Calls | CV |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(conv_rows[:15], 1):
        lines.append("| %d | `%s` | %.6f ms | %.2f%% | %d | %.3f%% |" % (
            index, row["name"], row["mean_ms"], row["share_profile_network_percent"], row["count"], row["cv_percent"]
        ))
    lines.extend([
        "",
        "## Boundary",
        "",
        "The table ranks work only. No layer time or HC-CV41 difference is counted as a release-speed contribution.",
    ])
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "release_control": release_summary,
        "top_convolutions": [{"name": row["name"], "mean_ms": row["mean_ms"]} for row in conv_rows[:8]],
        "watched": {key: (value["mean_ms"] if value else None) for key, value in watched.items()},
    }, ensure_ascii=False))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
