#!/usr/bin/env python3
"""Summarize official AOR libmath tail gate results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def best_row(data: dict[str, Any]) -> dict[str, Any]:
    if not data:
        return {}
    if isinstance(data.get("best"), dict):
        return data["best"]
    rows = data.get("rows", [])
    if not rows:
        return data if "total_mean_ms" in data else {}
    return min(rows, key=lambda row: float(row.get("total_mean_ms", 1e18) or 1e18))


def parse_named_path(raw: str) -> tuple[str, str]:
    name, sep, path = raw.partition("=")
    if not sep or not name or not path:
        raise ValueError(f"expected name=path, got {raw!r}")
    return name, path


def fnum(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def speedup(base: float, cand: float) -> float:
    return base / cand if base > 0.0 and cand > 0.0 else 0.0


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def collect_perf(items: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in items:
        name, path = parse_named_path(raw)
        row = best_row(load_json(path))
        rows.append(
            {
                "name": name,
                "path": path,
                "total_ms": fnum(row.get("total_mean_ms")),
                "total_p50_ms": fnum(row.get("total_p50_ms")),
                "total_p95_ms": fnum(row.get("total_p95_ms")),
                "inference_ms": fnum(row.get("inference_mean_ms")),
                "decode_ms": fnum(row.get("decode_mean_ms")),
                "nms_ms": fnum(row.get("nms_mean_ms")),
                "postprocess_ms": fnum(row.get("postprocess_mean_ms")),
                "fps": fnum(row.get("fps_mean")),
                "mean_candidates": fnum(row.get("mean_candidates")),
                "mean_kept": fnum(row.get("mean_kept")),
            }
        )
    by_name = {row["name"]: row for row in rows}
    exact = by_name.get("exact", {})
    for row in rows:
        row["total_speedup_vs_exact"] = speedup(fnum(exact.get("total_ms")), fnum(row.get("total_ms")))
        row["decode_speedup_vs_exact"] = speedup(fnum(exact.get("decode_ms")), fnum(row.get("decode_ms")))
        row["postprocess_speedup_vs_exact"] = speedup(
            fnum(exact.get("postprocess_ms")), fnum(row.get("postprocess_ms"))
        )
    return rows


def consistency_summary(path: str) -> dict[str, Any]:
    data = load_json(path)
    return data.get("summary", data) if data else {}


def collect_coco(items: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in items:
        name, path = parse_named_path(raw)
        data = load_json(path)
        if not data:
            continue
        baseline = next((row for row in data.get("rows", []) if row.get("route") == "baseline_out0"), {})
        fast = next((row for row in data.get("rows", []) if row.get("route") != "baseline_out0"), {})
        rows.append(
            {
                "name": name,
                "path": path,
                "baseline_map50": fnum(baseline.get("map50")),
                "baseline_map5095": fnum(baseline.get("map5095")),
                "fast_map50": fnum(fast.get("map50")),
                "fast_map5095": fnum(fast.get("map5095")),
                "fast_map75": fnum(fast.get("map75")),
                "map50_loss_vs_baseline": fnum(fast.get("map50_loss_vs_baseline")),
                "map5095_loss_vs_baseline": fnum(fast.get("map5095_loss_vs_baseline")),
                "speedup_vs_baseline": fnum(fast.get("speedup_vs_baseline")),
                "gate": fast.get("gate", ""),
            }
        )
    by_name = {row["name"]: row for row in rows}
    exact = by_name.get("exact", {})
    for row in rows:
        row["map50_delta_vs_exact_tail"] = fnum(row.get("fast_map50")) - fnum(exact.get("fast_map50"))
        row["map5095_delta_vs_exact_tail"] = fnum(row.get("fast_map5095")) - fnum(exact.get("fast_map5095"))
    return rows


def decide(tensor_rows: list[dict[str, Any]], video_rows: list[dict[str, Any]], consistency: dict[str, Any], coco_rows: list[dict[str, Any]]) -> str:
    tensor = {row["name"]: row for row in tensor_rows}
    video = {row["name"]: row for row in video_rows}
    aorlib_tensor = tensor.get("aorlib", {})
    aorlib_video = video.get("aorlib", {})
    tensor_post_ok = fnum(aorlib_tensor.get("postprocess_speedup_vs_exact")) >= 1.01
    tensor_total_ok = fnum(aorlib_tensor.get("total_speedup_vs_exact")) >= 1.01
    video_total_ok = not video_rows or fnum(aorlib_video.get("total_speedup_vs_exact")) >= 1.01
    class_ok = int(fnum(consistency.get("class_mismatch_candidates"))) == 0 if consistency else True
    coco_ok = True
    for row in coco_rows:
        if row["name"] == "aorlib":
            coco_ok = row.get("gate") == "PASS" and abs(fnum(row.get("map5095_delta_vs_exact_tail"))) <= 0.001
    if tensor_total_ok and video_total_ok and class_ok and coco_ok:
        return "PROMOTE_AORLIB_TAIL"
    if tensor_post_ok and class_ok and coco_ok:
        return "HOLD_E2E_TOTAL_INSUFFICIENT_BUT_KEEP_AS_TAIL_CANDIDATE"
    if not class_ok or not coco_ok:
        return "REJECT_ACCURACY_OR_CONSISTENCY"
    return "HOLD_SPEED_GATE_FAILED"


def write_csv(path: Path, tensor_rows: list[dict[str, Any]], video_rows: list[dict[str, Any]], coco_rows: list[dict[str, Any]], decision: str) -> None:
    fields = [
        "group",
        "name",
        "total_ms",
        "decode_ms",
        "postprocess_ms",
        "total_speedup_vs_exact",
        "decode_speedup_vs_exact",
        "postprocess_speedup_vs_exact",
        "fast_map50",
        "fast_map5095",
        "map50_loss_vs_baseline",
        "map5095_loss_vs_baseline",
        "map5095_delta_vs_exact_tail",
        "gate",
        "decision",
        "path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for group, rows in [("tensor", tensor_rows), ("video", video_rows), ("coco", coco_rows)]:
            for row in rows:
                out = dict(row)
                out["group"] = group
                out["decision"] = decision
                writer.writerow(out)


def write_md(
    path: Path,
    tensor_rows: list[dict[str, Any]],
    video_rows: list[dict[str, Any]],
    consistency_exact: dict[str, Any],
    consistency_aorlib: dict[str, Any],
    coco_rows: list[dict[str, Any]],
    decision: str,
) -> None:
    lines = [
        "# Official AORLIB Tail Gate",
        "",
        f"- Decision: `{decision}`",
        "",
        "## Tensor E2E",
        "",
        "| Backend | Total ms | Decode ms | Post ms | Total speedup | Decode speedup | Post speedup |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tensor_rows:
        lines.append(
            f"| `{row['name']}` | {fmt(row['total_ms'], 4)} | {fmt(row['decode_ms'], 6)} | {fmt(row['postprocess_ms'], 6)} | "
            f"{fmt(row['total_speedup_vs_exact'], 4)}x | {fmt(row['decode_speedup_vs_exact'], 4)}x | {fmt(row['postprocess_speedup_vs_exact'], 4)}x |"
        )
    if video_rows:
        lines.extend(
            [
                "",
                "## Video E2E",
                "",
                "| Backend | Total ms | Decode ms | Post ms | Total speedup | Decode speedup | Post speedup |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in video_rows:
            lines.append(
                f"| `{row['name']}` | {fmt(row['total_ms'], 4)} | {fmt(row['decode_ms'], 6)} | {fmt(row['postprocess_ms'], 6)} | "
                f"{fmt(row['total_speedup_vs_exact'], 4)}x | {fmt(row['decode_speedup_vs_exact'], 4)}x | {fmt(row['postprocess_speedup_vs_exact'], 4)}x |"
            )
    lines.extend(
        [
            "",
            "## Consistency",
            "",
            "| Backend | Baseline count | Fast count | Match ratio | Mean IoU | Score MAE | Class mismatch |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in [("exact", consistency_exact), ("aorlib", consistency_aorlib)]:
        if not row:
            continue
        lines.append(
            f"| `{name}` | {int(fnum(row.get('baseline_prediction_count')))} | {int(fnum(row.get('fast_prediction_count')))} | "
            f"{fmt(row.get('match_ratio_vs_min_count'), 6)} | {fmt(row.get('mean_iou'), 6)} | "
            f"{fmt(row.get('score_mae'), 8)} | {int(fnum(row.get('class_mismatch_candidates')))} |"
        )
    if coco_rows:
        lines.extend(
            [
                "",
                "## COCO Smoke",
                "",
                "| Backend | Fast mAP50 | Fast mAP50-95 | Loss50 | Loss50-95 | Delta50-95 vs exact tail | Gate |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in coco_rows:
            lines.append(
                f"| `{row['name']}` | {fmt(row['fast_map50'], 6)} | {fmt(row['fast_map5095'], 6)} | "
                f"{fmt(row['map50_loss_vs_baseline'], 6)} | {fmt(row['map5095_loss_vs_baseline'], 6)} | "
                f"{fmt(row['map5095_delta_vs_exact_tail'], 6)} | `{row.get('gate', '')}` |"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `aorlib` may be promoted only if speed, consistency, and COCO gates all pass.",
            "- If only decode/postprocess improves but total E2E does not, keep it as a technical innovation module rather than the default route.",
            "- Swish/SiLU replacement is intentionally excluded because the dedicated microbench showed official AOR slower than NCNN `sigmoid_ps` on that path.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensor", action="append", default=[], help="backend=json")
    parser.add_argument("--video", action="append", default=[], help="backend=json")
    parser.add_argument("--consistency-exact", default="")
    parser.add_argument("--consistency-aorlib", default="")
    parser.add_argument("--coco", action="append", default=[], help="backend=json")
    parser.add_argument("--json", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()

    tensor_rows = collect_perf(args.tensor)
    video_rows = collect_perf(args.video)
    consistency_exact = consistency_summary(args.consistency_exact) if args.consistency_exact else {}
    consistency_aorlib = consistency_summary(args.consistency_aorlib) if args.consistency_aorlib else {}
    coco_rows = collect_coco(args.coco)
    decision = decide(tensor_rows, video_rows, consistency_aorlib, coco_rows)
    report = {
        "decision": decision,
        "tensor": tensor_rows,
        "video": video_rows,
        "consistency": {"exact": consistency_exact, "aorlib": consistency_aorlib},
        "coco": coco_rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), tensor_rows, video_rows, coco_rows, decision)
    write_md(Path(args.md), tensor_rows, video_rows, consistency_exact, consistency_aorlib, coco_rows, decision)
    print(f"aorlib tail gate json: {args.json}")
    print(f"aorlib tail gate csv: {args.csv}")
    print(f"aorlib tail gate md: {args.md}")
    print(f"decision: {decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

