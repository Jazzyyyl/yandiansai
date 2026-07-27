from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze D3 model-structure optimization baselines")
    parser.add_argument("--final-route-json", default="results/json/final_route_profiles.json")
    parser.add_argument("--tail301-json", default="results/json/mainline_tail301_regression.json")
    parser.add_argument("--d2-json", default="results/json/d2_preprocess_e2e_repeat.json")
    parser.add_argument("--accuracy-gate-json", default="results/json/accuracy_gate_coco_val2017_full.json")
    parser.add_argument("--json", default="results/json/d3_baseline_freeze.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_baseline_freeze.csv")
    parser.add_argument("--md", default="docs/report/d3_baseline_freeze.md")
    return parser.parse_args()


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


def best_tail301_video(tail301: Dict[str, Any], profile: str = "tail301_fast", size: int = 640) -> Optional[Dict[str, Any]]:
    rows = tail301.get("rows", [])
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        file_name = str(row.get("file", ""))
        if row.get("profile") != profile:
            continue
        if int(fnum(row.get("input_size"), -1)) != size:
            continue
        if "video" not in file_name:
            continue
        candidates.append(row)
    if not candidates:
        return None
    return min(candidates, key=lambda r: fnum(r.get("total_ms"), 1e18))


def d2_summary_by_variant(d2: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("variant")): row for row in d2.get("summary", [])}


def full_coco_rows(gate: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in gate.get("rows", []):
        cand = str(row.get("candidate", ""))
        if cand:
            out[cand] = row
    return out


def route_rows(args: argparse.Namespace) -> List[Dict[str, Any]]:
    final_route = load_json(Path(args.final_route_json))
    tail301 = load_json(Path(args.tail301_json))
    d2 = load_json(Path(args.d2_json))
    gate = load_json(Path(args.accuracy_gate_json))
    gate_rows = full_coco_rows(gate)
    d2_by_variant = d2_summary_by_variant(d2)

    rows: List[Dict[str, Any]] = []
    for item in final_route.get("profiles", []):
        name = str(item.get("name", ""))
        route = str(item.get("route", ""))
        size = 576 if "576" in route else 640
        rows.append(
            {
                "name": name,
                "route": route,
                "role": item.get("role", ""),
                "type": "current_final_profile",
                "input_size": size,
                "map50": item.get("map50"),
                "map5095": item.get("map5095"),
                "precision": item.get("precision"),
                "recall": item.get("recall"),
                "native_tensor_ms": item.get("native_total_ms"),
                "native_inference_ms": item.get("native_inference_ms"),
                "native_tensor_fps": item.get("native_fps"),
                "video_e2e_ms": "",
                "video_e2e_fps": "",
                "speedup_vs_640": final_route.get("comparison", {}).get("native_speedup_speed_vs_accuracy")
                if size == 576
                else 1.0,
                "promotion_status": "baseline",
                "source": args.final_route_json,
            }
        )

    tail_best = best_tail301_video(tail301)
    if tail_best:
        total = fnum(tail_best.get("total_ms"))
        rows.append(
            {
                "name": "mainline_v1_tail301_640_video",
                "route": "YOLO11n + NCNN FP32 + 640 + tail301_fast + current preprocess",
                "role": "D3 video E2E baseline",
                "type": "video_e2e",
                "input_size": 640,
                "map50": gate_rows.get("yolo11n_ncnn_fp32", {}).get("map50", ""),
                "map5095": gate_rows.get("yolo11n_ncnn_fp32", {}).get("map5095", ""),
                "precision": gate_rows.get("yolo11n_ncnn_fp32", {}).get("mp", ""),
                "recall": gate_rows.get("yolo11n_ncnn_fp32", {}).get("mr", ""),
                "native_tensor_ms": "",
                "native_inference_ms": "",
                "native_tensor_fps": "",
                "video_e2e_ms": total,
                "video_e2e_fps": fnum(tail_best.get("fps")),
                "speedup_vs_640": 1.0,
                "promotion_status": "baseline",
                "source": args.tail301_json,
            }
        )

    cur = d2_by_variant.get("current_scalar")
    best_d2 = d2_by_variant.get("precompute_map_reuse_pad")
    if cur and best_d2:
        rows.append(
            {
                "name": "d2_optional_precompute_map_reuse_pad",
                "route": "YOLO11n + NCNN FP32 + 640 + tail301_fast + precompute_map_reuse_pad",
                "role": "optional input-memory optimization, not default",
                "type": "optional_d2",
                "input_size": 640,
                "map50": gate_rows.get("yolo11n_ncnn_fp32", {}).get("map50", ""),
                "map5095": gate_rows.get("yolo11n_ncnn_fp32", {}).get("map5095", ""),
                "precision": gate_rows.get("yolo11n_ncnn_fp32", {}).get("mp", ""),
                "recall": gate_rows.get("yolo11n_ncnn_fp32", {}).get("mr", ""),
                "native_tensor_ms": "",
                "native_inference_ms": fnum(best_d2.get("infer_ms_mean")),
                "native_tensor_fps": "",
                "video_e2e_ms": fnum(best_d2.get("total_ms_mean")),
                "video_e2e_fps": fnum(best_d2.get("fps_mean")),
                "speedup_vs_640": fnum(cur.get("total_ms_mean")) / fnum(best_d2.get("total_ms_mean"))
                if fnum(best_d2.get("total_ms_mean")) > 0
                else "",
                "promotion_status": "optional_not_default",
                "source": args.d2_json,
            }
        )

    # Full COCO runtime fallback/reference rows.
    for candidate in ["yolo11n_ort_fp32", "legacy_small_model_ncnn_fp32", "legacy_small_model_ort_fp32"]:
        row = gate_rows.get(candidate)
        if not row:
            continue
        rows.append(
            {
                "name": candidate,
                "route": f"{row.get('family')} + {row.get('route')}",
                "role": "D3 fallback/reference",
                "type": "reference",
                "input_size": 640,
                "map50": row.get("map50"),
                "map5095": row.get("map5095"),
                "precision": row.get("mp"),
                "recall": row.get("mr"),
                "native_tensor_ms": row.get("inference_ms"),
                "native_inference_ms": row.get("inference_ms"),
                "native_tensor_fps": 1000.0 / fnum(row.get("inference_ms")) if fnum(row.get("inference_ms")) > 0 else "",
                "video_e2e_ms": "",
                "video_e2e_fps": "",
                "speedup_vs_640": "",
                "promotion_status": "reference",
                "source": args.accuracy_gate_json,
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "name",
        "route",
        "role",
        "type",
        "input_size",
        "map50",
        "map5095",
        "precision",
        "recall",
        "native_tensor_ms",
        "native_inference_ms",
        "native_tensor_fps",
        "video_e2e_ms",
        "video_e2e_fps",
        "speedup_vs_640",
        "promotion_status",
        "source",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    if value == "" or value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_md(path: Path, rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    p640 = next((r for r in rows if r["name"] == "accuracy_profile"), None)
    p576 = next((r for r in rows if r["name"] == "speed_profile"), None)
    d2 = next((r for r in rows if r["name"] == "d2_optional_precompute_map_reuse_pad"), None)
    lines = [
        "# D3 Baseline Freeze",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Purpose",
        "",
        "This file freezes the comparison base for D3 model-structure optimization. D3 candidates must beat these rows rather than older ad-hoc results.",
        "",
        "## Frozen Routes",
        "",
        "| Name | Route | Role | mAP50 | mAP50-95 | Tensor ms | Video ms | FPS | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        fps = row.get("native_tensor_fps") or row.get("video_e2e_fps")
        lines.append(
            f"| `{row['name']}` | {row['route']} | {row['role']} | "
            f"{fmt(row.get('map50'))} | {fmt(row.get('map5095'))} | "
            f"{fmt(row.get('native_tensor_ms'), 3)} | {fmt(row.get('video_e2e_ms'), 3)} | "
            f"{fmt(fps, 2)} | `{row['promotion_status']}` |"
        )
    lines.extend(["", "## D3 Gate Baselines", ""])
    if p640:
        lines.append(
            f"- Accuracy profile baseline: `{p640['name']}`, {fmt(p640['native_tensor_ms'], 3)} ms tensor E2E, "
            f"mAP50 {fmt(p640['map50'])}, mAP50-95 {fmt(p640['map5095'])}."
        )
    if p576:
        lines.append(
            f"- Speed profile baseline: `{p576['name']}`, {fmt(p576['native_tensor_ms'], 3)} ms tensor E2E, "
            f"mAP50 {fmt(p576['map50'])}, mAP50-95 {fmt(p576['map5095'])}."
        )
    if d2:
        lines.append(
            f"- D2 optional baseline: `precompute_map_reuse_pad`, {fmt(d2['video_e2e_ms'], 3)} ms video E2E, "
            f"{fmt(d2['speedup_vs_640'], 4)}x vs current preprocess in repeated E2E."
        )
    lines.extend(
        [
            "",
            "## Promotion Rules",
            "",
            "- A D3 accuracy-profile candidate must beat 640 tensor E2E by at least 10% while keeping full COCO mAP50 loss <= 0.010 and mAP50-95 loss <= 0.015.",
            "- A D3 speed-profile candidate must beat or clearly improve the current 576 route; merely beating 640 is not enough.",
            "- D2 is not part of the default baseline, but D3 final video E2E should also be measured with the optional D2 preprocess path.",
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
    rows = route_rows(args)
    report = {
        "timestamp": time.strftime("%F %T"),
        "rows": rows,
        "sources": {
            "final_route_json": args.final_route_json,
            "tail301_json": args.tail301_json,
            "d2_json": args.d2_json,
            "accuracy_gate_json": args.accuracy_gate_json,
        },
        "gate": {
            "accuracy_profile_speedup": 1.10,
            "accuracy_profile_map50_loss": 0.010,
            "accuracy_profile_map5095_loss": 0.015,
            "speed_profile_must_beat_576": True,
        },
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, args)
    print(f"d3 baseline json: {args.json}")
    print(f"d3 baseline csv: {args.csv}")
    print(f"d3 baseline md: {args.md}")
    print(f"rows: {len(rows)}")


if __name__ == "__main__":
    main()

