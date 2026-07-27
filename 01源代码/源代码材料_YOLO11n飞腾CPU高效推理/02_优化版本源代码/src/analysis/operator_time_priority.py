from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank YOLO/NCNN optimization targets by measured time share.")
    parser.add_argument("--yolo11n-video", default="results/json/native_video_e2e_yolo11n_100f.json")
    parser.add_argument("--r7d2-video", default="results/json/r7d2_img672_multitail_video_e2e_100f.json")
    parser.add_argument("--source-timer", default="results/json/ncnn_source_timers_yolo11n_640.json")
    parser.add_argument("--aor-mathbench", default="results/json/aor_ncnn_mathbench_gate.json")
    parser.add_argument("--json", default="results/json/operator_time_priority.json")
    parser.add_argument("--csv", default="results/raw_csv/operator_time_priority.csv")
    parser.add_argument("--md", default="docs/report/operator_time_priority.md")
    return parser.parse_args()


def load_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def best_video_row(data: Dict[str, Any]) -> Dict[str, Any]:
    rows = data.get("rows") or []
    if not rows:
        return {}
    return min(rows, key=lambda row: fnum(row.get("total_mean_ms"), 1e18))


def timing_value(row: Dict[str, Any], key: str) -> float:
    direct = row.get(f"{key}_mean_ms")
    if direct is not None:
        return fnum(direct)
    return fnum(row.get("timing", {}).get(key, {}).get("mean_ms"))


def source_groups(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    return sorted(data.get("groups") or [], key=lambda row: fnum(row.get("share")), reverse=True)


def source_group_share(data: Dict[str, Any], names: Iterable[str]) -> float:
    wanted = set(names)
    return sum(fnum(row.get("share")) for row in data.get("groups") or [] if row.get("group") in wanted)


def source_group_abs_ms(source: Dict[str, Any], video_row: Dict[str, Any], names: Iterable[str]) -> float:
    inference = timing_value(video_row, "inference")
    return inference * source_group_share(source, names)


def mathbench_rows(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    rows = data.get("rows") or data.get("benchmarks") or []
    if isinstance(rows, dict):
        return {str(k): dict(v) for k, v in rows.items()}
    return {str(row.get("name") or row.get("benchmark")): row for row in rows}


def speedup_of(rows: Dict[str, Dict[str, Any]], name: str) -> float:
    row = rows.get(name, {})
    return fnum(row.get("speedup_vs_baseline") or row.get("speedup"))


def e2e_gain_from_local_speedup(total_ms: float, local_ms: float, local_speedup: float) -> Tuple[float, float]:
    if total_ms <= 0 or local_ms <= 0 or local_speedup <= 1.0:
        return 0.0, 1.0
    saved = local_ms * (1.0 - 1.0 / local_speedup)
    new_total = max(1e-9, total_ms - saved)
    return saved, total_ms / new_total


def target_row(
    name: str,
    route: str,
    measured_ms: float,
    total_ms: float,
    plausible_speedup: float,
    evidence: str,
    aor_fit: str,
    decision: str,
) -> Dict[str, Any]:
    saved, e2e_speedup = e2e_gain_from_local_speedup(total_ms, measured_ms, plausible_speedup)
    share = measured_ms / total_ms if total_ms > 0 else 0.0
    return {
        "target": name,
        "route": route,
        "measured_ms": measured_ms,
        "total_share": share,
        "plausible_local_speedup": plausible_speedup,
        "estimated_ms_saved": saved,
        "estimated_e2e_speedup": e2e_speedup,
        "aor_fit": aor_fit,
        "decision": decision,
        "evidence": evidence,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "rank",
        "target",
        "route",
        "measured_ms",
        "total_share",
        "plausible_local_speedup",
        "estimated_ms_saved",
        "estimated_e2e_speedup",
        "aor_fit",
        "decision",
        "evidence",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for idx, row in enumerate(rows, 1):
            writer.writerow({"rank": idx, **row})


def fmt_ms(value: float) -> str:
    return f"{value:.3f}"


def fmt_pct(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def write_md(
    path: Path,
    report: Dict[str, Any],
    priority_rows: List[Dict[str, Any]],
    yolo_stage_rows: List[Dict[str, Any]],
    source_rows: List[Dict[str, Any]],
) -> None:
    lines = [
        "# Operator Time Priority Map",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## 结论",
        "",
        "先按真实耗时排序后，AOR fast-math 不应作为全图替换路线；它只适合 DFL/Softmax 这类 `exp(logit - max)` 热区。",
        "当前默认视频推理中，`decode/DFL` 只占约 2%，而 NCNN 内部 `conv + swish + layout` 占推理主体。",
        "因此下一轮优化优先级应是：`layout/concat/slice/export-tail`、`Conv/Swish 融合或近似`、`预处理 YUV direct/NEON`，AOR 保留在 DFL+TopK 融合压力场景。",
        "",
        "## Pipeline Stage Breakdown",
        "",
        "| Route | Stage | Mean ms | Share of total |",
        "|---|---|---:|---:|",
    ]
    for row in yolo_stage_rows:
        lines.append(
            f"| {row['route']} | {row['stage']} | {fmt_ms(row['mean_ms'])} | {fmt_pct(row['share'])} |"
        )

    lines.extend(
        [
            "",
            "## NCNN Source-Level Operator Breakdown",
            "",
            f"- Source timer profile: `{report['source_timer_path']}`",
            f"- Bench mean: `{report['source_bench_mean_ms']:.4f} ms`",
            "",
            "| Operator group | Share inside NCNN inference | Approx ms/frame on selected video route | Calls | Shapes |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in source_rows:
        lines.append(
            f"| {row['group']} | {fmt_pct(row['share'])} | {fmt_ms(row['approx_video_ms'])} | "
            f"{row.get('calls', '')} | {row.get('shapes', '')} |"
        )

    lines.extend(
        [
            "",
            "## Raw Time Ranking",
            "",
            "This table ignores implementation difficulty and only answers: where is the time currently going?",
            "",
            "| Rank | Target | Measured ms | Total share | Evidence |",
            "|---:|---|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(sorted(priority_rows, key=lambda item: item["measured_ms"], reverse=True), 1):
        lines.append(
            f"| {idx} | {row['target']} | {fmt_ms(row['measured_ms'])} | "
            f"{fmt_pct(row['total_share'])} | {row['evidence']} |"
        )

    lines.extend(
        [
            "",
            "## Optimization Priority",
            "",
            "This table adds a conservative local-speedup assumption to estimate realistic E2E upside.",
            "",
            "| Rank | Target | Route | Measured ms | Total share | Assumed local speedup | Est. saved ms | Est. E2E speedup | AOR fit | Decision |",
            "|---:|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for idx, row in enumerate(priority_rows, 1):
        lines.append(
            f"| {idx} | {row['target']} | {row['route']} | {fmt_ms(row['measured_ms'])} | "
            f"{fmt_pct(row['total_share'])} | {row['plausible_local_speedup']:.2f}x | "
            f"{fmt_ms(row['estimated_ms_saved'])} | {row['estimated_e2e_speedup']:.4f}x | "
            f"{row['aor_fit']} | {row['decision']} |"
        )

    lines.extend(
        [
            "",
            "## AOR Fast-Math Interpretation",
            "",
            f"- official AOR `exp_neg` vs NCNN exp: `{report['aor_exp_neg_speedup']:.4f}x`.",
            f"- official AOR `softmax12` vs NCNN softmax12: `{report['aor_softmax12_speedup']:.4f}x`.",
            f"- official AOR `dfl12` vs NCNN dfl12: `{report['aor_dfl12_speedup']:.4f}x`.",
            f"- official AOR `swish` vs NCNN swish: `{report['aor_swish_speedup']:.4f}x`，低于 1，不能替换 Swish。",
            "",
            "这解释了正式 gate 的现象：AOR 在 DFL microbench 上很强，但 DFL decode 在默认视频 E2E 中占比太小；只有把 DFL 与候选筛选、TopK、tail layout 融合，让一次 kernel 处理更多连续数据，才可能把 microbench 收益转成 E2E 收益。",
            "",
            "## Next Actions",
            "",
            "1. 先做 `concat/slice/convert_packing` 归因：定位是检测头 reshape/tail 还是主干 C2f concat，并尝试 export/head layout 改写。",
            "2. 对 `Conv + Swish` 做真实 source-level 方案：不是全局 AOR sigmoid，而是 epilogue 融合或低误差 FastSiLU，并必须过 COCO gate。",
            "3. 预处理继续推进 YUV direct + NEON + 多线程，目标至少节省 `0.5 ms/frame`，否则不进主线。",
            "4. AOR 只保留在 `DFL + pre-DFL TopK + batch softmax` 融合实验，不再做全图 fast-math 替换。",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{report['json_path']}`",
            f"- CSV: `{report['csv_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    yolo_video = load_json(args.yolo11n_video)
    r7d2_video = load_json(args.r7d2_video)
    source = load_json(args.source_timer)
    mathbench = load_json(args.aor_mathbench)

    yolo_row = best_video_row(yolo_video)
    r7d2_row = best_video_row(r7d2_video)
    selected_total = timing_value(yolo_row, "total")
    selected_infer = timing_value(yolo_row, "inference")

    stage_keys = ["read", "preprocess", "inference", "decode", "nms", "draw", "encode"]
    stage_rows: List[Dict[str, Any]] = []
    for route, row in [("YOLO11n NCNN video", yolo_row), ("R7D2-672 multi-tail video", r7d2_row)]:
        total = timing_value(row, "total")
        for key in stage_keys:
            ms = timing_value(row, key)
            if ms > 0:
                stage_rows.append({"route": route, "stage": key, "mean_ms": ms, "share": ms / total if total else 0.0})

    source_rows = []
    for group in source_groups(source):
        source_rows.append(
            {
                **group,
                "approx_video_ms": selected_infer * fnum(group.get("share")),
            }
        )

    math_rows = mathbench_rows(mathbench)
    aor_exp_neg = speedup_of(math_rows, "official_aor_expf_neg")
    aor_softmax12 = speedup_of(math_rows, "official_aor_softmax12")
    aor_dfl12 = speedup_of(math_rows, "official_aor_dfl12")
    aor_swish = speedup_of(math_rows, "official_aor_swish")

    conv_ms = source_group_abs_ms(source, yolo_row, ["conv", "depthwise_conv"])
    layout_ms = source_group_abs_ms(source, yolo_row, ["concat", "slice", "convert_packing", "split"])
    swish_ms = source_group_abs_ms(source, yolo_row, ["swish"])
    preprocess_ms = timing_value(yolo_row, "preprocess")
    decode_ms = timing_value(yolo_row, "decode")
    io_ms = timing_value(yolo_row, "read") + timing_value(yolo_row, "encode")
    nms_ms = timing_value(yolo_row, "nms")

    priority_rows = [
        target_row(
            "NCNN layout ops: concat/slice/packing",
            "export/head layout rewrite + native tail",
            layout_ms,
            selected_total,
            1.50,
            "source_timer concat+slice+packing share",
            "low",
            "P0: highest non-conv structural target",
        ),
        target_row(
            "Convolution kernels",
            "shape-specific NCNN/ACL/kernel tuning",
            conv_ms,
            selected_total,
            1.08,
            "source_timer conv+dwconv share",
            "none",
            "P0/P1: largest absolute share",
        ),
        target_row(
            "Swish/SiLU activation chain",
            "Conv+Swish epilogue or FastSiLU with KD gate",
            swish_ms,
            selected_total,
            1.25,
            "source_timer swish share",
            "negative for official AOR",
            "P1: do not use AOR sigmoid directly",
        ),
        target_row(
            "Video preprocess",
            "YUV direct + resize + normalize + CHW fusion",
            preprocess_ms,
            selected_total,
            1.30,
            "video_e2e preprocess timing",
            "none",
            "P1: worthwhile if real video route matters",
        ),
        target_row(
            "Video read+encode wrapper",
            "avoid BGR roundtrip or exclude non-AI wrapper from benchmark",
            io_ms,
            selected_total,
            1.20,
            "video_e2e read+encode timing",
            "none",
            "P2: benchmark policy / demo path",
        ),
        target_row(
            "DFL decode / score sigmoid / NMS tail",
            "AOR DFL + TopK + candidate batch fusion",
            decode_ms + nms_ms,
            selected_total,
            max(1.01, aor_dfl12 or 1.0),
            "video_e2e decode+nms and aor_dfl12 microbench",
            "high for DFL only",
            "P2: not default unless dense candidates",
        ),
    ]
    priority_rows = sorted(priority_rows, key=lambda row: row["estimated_ms_saved"], reverse=True)

    report = {
        "timestamp": time.strftime("%F %T"),
        "yolo11n_video_path": args.yolo11n_video,
        "r7d2_video_path": args.r7d2_video,
        "source_timer_path": args.source_timer,
        "aor_mathbench_path": args.aor_mathbench,
        "selected_route": "YOLO11n NCNN video",
        "selected_total_ms": selected_total,
        "selected_inference_ms": selected_infer,
        "source_bench_mean_ms": fnum(source.get("bench", {}).get("mean_ms")),
        "aor_exp_neg_speedup": aor_exp_neg,
        "aor_softmax12_speedup": aor_softmax12,
        "aor_dfl12_speedup": aor_dfl12,
        "aor_swish_speedup": aor_swish,
        "stage_rows": stage_rows,
        "source_rows": source_rows,
        "priority_rows": priority_rows,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), priority_rows)
    write_md(Path(args.md), report, priority_rows, stage_rows, source_rows)
    print(f"operator priority json: {args.json}")
    print(f"operator priority csv: {args.csv}")
    print(f"operator priority md: {args.md}")


if __name__ == "__main__":
    main()

