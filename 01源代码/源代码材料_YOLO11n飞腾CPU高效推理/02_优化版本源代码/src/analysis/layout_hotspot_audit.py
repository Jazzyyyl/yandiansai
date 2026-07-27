from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


LAYOUT_GROUPS = {"concat", "slice", "convert_packing", "split"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit NCNN layout/copy hotspots by shape bucket.")
    parser.add_argument("--source-timer", default="results/json/ncnn_source_timers_yolo11n_640.json")
    parser.add_argument("--operator-priority", default="results/json/operator_time_priority.json")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--json", default="results/json/layout_hotspot_audit.json")
    parser.add_argument("--csv", default="results/raw_csv/layout_hotspot_audit.csv")
    parser.add_argument("--md", default="docs/report/layout_hotspot_audit.md")
    return parser.parse_args()


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def classify(row: Dict[str, Any]) -> str:
    shape = str(row.get("shape") or "")
    group = str(row.get("group") or "")
    dims = int(row.get("dims") or 0)
    if group == "split":
        return "split_metadata_negligible"
    if dims == 2 and shape.startswith(("8400", "6400", "1600", "400")):
        return "detect_tail_2d_layout"
    if shape.startswith(("8400", "6400", "1600", "400")):
        return "detect_tail_or_attention_layout"
    if dims == 3 and shape.startswith(("320x320", "160x160", "80x80")):
        return "feature_fusion_highres"
    if dims == 3 and shape.startswith(("40x40", "20x20")):
        return "feature_fusion_lowres"
    if group == "convert_packing":
        return "packing_misc"
    return "other_layout"


def bucket_recommendation(bucket: str) -> str:
    return {
        "feature_fusion_highres": "优先分析 C2f/neck 的 Slice+Concat 复制，尝试结构化重导出或局部 NCNN fast path。",
        "feature_fusion_lowres": "中低分辨率 feature fusion，收益次于 highres，但可与同一优化共用。",
        "detect_tail_2d_layout": "检测头输出布局，继续走 native tail/export-head layout，减少 reshape/concat/slice/packing。",
        "detect_tail_or_attention_layout": "检测头或 attention 周边布局，需要结合 param graph 定位后再改。",
        "packing_misc": "packing 转换，优先避免触发；若不可避免再做特化 copy kernel。",
        "split_metadata_negligible": "Split 基本无拷贝，忽略。",
        "other_layout": "低优先级，等热点处理后再看。",
    }.get(bucket, "待分析")


def likely_source(bucket: str) -> str:
    if bucket.startswith("feature_fusion"):
        return "backbone/neck C2f-style feature fusion"
    if bucket.startswith("detect_tail"):
        return "YOLO detect head / exported tail layout"
    if bucket == "split_metadata_negligible":
        return "metadata/view-like split"
    if bucket == "packing_misc":
        return "NCNN elempack conversion"
    return "mixed"


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "rank",
        "bucket",
        "group",
        "shape",
        "dims",
        "elempack",
        "target_elempack",
        "input_count",
        "calls",
        "total_ms",
        "mean_us",
        "max_ms",
        "estimated_ms_per_video_frame",
        "layout_share",
        "tag",
        "recommendation",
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


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# Layout Hotspot Audit",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## 结论",
        "",
        "当前 `concat/slice/convert_packing/split` 不是一个单一问题：主耗时来自主干/neck 的高分辨率 feature fusion，检测头 tail 只是第二层热点。",
        "所以后续不能只盯着 DFL/tail；更高收益路线是减少或加速 C2f/neck 中的 Slice+Concat 数据搬运，同时保留检测头 native tail 作为独立优化分支。",
        "",
        "## Bucket Summary",
        "",
        "| Bucket | Likely source | Raw profiled ms | Share of layout | Est. video ms/frame | Recommendation |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in report["bucket_rows"]:
        lines.append(
            f"| {row['bucket']} | {row['likely_source']} | {fmt_ms(row['raw_profiled_ms'])} | "
            f"{fmt_pct(row['layout_share'])} | {fmt_ms(row['estimated_ms_per_video_frame'])} | {row['recommendation']} |"
        )

    lines.extend(
        [
            "",
            "## Top Layout Rows",
            "",
            "| Rank | Bucket | Group | Shape | Pack | Inputs | Calls | Raw ms | Est. ms/frame | Tag |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(report["top_rows"], 1):
        pack = f"{row.get('elempack')}->{row.get('target_elempack')}"
        lines.append(
            f"| {idx} | {row['bucket']} | {row['group']} | {row['shape']} | {pack} | "
            f"{row.get('input_count')} | {row.get('calls')} | {fmt_ms(row['total_ms'])} | "
            f"{fmt_ms(row['estimated_ms_per_video_frame'])} | `{row['tag']}` |"
        )

    lines.extend(
        [
            "",
            "## Optimization Implications",
            "",
            "1. **Feature fusion highres 是第一目标。** `160x160`、`80x80` 的 Slice/Concat 单行就能到 0.2-0.4 ms 量级，来自 C2f/neck feature copy。这里适合做结构级导出改写或 NCNN source fast path。",
            "2. **Detect tail layout 仍有价值，但不是最大头。** 诸如 `8400x18x1`、`6400x18x1` 的 Slice/Concat/packing 与 YOLO head/tail 相关，适合继续接 native tail、per-level head 输出、DFL+TopK 融合。",
            "3. **Split 可以忽略。** Split 统计占比接近 0，继续优化它不会带来 E2E 收益。",
            "4. **AOR fast-math 不能解决 layout。** AOR 只处理 exp/softmax 数学热区，对 Slice/Concat/packing 的内存搬运没有帮助。",
            "",
            "## Concrete Next Experiments",
            "",
            "| Priority | Experiment | Acceptance gate |",
            "|---:|---|---|",
            "| P0 | 统计 param graph 中 C2f/neck Slice+Concat 对应层，尝试局部删除中间 concat 或导出更少分支的结构变体 | layout bucket 下降 >= 10%，COCO500 不明显掉点 |",
            "| P0 | NCNN Concat/Slice highres fast path：针对 elempack=8、同尺寸、axis channel 的 contiguous copy 做专用实现 | source timer highres bucket >= 1.1x，tensor E2E >= 1% |",
            "| P1 | Detect head per-level layout：避免 8400 级别的二次 concat/slice/packing，让 native tail 直接吃 P3/P4/P5 | detect_tail bucket >= 1.2x，COCO500 一致 |",
            "| P2 | 与 AOR DFL+TopK 融合：只在低阈值/dense candidate 场景启用 | postprocess >= 1.05x 且总 E2E >= 1% |",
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
    source = load_json(args.source_timer)
    priority = load_json(args.operator_priority)

    layout_ms_per_frame = 0.0
    for row in priority.get("priority_rows", []):
        if str(row.get("target", "")).startswith("NCNN layout ops"):
            layout_ms_per_frame = fnum(row.get("measured_ms"))
            break

    raw_rows = []
    for row in source.get("rows") or []:
        if row.get("group") not in LAYOUT_GROUPS:
            continue
        enriched = dict(row)
        enriched["bucket"] = classify(row)
        raw_rows.append(enriched)

    raw_layout_total = sum(fnum(row.get("total_ms")) for row in raw_rows)
    bucket_totals: Dict[str, float] = defaultdict(float)
    for row in raw_rows:
        bucket_totals[row["bucket"]] += fnum(row.get("total_ms"))

    bucket_rows = []
    for bucket, raw_ms in sorted(bucket_totals.items(), key=lambda item: item[1], reverse=True):
        share = raw_ms / raw_layout_total if raw_layout_total else 0.0
        bucket_rows.append(
            {
                "bucket": bucket,
                "likely_source": likely_source(bucket),
                "raw_profiled_ms": raw_ms,
                "layout_share": share,
                "estimated_ms_per_video_frame": layout_ms_per_frame * share,
                "recommendation": bucket_recommendation(bucket),
            }
        )

    top_rows = sorted(raw_rows, key=lambda row: fnum(row.get("total_ms")), reverse=True)[: args.topk]
    top_out = []
    for row in top_rows:
        share = fnum(row.get("total_ms")) / raw_layout_total if raw_layout_total else 0.0
        top_out.append(
            {
                **row,
                "layout_share": share,
                "estimated_ms_per_video_frame": layout_ms_per_frame * share,
                "recommendation": bucket_recommendation(row["bucket"]),
            }
        )

    report = {
        "timestamp": time.strftime("%F %T"),
        "source_timer": args.source_timer,
        "operator_priority": args.operator_priority,
        "raw_layout_total_ms": raw_layout_total,
        "estimated_layout_ms_per_video_frame": layout_ms_per_frame,
        "bucket_rows": bucket_rows,
        "top_rows": top_out,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), top_out)
    write_md(Path(args.md), report)
    print(f"layout hotspot json: {args.json}")
    print(f"layout hotspot csv: {args.csv}")
    print(f"layout hotspot md: {args.md}")


if __name__ == "__main__":
    main()

