from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


CATEGORY_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("final_delivery", ("final_", "delivery", "defense", "ppt", "evidence_package", "route_profiles")),
    ("public_accuracy", ("coco", "val2017", "accuracy", "map", "validate", "validation")),
    ("baseline_backend", ("baseline", "model_selection", "pytorch", "ort", "onnx", "ncnn_runtime", "packing")),
    ("video_pipeline", ("video", "yuv", "ffmpeg", "pipeline", "draw", "encode", "preprocess")),
    ("direction1_ncnn_kernel", ("winograd", "conv", "direct3x3", "kernel", "microkernel", "gemm", "tile", "pack8")),
    ("direction2_memory_layout", ("first_layer", "fusion", "layout", "blob", "tap", "yuv_direct")),
    ("direction3_model_structure", ("d3_", "regmax", "decodeaware", "perlevel", "dfl", "kd", "distill", "centeraware")),
    ("quantization", ("int8", "quant", "calib", "mixed_int8", "qdq")),
    ("activation_fast_math", ("silu", "hardswish", "fastsilu", "aor", "fast_math", "libmath", "sigmoid", "softmax")),
    ("attention_ablation", ("attention", "c2psa")),
    ("hardware_libraries", ("acl", "armnn", "ne10", "vsipl", "vml", "openblas", "optimized_routines")),
    ("planning_and_audit", ("plan", "audit", "decision", "roadmap", "route_map", "analysis")),
]

EXCLUDED_NARRATIVE_TERMS = ("legacy_model", "legacy_model")

DELIVERY_PRIORITY = {
    "docs/report/final_evidence_package.md",
    "results/json/final_evidence_package.json",
    "docs/report/final_route_profiles.md",
    "docs/report/core_innovation_comparison.md",
    "docs/report/public_dataset_accuracy.md",
    "docs/report/perlevel_yuv_direct_video_output_100f.md",
    "docs/report/perlevel_yuv_direct_video_gate_100f.md",
    "docs/report/winograd_n88_delivery_candidate.md",
    "docs/report/winograd_e2e_gap_analysis.md",
    "docs/report/d3_direction3_structure_innovation.md",
    "docs/report/d3_perlevel_precision_recovery_final.md",
    "docs/report/final_delivery_audit.md",
    "docs/report/optimization_experiment_compendium.md",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a searchable archive index for all experiment artifacts.")
    parser.add_argument("--report-dir", default="docs/report")
    parser.add_argument("--json-dir", default="results/json")
    parser.add_argument("--csv-dir", default="results/raw_csv")
    parser.add_argument("--log-md", default="docs/report/EXPERIMENT_LOG.md")
    parser.add_argument("--out-md", default="docs/report/experiment_archive_index.md")
    parser.add_argument("--out-json", default="results/json/experiment_archive_index.json")
    parser.add_argument("--out-csv", default="results/raw_csv/experiment_archive_index.csv")
    parser.add_argument("--timeline-csv", default="results/raw_csv/experiment_timeline_index.csv")
    return parser.parse_args()


def rel(path: Path) -> str:
    return path.as_posix()


def safe_read_text(path: Path, limit: int = 200_000) -> str:
    try:
        data = path.read_bytes()[:limit]
        return data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return data.decode("gbk", errors="replace")
        except Exception:
            return ""
    except Exception:
        return ""


def markdown_title(path: Path) -> str:
    text = safe_read_text(path, 60_000)
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return path.stem


def json_signal(path: Path) -> str:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return ""

    signals: List[str] = []
    if isinstance(obj, dict):
        for key in ("decision", "status", "route", "profile", "name", "tag", "model"):
            value = obj.get(key)
            if isinstance(value, (str, int, float, bool)):
                signals.append(f"{key}={value}")
        for key in ("speedup", "gate_speedup", "map50", "map5095", "total_ms", "fps", "native_fps"):
            value = obj.get(key)
            if isinstance(value, (int, float, str)):
                signals.append(f"{key}={value}")
        rows = obj.get("rows")
        if isinstance(rows, list):
            signals.append(f"rows={len(rows)}")
            if rows and isinstance(rows[0], dict):
                for key in ("speedup_vs_baseline", "total_ms", "fps", "map50", "map5095"):
                    value = rows[-1].get(key)
                    if isinstance(value, (int, float, str)):
                        signals.append(f"last_{key}={value}")
        profiles = obj.get("profiles")
        if isinstance(profiles, list):
            signals.append(f"profiles={len(profiles)}")
        innovations = obj.get("innovations")
        if isinstance(innovations, list):
            signals.append(f"innovations={len(innovations)}")
    return "; ".join(signals[:10])


def csv_signal(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception:
        return ""
    fields = list(reader.fieldnames or [])
    return f"rows={len(rows)}; columns={','.join(fields[:8])}"


def category_for(path: Path) -> str:
    name = rel(path).lower()
    matches: List[str] = []
    for category, needles in CATEGORY_RULES:
        if any(n in name for n in needles):
            matches.append(category)
    if "experiment_log" in name:
        return "timeline"
    if matches:
        return matches[0]
    return "other"


def contains_excluded_narrative_term(value: Any) -> bool:
    text = str(value).lower()
    return any(term in text for term in EXCLUDED_NARRATIVE_TERMS)


def artifact_role(path: Path, category: str) -> str:
    p = rel(path)
    if p in DELIVERY_PRIORITY:
        return "delivery_core"
    if category.startswith("direction"):
        return "research_evidence"
    if category in {"quantization", "activation_fast_math", "attention_ablation"}:
        return "negative_or_ablation_evidence"
    if category in {"final_delivery", "public_accuracy"}:
        return "primary_delivery_evidence"
    if category == "video_pipeline":
        return "e2e_performance_evidence"
    return "supporting_evidence"


def collect_artifacts(args: argparse.Namespace) -> List[Dict[str, Any]]:
    paths: List[Path] = []
    for root, pattern in [
        (Path(args.report_dir), "*.md"),
        (Path(args.json_dir), "*.json"),
        (Path(args.csv_dir), "*.csv"),
    ]:
        if root.exists():
            paths.extend(root.glob(pattern))

    rows: List[Dict[str, Any]] = []
    for path in sorted(paths):
        if contains_excluded_narrative_term(rel(path)):
            continue
        category = category_for(path)
        suffix = path.suffix.lower()
        signal = ""
        title = path.stem
        if suffix == ".md":
            title = markdown_title(path)
        elif suffix == ".json":
            signal = json_signal(path)
        elif suffix == ".csv":
            signal = csv_signal(path)
        rows.append(
            {
                "artifact": rel(path),
                "category": category,
                "role": artifact_role(path, category),
                "type": suffix.lstrip("."),
                "title_or_signal": title if suffix == ".md" else signal,
                "bytes": path.stat().st_size,
                "mtime": time.strftime("%F %T", time.localtime(path.stat().st_mtime)),
                "delivery_priority": "yes" if rel(path) in DELIVERY_PRIORITY else "no",
            }
        )
    return [row for row in rows if not any(contains_excluded_narrative_term(v) for v in row.values())]


def parse_experiment_log(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    text = safe_read_text(path)
    rows: List[Dict[str, str]] = []
    header: List[str] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not header:
            header = cells
            continue
        if cells and all(re.fullmatch(r"-+", c.replace(":", "")) for c in cells):
            continue
        if len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        if row.get("ID"):
            rows.append(row)
    return [row for row in rows if not any(contains_excluded_narrative_term(v) for v in row.values())]


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["artifact"]
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table_line(values: Iterable[Any]) -> str:
    return "| " + " | ".join(str(v).replace("\n", " ") for v in values) + " |"


def build_markdown(artifacts: List[Dict[str, Any]], timeline: List[Dict[str, str]], args: argparse.Namespace) -> List[str]:
    counts = Counter(row["category"] for row in artifacts)
    by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in sorted(artifacts, key=lambda r: (r["category"], r["delivery_priority"] != "yes", r["mtime"]), reverse=False):
        by_category[row["category"]].append(row)

    lines: List[str] = [
        "# 交付实验档案索引",
        "",
        f"生成时间：{time.strftime('%F %T')}",
        "",
        "这份索引用于支撑最终交付材料写作时的追溯：主报告引用总梳理和最终证据包，附录或答辩追问时可回到这里查找每一类实验的正式报告、JSON 和 CSV。索引按交付叙事过滤历史非主线工件，正式材料统一采用 YOLO11n 主线。",
        "",
        "## 1. 档案规模",
        "",
        f"- Markdown 报告、JSON 结果、CSV 表格合计：`{len(artifacts)}` 个。",
        f"- 阶段实验日志条目：`{len(timeline)}` 条，来源 `{args.log_md}`。",
        f"- 交付档案 CSV 索引：`{args.out_csv}`。",
        f"- 阶段日志 CSV：`{args.timeline_csv}`。",
        "",
        "| Category | Count | Writing use |",
        "|---|---:|---|",
    ]

    category_use = {
        "final_delivery": "最终路线、结论、答辩材料、审计证据",
        "public_accuracy": "COCO val2017 精度口径和 mAP 表",
        "baseline_backend": "YOLO11n PyTorch/ORT/NCNN baseline 演进",
        "video_pipeline": "视频端到端吞吐、YUV direct、输出演示",
        "direction1_ncnn_kernel": "NCNN 源码级 kernel/Winograd/conv 深挖",
        "direction2_memory_layout": "预处理、内存布局、首层融合",
        "direction3_model_structure": "RegMax/DecodeAware/per-level/KD 结构创新",
        "quantization": "INT8 和 mixed-INT8 负结果",
        "activation_fast_math": "SiLU/HardSwish/AOR fast-math 取舍",
        "attention_ablation": "Attention/C2PSA 消融边界",
        "hardware_libraries": "飞腾/ARM 加速库探索",
        "planning_and_audit": "阶段计划、审计、路线决策",
        "timeline": "人工维护的实验阶段日志",
        "other": "暂未归类但保留追溯",
    }
    for category, count in counts.most_common():
        lines.append(table_line([category, count, category_use.get(category, "辅助追溯")]))

    lines.extend(
        [
            "",
            "## 2. 交付优先阅读清单",
            "",
            "| Artifact | Category | Role | Title / Signal |",
            "|---|---|---|---|",
        ]
    )
    priority_rows = [row for row in artifacts if row["delivery_priority"] == "yes"]
    for row in sorted(priority_rows, key=lambda r: (r["category"], r["artifact"])):
        lines.append(table_line([f"`{row['artifact']}`", row["category"], row["role"], row["title_or_signal"]]))

    lines.extend(
        [
            "",
            "## 3. 阶段实验日志摘要",
            "",
            "完整阶段日志来自 `docs/report/EXPERIMENT_LOG.md`，下表保留关键字段，便于按时间线写“我们如何一步步推进”。",
            "",
            "| ID | Date | Hypothesis | Metric | Result File | Decision |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in timeline:
        lines.append(
            table_line(
                [
                    row.get("ID", ""),
                    row.get("Date", ""),
                    row.get("Hypothesis", ""),
                    row.get("Metric", ""),
                    row.get("Result File", ""),
                    row.get("Decision", ""),
                ]
            )
        )

    lines.extend(
        [
            "",
            "## 4. 分类档案摘录",
            "",
            "每类最多展示 20 个最近或交付优先文件；全量请使用 CSV 索引。",
        ]
    )
    for category in sorted(by_category):
        rows = sorted(
            by_category[category],
            key=lambda r: (r["delivery_priority"] != "yes", r["mtime"]),
            reverse=False,
        )[:20]
        lines.extend(["", f"### {category}", "", "| Artifact | Type | Role | Title / Signal | MTime |", "|---|---|---|---|---|"])
        for row in rows:
            lines.append(
                table_line(
                    [
                        f"`{row['artifact']}`",
                        row["type"],
                        row["role"],
                        row["title_or_signal"],
                        row["mtime"],
                    ]
                )
            )

    lines.extend(
        [
            "",
            "## 5. 使用方式",
            "",
            "- 写最终报告正文：优先读 `optimization_experiment_compendium.md`，需要数字时回到 `final_evidence_package.json`。",
            "- 写实验过程：按本文件第 3 节时间线展开，再用第 4 节分类档案补充细节。",
            "- 写创新点：从 `direction1_ncnn_kernel`、`direction2_memory_layout`、`direction3_model_structure` 中挑正结果，并把负结果放在消融/取舍章节。",
            "- 写答辩问答：遇到“为什么没选 INT8/NEON/AOR/attention”等问题，到对应分类中引用负结果证据。",
        ]
    )
    return lines


def write_text(path: str, lines: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    artifacts = collect_artifacts(args)
    timeline = parse_experiment_log(Path(args.log_md))

    write_csv(args.out_csv, artifacts)
    write_csv(args.timeline_csv, timeline)
    write_text(args.out_md, build_markdown(artifacts, timeline, args))

    summary = {
        "timestamp": time.strftime("%F %T"),
        "artifact_count": len(artifacts),
        "timeline_count": len(timeline),
        "category_counts": dict(Counter(row["category"] for row in artifacts)),
        "outputs": {
            "md": args.out_md,
            "json": args.out_json,
            "csv": args.out_csv,
            "timeline_csv": args.timeline_csv,
        },
    }
    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"archive md: {args.out_md}")
    print(f"archive json: {args.out_json}")
    print(f"archive csv: {args.out_csv}")
    print(f"timeline csv: {args.timeline_csv}")


if __name__ == "__main__":
    main()

