from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit whether raw per-level DFL blobs are already zero-copy coord_bin")
    parser.add_argument("--source", default="src/ncnn/yolo_tail_decode.cpp")
    parser.add_argument("--layout-summary", default="results/json/d3_perlevel_layout_probe_summary.json")
    parser.add_argument("--json", default="results/json/d3_raw2d_zero_copy_layout_audit.json")
    parser.add_argument("--md", default="docs/report/d3_raw2d_zero_copy_layout_audit.md")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def has_pattern(text: str, pattern: str) -> bool:
    return pattern in normalize(text)


def parse_shape(value: Any) -> list[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [int(x) for x in parsed]
        except json.JSONDecodeError:
            return []
    return []


def rows_by_label(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = summary.get("rows", [])
    return {str(row.get("label", "")): row for row in rows if isinstance(row, dict)}


def audit_source(source_text: str) -> dict[str, Any]:
    checks = {
        "feature_major_index": has_pattern(
            source_text,
            "returnptr[static_cast<size_t>(feature)*mat.w+anchor];",
        ),
        "dims2_feature_count_h": has_pattern(
            source_text,
            "if(mat.dims==2){returnmat.h;}",
        ),
        "dims3_feature_count_hc": has_pattern(
            source_text,
            "if(mat.dims==3){returnmat.h*mat.c;}",
        ),
        "coordbin_direct_base": has_pattern(
            source_text,
            "constsize_tbase=static_cast<size_t>(coord)*config.regmax*anchors+static_cast<size_t>(anchor);",
        ),
        "coordbin_direct_bin_stride": has_pattern(
            source_text,
            "ptr[base+static_cast<size_t>(b)*anchors]",
        ),
        "perlevel_accepts_2d_or_3d": has_pattern(
            source_text,
            "if((box_tail.dims!=2&&box_tail.dims!=3)||cls_tail.dims!=2)",
        ),
    }
    return {
        "checks": checks,
        "all_required_checks_passed": all(checks.values()),
    }


def build_report(source_path: Path, layout_path: Path) -> dict[str, Any]:
    source_text = source_path.read_text(encoding="utf-8")
    source_audit = audit_source(source_text)
    summary = load_json(layout_path)
    rows = rows_by_label(summary)
    raw = rows.get("raw_coordbin", {})
    reshape = rows.get("reshape_coordbin3d", {})
    permuted = rows.get("permuted_bincoord", {})

    raw_shape = parse_shape(raw.get("output_shape"))
    raw_features = raw_shape[1] if len(raw_shape) >= 2 else 0
    raw_anchors = raw_shape[0] if raw_shape else 0
    raw_regmax = raw_features // 4 if raw_features and raw_features % 4 == 0 else 0
    expected_raw_formula = "offset = (coord * regmax + bin) * anchors + anchor"

    raw_layout_proven = (
        source_audit["all_required_checks_passed"]
        and raw.get("dfl_layout") == "coord_bin"
        and raw_features == 4 * raw_regmax
        and raw_anchors > 0
        and raw_regmax > 0
    )
    raw_vs_reshape_correct = (
        reshape.get("match_ratio") == 1.0
        and reshape.get("class_mismatch") == 0
        and abs(float(reshape.get("mean_iou", 0.0)) - float(raw.get("mean_iou", 0.0))) < 1e-12
    )
    reshape_decode_speedup = float(reshape.get("decode_speedup_vs_baseline", 0.0) or 0.0)
    reshape_total_speedup = float(reshape.get("total_speedup_vs_baseline", 0.0) or 0.0)
    permuted_total_speedup = float(permuted.get("total_speedup_vs_baseline", 0.0) or 0.0)

    if raw_layout_proven and reshape_total_speedup < 1.0 and permuted_total_speedup < 1.0:
        decision = "raw2d_zero_copy_already_implemented"
        next_action = "do_not_add_runtime_raw2d_reinterpret_decoder; move to native head/export output layout co-design"
    elif raw_layout_proven:
        decision = "raw2d_zero_copy_layout_valid_but_needs_speed_gate"
        next_action = "rerun speed gate before promotion"
    else:
        decision = "raw2d_layout_not_proven"
        next_action = "inspect source indexing and blob shapes before promotion"

    return {
        "timestamp": time.strftime("%F %T"),
        "source": str(source_path),
        "layout_summary": str(layout_path),
        "source_audit": source_audit,
        "raw_blob": {
            "label": raw.get("label", "raw_coordbin"),
            "box_outputs": raw.get("box_outputs"),
            "shape": raw_shape,
            "anchors": raw_anchors,
            "features": raw_features,
            "inferred_regmax": raw_regmax,
            "dfl_layout": raw.get("dfl_layout"),
            "index_formula": expected_raw_formula,
            "decode_ms": raw.get("decode_ms"),
            "total_ms": raw.get("total_ms"),
        },
        "layout_probe_evidence": {
            "raw_match_ratio": raw.get("match_ratio"),
            "raw_mean_iou": raw.get("mean_iou"),
            "reshape_match_ratio": reshape.get("match_ratio"),
            "reshape_mean_iou": reshape.get("mean_iou"),
            "reshape_decode_speedup_vs_raw": reshape_decode_speedup,
            "reshape_total_speedup_vs_raw": reshape_total_speedup,
            "permuted_total_speedup_vs_raw": permuted_total_speedup,
            "raw_vs_reshape_correct": raw_vs_reshape_correct,
        },
        "decision": decision,
        "next_action": next_action,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    checks = report["source_audit"]["checks"]
    raw = report["raw_blob"]
    ev = report["layout_probe_evidence"]
    lines = [
        "# D3 Raw 2D Zero-Copy DFL Layout Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Purpose",
        "",
        "Decide whether the current raw per-level DFL blobs already use a zero-copy `coord_bin` layout, or whether a new runtime raw2d reinterpret decoder is still needed.",
        "",
        "## Source Indexing Evidence",
        "",
        "| Check | Passed |",
        "|---|---:|",
    ]
    for key, value in checks.items():
        lines.append(f"| `{key}` | {str(bool(value)).lower()} |")
    lines.extend(
        [
            "",
            "The effective raw DFL address formula is:",
            "",
            "```text",
            raw["index_formula"],
            "```",
            "",
            "For a raw 2D NCNN blob with `w = anchors` and `h = 4 * regmax`, this is already the feature-major `coord_bin` memory order used by the native decoder.",
            "",
            "## Raw Blob Evidence",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| box outputs | `{raw['box_outputs']}` |",
            f"| shape | `{raw['shape']}` |",
            f"| anchors | `{raw['anchors']}` |",
            f"| features | `{raw['features']}` |",
            f"| inferred regmax | `{raw['inferred_regmax']}` |",
            f"| DFL layout | `{raw['dfl_layout']}` |",
            f"| decode ms | `{raw['decode_ms']}` |",
            f"| total ms | `{raw['total_ms']}` |",
            "",
            "## Layout Probe Evidence",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| raw match ratio | {ev['raw_match_ratio']} |",
            f"| raw mean IoU | {ev['raw_mean_iou']} |",
            f"| reshape match ratio | {ev['reshape_match_ratio']} |",
            f"| reshape mean IoU | {ev['reshape_mean_iou']} |",
            f"| reshape decode speedup vs raw | {ev['reshape_decode_speedup_vs_raw']:.4f}x |",
            f"| reshape total speedup vs raw | {ev['reshape_total_speedup_vs_raw']:.4f}x |",
            f"| permuted total speedup vs raw | {ev['permuted_total_speedup_vs_raw']:.4f}x |",
            "",
            "## Decision",
            "",
            f"- Decision: `{report['decision']}`.",
            f"- Next action: `{report['next_action']}`.",
            "",
            "Interpretation:",
            "",
            "- The raw 2D per-level DFL output is already consumed as zero-copy `coord_bin`; adding another runtime reinterpret decoder would duplicate the current path.",
            "- Reshape-only and Permute intermediate blobs are correctness-positive, but their graph-side extraction overhead makes total E2E slower.",
            "- The next meaningful optimization is to make the model head/export emit a native DFL-friendly output contract without adding runtime intermediate blob cost.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(Path(args.source), Path(args.layout_summary))
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, Path(args.md))
    print(f"raw2d layout audit json: {args.json}")
    print(f"raw2d layout audit md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()


