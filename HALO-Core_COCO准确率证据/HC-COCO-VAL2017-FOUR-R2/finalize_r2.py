from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-report", required=True)
    parser.add_argument("--same-raw-comparison", required=True)
    parser.add_argument("--r1-failure-report", required=True)
    parser.add_argument("--batch-streamer", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()
    paths = {name: Path(value).resolve() for name, value in vars(args).items()}
    for name, path in paths.items():
        if name.startswith("output_"):
            if path.exists():
                raise FileExistsError(path)
        elif not path.exists():
            raise FileNotFoundError(path)

    report = json.loads(paths["raw_report"].read_text(encoding="utf-8"))
    comparison = json.loads(paths["same_raw_comparison"].read_text(encoding="utf-8"))
    r1_failure = json.loads(paths["r1_failure_report"].read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise ValueError("raw full-COCO evaluator did not pass")
    if comparison.get("status") != "PASS" or comparison.get("count_mismatches"):
        raise ValueError("same-raw decoder preflight did not pass")
    if comparison.get("compared_predictions") != 3489:
        raise ValueError("unexpected same-raw comparison count")
    if r1_failure.get("status") != "PREFLIGHT_FAIL_NO_FORMAL":
        raise ValueError("R1 failure lineage is incomplete")

    report["experiment_id"] = "HC-COCO-VAL2017-FOUR-R2"
    report["material_passport"]["version_label"] = "coco_accuracy_v2"
    report["material_passport"]["verification_status"] = "VERIFIED"
    report["lineage"] = {
        "supersedes_for_execution": "HC-COCO-VAL2017-FOUR-R1 stopped before formal inference",
        "r1_failure_report": artifact(paths["r1_failure_report"]),
        "frozen_runner_source_lineage": "R1 C++ exporter and helper scripts were reused byte-for-byte after same-raw independent-decoder validation",
        "runner_stats_internal_id_note": "The runner stats retain their source-lineage R1 ID; this enclosing formal experiment is R2.",
    }
    report["preflight_validation"] = {
        "method": "HC-CV44 out0 emitted by an independent frozen batch streamer, then decoded by the established Python HALO decoder and compared with the C++ exporter",
        "batch_streamer": artifact(paths["batch_streamer"]),
        "comparison_artifact": artifact(paths["same_raw_comparison"]),
        "comparison": comparison,
        "passed": True,
    }
    report["gates"]["same_raw_independent_decoder_smoke"] = True
    report["gates"]["r1_historical_cross_runtime_exact_gate_not_reused"] = True
    report["status"] = "PASS" if all(report["gates"].values()) else "FAIL"
    routes = report["four_route_accuracy"]
    if len(routes) != 4 or any("stock" in row["route"].lower() for row in routes):
        raise AssertionError("formal four-route scope violation")

    paths["output_json"].parent.mkdir(parents=True, exist_ok=True)
    paths["output_json"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with paths["output_csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["route", "map50_95", "map50", "map75", "source_kind"])
        writer.writeheader()
        for row in routes:
            writer.writerow({key: row[key] for key in writer.fieldnames})

    current = report["current_final_metrics"]
    reference = report["reference_check"]
    lines = [
        "# HC-COCO-VAL2017-FOUR-R2 正式准确率结果",
        "",
        f"状态：`{report['status']}`。COCO val2017 全量 5,000 张；stock NCNN 不进入正式比较。",
        "",
        "| 路线 | mAP50-95 | mAP50 | mAP75 | 证据类型 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in routes:
        lines.append(
            f"| {row['route']} | {row['map50_95']:.9f} | {row['map50']:.9f} | "
            f"{row['map75']:.9f} | {row['source_kind']} |"
        )
    lines.extend(
        [
            "",
            "## HC-CV44 最终运行时直接复验",
            "",
            f"- 本次 mAP50-95：`{current['map50_95']:.12f}`。",
            f"- 既有完整 COCO 参考：`{reference['reference_map50_95']:.12f}`。",
            f"- 差值：`{reference['delta_map50_95']:+.12f}`；预注册容差：`±{reference['absolute_tolerance']}`。",
            f"- mAP50：`{current['map50']:.12f}`；mAP75：`{current['map75']:.12f}`。",
            "",
            "## R1→R2 口径修复",
            "",
            "R1 在正式 5,000 图运行前停止：它错误地要求不同 NCNN 运行时版本的最终检测 JSON 逐项精确一致。R2 没有放宽同一比较的阈值，而是把预检改为更可归因的 same-raw 检验：同一份 HC-CV44 `out0` 分别由 C++ 与既有 Python 解码器处理。两者 3,489 个预测全部对齐，最大分数差与框坐标差分别为 "
            f"`{comparison['max_score_abs']:.12g}`、`{comparison['max_bbox_abs']:.12g}`。",
            "",
            "前三条路线与 HC-CV44 共享同一 COCO val2017 5,000 图集合和 COCO AP 定义；但 HC-CV44 使用 HALO mixed INT8/FP16 图，因此跨模型精度差包含图变换和量化影响，不能归因给运行时卷积内核。准确率运行耗时只作诊断。",
        ]
    )
    paths["output_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "map50_95": current["map50_95"]}, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
