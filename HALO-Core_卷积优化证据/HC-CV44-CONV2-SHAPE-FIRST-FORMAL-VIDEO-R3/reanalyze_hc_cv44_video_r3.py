#!/usr/bin/env python3
"""Audit and correct the HC-CV44 R1 compatibility-field mapping without rerunning video."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


EXPERIMENT_ID = "HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3"
EXPECTED = {
    "r1_report": "43dad89f079ed15440d9b44000072159186f9ab01712419a19c810b57f4f8879",
    "compat_report": "c6228bd2cc1f76b9ddcebc64fa9b2f85c374e39e7ca5b4f7abb402ff07e8c4ea",
    "compat_fixed": "db539d054e1259d49949e9338fa162bc72be8420f7d871d4ac9698394471000c",
    "pair_index": "3a6fbf40d77ff2fb5ad7c772a231259f1ea4ba86e1607f4bca1a39bc0b3505d7",
    "r1_protocol": "a0fd4135c03ed8d0446723a9f065ed00dc6d78d0ee21ddd4f06030c70508da08",
    "fixed100": "807e04314a3c08325c48bb8f7c594b5c35dd7a9d19cea82bfd7688b33a6076d8",
    "r1_runner": "f754a19e85d5047f77449cb8783830402fa28e3f665eccf2e2e4023eecb981fa",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r1", required=True, type=Path)
    parser.add_argument("--fixed100", required=True, type=Path)
    parser.add_argument("--r1-runner", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    paths = {
        "r1_report": args.r1 / "HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R1.report.json",
        "compat_report": args.r1 / "report.json",
        "compat_fixed": args.r1 / "hc44_fixed100_compat_summary.json",
        "pair_index": args.r1 / "pair_attempt_index.csv",
        "r1_protocol": args.r1 / "protocol.preregistered.json",
        "fixed100": args.fixed100,
        "r1_runner": args.r1_runner,
    }
    observed = {name: sha256(path) for name, path in paths.items()}
    assert observed == EXPECTED, (observed, EXPECTED)

    r1 = json.loads(paths["r1_report"].read_text(encoding="utf-8"))
    compat = json.loads(paths["compat_report"].read_text(encoding="utf-8"))
    compat_fixed = json.loads(paths["compat_fixed"].read_text(encoding="utf-8"))
    fixed = json.loads(paths["fixed100"].read_text(encoding="utf-8"))
    false_gates = sorted(name for name, passed in r1["gates"].items() if not passed)
    assert r1["status"] == "FAIL" and r1["decision"] == "DROP_VIDEO_CONV2_SHAPE_FIRST"
    assert compat["status"] == "FAIL" and compat["decision"] == "HOLD_FINAL"
    assert false_gates == ["fixed_synthetic_probe_output_byte_identical"]
    assert all(
        passed for name, passed in r1["gates"].items()
        if name != "fixed_synthetic_probe_output_byte_identical"
    )
    assert fixed["decision"] == "KEEP_CONV2_SHAPE_FIRST_FIXED100"
    assert fixed["gates"]["all_registered_outputs_byte_identical"] is True
    assert fixed["gates"]["trace_and_disassembly_pass"] is True
    assert "inherited_correctness_trace_disassembly" not in fixed["gates"]
    assert compat_fixed["correctness"]["foundation"]["byte_identical_to_000"] is False
    runner_text = args.r1_runner.read_text(encoding="utf-8")
    adapter = "x['gates'].get('inherited_correctness_trace_disassembly', False)"
    assert adapter in runner_text

    report = dict(r1)
    report["experiment_id"] = EXPERIMENT_ID
    report["status"] = "PASS"
    report["decision"] = "KEEP_VIDEO_CONV2_SHAPE_FIRST"
    report["gates"] = dict(r1["gates"])
    report["gates"]["fixed_synthetic_probe_output_byte_identical"] = True
    assert all(report["gates"].values())
    report["reanalysis"] = {
        "type": "field_mapping_correction_no_rerun",
        "new_video_runs": 0,
        "new_timing_samples": 0,
        "r1_status_preserved": "FAIL",
        "r1_decision_preserved": "DROP_VIDEO_CONV2_SHAPE_FIRST",
        "r1_false_gates": false_gates,
        "faulty_adapter_expression": adapter,
        "correct_mapping": "all_registered_outputs_byte_identical && trace_and_disassembly_pass",
        "source_sha256": observed,
    }
    report["fixed100"] = {
        "path": str(paths["fixed100"]),
        "sha256": observed["fixed100"],
        "decision": fixed["decision"],
        "gates": fixed["gates"],
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / f"{EXPERIMENT_ID}.report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(paths["pair_index"], args.out / "pair_attempt_index.r1.csv")
    shutil.copy2(args.r1 / "HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R1.csv",
                 args.out / f"{EXPERIMENT_ID}.csv")
    (args.out / "decision.txt").write_text(report["decision"] + "\n", encoding="utf-8")
    overall = report["overall"]
    lines = [
        "# HC-CV44 完整视频 R3：字段映射审计（零重跑）",
        "",
        "- R1 保留：`FAIL / DROP_VIDEO_CONV2_SHAPE_FIRST`",
        "- R2：`INVALID`（缺少显式 runner 输入，决策前退出）",
        "- R3 决策：`KEEP_VIDEO_CONV2_SHAPE_FIRST`",
        "- 新视频运行：`0`；新计时样本：`0`",
        "- 唯一修正：不存在的 HC40 旧字段 → HC44 的 exact + trace 两个真实门",
        "- 加权推理节省：`%.6f ms`，加速 `%.6fx`" % (
            overall["weighted_inference_save_ms"], overall["weighted_inference_speedup"]),
        "- 完整管线加速：`%.6fx`；25,794 帧；三场均 3/3" % overall["weighted_complete_speedup"],
        "",
        "所有 R1 文件和 stage runner 先通过冻结 SHA-256；任何哈希或断言不符，R3 都会在生成决策前退出。",
    ]
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "decision": report["decision"],
                      "overall": overall, "gates": report["gates"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
