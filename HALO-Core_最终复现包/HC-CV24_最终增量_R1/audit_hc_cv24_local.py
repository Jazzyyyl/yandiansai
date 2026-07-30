#!/usr/bin/env python3
"""Independent local consistency audit for the HC-CV16--24 delivery."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path


B_SWISH = {"silu_88", "silu_91", "silu_106", "silu_125", "silu_131", "silu_134"}
A_SWISH = {"silu_96", "silu_97", "silu_126"}
B_CONVS = {"conv_3", "conv_6", "conv_21", "conv_43", "conv_49", "conv_52"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_param(path: Path) -> tuple[int, int, dict[str, list[str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "7767517":
        raise ValueError("invalid NCNN param")
    layer_count, blob_count = map(int, lines[1].split())
    rows = {tokens[1]: tokens for line in lines[2:] if len((tokens := line.split())) >= 4}
    return layer_count, blob_count, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    evidence = root / "HALO-Core_卷积优化证据"
    package = root / "HALO-Core_最终复现包" / "HC-CV24_最终增量_R1"
    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    required_dirs = [
        "HC-CV16",
        "HC-CV17-R2",
        "HC-CV18",
        "HC-CV19",
        "HC-CV20",
        "HC-CV20-R2",
        "HC-CV18-A",
        "HC-CV21",
        "HC-CV21-R2",
        "HC-CV21-R3",
        "HC-CV18-B",
        "HC-CV18-B-R2",
        "HC-CV18-B-R3",
        "HC-CV22",
        "HC-CV23",
        "HC-CV24",
        "HC-CV24-BATCH-CORRECTNESS-R1",
        "HC-CV24-FORMAL-VIDEO-R1",
        "HC-CV24-REPRO-AUDIT-R1",
    ]
    missing = [name for name in required_dirs if not (evidence / name).is_dir()]
    checks["all_required_evidence_directories_present"] = not missing
    details["missing_evidence_directories"] = missing

    hc23 = read_json(evidence / "HC-CV23" / "HC-CV23-SUMMARY-R1.json")
    checks["hc_cv23_passed"] = hc23.get("status") == "PASS"
    checks["hc_cv23_kept_preregistered_baseline"] = hc23.get("selected_variant") == "t6_u1"
    checks["hc_cv23_all_candidate_outputs_identical"] = all(
        item.get("byte_identical") is True for item in hc23.get("correctness", {}).values()
    )

    hc24 = read_json(evidence / "HC-CV24" / "HC-CV24-SUMMARY-R1.json")
    checks["hc_cv24_passed"] = hc24.get("status") == "PASS"
    checks["hc_cv24_selected_b_plus_c_only"] = hc24.get("selected_variant") == "a0_b1_c1"
    checks["hc_cv24_has_40_measurements"] = len(hc24.get("rows", [])) == 40
    checks["hc_cv24_selected_is_eligible"] = (
        hc24.get("decisions", {}).get("a0_b1_c1", {}).get("decision") == "ELIGIBLE_FINALIST"
    )
    checks["hc_cv24_all_factorial_outputs_identical"] = all(
        item.get("byte_identical_to_000") is True for item in hc24.get("correctness", {}).values()
    )

    batch = read_json(evidence / "HC-CV24-BATCH-CORRECTNESS-R1" / "report.json")
    checks["batch_100_real_tensors_passed"] = (
        batch.get("status") == "PASS"
        and batch.get("decision") == "BYTE_IDENTICAL"
        and batch.get("input_samples") == 100
    )
    checks["batch_parent_final_digests_equal"] = (
        batch.get("parent_output_stream_sha256") == batch.get("final_output_stream_sha256")
    )

    repro = read_json(evidence / "HC-CV24-REPRO-AUDIT-R1" / "report.json")
    checks["clean_commit_reproduction_passed"] = repro.get("status") == "PASS"
    checks["clean_commit_reproduction_all_checks_true"] = (
        bool(repro.get("checks")) and all(repro["checks"].values())
    )
    checks["reproduced_output_matches_batch_digest"] = (
        repro.get("output_stream_sha256") == batch.get("final_output_stream_sha256")
    )
    checks["reproduced_latency_within_5_percent"] = (
        abs(float(repro.get("reproduced_relative_difference", 1.0))) <= 0.05
    )

    formal = read_json(evidence / "HC-CV24-FORMAL-VIDEO-R1" / "report.json")
    checks["formal_video_passed"] = formal.get("status") == "PASS" and formal.get("decision") == "KEEP_FINAL"
    checks["formal_all_gates_true"] = bool(formal.get("gates")) and all(formal["gates"].values())
    checks["formal_measured_25794_frames"] = formal.get("overall", {}).get("measured_frames_all_runs") == 25794
    checks["formal_three_scenes_present"] = len(formal.get("scenes", [])) == 3
    checks["formal_every_scene_three_paired_wins"] = all(
        scene.get("comparison", {}).get("paired_inference_wins") == 3 for scene in formal.get("scenes", [])
    )
    checks["formal_decoded_frames_identical"] = all(
        scene.get("comparison", {}).get("decoded_rep1_frames_identical") is True
        for scene in formal.get("scenes", [])
    )
    checks["formal_all_runs_complete"] = all(
        scene.get("routes", {}).get(route, {}).get("all_complete") is True
        for scene in formal.get("scenes", [])
        for route in ("parent", "final")
    )

    final_param = package / "halo_core_hc_cv24_final.ncnn.param"
    final_bin = package / "halo_core_hc_cv24_final.ncnn.bin"
    final_patch = package / "HC-CV24-RUNTIME-SOURCE-R1.patch"
    required_package_files = [
        final_param,
        final_bin,
        final_patch,
        package / "halo_core_hc_cv24_parent.ncnn.param",
        package / "HC-CV24-SUMMARY-R1.json",
        package / "HC-CV24-EFFECTS-R1.csv",
        package / "HC-CV24-GRAPH-MANIFEST-R1.json",
        package / "HC-CV24-FORMAL-VIDEO-R1.csv",
        package / "HC-CV24-FORMAL-VIDEO-R1.json",
        package / "HC-CV24-BATCH-CORRECTNESS-R1.json",
        package / "HC-CV24-REPRO-AUDIT-R1.json",
        package / "BASE_COMMIT.txt",
        package / "BATCH_OUTPUT_EXPECTED.sha256",
        package / "INPUTS.sha256",
        package / "ncnn_infer_bench.cpp",
        package / "ncnn_batch_output_stream.cpp",
        package / "reproduce_hc_cv24.sh",
        package / "README.md",
        package / "sha256sum.txt",
    ]
    missing_package = [str(path.relative_to(package)) for path in required_package_files if not path.is_file()]
    checks["final_incremental_package_complete"] = not missing_package
    details["missing_package_files"] = missing_package

    source_final = evidence / "HC-CV24" / "final"
    checks["packaged_param_matches_frozen_evidence"] = (
        final_param.is_file()
        and sha256(final_param) == sha256(source_final / "halo_core_hc_cv24_final.ncnn.param")
    )
    checks["packaged_bin_matches_frozen_evidence"] = (
        final_bin.is_file()
        and sha256(final_bin) == sha256(source_final / "halo_core_hc_cv24_final.ncnn.bin")
    )
    checks["packaged_patch_matches_frozen_evidence"] = (
        final_patch.is_file()
        and sha256(final_patch) == sha256(source_final / "HC-CV24-RUNTIME-SOURCE-R1.patch")
    )
    parent_param = package / "halo_core_hc_cv24_parent.ncnn.param"
    checks["packaged_parent_param_matches_formal_parent"] = (
        parent_param.is_file()
        and sha256(parent_param) == formal.get("artifacts", {}).get("parent_param", {}).get("sha256")
    )
    checks["packaged_base_commit_matches_reproduction"] = (
        (package / "BASE_COMMIT.txt").read_text(encoding="utf-8").strip() == repro.get("base_commit")
    )
    checks["packaged_expected_output_digest_matches_batch"] = (
        (package / "BATCH_OUTPUT_EXPECTED.sha256").read_text(encoding="utf-8").strip()
        == batch.get("final_output_stream_sha256")
    )
    checks["packaged_input_digest_is_frozen"] = (
        (package / "INPUTS.sha256").read_text(encoding="utf-8").split()[0]
        == "6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a"
    )

    layer_count, blob_count, rows = parse_param(final_param)
    checks["final_graph_header_is_252_layers_302_blobs"] = (layer_count, blob_count) == (252, 302)
    checks["final_graph_removes_only_b_swishes"] = B_SWISH.isdisjoint(rows) and A_SWISH.issubset(rows)
    checks["final_graph_removes_cat10"] = "cat_10" not in rows
    checks["final_graph_marks_all_b_convs_exact_silu"] = all("9=7" in rows[name] for name in B_CONVS)
    checks["final_graph_conv44_segmented_without_a"] = "20=2" in rows["conv_44"] and "9=7" not in rows["conv_44"]

    ledger_path = root / "HALO-Core_最终复现包" / "optimization_ledger_R3.csv"
    ledger_ids: set[str] = set()
    with ledger_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            ledger_ids.add(row["experiment_id"])
    expected_ledger_ids = {
        "HC-CV16",
        "HC-CV17-R2",
        "HC-CV18-R3",
        "HC-CV19-R3",
        "HC-CV20-R1",
        "HC-CV20-R2",
        "HC-CV18-A-R1",
        "HC-CV21-R1",
        "HC-CV21-R2",
        "HC-CV21-R3",
        "HC-CV18-B-R1",
        "HC-CV18-B-R2",
        "HC-CV18-B-R3",
        "HC-CV22-R1",
        "HC-CV23-R1",
        "HC-CV24-R1",
        "HC-CV24-BATCH-CORRECTNESS-R1",
        "HC-CV24-FORMAL-VIDEO-R1",
        "HC-CV24-REPRO-AUDIT-R1",
    }
    missing_ledger = sorted(expected_ledger_ids - ledger_ids)
    checks["ledger_contains_required_hc_cv16_24_rows"] = not missing_ledger
    details["missing_ledger_ids"] = missing_ledger

    video_dir = package / "representative_videos"
    expected_videos = [
        video_dir / f"{scene}_{route}_rep1.mp4"
        for scene in ("hanoi_traffic", "north_beach_roundabout", "slovenska_street")
        for route in ("parent", "final")
    ]
    checks["six_representative_videos_present"] = all(path.is_file() and path.stat().st_size > 0 for path in expected_videos)
    expected_video_hashes = {
        (scene["scene"], route): scene["routes"][route]["raw"][0]["output_video_sha256"]
        for scene in formal.get("scenes", [])
        for route in ("parent", "final")
    }
    checks["six_representative_video_hashes_match_formal_report"] = all(
        sha256(path) == expected_video_hashes[(scene, route)]
        for scene in ("hanoi_traffic", "north_beach_roundabout", "slovenska_street")
        for route in ("parent", "final")
        for path in [video_dir / f"{scene}_{route}_rep1.mp4"]
    )

    manifest_path = package / "sha256sum.txt"
    manifest_entries: dict[str, str] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            digest, relative = line.split(maxsplit=1)
            manifest_entries[relative.lstrip("* ")] = digest
    package_files = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file() and path != manifest_path
    }
    checks["package_manifest_covers_every_other_file"] = set(manifest_entries) == package_files
    checks["package_manifest_all_hashes_match"] = all(
        (package / relative).is_file() and sha256(package / relative) == digest
        for relative, digest in manifest_entries.items()
    )

    failed = [name for name, passed in checks.items() if not passed]
    report = {
        "schema_version": 1,
        "timestamp": time.strftime("%FT%T%z"),
        "audit_id": "FINAL-CONSISTENCY-AUDIT-R3",
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failed_checks": failed,
        "details": details,
        "selected_variant": hc24.get("selected_variant"),
        "factorial_selected_mean_ms": hc24.get("summaries", {}).get("a0_b1_c1", {}).get("mean_ms"),
        "factorial_baseline_mean_ms": hc24.get("summaries", {}).get("a0_b0_c0", {}).get("mean_ms"),
        "formal_overall": formal.get("overall", {}),
        "batch_output_sha256": batch.get("final_output_stream_sha256"),
    }
    json_path = evidence / "FINAL-CONSISTENCY-AUDIT-R3.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [
        "# HALO-Core 最终一致性审计 R3",
        "",
        f"- Status: **{report['status']}**",
        f"- Checks: `{len(checks) - len(failed)}/{len(checks)}` passed",
        f"- Selected: `{report['selected_variant']}`",
        f"- Failed: `{', '.join(failed) if failed else 'none'}`",
        "",
        "| Check | Result |",
        "|---|---|",
        *[f"| {name} | {'PASS' if passed else 'FAIL'} |" for name, passed in checks.items()],
    ]
    (evidence / "最终一致性审计_R3.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "passed": len(checks) - len(failed), "total": len(checks), "failed": failed}, ensure_ascii=False))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
