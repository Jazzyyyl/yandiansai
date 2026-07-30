#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    checks: dict[str, bool] = {}

    expected_hashes = {
        root / "submission/models/halo_packed_raw.torchscript": "674478d046e93825c12b41ffd3e0626af0e86a0e84be75acc1a2499ec07586d4",
        root / "submission/models/halo_packed_raw.ncnn.param": "7903337287c8c114795149c42f133f8c0dd23c052bffa528e30059416f3cdafb",
        root / "submission/models/halo_packed_raw.ncnn.bin": "e8357bdfb16bd8561a4b3f274c9d8ac2838b3c96f2ebcaf9c0275b060fab38fa",
        root / "submission/patches/HC-CV44-CUMULATIVE-SOURCE-R1.patch": "cc47786d41ffa67e5a1cd9fe2c273ce5b09cc99016b50adec0a9e681b261ea5e",
        root / "results/final_default_accuracy/HC-REVIEW-R1-FINAL-DEFAULT-ACC.json": "5157e8f4c72f12d7f427f8baf756857994997dc99e3f719f18d6016c421e07e6",
        root / "results/final_default_accuracy/HC-REVIEW-R1-FINAL-DEFAULT-ACC_predictions.json.gz": "b9358673d152bbd7277bf751388388d3d36635d301ded18c7ccfb187b79577f6",
    }
    for path, expected in expected_hashes.items():
        checks[f"sha256:{path.relative_to(root).as_posix()}"] = path.is_file() and sha256(path) == expected

    strict = load(root / "results/formal_strict/report.json")
    first = load(root / "results/formal_final_model_first_failed/report.json")
    final = load(root / "results/formal_final_model_confirm/report.json")
    accuracy = load(root / "results/final_default_accuracy/HC-REVIEW-R1-FINAL-DEFAULT-ACC.json")
    perf = load(root / "results/platform_final_model/report.json")
    checks["strict_matrix_pass"] = strict.get("decision") == "PASS_TIMING_MATRIX"
    checks["first_final_matrix_retained_as_fail"] = first.get("decision") == "FAIL_FINAL_MODEL_MATRIX"
    checks["confirmation_matrix_pass"] = final.get("decision") == "PASS_FINAL_MODEL_MATRIX" and all(final.get("gates", {}).values())
    checks["confirmation_is_five_restarts"] = final.get("valid_attempts") == [1, 2, 3, 4, 5]
    checks["confirmation_cv_le_2"] = all(float(row["restart_cv_percent"]) <= 2.0 for row in final["arms"].values())
    checks["default_accuracy_pass"] = accuracy.get("status") == "PASS" and bool(accuracy.get("accuracy_gate", {}).get("passed"))
    checks["default_map_expected"] = abs(float(accuracy["metrics"]["map50_95"]) - 0.38925096039651835) < 1e-12
    checks["fixed100_runtime_routes_equal"] = len(set(final["fixed100_output_stream_sha256"].values())) == 1
    sample_bins = [root / f"results/final_model_consistency/{name}.bin" for name in ("stock", "flags00", "flags10", "flags11")]
    checks["sample0_runtime_routes_byte_exact"] = len({sha256(path) for path in sample_bins}) == 1
    fixed100_hash_files = [root / f"results/final_model_consistency/{name}.fixed100.sha256" for name in ("stock", "flags00", "flags10", "flags11")]
    checks["fixed100_hash_files_equal"] = len({path.read_text(encoding="utf-8").strip() for path in fixed100_hash_files}) == 1
    checks["final_perf_pass"] = perf.get("status") == "PASS"
    checks["final_cycles_improve"] = perf["arms"]["flags11"]["cycles"] < perf["arms"]["stock"]["cycles"]

    with (root / "results/PER_OPTIMIZATION_ATTRIBUTION.csv").open(newline="", encoding="utf-8-sig") as handle:
        attribution = list(csv.DictReader(handle))
    checks["attribution_has_28_rows"] = len(attribution) == 28
    checks["attribution_has_primary_total"] = any(
        row["experiment_id"] == "HC-K-FINAL-TOTAL"
        and abs(float(row["observed_saving_ms"]) - 5.2402086) < 1e-9
        for row in attribution
    )
    checks["packing_is_excluded"] = any(
        row["experiment_id"] == "HC-P-PACKING-A4"
        and row["decision"] == "INVALID_NUMERIC_GATE"
        and float(row["credited_final_self_ms"]) == 0.0
        for row in attribution
    )

    report = {
        "schema_version": 1,
        "verification_id": "HC-REVIEW-R1-SUBMISSION-VERIFY",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(report["status"])
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
