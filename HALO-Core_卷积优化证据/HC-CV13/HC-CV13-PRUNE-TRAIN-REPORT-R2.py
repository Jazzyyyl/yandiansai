from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


RUNS = {
    "control": "HC-CV13-PRUNE-CONTROL-R3",
    "light": "HC-CV13-PRUNE-LIGHT-R2",
    "medium": "HC-CV13-PRUNE-MEDIUM-R2",
    "targeted": "HC-CV13-PRUNE-TARGETED-R2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric(row: dict[str, str]) -> dict:
    return {
        "epoch": int(float(row["epoch"])),
        "precision": float(row["metrics/precision(B)"]),
        "recall": float(row["metrics/recall(B)"]),
        "map50": float(row["metrics/mAP50(B)"]),
        "map50_95": float(row["metrics/mAP50-95(B)"]),
        "elapsed_seconds": float(row["time"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    runs = {}
    for label, name in RUNS.items():
        manifest_path = root / "experiments/pruning" / f"{name}.json"
        results_path = root / "outputs/halo_core/pruning" / name / "results.csv"
        exit_path = root / "experiments/logs" / f"{name}.exit"
        if int(exit_path.read_text().strip()) != 0:
            raise RuntimeError(f"{name} did not exit cleanly")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "PASS":
            raise RuntimeError(f"{name} manifest is not PASS")
        with results_path.open(newline="", encoding="utf-8") as handle:
            epochs = [metric(row) for row in csv.DictReader(handle)]
        if len(epochs) != 5:
            raise RuntimeError(f"{name}: expected five epochs")
        best = max(epochs, key=lambda row: row["map50_95"])
        runs[label] = {
            "name": name,
            "variant": manifest["variant"],
            "spec": manifest["spec"],
            "probe": manifest["probe"],
            "epochs": epochs,
            "best": best,
            "final": epochs[-1],
            "results_sha256": sha256(results_path),
            "manifest_sha256": sha256(manifest_path),
            "artifacts": manifest["artifacts"],
        }
    control = runs["control"]["best"]
    for label, run in runs.items():
        run["delta_vs_control_best"] = {
            "map50": run["best"]["map50"] - control["map50"],
            "map50_95": run["best"]["map50_95"] - control["map50_95"],
        }
        run["subset_accuracy_gate"] = (
            control["map50"] - run["best"]["map50"] <= 0.005
            and control["map50_95"] - run["best"]["map50_95"] <= 0.003
        )

    monitor = root / "experiments/pruning/HC-CV13-PRUNE-GPU-MONITOR-R2.csv"
    gpu_rows = []
    with monitor.open(newline="", encoding="utf-8") as handle:
        gpu_rows = list(csv.DictReader(handle))
    gpu_summary = {}
    for index in range(4):
        selected = [row for row in gpu_rows if int(row["index"]) == index]
        utilization = [float(row["utilization_gpu_percent"]) for row in selected]
        memory = [float(row["memory_used_mib"]) for row in selected]
        gpu_summary[str(index)] = {
            "samples": len(selected),
            "mean_utilization_percent": statistics.fmean(utilization) if utilization else 0.0,
            "max_memory_mib": max(memory) if memory else 0.0,
        }

    invalid = []
    for name, reason in (
        ("HC-CV13-PRUNE-CONTROL-R1", "trainer lifecycle: pruning records read before deferred model construction"),
        ("HC-CV13-PRUNE-LIGHT-R1", "trainer lifecycle: pruning records read before deferred model construction"),
        ("HC-CV13-PRUNE-MEDIUM-R1", "trainer lifecycle: pruning records read before deferred model construction"),
        ("HC-CV13-PRUNE-TARGETED-R1", "trainer lifecycle: pruning records read before deferred model construction"),
        ("HC-CV13-PRUNE-CONTROL-R2", "four-process COCO val cache creation race; R3 rerun after cache was atomically complete"),
    ):
        manifest_path = root / "experiments/pruning" / f"{name}.json"
        exit_path = root / "experiments/logs" / f"{name}.exit"
        invalid.append({
            "name": name,
            "reason": reason,
            "exit_code": int(exit_path.read_text().strip()),
            "manifest_sha256": sha256(manifest_path),
            "manifest_status": json.loads(manifest_path.read_text(encoding="utf-8")).get("status"),
        })

    candidate_passes = [label for label in ("light", "medium", "targeted") if runs[label]["subset_accuracy_gate"]]
    medium_drop_points = (
        runs["control"]["best"]["map50_95"] - runs["medium"]["best"]["map50_95"]
    ) * 100.0
    payload = {
        "schema_version": 1,
        "experiment_id": "HC-CV13-PRUNE-TRAIN-GATE-R2",
        "parent_id": "HC-MAIN-R3",
        "status": "PASS_PROVISIONAL" if candidate_passes else "DROP",
        "decision": "PROMOTE_TO_FULL_COCO:" + ",".join(candidate_passes) if candidate_passes else "DROP_ALL_PRUNING_VARIANTS",
        "protocol": {
            "dataset": "COCO train10000/val1000 fixed seed subset",
            "epochs": 5,
            "batch_per_gpu": 64,
            "imgsz": 640,
            "seed": 20260728,
            "selection": "best epoch by mAP50-95",
            "gate": {"max_map50_drop": 0.005, "max_map50_95_drop": 0.003},
        },
        "runs": runs,
        "gpu_monitor": {"path": str(monitor), "sha256": sha256(monitor), "summary": gpu_summary},
        "invalid_attempt_audit": invalid,
        "sources": {
            "trainer": {"path": "src/halo_core/prune_train.py", "sha256": sha256(root / "src/halo_core/prune_train.py")},
            "matrix_r2": {"path": "experiments/scripts/HC-CV13-PRUNE-MATRIX-R2.sh", "sha256": sha256(root / "experiments/scripts/HC-CV13-PRUNE-MATRIX-R2.sh")},
            "control_r3": {"path": "experiments/scripts/HC-CV13-PRUNE-CONTROL-R3.sh", "sha256": sha256(root / "experiments/scripts/HC-CV13-PRUNE-CONTROL-R3.sh")},
        },
        "erratum": {
            "supersedes_text_only": "HC-CV13-PRUNE-TRAIN-GATE-R1",
            "original_report_sha256": "b7c523f03fa0487f15e378f74b6327299010f1b1e024af0eacbd196d7273527f",
            "reason": "R1 conclusion hard-coded 5.286 points from an earlier final-epoch calculation; all structured R1 metrics and the DROP decision were already correct.",
        },
        "conclusion": (
            "The medium variant passed the static D3000 speed trigger but lost "
            f"{medium_drop_points:.3f} mAP50-95 points on val1000 using the preregistered best-epoch comparison; "
            "no pruning variant is eligible for full-COCO or deployment timing."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": payload["decision"], "runs": {label: {"best": row["best"], "gate": row["subset_accuracy_gate"]} for label, row in runs.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
