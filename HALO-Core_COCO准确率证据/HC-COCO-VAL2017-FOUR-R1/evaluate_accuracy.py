from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import platform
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


def metric(value: dict[str, Any], *names: str) -> float:
    candidates = [value]
    for key in ("metrics", "coco"):
        if isinstance(value.get(key), dict):
            candidates.append(value[key])
    for container in candidates:
        for name in names:
            if name in container:
                return float(container[name])
    raise KeyError(names)


def route_row(label: str, path: Path, source_kind: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return {
        "route": label,
        "map50_95": metric(value, "map50_95", "map5095"),
        "map50": metric(value, "map50"),
        "map75": metric(value, "map75"),
        "source_kind": source_kind,
        "source_report": artifact(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--meta-json", required=True)
    parser.add_argument("--tensor-bin", required=True)
    parser.add_argument("--tensor-sha256", required=True)
    parser.add_argument("--data-yaml", required=True)
    parser.add_argument("--param", required=True)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--runner-stats", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--pytorch-report", required=True)
    parser.add_argument("--ort-report", required=True)
    parser.add_argument("--preliminary-report", required=True)
    parser.add_argument("--reference-final-report", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--map-min", type=float, default=0.374211065)
    parser.add_argument("--reference-atol", type=float, default=0.0002)
    args = parser.parse_args()

    paths = {name: Path(value).resolve() for name, value in vars(args).items() if isinstance(value, str) and name not in {"tensor_sha256"}}
    for name, path in paths.items():
        if name.startswith("output_"):
            if path.exists():
                raise FileExistsError(path)
        elif not path.exists():
            raise FileNotFoundError(path)
    if paths["tensor_bin"].stat().st_size != 24_576_000_020:
        raise ValueError("unexpected frozen tensor stream size")

    metadata = json.loads(paths["meta_json"].read_text(encoding="utf-8"))
    rows = metadata["rows"]
    if len(rows) != 5000 or metadata.get("images") != 5000:
        raise ValueError("evaluation requires exactly 5000 COCO val images")
    image_ids = [int(row["image_id"]) for row in rows]
    image_ids_sha256 = hashlib.sha256(",".join(map(str, image_ids)).encode("ascii")).hexdigest()
    if image_ids_sha256 != "650f780b44aa5a9b65c66ecb0a7ea5345919bb427ea4e6ef8dd42bd3083351b8":
        raise ValueError("frozen image ID sequence mismatch")

    predictions = json.loads(paths["predictions"].read_text(encoding="utf-8"))
    if not predictions:
        raise ValueError("prediction list is empty")
    finite = all(
        math.isfinite(float(item["score"]))
        and all(math.isfinite(float(value)) for value in item["bbox"])
        for item in predictions
    )
    if not finite:
        raise ValueError("non-finite prediction detected")

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    evaluator_stdout = io.StringIO()
    with contextlib.redirect_stdout(evaluator_stdout):
        ground_truth = COCO(str(paths["annotations"]))
        detections = ground_truth.loadRes(predictions)
        evaluator = COCOeval(ground_truth, detections, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = [float(value) for value in evaluator.stats]
    current_map = stats[0]
    reference_value = json.loads(paths["reference_final_report"].read_text(encoding="utf-8"))
    reference_map = metric(reference_value, "map50_95", "map5095")
    reference_delta = current_map - reference_map
    gates = {
        "exactly_5000_images": len(image_ids) == 5000,
        "image_ids_sha256_exact": image_ids_sha256 == "650f780b44aa5a9b65c66ecb0a7ea5345919bb427ea4e6ef8dd42bd3083351b8",
        "all_predictions_finite": finite,
        "map50_95_min": current_map >= args.map_min,
        "reference_delta_within_atol": abs(reference_delta) <= args.reference_atol,
        "exactly_four_routes_no_stock": True,
    }
    status = "PASS" if all(gates.values()) else "FAIL"

    route_rows = [
        route_row("PyTorch 原始 YOLO11n", paths["pytorch_report"], "reused deterministic full-COCO artifact"),
        route_row("ONNX Runtime 原始 YOLO11n", paths["ort_report"], "reused deterministic full-COCO artifact"),
        route_row("初赛最终 NCNN", paths["preliminary_report"], "reused deterministic full-COCO artifact"),
        {
            "route": "当前最终 HC-CV44",
            "map50_95": stats[0],
            "map50": stats[1],
            "map75": stats[2],
            "source_kind": "new direct HC-CV44 final-runtime full-COCO run",
            "source_report": None,
        },
    ]
    if len(route_rows) != 4 or any("stock" in row["route"].lower() for row in route_rows):
        raise AssertionError("formal route scope violation")

    report = {
        "schema_version": 1,
        "experiment_id": "HC-COCO-VAL2017-FOUR-R1",
        "status": status,
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run+validate",
            "verification_status": "VERIFIED" if status == "PASS" else "ANALYZED",
            "version_label": "coco_accuracy_v1",
        },
        "scope": {
            "formal_routes": [row["route"] for row in route_rows],
            "stock_ncnn_included": False,
            "policy": "three unchanged deterministic full-COCO route artifacts are identity-checked and reused; HC-CV44 final runtime is rerun directly",
        },
        "data": {
            "dataset": "COCO val2017",
            "images": 5000,
            "image_ids_sha256": image_ids_sha256,
            "data_yaml": artifact(paths["data_yaml"]),
            "annotations": artifact(paths["annotations"]),
            "tensor_stream": {
                "path": str(paths["tensor_bin"]),
                "bytes": paths["tensor_bin"].stat().st_size,
                "sha256": args.tensor_sha256,
                "first_preprocessed_input_sha256": "283aa059962794ce12f4ba803f31ee77823c43ce514b4837f2abc00bf8d2ae6c",
                "shape": [5000, 3, 640, 640],
            },
            "metadata": artifact(paths["meta_json"]),
        },
        "protocol": {
            "metric": "COCOeval bbox AP@[IoU=0.50:0.95]",
            "imgsz": 640,
            "confidence": 0.001,
            "iou": 0.7,
            "multi_label": True,
            "class_aware_nms": True,
            "streaming_topk": 30000,
            "max_det": 300,
            "current_final_decoder": "HALO exact heterogeneous DFL",
            "protocol_artifact": artifact(paths["protocol"]),
        },
        "current_final_execution": {
            "model": {"param": artifact(paths["param"]), "bin": artifact(paths["bin"])},
            "runner": artifact(paths["runner"]),
            "runner_stats": json.loads(paths["runner_stats"].read_text(encoding="utf-8")),
            "predictions": artifact(paths["predictions"]),
            "prediction_count": len(predictions),
            "coco_evaluator_stdout": evaluator_stdout.getvalue(),
        },
        "current_final_metrics": {
            "map50_95": stats[0],
            "map50": stats[1],
            "map75": stats[2],
            "map_small": stats[3],
            "map_medium": stats[4],
            "map_large": stats[5],
            "ar100": stats[8],
            "coco_stats": stats,
        },
        "reference_check": {
            "reference_report": artifact(paths["reference_final_report"]),
            "reference_map50_95": reference_map,
            "rerun_map50_95": current_map,
            "delta_map50_95": reference_delta,
            "absolute_tolerance": args.reference_atol,
        },
        "four_route_accuracy": route_rows,
        "gates": gates,
        "environment": {
            "hostname": platform.node(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "boundary_notes": [
            "Accuracy comparison shares the exact 5000-image COCO set and COCO AP definition.",
            "The first three routes are the original YOLO11n graph; HC-CV44 is the accepted HALO mixed-precision model, so its accuracy delta includes model and precision changes, not runtime convolution kernels alone.",
            "HC-CV24 through HC-CV44 registered outputs were already byte-identical; this run directly closes the final-binary accuracy loop.",
            "Timing fields from accuracy runs are operational diagnostics and are not used as the formal speed comparison.",
        ],
    }
    paths["output_json"].parent.mkdir(parents=True, exist_ok=True)
    paths["output_json"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with paths["output_csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["route", "map50_95", "map50", "map75", "source_kind"])
        writer.writeheader()
        for row in route_rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})

    lines = [
        "# HC-COCO-VAL2017-FOUR-R1 正式准确率结果",
        "",
        f"状态：`{status}`。COCO val2017 全量 5,000 张；stock NCNN 不进入正式比较。",
        "",
        "| 路线 | mAP50-95 | mAP50 | mAP75 | 证据类型 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in route_rows:
        lines.append(
            f"| {row['route']} | {row['map50_95']:.9f} | {row['map50']:.9f} | "
            f"{row['map75']:.9f} | {row['source_kind']} |"
        )
    lines.extend(
        [
            "",
            "## HC-CV44 最终运行时复验",
            "",
            f"- 参考 mAP50-95：`{reference_map:.12f}`。",
            f"- 本次直接复验：`{current_map:.12f}`。",
            f"- 差值：`{reference_delta:+.12f}`；预注册容差：`±{args.reference_atol}`。",
            f"- 预测数：`{len(predictions)}`。",
            "",
            "前三条路线与 HC-CV44 共享同一 COCO val2017 5,000 图集合和 COCO AP 定义；但 HC-CV44 使用自研 HALO 图与 mixed INT8/FP16，因此跨模型精度差包含模型/量化变化，不能归因给运行时卷积内核。准确率运行中的耗时只作诊断，不替代统一速度实验。",
        ]
    )
    paths["output_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "map50_95": current_map, "reference_delta": reference_delta}, ensure_ascii=False))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
