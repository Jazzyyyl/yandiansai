from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


COCO80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]
LEVELS = ((12, True, 8), (12, True, 16), (16, False, 32))
DECODED_RANGE = 15.0
RESIDUAL_ALPHA = 0.5
CLASSES = 80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a packed HALO-Core NCNN graph directly on COCO val2017"
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--param", required=True)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--annotations", default="")
    parser.add_argument("--report", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--reference-report", default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--affinity", default="0-7")
    parser.add_argument("--packing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--precision", choices=("fp32", "default"), default="fp32")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--topk", type=int, default=1000)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--progress", type=int, default=100)
    parser.add_argument("--map-min", type=float, default=0.0)
    parser.add_argument("--max-map-drop", type=float, default=0.003)
    parser.add_argument("--agnostic-nms", action="store_true")
    parser.add_argument(
        "--multi-label",
        action="store_true",
        help="Retain every class above confidence per anchor, matching Ultralytics COCO validation.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_predictions(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if path.name.endswith(".json.gz"):
        path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    elif path.suffix == ".json":
        path.write_bytes(payload)
    else:
        raise ValueError("--predictions must end in .json or .json.gz")


def cpu_indices(specification: str) -> list[int]:
    result: list[int] = []
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            first, last = (int(value) for value in item.split("-", 1))
            result.extend(range(first, last + 1))
        else:
            result.append(int(item))
    return sorted(set(result))


def governors(cpus: Sequence[int]) -> dict[str, str]:
    result: dict[str, str] = {}
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
        result[str(cpu)] = path.read_text(encoding="utf-8").strip()
    return result


def resolve_data(data_yaml: Path, annotations_arg: str, limit: int) -> tuple[Path, list[Path], dict[str, Any]]:
    import yaml

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_root = Path(str(data.get("path", data_yaml.parent)))
    root = raw_root if raw_root.is_absolute() else (data_yaml.parent / raw_root).resolve()
    raw_val = Path(str(data["val"]))
    val_path = raw_val if raw_val.is_absolute() else root / raw_val
    if val_path.is_dir():
        images = sorted(
            path for path in val_path.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
    elif val_path.is_file():
        images = []
        for line in val_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if item:
                candidate = Path(item)
                images.append(candidate if candidate.is_absolute() else root / candidate)
    else:
        raise FileNotFoundError(f"validation image path does not exist: {val_path}")
    if limit > 0:
        images = images[:limit]
    if not images:
        raise ValueError("validation image set is empty")
    annotations = Path(annotations_arg) if annotations_arg else root / "annotations" / "instances_val2017.json"
    annotations = annotations.resolve()
    if not annotations.exists():
        raise FileNotFoundError(annotations)
    coco = json.loads(annotations.read_text(encoding="utf-8"))
    records = {Path(str(item["file_name"])).name: item for item in coco.get("images", [])}
    missing = [path.name for path in images if path.name not in records]
    if missing:
        raise KeyError(f"{len(missing)} validation images are absent from annotations; first={missing[0]}")
    return annotations, images, records


def preprocess(image_bgr: Any, size: int) -> tuple[Any, float, tuple[float, float]]:
    import cv2
    import numpy as np

    height, width = image_bgr.shape[:2]
    gain = min(float(size) / height, float(size) / width)
    new_width = int(round(width * gain))
    new_height = int(round(height * gain))
    pad_x = (size - new_width) / 2.0
    pad_y = (size - new_height) / 2.0
    if (new_width, new_height) != (width, height):
        image_bgr = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    image_bgr = cv2.copyMakeBorder(
        image_bgr,
        int(round(pad_y - 0.1)),
        int(round(pad_y + 0.1)),
        int(round(pad_x - 0.1)),
        int(round(pad_x + 0.1)),
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(image_bgr[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
    return tensor, gain, (pad_x, pad_y)


def unpack_levels(packed: Any, size: int) -> list[Any]:
    import numpy as np

    flat = np.asarray(packed, dtype=np.float32).reshape(-1)
    expected = 0
    shapes: list[tuple[int, int]] = []
    for regmax, residual, stride in LEVELS:
        side = size // stride
        channels = 4 * regmax + (4 if residual else 0) + CLASSES
        shapes.append((channels, side))
        expected += channels * side * side
    if flat.size != expected:
        raise ValueError(f"packed output has {flat.size} elements, expected {expected}")
    levels = []
    offset = 0
    for channels, side in shapes:
        count = channels * side * side
        levels.append(flat[offset : offset + count].reshape(channels, side * side))
        offset += count
    return levels


def decode_packed(
    packed: Any,
    size: int,
    confidence: float,
    topk: int,
    multi_label: bool = False,
) -> tuple[Any, Any, Any, Any, Any, dict[str, int]]:
    import numpy as np

    levels = unpack_levels(packed, size)
    threshold = math.log(confidence / max(1.0 - confidence, 1e-8))
    candidate_levels: list[Any] = []
    candidate_anchors: list[Any] = []
    candidate_classes: list[Any] = []
    candidate_logits: list[Any] = []
    for level_index, (level, (regmax, residual, _stride)) in enumerate(zip(levels, LEVELS)):
        class_offset = 4 * regmax + (4 if residual else 0)
        class_logits = level[class_offset:]
        if multi_label:
            classes, anchors = np.nonzero(class_logits > threshold)
            classes = classes.astype(np.int32, copy=False)
            anchors = anchors.astype(np.int32, copy=False)
            logits = class_logits[classes, anchors]
            count = int(len(logits))
            selected = slice(None)
        else:
            classes = np.argmax(class_logits, axis=0).astype(np.int32, copy=False)
            anchors = np.arange(level.shape[1], dtype=np.int32)
            logits = class_logits[classes, anchors]
            selected = logits > threshold
            count = int(selected.sum())
        if count:
            candidate_levels.append(np.full(count, level_index, dtype=np.int32))
            candidate_anchors.append(anchors[selected])
            candidate_classes.append(classes[selected])
            candidate_logits.append(logits[selected].astype(np.float32, copy=False))
    if not candidate_logits:
        empty_float = np.zeros((0,), dtype=np.float32)
        empty_int = np.zeros((0,), dtype=np.int32)
        return (
            np.zeros((0, 4), dtype=np.float32), empty_float, empty_int, empty_int, empty_int,
            {"confidence_candidates": 0, "retained_candidates": 0, "dfl_decodes": 0},
        )
    level_ids = np.concatenate(candidate_levels)
    anchors = np.concatenate(candidate_anchors)
    classes = np.concatenate(candidate_classes)
    logits = np.concatenate(candidate_logits)
    order = np.lexsort((classes, anchors, level_ids, -logits))
    if topk > 0:
        order = order[:topk]
    level_ids = level_ids[order]
    anchors = anchors[order]
    classes = classes[order]
    logits = logits[order]
    boxes = np.empty((len(order), 4), dtype=np.float32)
    for level_index, (level, (regmax, residual, stride)) in enumerate(zip(levels, LEVELS)):
        positions = np.flatnonzero(level_ids == level_index)
        if not len(positions):
            continue
        selected_anchors = anchors[positions]
        distributions = np.take(
            level[: 4 * regmax].reshape(4, regmax, -1), selected_anchors, axis=2
        )
        shifted = distributions - distributions.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted).astype(np.float32, copy=False)
        bins = np.arange(regmax, dtype=np.float32) * np.float32(DECODED_RANGE / (regmax - 1))
        distances = (exponentials * bins[None, :, None]).sum(axis=1) / exponentials.sum(axis=1)
        if residual:
            residuals = np.take(level[4 * regmax : 4 * regmax + 4], selected_anchors, axis=1)
            distances += np.float32(RESIDUAL_ALPHA * DECODED_RANGE / (regmax - 1)) * np.tanh(residuals)
        distances = np.maximum(distances, np.float32(0.0))
        side = size // stride
        grid_x = selected_anchors % side
        grid_y = selected_anchors // side
        anchor_x = grid_x.astype(np.float32) + np.float32(0.5)
        anchor_y = grid_y.astype(np.float32) + np.float32(0.5)
        boxes[positions, 0] = (anchor_x - distances[0]) * stride
        boxes[positions, 1] = (anchor_y - distances[1]) * stride
        boxes[positions, 2] = (anchor_x + distances[2]) * stride
        boxes[positions, 3] = (anchor_y + distances[3]) * stride
    scores = (np.float32(1.0) / (np.float32(1.0) + np.exp(-logits))).astype(np.float32, copy=False)
    return boxes, scores, classes, level_ids, anchors, {
        "confidence_candidates": int(sum(len(item) for item in candidate_logits)),
        "retained_candidates": int(len(order)),
        "dfl_decodes": int(len(order)),
    }


def nms(
    boxes: Any,
    scores: Any,
    classes: Any,
    level_ids: Any,
    anchors: Any,
    threshold: float,
    max_det: int,
    agnostic: bool,
) -> Any:
    import numpy as np

    if not len(scores):
        return np.zeros((0,), dtype=np.int64)
    order = np.lexsort((anchors, level_ids, -scores))
    kept: list[int] = []
    while len(order) and len(kept) < max_det:
        current = int(order[0])
        kept.append(current)
        remaining = order[1:]
        if not len(remaining):
            break
        x1 = np.maximum(boxes[current, 0], boxes[remaining, 0])
        y1 = np.maximum(boxes[current, 1], boxes[remaining, 1])
        x2 = np.minimum(boxes[current, 2], boxes[remaining, 2])
        y2 = np.minimum(boxes[current, 3], boxes[remaining, 3])
        intersection = np.maximum(np.float32(0.0), x2 - x1) * np.maximum(np.float32(0.0), y2 - y1)
        current_area = max(0.0, float(boxes[current, 2] - boxes[current, 0])) * max(
            0.0, float(boxes[current, 3] - boxes[current, 1])
        )
        remaining_area = np.maximum(np.float32(0.0), boxes[remaining, 2] - boxes[remaining, 0]) * np.maximum(
            np.float32(0.0), boxes[remaining, 3] - boxes[remaining, 1]
        )
        overlaps = intersection / (current_area + remaining_area - intersection + np.float32(1e-7))
        same_class = np.ones(len(remaining), dtype=bool) if agnostic else classes[remaining] == classes[current]
        order = remaining[~(same_class & (overlaps > threshold))]
    return np.asarray(kept, dtype=np.int64)


def scale_boxes(boxes: Any, gain: float, pad: tuple[float, float], shape: tuple[int, int]) -> Any:
    import numpy as np

    result = boxes.astype(np.float32, copy=True)
    result[:, [0, 2]] -= np.float32(pad[0])
    result[:, [1, 3]] -= np.float32(pad[1])
    result /= np.float32(gain)
    height, width = shape
    result[:, [0, 2]] = result[:, [0, 2]].clip(0, width)
    result[:, [1, 3]] = result[:, [1, 3]].clip(0, height)
    return result


def summarize(values: Iterable[float]) -> dict[str, float | int]:
    import numpy as np

    array = np.asarray(list(values), dtype=np.float64)
    if not array.size:
        return {"samples": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "samples": int(array.size),
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
    }


def reference_map(path: Path) -> float:
    value = json.loads(path.read_text(encoding="utf-8"))
    candidates = (
        value.get("metrics", {}).get("map50_95"),
        value.get("coco", {}).get("map50_95"),
        value.get("map50_95"),
        value.get("map5095"),
    )
    for candidate in candidates:
        if candidate is not None:
            return float(candidate)
    raise KeyError(f"cannot find mAP50-95 in reference report: {path}")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def main() -> None:
    args = parse_args()
    if args.imgsz != 640:
        raise ValueError("the registered HALO-Core packed layout is fixed to 640x640")
    if not 0.0 < args.conf < 1.0:
        raise ValueError("--conf must be between zero and one")
    paths = {
        "param": Path(args.param).resolve(),
        "bin": Path(args.bin).resolve(),
        "data": Path(args.data).resolve(),
    }
    if args.reference_report:
        paths["reference_report"] = Path(args.reference_report).resolve()
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)
    report_path = Path(args.report).resolve()
    predictions_path = Path(args.predictions).resolve()
    if report_path == predictions_path:
        raise ValueError("--report and --predictions must be different immutable paths")
    for path in (report_path, predictions_path):
        if args.experiment_id not in path.name:
            raise ValueError(
                f"immutable output filename must contain experiment ID {args.experiment_id!r}: {path}"
            )
    for path in (report_path, predictions_path):
        if path.exists():
            raise FileExistsError(f"immutable output already exists: {path}")

    import cv2
    import ncnn
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cpus = cpu_indices(args.affinity)
    os.sched_setaffinity(0, cpus)
    governor_values = governors(cpus)
    if set(governor_values.values()) != {"performance"}:
        raise RuntimeError(f"CPU governor gate failed: {governor_values}")
    annotations, images, records = resolve_data(paths["data"], args.annotations, args.limit)

    net = ncnn.Net()
    net.opt.num_threads = args.threads
    net.opt.use_packing_layout = bool(args.packing)
    if args.precision == "fp32":
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_arithmetic = False
        net.opt.use_bf16_storage = False
    if net.load_param(str(paths["param"])) != 0 or net.load_model(str(paths["bin"])) != 0:
        raise RuntimeError("failed to load NCNN param/bin")
    input_names = list(net.input_names())
    output_names = list(net.output_names())
    if input_names != ["in0"] or output_names != ["out0"]:
        raise ValueError(f"unexpected NCNN IO names: inputs={input_names}, outputs={output_names}")

    predictions: list[dict[str, Any]] = []
    image_ids: list[int] = []
    timings = {"read": [], "preprocess": [], "inference": [], "postprocess": []}
    candidate_totals = {"confidence_candidates": 0, "retained_candidates": 0, "dfl_decodes": 0, "kept": 0}
    first_input_sha256 = ""
    started = time.perf_counter()
    for index, image_path in enumerate(images, start=1):
        phase = time.perf_counter()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"failed to read image: {image_path}")
        timings["read"].append((time.perf_counter() - phase) * 1000.0)
        original_shape = image.shape[:2]

        phase = time.perf_counter()
        tensor, gain, pad = preprocess(image, args.imgsz)
        if not first_input_sha256:
            first_input_sha256 = hashlib.sha256(tensor.tobytes()).hexdigest()
        timings["preprocess"].append((time.perf_counter() - phase) * 1000.0)

        phase = time.perf_counter()
        with net.create_extractor() as extractor:
            if extractor.input("in0", ncnn.Mat(tensor)) != 0:
                raise RuntimeError("failed to bind NCNN input in0")
            output_code, output = extractor.extract("out0")
            if output_code != 0:
                raise RuntimeError(f"failed to extract NCNN out0: {output_code}")
            packed = np.array(output, dtype=np.float32, copy=True)
        timings["inference"].append((time.perf_counter() - phase) * 1000.0)

        phase = time.perf_counter()
        boxes, scores, classes, level_ids, anchors, counts = decode_packed(
            packed, args.imgsz, args.conf, args.topk, args.multi_label
        )
        keep = nms(
            boxes, scores, classes, level_ids, anchors, args.iou, args.max_det, args.agnostic_nms
        )
        scaled = scale_boxes(boxes[keep], gain, pad, original_shape) if len(keep) else boxes[:0]
        record = records[image_path.name]
        image_id = int(record["id"])
        image_ids.append(image_id)
        for box, score, class_id in zip(scaled, scores[keep], classes[keep]):
            x1, y1, x2, y2 = (float(value) for value in box)
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width > 0.0 and height > 0.0:
                predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": COCO80_TO_91[int(class_id)],
                        "bbox": [x1, y1, width, height],
                        "score": float(score),
                    }
                )
        for name, value in counts.items():
            candidate_totals[name] += int(value)
        candidate_totals["kept"] += int(len(keep))
        timings["postprocess"].append((time.perf_counter() - phase) * 1000.0)
        if args.progress > 0 and (index % args.progress == 0 or index == len(images)):
            print(
                json.dumps(
                    {
                        "processed": index,
                        "images": len(images),
                        "predictions": len(predictions),
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                ),
                flush=True,
            )

    write_predictions(predictions_path, predictions)
    coco_gt = COCO(str(annotations))
    if predictions:
        coco_dt = coco_gt.loadRes(predictions)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        stats = [float(value) for value in evaluator.stats]
    else:
        stats = [0.0] * 12
    measured_map = stats[0]
    reference_value = reference_map(paths["reference_report"]) if "reference_report" in paths else None
    delta = measured_map - reference_value if reference_value is not None else None
    absolute_gate = measured_map >= args.map_min
    reference_gate = delta is None or delta >= -args.max_map_drop
    passed = absolute_gate and reference_gate and bool(np.isfinite(np.asarray(stats)).all())
    elapsed_seconds = time.perf_counter() - started
    timing_summary = {name: summarize(values) for name, values in timings.items()}
    per_image_total = [sum(items) for items in zip(*(timings[name] for name in ("preprocess", "inference", "postprocess")))]
    timing_summary["model_pipeline"] = summarize(per_image_total)
    report = {
        "schema_version": 1,
        "timestamp": time.strftime("%FT%T%z"),
        "experiment_id": args.experiment_id,
        "scope": args.scope,
        "status": "PASS" if passed else "FAIL",
        "source_commit": git_commit(),
        "model": {"param": artifact(paths["param"]), "bin": artifact(paths["bin"])},
        "data": {
            "yaml": artifact(paths["data"]),
            "annotations": artifact(annotations),
            "images": len(images),
            "image_ids_sha256": hashlib.sha256(
                ",".join(str(value) for value in image_ids).encode("ascii")
            ).hexdigest(),
            "first_preprocessed_input_sha256": first_input_sha256,
        },
        "protocol": {
            "imgsz": args.imgsz,
            "threads": args.threads,
            "affinity": args.affinity,
            "packing": bool(args.packing),
            "precision": args.precision,
            "strict_fp32": args.precision == "fp32",
            "decoder": "HALO exact heterogeneous DFL",
            "box_clipping": "after NMS while scaling detections to the original image",
            "regmaxes": [item[0] for item in LEVELS],
            "residual_levels": [item[1] for item in LEVELS],
            "strides": [item[2] for item in LEVELS],
            "confidence": args.conf,
            "nms_iou": args.iou,
            "nms_class_agnostic": args.agnostic_nms,
            "multi_label": args.multi_label,
            "candidate_semantics": (
                "all classes above confidence per anchor"
                if args.multi_label
                else "best class per anchor"
            ),
            "streaming_topk": args.topk,
            "max_det": args.max_det,
            "limit": args.limit,
        },
        "metrics": {
            "map50_95": stats[0],
            "map50": stats[1],
            "map75": stats[2],
            "map_small": stats[3],
            "map_medium": stats[4],
            "map_large": stats[5],
            "ar100": stats[8],
            "coco_stats": stats,
            "predictions": len(predictions),
        },
        "accuracy_gate": {
            "map50_95_min": args.map_min,
            "reference_report": artifact(paths["reference_report"]) if "reference_report" in paths else None,
            "reference_map50_95": reference_value,
            "delta_map50_95": delta,
            "max_allowed_drop": args.max_map_drop,
            "absolute_gate_passed": absolute_gate,
            "reference_gate_passed": reference_gate,
            "passed": passed,
        },
        "candidate_counts_per_image": {
            key: value / len(images) for key, value in candidate_totals.items()
        },
        "timing": timing_summary,
        "elapsed_seconds": elapsed_seconds,
        "artifacts": {"predictions": artifact(predictions_path)},
        "environment": {
            "hostname": platform.node(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "ncnn": getattr(ncnn, "__version__", "unknown"),
            "governors": governor_values,
            "effective_affinity": sorted(os.sched_getaffinity(0)),
        },
    }
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
