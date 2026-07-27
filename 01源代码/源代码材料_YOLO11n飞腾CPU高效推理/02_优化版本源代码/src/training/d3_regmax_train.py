from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List


COCO_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train D3 YOLO11n RegMax variants on GPU")
    parser.add_argument("--regmax", type=int, required=True)
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--data", default="coco8.yaml")
    parser.add_argument("--weights", default="models/raw/yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--project", default="outputs/d3_regmax_gpu")
    parser.add_argument("--name", default="")
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--box", type=float, default=7.5)
    parser.add_argument("--cls", type=float, default=0.5)
    parser.add_argument("--dfl", type=float, default=1.5)
    parser.add_argument("--rp-range", type=float, default=0.0, help="Range-preserving DFL decoded distance max; 0 disables")
    parser.add_argument("--dfl-centers", default="", help="Optional comma/space-separated decoded DFL centers")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="")
    parser.add_argument("--md", default="")
    parser.add_argument("--keep-run", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    return parser.parse_args()


def ultralytics_root() -> Path:
    spec = importlib.util.find_spec("ultralytics")
    if not spec or not spec.submodule_search_locations:
        raise ModuleNotFoundError("ultralytics")
    return Path(list(spec.submodule_search_locations)[0]).resolve()


def source_yaml() -> Path:
    path = ultralytics_root() / "cfg/models/11/yolo11.yaml"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def ensure_regmax_patch() -> Path:
    path = ultralytics_root() / "nn/modules/head.py"
    text = path.read_text(encoding="utf-8")
    if "YOLO_DFL_REG_MAX" not in text:
        raise RuntimeError(f"Ultralytics head.py is not D3 RegMax configurable: {path}")
    return path


def ensure_rpdfl_patch() -> None:
    root = ultralytics_root()
    block = root / "nn/modules/block.py"
    loss = root / "utils/loss.py"
    missing = [str(p) for p in [block, loss] if "YOLO_DFL_RP_RANGE" not in p.read_text(encoding="utf-8")]
    if missing:
        raise RuntimeError(f"Ultralytics RP-DFL patch missing: {missing}")


def ensure_data_yaml(path: Path) -> None:
    if path.exists():
        return
    if path.name != "coco8.yaml":
        raise FileNotFoundError(path)
    root = path.parent
    lines = [
        f"path: {root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test:",
        "names:",
    ]
    for idx, name in COCO_NAMES.items():
        lines.append(f"  {idx}: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def maybe_ensure_data_yaml(raw: str) -> None:
    path = Path(raw)
    if path.suffix.lower() == ".yaml" and (path.is_absolute() or len(path.parts) > 1):
        ensure_data_yaml(path)


def ensure_weights(path: Path) -> Path:
    if path.exists():
        return path
    if path.name != "yolo11n.pt":
        raise FileNotFoundError(path)
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    source = Path("yolo11n.pt")
    if not source.exists():
        ckpt_path = getattr(model, "ckpt_path", "")
        if ckpt_path:
            source = Path(ckpt_path)
    if not source.exists():
        raise FileNotFoundError("failed to auto-download yolo11n.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != path.resolve():
        shutil.copy2(source, path)
    return path


def make_variant_yaml(regmax: int, arch_dir: Path) -> Path:
    text = source_yaml().read_text(encoding="utf-8")
    if "\nscale:" not in text:
        text = text.replace(
            "nc: 80 # number of classes",
            "nc: 80 # number of classes\nscale: n # D3 explicit nano scale",
            1,
        )
    arch_dir.mkdir(parents=True, exist_ok=True)
    path = arch_dir / f"d3_yolo11n_regmax{regmax}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def model_state_dict(model: Any) -> Dict[str, Any]:
    target = getattr(model, "model", model)
    if hasattr(target, "state_dict"):
        return target.state_dict()
    raise TypeError(f"cannot get state_dict from {type(model)}")


def load_matching_weights(model: Any, weights: Path) -> Dict[str, Any]:
    import torch
    from ultralytics import YOLO

    source = YOLO(str(weights))
    src_state = model_state_dict(source)
    dst_state = model_state_dict(model)
    matched: Dict[str, Any] = {}
    skipped: List[Dict[str, Any]] = []
    for key, value in src_state.items():
        if key in dst_state and tuple(dst_state[key].shape) == tuple(value.shape):
            matched[key] = value.detach().clone()
        else:
            skipped.append(
                {
                    "name": key,
                    "source_shape": list(value.shape) if hasattr(value, "shape") else [],
                    "target_shape": list(dst_state[key].shape) if key in dst_state and hasattr(dst_state[key], "shape") else [],
                }
            )
    dst_state.update(matched)
    model.model.load_state_dict(dst_state, strict=True)
    loaded_params = sum(int(v.numel()) for v in matched.values() if isinstance(v, torch.Tensor))
    total_params = sum(int(v.numel()) for v in dst_state.values() if isinstance(v, torch.Tensor))
    return {
        "weights": str(weights),
        "matched_tensors": len(matched),
        "skipped_tensors": len(skipped),
        "loaded_params": loaded_params,
        "total_params": total_params,
        "loaded_param_ratio": loaded_params / total_params if total_params else 0.0,
        "skipped": skipped,
    }


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "variant",
        "regmax",
        "rp_range",
        "dfl_centers",
        "imgsz",
        "epochs",
        "batch",
        "device",
        "box",
        "cls",
        "dfl",
        "status",
        "train_seconds",
        "matched_tensors",
        "skipped_tensors",
        "loaded_param_ratio",
        "init_pt",
        "last_pt",
        "best_pt",
        "run_dir",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    transfer = report.get("transfer", {})
    lines = [
        "# D3 RegMax GPU Training Smoke",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Result",
        "",
        f"- Variant: `{report['variant']}`",
        f"- Status: `{report['status']}`",
        f"- RegMax: `{report['regmax']}`",
        f"- RP range: `{report.get('rp_range', 0.0)}`",
        f"- DFL centers: `{report.get('dfl_centers', '')}`",
        f"- ImgSz: `{report['imgsz']}`",
        f"- Epochs: `{report['epochs']}`",
        f"- Device: `{report['device']}`",
        f"- Train seconds: `{report.get('train_seconds', 0.0):.1f}`",
        "",
        "## Partial Load",
        "",
        f"- Source weights: `{transfer.get('weights', '')}`",
        f"- Matched tensors: `{transfer.get('matched_tensors', 0)}`",
        f"- Skipped tensors: `{transfer.get('skipped_tensors', 0)}`",
        f"- Loaded parameter ratio: `{transfer.get('loaded_param_ratio', 0.0):.4f}`",
        "",
        "## Artifacts",
        "",
        f"- Init checkpoint: `{report.get('init_pt', '')}`",
        f"- Last checkpoint: `{report.get('last_pt', '')}`",
        f"- Best checkpoint: `{report.get('best_pt', '')}`",
        f"- Transfer report: `{report.get('transfer_json', '')}`",
    ]
    if report.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{report['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def safe_unlink_tree(path: Path, keep: bool) -> None:
    if path.exists() and not keep:
        shutil.rmtree(path)


def main() -> None:
    args = parse_args()
    os.environ["YOLO_DFL_REG_MAX"] = str(args.regmax)
    if args.dfl_centers.strip():
        centers = [x for x in args.dfl_centers.replace(",", " ").split() if x.strip()]
        if len(centers) != int(args.regmax):
            raise ValueError(f"--dfl-centers length {len(centers)} != regmax {args.regmax}")
        os.environ["YOLO_DFL_CENTERS"] = " ".join(centers)
    else:
        os.environ.pop("YOLO_DFL_CENTERS", None)
    if args.rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(args.rp_range)
    else:
        os.environ.pop("YOLO_DFL_RP_RANGE", None)
    head_path = ensure_regmax_patch()
    if args.rp_range > 0 or args.dfl_centers.strip():
        ensure_rpdfl_patch()
    maybe_ensure_data_yaml(args.data)
    weights = ensure_weights(Path(args.weights))
    yaml_path = make_variant_yaml(args.regmax, Path(args.arch_dir))
    rp_tag = f"_rp{args.rp_range:g}" if args.rp_range > 0 else ""
    name = args.name or f"d3_regmax{args.regmax}{rp_tag}_img{args.imgsz}_e{args.epochs}"
    project = Path(args.project)
    run_dir = project / name
    init_dir = project / "_init"
    init_dir.mkdir(parents=True, exist_ok=True)
    init_pt = init_dir / f"{name}_partial_init.pt"
    out_json = Path(args.json or f"results/json/{name}_gpu_train.json")
    out_csv = Path(args.csv or "results/raw_csv/d3_regmax_gpu_train.csv")
    out_md = Path(args.md or f"docs/report/{name}_gpu_train.md")

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "variant": f"d3_yolo11n_regmax{args.regmax}{'_rpdfl' if args.rp_range > 0 else ''}",
        "regmax": args.regmax,
        "rp_range": args.rp_range,
        "dfl_centers": args.dfl_centers,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "box": args.box,
        "cls": args.cls,
        "dfl": args.dfl,
        "data": args.data,
        "weights": str(weights),
        "yaml": str(yaml_path),
        "head_py": str(head_path),
        "status": "pending",
        "error": "",
    }
    try:
        from ultralytics import YOLO

        model = YOLO(str(yaml_path))
        transfer = load_matching_weights(model, weights)
        report["transfer"] = transfer
        transfer_json = Path("results/json") / f"{name}_transfer_report.json"
        save_json(transfer_json, transfer)
        report["transfer_json"] = str(transfer_json)
        if getattr(model, "ckpt", None) is None:
            model.ckpt = {}
        model.save(str(init_pt))
        report["init_pt"] = str(init_pt)

        if not args.no_train:
            safe_unlink_tree(run_dir, args.keep_run)
            started = time.perf_counter()
            trainer = YOLO(str(init_pt))
            trainer.train(
                data=args.data,
                imgsz=args.imgsz,
                epochs=args.epochs,
                batch=args.batch,
                workers=args.workers,
                device=args.device,
                project=str(project),
                name=name,
                exist_ok=True,
                pretrained=False,
                val=False,
                plots=False,
                save=True,
                seed=args.seed,
                deterministic=True,
                amp=True,
                patience=args.patience,
                box=args.box,
                cls=args.cls,
                dfl=args.dfl,
                verbose=False,
            )
            report["train_seconds"] = time.perf_counter() - started
        else:
            report["train_seconds"] = 0.0

        report["run_dir"] = str(run_dir)
        report["last_pt"] = str(run_dir / "weights" / "last.pt")
        report["best_pt"] = str(run_dir / "weights" / "best.pt")
        if not args.no_train and not Path(report["last_pt"]).exists():
            raise FileNotFoundError(report["last_pt"])
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)

    save_json(out_json, report)
    row = {
        "timestamp": report["timestamp"],
        "variant": report["variant"],
        "regmax": args.regmax,
        "rp_range": args.rp_range,
        "dfl_centers": args.dfl_centers,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "box": args.box,
        "cls": args.cls,
        "dfl": args.dfl,
        "status": report["status"],
        "train_seconds": report.get("train_seconds", 0.0),
        "matched_tensors": report.get("transfer", {}).get("matched_tensors", 0),
        "skipped_tensors": report.get("transfer", {}).get("skipped_tensors", 0),
        "loaded_param_ratio": report.get("transfer", {}).get("loaded_param_ratio", 0.0),
        "init_pt": report.get("init_pt", ""),
        "last_pt": report.get("last_pt", ""),
        "best_pt": report.get("best_pt", ""),
        "run_dir": report.get("run_dir", ""),
        "error": report.get("error", ""),
    }
    append_csv(out_csv, row)
    write_md(out_md, report)
    print(json.dumps({"status": report["status"], "json": str(out_json), "md": str(out_md)}, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

