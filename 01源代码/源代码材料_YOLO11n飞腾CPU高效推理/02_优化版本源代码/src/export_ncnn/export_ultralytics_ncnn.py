from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Ultralytics YOLO model through the official NCNN/pnnx route")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-export", action="store_true")
    return parser.parse_args()


def default_export_dir(model_path: Path) -> Path:
    return model_path.with_name(model_path.stem + "_ncnn_model")


def copy_export(exported_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in exported_dir.iterdir():
        dst = output_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    model_path = Path(args.model)
    output_dir = Path(args.output_dir)
    exported_dir = default_export_dir(model_path)

    if args.force_export or not exported_dir.exists():
        model = YOLO(str(model_path))
        exported = Path(model.export(format="ncnn", imgsz=args.imgsz, device=args.device))
        exported_dir = exported if exported.exists() else exported_dir

    required = ["model.ncnn.param", "model.ncnn.bin", "metadata.yaml"]
    missing = [name for name in required if not (exported_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"NCNN export missing files in {exported_dir}: {missing}")

    if exported_dir.resolve() != output_dir.resolve():
        copy_export(exported_dir, output_dir)

    print(f"ncnn export: {output_dir}")


if __name__ == "__main__":
    main()

