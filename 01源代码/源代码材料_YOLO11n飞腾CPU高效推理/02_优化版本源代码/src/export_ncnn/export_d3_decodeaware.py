from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export D3 DecodeAware DFL candidate with fixed center metadata")
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", default="d3_decodeaware9_ft20_img576")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--formats", default="onnx,ncnn")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--regmax", type=int, default=12)
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--dfl-centers", default="0,1,2,3,4,5,6,7,8,9,12,15")
    parser.add_argument("--onnx-dir", default="models/onnx/d3")
    parser.add_argument("--ncnn-dir", default="models/ncnn/d3")
    parser.add_argument("--json", default="")
    parser.add_argument("--md", default="")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def parse_formats(raw: str) -> List[str]:
    formats = [x.strip().lower() for x in raw.split(",") if x.strip()]
    allowed = {"onnx", "ncnn"}
    bad = [x for x in formats if x not in allowed]
    if bad:
        raise ValueError(f"unsupported export formats: {bad}")
    return formats


def configure_decodeaware_env(args: argparse.Namespace) -> Dict[str, str]:
    centers = [x for x in args.dfl_centers.replace(",", " ").split() if x.strip()]
    if len(centers) != int(args.regmax):
        raise ValueError(f"--dfl-centers length {len(centers)} != regmax {args.regmax}")
    os.environ["YOLO_DFL_REG_MAX"] = str(args.regmax)
    os.environ["YOLO_DFL_RP_RANGE"] = str(args.rp_range)
    os.environ["YOLO_DFL_CENTERS"] = " ".join(centers)
    return {
        "YOLO_DFL_REG_MAX": os.environ["YOLO_DFL_REG_MAX"],
        "YOLO_DFL_RP_RANGE": os.environ["YOLO_DFL_RP_RANGE"],
        "YOLO_DFL_CENTERS": os.environ["YOLO_DFL_CENTERS"],
    }


def parse_centers(raw: str, regmax: int) -> List[float]:
    centers = [float(x) for x in raw.replace(",", " ").split() if x.strip()]
    if len(centers) != regmax:
        raise ValueError(f"--dfl-centers length {len(centers)} != regmax {regmax}")
    return centers


def tensor_values(tensor: Any) -> List[float]:
    try:
        return [float(x) for x in tensor.detach().flatten().cpu().tolist()]
    except Exception:
        return []


def force_dfl_centers(model: Any, centers: Sequence[float]) -> Dict[str, Any]:
    import torch

    patched: List[Dict[str, Any]] = []
    for name, module in model.model.named_modules():
        conv = getattr(module, "conv", None)
        weight = getattr(conv, "weight", None)
        if weight is None:
            continue
        if tuple(weight.shape) != (1, len(centers), 1, 1):
            continue
        module_name = module.__class__.__name__
        if module_name != "DFL" and ".dfl" not in name.lower() and not name.lower().endswith("dfl"):
            continue
        before = tensor_values(weight)
        center_tensor = torch.tensor(centers, dtype=weight.dtype, device=weight.device).view(1, len(centers), 1, 1)
        with torch.no_grad():
            weight.copy_(center_tensor)
        weight.requires_grad_(False)
        patched.append(
            {
                "module": name,
                "class": module_name,
                "shape": list(weight.shape),
                "before": before,
                "after": tensor_values(weight),
            }
        )
    if not patched:
        raise RuntimeError("no DFL conv weight was patched; model structure does not expose a matching DFL module")
    return {"patched": patched}


def ensure_patches() -> None:
    from src.training.d3_regmax_train import ensure_regmax_patch, ensure_rpdfl_patch

    ensure_regmax_patch()
    ensure_rpdfl_patch()


def copy_onnx(exported: Path, output: Path, force: bool) -> Dict[str, Any]:
    if output.exists() and not force:
        return {"status": "cached", "path": str(output)}
    output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output.resolve():
        shutil.copy2(exported, output)
    return {"status": "exported", "path": str(output), "source": str(exported)}


def copy_ncnn(exported: Path, output_dir: Path, force: bool) -> Dict[str, Any]:
    required = ["model.ncnn.param", "model.ncnn.bin", "metadata.yaml"]
    if output_dir.exists() and not force and all((output_dir / name).exists() for name in required):
        return {"status": "cached", "path": str(output_dir)}
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(exported, output_dir)
    missing = [name for name in required if not (output_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"NCNN export missing files in {output_dir}: {missing}")
    return {"status": "exported", "path": str(output_dir), "source": str(exported)}


def export_model(args: argparse.Namespace) -> Dict[str, Any]:
    env = configure_decodeaware_env(args)
    ensure_patches()

    from ultralytics import YOLO

    model_path = Path(args.model)
    model = YOLO(str(model_path))
    centers = parse_centers(args.dfl_centers, int(args.regmax))
    dfl_patch = force_dfl_centers(model, centers)
    formats = parse_formats(args.formats)
    exports: Dict[str, Any] = {}

    for fmt in formats:
        try:
            if fmt == "onnx":
                output = Path(args.onnx_dir) / f"{args.name}.onnx"
                if output.exists() and not args.force:
                    exports[fmt] = {"status": "cached", "path": str(output)}
                    continue
                exported = Path(
                    model.export(
                        format="onnx",
                        imgsz=args.imgsz,
                        device=args.device,
                        dynamic=False,
                        simplify=True,
                        opset=12,
                    )
                )
                exports[fmt] = copy_onnx(exported, output, args.force)
            elif fmt == "ncnn":
                output_dir = Path(args.ncnn_dir) / f"{args.name}_ncnn_model"
                if output_dir.exists() and not args.force and (output_dir / "model.ncnn.param").exists():
                    exports[fmt] = {"status": "cached", "path": str(output_dir)}
                    continue
                exported = Path(model.export(format="ncnn", imgsz=args.imgsz, device=args.device))
                exports[fmt] = copy_ncnn(exported, output_dir, args.force)
        except Exception as exc:
            exports[fmt] = {"status": "failed", "error": repr(exc)}

    return {
        "timestamp": time.strftime("%F %T"),
        "model": str(model_path),
        "name": args.name,
        "imgsz": args.imgsz,
        "device": args.device,
        "env": env,
        "dfl_center_patch": dfl_patch,
        "formats": formats,
        "exports": exports,
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 DecodeAware Export",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Model: `{report['model']}`",
        f"- Name: `{report['name']}`",
        f"- ImgSz: `{report['imgsz']}`",
        f"- Device: `{report['device']}`",
        f"- RegMax: `{report['env']['YOLO_DFL_REG_MAX']}`",
        f"- RP range: `{report['env']['YOLO_DFL_RP_RANGE']}`",
        f"- DFL centers: `{report['env']['YOLO_DFL_CENTERS']}`",
        f"- DFL center patch count: `{len(report.get('dfl_center_patch', {}).get('patched', []))}`",
        "",
        "## Exports",
        "",
        "| Format | Status | Path | Error |",
        "|---|---|---|---|",
    ]
    for fmt, item in report["exports"].items():
        lines.append(f"| `{fmt}` | `{item.get('status', '')}` | `{item.get('path', '')}` | `{item.get('error', '')}` |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = export_model(args)
    out_json = Path(args.json or f"results/json/{args.name}_export.json")
    out_md = Path(args.md or f"docs/report/{args.name}_export.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(out_md, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    failed = [fmt for fmt, item in report["exports"].items() if item.get("status") == "failed"]
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

