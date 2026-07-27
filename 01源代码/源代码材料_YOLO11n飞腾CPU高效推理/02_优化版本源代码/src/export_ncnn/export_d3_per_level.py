from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.d3_per_level_regmax_probe import (  # noqa: E402
    install_per_level_detect_patch,
    parse_perlevel_rp_ranges,
    parse_regmaxes,
    profile_name,
    set_per_level_env,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export D3 per-level RegMax candidate to ONNX/NCNN")
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", default="d3_perlevel_pl_i_img576")
    parser.add_argument("--profile", default="pl_i")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--formats", default="onnx,ncnn")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument(
        "--perlevel-rp-ranges",
        default="",
        help="Optional decoded DFL range per detection level, e.g. 0,15,15.",
    )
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


def copy_onnx(exported: Path, output: Path, force: bool) -> Dict[str, Any]:
    if output.exists() and not force:
        return {"status": "cached", "path": str(output)}
    output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output.resolve():
        shutil.copy2(exported, output)
    return {"status": "exported", "path": str(output), "source": str(exported)}


def copy_ncnn(exported: Path, output_dir: Path, force: bool) -> Dict[str, Any]:
    required = ["model.ncnn.param", "model.ncnn.bin"]
    if output_dir.exists() and not force and all((output_dir / name).exists() for name in required):
        return {"status": "cached", "path": str(output_dir)}
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(exported, output_dir)
    missing = [name for name in required if not (output_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"NCNN export missing files in {output_dir}: {missing}")
    metadata = output_dir / "metadata.yaml"
    if not metadata.exists():
        metadata.write_text("task: detect\nformat: ncnn\nsource: d3_per_level_export\n", encoding="utf-8")
    return {"status": "exported", "path": str(output_dir), "source": str(exported)}


def export_model(args: argparse.Namespace) -> Dict[str, Any]:
    from ultralytics import YOLO
    import torch

    regmaxes = parse_regmaxes(args.profile)
    rp_ranges = parse_perlevel_rp_ranges(args.perlevel_rp_ranges, regmaxes, args.rp_range)
    set_per_level_env(regmaxes, args.rp_range, rp_ranges)
    install_per_level_detect_patch(regmaxes)

    model_path = Path(args.model)
    model = YOLO(str(model_path))
    head = model.model.model[-1]
    alias_removed = False
    if hasattr(head, "dfls") and hasattr(head, "dfl"):
        # The compatibility alias points to dfls[0]. PNNX may leave that alias as
        # an unsupported nn.Conv2d module. The per-level forward uses dfls[i],
        # so replacing the alias is export-safe and keeps inference unchanged.
        head.dfl = torch.nn.Identity()
        alias_removed = True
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

    short = profile_name(args.profile, regmaxes)
    return {
        "timestamp": time.strftime("%F %T"),
        "model": str(model_path),
        "name": args.name,
        "profile": short,
        "regmaxes": "/".join(str(x) for x in regmaxes),
        "rp_range": args.rp_range,
        "perlevel_rp_ranges": ",".join(f"{x:g}" for x in rp_ranges),
        "imgsz": args.imgsz,
        "device": args.device,
        "formats": formats,
        "export_cleanup": {"dfl_alias_replaced_with_identity": alias_removed},
        "exports": exports,
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 Per-Level RegMax Export",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Model: `{report['model']}`",
        f"- Name: `{report['name']}`",
        f"- Profile: `{report['profile']}`",
        f"- RegMaxes P3/P4/P5: `{report['regmaxes']}`",
        f"- RP range: `{report['rp_range']}`",
        f"- RP ranges P3/P4/P5: `{report.get('perlevel_rp_ranges', report['rp_range'])}`",
        f"- ImgSz: `{report['imgsz']}`",
        f"- Device: `{report['device']}`",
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

