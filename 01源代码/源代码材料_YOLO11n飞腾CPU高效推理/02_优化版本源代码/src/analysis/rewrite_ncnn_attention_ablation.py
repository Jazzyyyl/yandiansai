from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List


VARIANTS = {
    "local_only": {
        "target": "add_7",
        "replacement": "Split                    add_7                    1 1 141 142",
        "description": "Remove MatMul/Softmax attention output and keep only the depthwise local mixer branch before conv_38.",
        "removed_path": "matmul_175,mul_6,softmax_1,matmultransb_0,reshape_167 contribution",
    },
    "residual_only": {
        "target": "add_8",
        "replacement": "Split                    add_8                    1 1 125 144",
        "description": "Bypass the whole attention branch and pass the residual input directly to the next block.",
        "removed_path": "conv_37,attention,convdw_180,conv_38 contribution",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rewrite YOLO11n NCNN attention/C2PSA block into ablation variants.")
    parser.add_argument("--src-param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--src-bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--src-dir", default="models/ncnn/yolo11n_ultralytics_ncnn_model")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json", default="")
    return parser.parse_args()


def layer_name(line: str) -> str:
    parts = line.split()
    return parts[1] if len(parts) >= 2 else ""


def copy_auxiliary_files(src_dir: Path, out_dir: Path) -> None:
    for name in ("metadata.yaml", "model_ncnn.py"):
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)


def rewrite_param(src_param: Path, out_param: Path, variant: str) -> Dict[str, Any]:
    spec = VARIANTS[variant]
    lines = src_param.read_text(encoding="utf-8", errors="ignore").splitlines()
    changed = 0
    original = ""
    out_lines: List[str] = []
    for line in lines:
        if layer_name(line) == spec["target"]:
            original = line
            out_lines.append(spec["replacement"])
            changed += 1
        else:
            out_lines.append(line)
    if changed != 1:
        raise RuntimeError(f"expected exactly one target layer {spec['target']}, changed={changed}")
    out_param.parent.mkdir(parents=True, exist_ok=True)
    out_param.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "target_layer": spec["target"],
        "original_line": original,
        "replacement_line": spec["replacement"],
        "description": spec["description"],
        "removed_path": spec["removed_path"],
    }


def main() -> None:
    args = parse_args()
    src_param = Path(args.src_param)
    src_bin = Path(args.src_bin)
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_param = out_dir / "model.ncnn.param"
    out_bin = out_dir / "model.ncnn.bin"

    rewrite = rewrite_param(src_param, out_param, args.variant)
    shutil.copy2(src_bin, out_bin)
    copy_auxiliary_files(src_dir, out_dir)

    report = {
        "timestamp": time.strftime("%F %T"),
        "variant": args.variant,
        "src_param": str(src_param),
        "src_bin": str(src_bin),
        "out_dir": str(out_dir),
        "out_param": str(out_param),
        "out_bin": str(out_bin),
        **rewrite,
    }
    json_path = Path(args.json) if args.json else Path("results/json") / f"rewrite_ncnn_attention_{args.variant}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"attention rewrite json: {json_path}")
    print(f"variant: {args.variant}")
    print(f"out dir: {out_dir}")


if __name__ == "__main__":
    main()

