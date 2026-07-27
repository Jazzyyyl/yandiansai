from __future__ import annotations

import argparse
import json
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch embedded DFL center weights in exported ONNX/NCNN artifacts")
    parser.add_argument("--src-onnx", default="models/onnx/d3/d3_decodeaware9_ft20_img576.onnx")
    parser.add_argument("--src-ncnn-dir", default="models/ncnn/d3/d3_decodeaware9_ft20_img576_ncnn_model")
    parser.add_argument("--name", default="d3_decodeaware9_centerpatched_traincenters_img576")
    parser.add_argument("--onnx-dir", default="models/onnx/d3")
    parser.add_argument("--ncnn-dir", default="models/ncnn/d3")
    parser.add_argument("--from-centers", default="0 1 2 3 4 5 6 7 8 9 10 11")
    parser.add_argument("--to-centers", default="0 1 2 3 4 5 6 7 8 9 12 15")
    parser.add_argument("--regmax", type=int, default=12)
    parser.add_argument("--json", default="")
    parser.add_argument("--md", default="")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def parse_centers(raw: str, regmax: int) -> List[float]:
    values = [float(x) for x in raw.replace(",", " ").split() if x.strip()]
    if len(values) != regmax:
        raise ValueError(f"center count {len(values)} != regmax {regmax}: {raw}")
    return values


def pattern(values: Sequence[float]) -> bytes:
    return b"".join(struct.pack("<f", float(v)) for v in values)


def patch_file(src: Path, dst: Path, old: Sequence[float], new: Sequence[float], *, force: bool) -> Dict[str, Any]:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists() and not force:
        raise FileExistsError(f"output exists; pass --force: {dst}")
    data = src.read_bytes()
    old_pat = pattern(old)
    new_pat = pattern(new)
    count = data.count(old_pat)
    if count != 1:
        raise RuntimeError(f"expected exactly one DFL center pattern in {src}, found {count}")
    patched = data.replace(old_pat, new_pat, 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(patched)
    offset = data.find(old_pat)
    return {"src": str(src), "dst": str(dst), "replacements": count, "offset": offset}


def copy_ncnn_dir(src_dir: Path, dst_dir: Path, *, force: bool) -> None:
    if not src_dir.exists():
        raise FileNotFoundError(src_dir)
    if dst_dir.exists():
        if not force:
            raise FileExistsError(f"output exists; pass --force: {dst_dir}")
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    old_centers = " ".join(f"{v:g}" for v in report["from_centers"])
    new_centers = " ".join(f"{v:g}" for v in report["to_centers"])
    lines = [
        "# D3 Center-Patched DFL Artifact",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Patch",
        "",
        f"- From centers: `{old_centers}`",
        f"- To centers: `{new_centers}`",
        f"- ONNX output: `{report['onnx']['dst']}`",
        f"- NCNN output dir: `{report['ncnn_dir']}`",
        f"- ONNX replacement offset: `{report['onnx']['offset']}`",
        f"- NCNN replacement offset: `{report['ncnn_bin']['offset']}`",
        "",
        "## Interpretation",
        "",
        "- This is a surgical center-aware artifact patch, not a new training run.",
        "- It is valid for isolating the deployment effect of DFL projection centers because only the embedded DFL integral weights are changed.",
        "- After patching, out0-vs-tail301 consistency must be rerun with the same target centers.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    from_centers = parse_centers(args.from_centers, args.regmax)
    to_centers = parse_centers(args.to_centers, args.regmax)

    src_onnx = Path(args.src_onnx)
    src_ncnn_dir = Path(args.src_ncnn_dir)
    out_onnx = Path(args.onnx_dir) / f"{args.name}.onnx"
    out_ncnn_dir = Path(args.ncnn_dir) / f"{args.name}_ncnn_model"

    copy_ncnn_dir(src_ncnn_dir, out_ncnn_dir, force=args.force)
    onnx_result = patch_file(src_onnx, out_onnx, from_centers, to_centers, force=args.force)
    ncnn_bin_result = patch_file(
        src_ncnn_dir / "model.ncnn.bin",
        out_ncnn_dir / "model.ncnn.bin",
        from_centers,
        to_centers,
        force=True,
    )

    metadata = out_ncnn_dir / "metadata.yaml"
    if metadata.exists():
        with metadata.open("a", encoding="utf-8") as f:
            f.write("\n# D3 center patch\n")
            f.write(f"d3_center_patch_from: {args.from_centers!r}\n")
            f.write(f"d3_center_patch_to: {args.to_centers!r}\n")

    report = {
        "timestamp": time.strftime("%F %T"),
        "name": args.name,
        "from_centers": from_centers,
        "to_centers": to_centers,
        "onnx": onnx_result,
        "ncnn_bin": ncnn_bin_result,
        "ncnn_dir": str(out_ncnn_dir),
    }
    out_json = Path(args.json or f"results/json/{args.name}_patch.json")
    out_md = Path(args.md or f"docs/report/{args.name}_patch.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(out_md, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

