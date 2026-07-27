from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit exported ONNX/NCNN artifacts for embedded DFL center weights")
    parser.add_argument("--onnx", default="models/onnx/d3/d3_decodeaware9_ft20_img576.onnx")
    parser.add_argument("--ncnn-bin", default="models/ncnn/d3/d3_decodeaware9_ft20_img576_ncnn_model/model.ncnn.bin")
    parser.add_argument("--ncnn-param", default="models/ncnn/d3/d3_decodeaware9_ft20_img576_ncnn_model/model.ncnn.param")
    parser.add_argument("--regmax", type=int, default=12)
    parser.add_argument("--train-centers", default="0 1 2 3 4 5 6 7 8 9 12 15")
    parser.add_argument("--auto-centers", default="")
    parser.add_argument("--json", default="results/json/d3_dfl_center_artifact_audit.json")
    parser.add_argument("--md", default="docs/report/d3_dfl_center_artifact_audit.md")
    return parser.parse_args()


def parse_centers(raw: str, *, regmax: int) -> List[float]:
    values = [float(x) for x in raw.replace(",", " ").split() if x.strip()]
    if len(values) != regmax:
        raise ValueError(f"center count {len(values)} != regmax {regmax}: {raw}")
    return values


def linear_centers(regmax: int) -> List[float]:
    return [float(i) for i in range(regmax)]


def rp_centers(regmax: int, rp_range: float = 15.0) -> List[float]:
    return [float(i) * rp_range / float(regmax - 1) for i in range(regmax)]


def float_pattern(values: Sequence[float]) -> bytes:
    return b"".join(struct.pack("<f", float(v)) for v in values)


def find_offsets(path: Path, values: Sequence[float]) -> List[int]:
    if not path.exists():
        return []
    data = path.read_bytes()
    pattern = float_pattern(values)
    offsets: List[int] = []
    start = 0
    while True:
        idx = data.find(pattern, start)
        if idx < 0:
            break
        offsets.append(idx)
        start = idx + 1
    return offsets


def inspect_param(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    tail_lines = []
    for i, line in enumerate(lines, start=1):
        if any(token in line for token in [" 301 ", " 302 ", " 303 ", " out0"]) or line.startswith(("Softmax", "Convolution")):
            if "split_10" in line or "reshape_172" in line or "transpose_179" in line or "softmax" in line or "conv_80" in line or "conv_83" in line or "cat_22" in line:
                tail_lines.append({"line": i, "text": line})
    return {"exists": True, "tail_lines": tail_lines}


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 DFL Center Artifact Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        f"- ONNX: `{report['onnx']}`",
        f"- NCNN bin: `{report['ncnn_bin']}`",
        f"- NCNN param: `{report['ncnn_param']}`",
        f"- RegMax: `{report['regmax']}`",
        "",
        "## Pattern Scan",
        "",
        "| Center profile | Centers | ONNX hits | NCNN hits | Decision |",
        "|---|---|---:|---:|---|",
    ]
    for row in report["profiles"]:
        centers = " ".join(f"{v:g}" for v in row["centers"])
        decision = "embedded" if row["onnx_count"] or row["ncnn_count"] else "not_found"
        lines.append(
            f"| `{row['name']}` | `{centers}` | {row['onnx_count']} | {row['ncnn_count']} | `{decision}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- A profile is considered embedded only if its exact float32 center sequence appears in the exported artifact.",
            "- This audit is intentionally low-level: it checks the artifact bytes, not the training script configuration.",
            "- If ONNX/NCNN contain linear centers while training expected non-linear centers, the export path is not center-aware.",
        ]
    )
    if report.get("param", {}).get("tail_lines"):
        lines.extend(["", "## NCNN Tail Subgraph", ""])
        for item in report["param"]["tail_lines"]:
            lines.append(f"- L{item['line']}: `{item['text']}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    profiles = [
        {"name": "linear0_11", "centers": linear_centers(args.regmax)},
        {"name": "train_decodeaware", "centers": parse_centers(args.train_centers, regmax=args.regmax)},
        {"name": "rp15", "centers": rp_centers(args.regmax, 15.0)},
    ]
    if args.auto_centers.strip():
        profiles.append({"name": "auto_search", "centers": parse_centers(args.auto_centers, regmax=args.regmax)})

    onnx = Path(args.onnx)
    ncnn_bin = Path(args.ncnn_bin)
    out_profiles: List[Dict[str, Any]] = []
    for profile in profiles:
        onnx_offsets = find_offsets(onnx, profile["centers"])
        ncnn_offsets = find_offsets(ncnn_bin, profile["centers"])
        out_profiles.append(
            {
                "name": profile["name"],
                "centers": profile["centers"],
                "onnx_offsets": onnx_offsets,
                "ncnn_offsets": ncnn_offsets,
                "onnx_count": len(onnx_offsets),
                "ncnn_count": len(ncnn_offsets),
            }
        )

    report = {
        "timestamp": time.strftime("%F %T"),
        "onnx": args.onnx,
        "ncnn_bin": args.ncnn_bin,
        "ncnn_param": args.ncnn_param,
        "regmax": args.regmax,
        "profiles": out_profiles,
        "param": inspect_param(Path(args.ncnn_param)),
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

