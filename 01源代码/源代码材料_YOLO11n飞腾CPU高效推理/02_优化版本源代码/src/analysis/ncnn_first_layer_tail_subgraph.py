#!/usr/bin/env python3
"""Generate a first-layer NCNN tail subgraph for tap1/tap2 replay gates."""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any


def parse_layer(line: str) -> dict[str, Any]:
    parts = line.split()
    layer_type = parts[0]
    name = parts[1]
    bottom_count = int(parts[2])
    top_count = int(parts[3])
    bottoms = parts[4 : 4 + bottom_count]
    tops = parts[4 + bottom_count : 4 + bottom_count + top_count]
    raw_params = parts[4 + bottom_count + top_count :]
    params: dict[str, str] = {}
    for token in raw_params:
        if "=" in token:
            key, value = token.split("=", 1)
            params[key] = value
    return {
        "type": layer_type,
        "name": name,
        "bottoms": bottoms,
        "tops": tops,
        "params": params,
        "raw": line,
    }


def align4(n: int) -> int:
    return (n + 3) & ~3


def skip_modelbin_type0(data: bytes, offset: int, w: int) -> tuple[int, dict[str, Any]]:
    tag = struct.unpack_from("<I", data, offset)[0]
    flag_bytes = data[offset : offset + 4]
    offset += 4
    flag_sum = sum(flag_bytes)
    if tag == 0x01306B47:
        payload = align4(w * 2)
        kind = "fp16"
    elif tag == 0x000D4B38:
        payload = align4(w)
        kind = "int8"
    elif tag == 0x0002C056:
        payload = w * 4
        kind = "raw_with_scale_fp32"
    elif flag_sum != 0:
        payload = 256 * 4 + align4(w)
        kind = "quantized_index"
    elif flag_bytes[0] == 0:
        payload = w * 4
        kind = "raw_fp32"
    else:
        raise ValueError(f"unsupported NCNN modelbin tag at offset {offset - 4}: 0x{tag:08x}")
    return offset + payload, {"tag": f"0x{tag:08x}", "kind": kind, "payload_bytes": payload}


def generate_tail(param_path: Path, bin_path: Path, tap_blob: str, output_dir: Path) -> dict[str, Any]:
    lines = [line.strip() for line in param_path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    if len(lines) < 4 or lines[0] != "7767517":
        raise ValueError(f"unexpected NCNN param format: {param_path}")
    layers = [parse_layer(line) for line in lines[2:]]
    if not layers or layers[0]["type"] != "Input":
        raise ValueError("expected first layer to be Input")
    if len(layers) < 3 or layers[1]["type"] != "Convolution":
        raise ValueError("expected second layer to be first Convolution")

    first_conv = layers[1]
    if "1" not in first_conv["tops"]:
        raise ValueError("expected first convolution to produce blob 1")
    producer_index = None
    for idx, layer in enumerate(layers):
        if tap_blob in layer["tops"]:
            producer_index = idx
            break
    if producer_index is None:
        raise ValueError(f"tap blob {tap_blob!r} is not produced by the graph")
    if tap_blob not in {"1", "2"}:
        raise ValueError("this first-layer generator supports only tap blobs 1 and 2")

    tail_layers_raw = [f"Input                    tail_in                  0 1 {tap_blob}"]
    tail_layers_raw.extend(layer["raw"] for layer in layers[producer_index + 1 :])
    top_blobs = set()
    for raw in tail_layers_raw:
        layer = parse_layer(raw)
        top_blobs.update(layer["tops"])
    out_param = output_dir / f"tail_tap{tap_blob}.ncnn.param"
    out_bin = output_dir / f"tail_tap{tap_blob}.ncnn.bin"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_param.write_text(
        "\n".join(["7767517", f"{len(tail_layers_raw)} {len(top_blobs)}", *tail_layers_raw]) + "\n",
        encoding="utf-8",
    )

    data = bin_path.read_bytes()
    weight_size = int(float(first_conv["params"].get("6", "0")))
    bias_term = int(float(first_conv["params"].get("5", "0")))
    num_output = int(float(first_conv["params"].get("0", "0")))
    offset, weight_skip = skip_modelbin_type0(data, 0, weight_size)
    bias_bytes = 0
    if bias_term:
        bias_bytes = num_output * 4
        offset += bias_bytes
    out_bin.write_bytes(data[offset:])

    report = {
        "timestamp": time.strftime("%F %T"),
        "source_param": str(param_path),
        "source_bin": str(bin_path),
        "tap_blob": tap_blob,
        "producer_layer": layers[producer_index]["name"],
        "tail_layers": len(tail_layers_raw),
        "tail_blobs": len(top_blobs),
        "tail_param": str(out_param),
        "tail_bin": str(out_bin),
        "skip": {
            "first_conv": first_conv["name"],
            "weight_size": weight_size,
            "num_output": num_output,
            "bias_term": bias_term,
            "weight": weight_skip,
            "bias_bytes": bias_bytes,
            "total_skipped_bytes": offset,
            "source_bin_bytes": len(data),
            "tail_bin_bytes": len(data) - offset,
        },
    }
    (output_dir / f"tail_tap{tap_blob}_generation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--tap-blob", default="1", choices=["1", "2"])
    parser.add_argument("--output-dir", default="results/ablation/first_layer_tail_subgraph")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    report = generate_tail(Path(args.param), Path(args.bin), args.tap_blob, Path(args.output_dir))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

