#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_rows(lines: list[str]) -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for raw in lines[2:]:
        tokens = raw.split()
        if len(tokens) >= 4:
            rows[tokens[1]] = tokens
    return rows


def build_fused(lines: list[str]) -> tuple[list[str], dict[str, object]]:
    counts = lines[1].split()
    if len(counts) != 2:
        raise ValueError("invalid NCNN layer/blob header")
    layer_count, blob_count = map(int, counts)
    if (layer_count, blob_count) != (252, 302):
        raise ValueError(f"unexpected parent counts {(layer_count, blob_count)}")

    rows = parse_rows(lines)
    conv = rows.get("conv_1")
    swish = rows.get("silu_86")
    if conv is None or swish is None:
        raise ValueError("missing conv_1 or silu_86")
    if conv[0] != "Convolution" or conv[2:6] != ["1", "1", "in0", "1"]:
        raise ValueError(f"unexpected conv_1 row: {' '.join(conv)}")
    if swish[0] != "Swish" or swish[2:6] != ["1", "1", "1", "2"]:
        raise ValueError(f"unexpected silu_86 row: {' '.join(swish)}")
    if any(token.startswith("9=") for token in conv[6:]):
        raise ValueError("conv_1 already has an activation")

    output: list[str] = [lines[0], f"{layer_count - 1} {blob_count - 1}"]
    changed = 0
    removed = 0
    for raw in lines[2:]:
        tokens = raw.split()
        if len(tokens) < 4:
            output.append(raw)
            continue
        name = tokens[1]
        if name == "silu_86":
            removed += 1
            continue
        if name == "conv_1":
            # type name bottom_count top_count bottom top params...
            tokens[5] = "2"
            tokens.append("9=7")
            output.append(" ".join(tokens))
            changed += 1
            continue
        output.append(raw)

    if changed != 1 or removed != 1:
        raise ValueError(f"rewrite cardinality changed={changed} removed={removed}")

    fused_rows = parse_rows(output)
    if "silu_86" in fused_rows:
        raise ValueError("silu_86 was not removed")
    fused_conv = fused_rows["conv_1"]
    if fused_conv[5] != "2" or "9=7" not in fused_conv[6:]:
        raise ValueError("conv_1 rewrite incomplete")

    # Existing HC-CV24 B/C components are immutable.
    expected_b = {
        "conv_3": "6",
        "conv_6": "19",
        "conv_21": "71",
        "conv_43": "172",
        "conv_49": "199",
        "conv_52": "212",
    }
    for name, top in expected_b.items():
        row = fused_rows.get(name)
        if row is None or row[5] != top or "9=7" not in row[6:]:
            raise ValueError(f"frozen factor B changed at {name}")
    if "cat_10" in fused_rows:
        raise ValueError("frozen factor C cat_10 removal was lost")
    conv44 = fused_rows.get("conv_44")
    if conv44 is None or "20=2" not in conv44[6:]:
        raise ValueError("frozen factor C conv_44 segmented mode was lost")

    record = {
        "factor": "HC-CV26",
        "producer": "conv_1",
        "removed_swish": "silu_86",
        "old_blob": "1",
        "new_blob": "2",
        "activation_type": 7,
        "expected_shape": "642x642x3_to_320x320x16_pack1to8",
    }
    return output, record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()

    lines = args.source.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "7767517":
        raise ValueError("invalid NCNN magic")
    fused, record = build_fused(lines)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    control_path = args.out_dir / "hc_cv26_c0.ncnn.param"
    fused_path = args.out_dir / "hc_cv26_f1.ncnn.param"
    control_path.write_bytes(args.source.read_bytes())
    fused_path.write_text("\n".join(fused) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "experiment_id": "HC-CV26-CONV1-SILU86-R1",
        "parent": str(args.source),
        "parent_sha256": sha256(args.source),
        "variants": {
            "C0": {
                "path": str(control_path),
                "sha256": sha256(control_path),
                "layers": 252,
                "blobs": 302,
                "rewrites": [],
            },
            "F1": {
                "path": str(fused_path),
                "sha256": sha256(fused_path),
                "layers": 251,
                "blobs": 301,
                "rewrites": [record],
            },
        },
        "frozen_components": {
            "factor_A": 0,
            "factor_B": 1,
            "factor_C": 1,
            "model_bin_unchanged": True,
        },
    }
    (args.out_dir / "HC-CV26-GRAPH-MANIFEST-R1.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
