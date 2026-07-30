#!/usr/bin/env python3
"""Generate the preregistered 2^3 HC-CV24 attribution graph set.

Factor A: exact INT8 dequantize -> FP16 round -> exact FP16 SiLU fusion.
Factor B: exact SiLU epilogue in the promoted high/low FP16 1x1 kernels.
Factor C: cat10 materialization removal with exact segmented INT8 quantization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FACTOR_A = {
    "conv_11": "silu_96",
    "conv_12": "silu_97",
    "conv_44": "silu_126",
}
FACTOR_B = {
    "conv_3": "silu_88",
    "conv_6": "silu_91",
    "conv_21": "silu_106",
    "conv_43": "silu_125",
    "conv_49": "silu_131",
    "conv_52": "silu_134",
}
CAT10 = "cat_10"
CAT10_CONSUMER = "conv_44"
UNROLL_TO_MODE = {1: 2, 2: 3, 4: 4}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_param(params: list[str], param_id: int, value: int) -> list[str]:
    prefix = f"{param_id}="
    found = False
    result: list[str] = []
    for token in params:
        if token.startswith(prefix):
            if found:
                raise ValueError(f"duplicate param {param_id}")
            result.append(f"{param_id}={value}")
            found = True
        else:
            result.append(token)
    if not found:
        result.append(f"{param_id}={value}")
    return result


def rewrite(
    lines: list[str], use_a: bool, use_b: bool, use_c: bool, tile: int, unroll: int
) -> tuple[list[str], list[dict[str, object]]]:
    if tile not in {2, 4, 6, 8}:
        raise ValueError("tile outside the HC-CV23 preregistered grid")
    if unroll not in UNROLL_TO_MODE:
        raise ValueError("unroll outside the HC-CV23 preregistered grid")
    if len(lines) < 3 or lines[0].strip() != "7767517":
        raise ValueError("not an ncnn text param")

    layer_count, blob_count = (int(value) for value in lines[1].split())
    rows = {
        tokens[1]: tokens
        for raw in lines[2:]
        if len((tokens := raw.split())) >= 4
    }
    active_fusions: dict[str, tuple[str, str]] = {}
    if use_a:
        active_fusions.update({name: (swish, "A") for name, swish in FACTOR_A.items()})
    if use_b:
        active_fusions.update({name: (swish, "B") for name, swish in FACTOR_B.items()})
    removed_swishes = {swish for swish, _ in active_fusions.values()}

    cat10 = rows.get(CAT10)
    if use_c:
        if cat10 is None or cat10[0] != "Concat" or int(cat10[3]) != 1:
            raise ValueError("missing or unsupported cat_10")
        cat_bottom_count = int(cat10[2])
        cat_bottoms = cat10[4 : 4 + cat_bottom_count]
        cat_top = cat10[4 + cat_bottom_count]
    else:
        cat_bottom_count, cat_bottoms, cat_top = 0, [], ""

    output = [lines[0], lines[1]]
    seen_fusions: set[str] = set()
    seen_c = False
    records: list[dict[str, object]] = []
    for raw in lines[2:]:
        tokens = raw.split()
        if len(tokens) < 4:
            output.append(raw)
            continue
        layer_type, name = tokens[:2]
        if name in removed_swishes:
            if layer_type != "Swish":
                raise ValueError(f"expected Swish row for {name}")
            continue
        if use_c and name == CAT10:
            continue
        if layer_type != "Convolution" or (name not in active_fusions and not (use_c and name == CAT10_CONSUMER)):
            output.append(raw)
            continue

        bottom_count, top_count = int(tokens[2]), int(tokens[3])
        if top_count != 1:
            raise ValueError(f"unsupported top count for {name}")
        bottoms = tokens[4 : 4 + bottom_count]
        top_index = 4 + bottom_count
        top = tokens[top_index]
        params = tokens[top_index + top_count :]

        if use_c and name == CAT10_CONSUMER:
            if bottom_count != 1 or bottoms[0] != cat_top:
                raise ValueError("cat_10 does not directly feed conv_44")
            if "8=2" not in params:
                raise ValueError("conv_44 is not the audited INT8 path")
            bottoms = list(cat_bottoms)
            params = set_param(params, 20, UNROLL_TO_MODE[unroll])
            seen_c = True
            records.append(
                {
                    "factor": "C",
                    "removed_concat": CAT10,
                    "consumer": name,
                    "segment_count": cat_bottom_count,
                    "segment_blobs": cat_bottoms,
                    "removed_blob": cat_top,
                    "pixel_unroll": unroll,
                    "segmented_mode": UNROLL_TO_MODE[unroll],
                }
            )

        if name in active_fusions:
            swish_name, factor = active_fusions[name]
            swish = rows.get(swish_name)
            if swish is None or swish[0] != "Swish" or int(swish[2]) != 1 or int(swish[3]) != 1:
                raise ValueError(f"missing or unsupported {swish_name}")
            if swish[4] != top:
                raise ValueError(f"broken adjacency {name}->{swish_name}")
            if any(token.startswith("9=") for token in params):
                raise ValueError(f"activation already present on {name}")
            top = swish[5]
            params.append("9=7")
            if factor == "B":
                params = set_param(params, 22, tile)
            seen_fusions.add(name)
            records.append(
                {
                    "factor": factor,
                    "conv": name,
                    "removed_swish": swish_name,
                    "new_output_blob": top,
                    "spatial_tile": tile if factor == "B" else None,
                }
            )

        output.append(" ".join([tokens[0], name, str(len(bottoms)), "1", *bottoms, top, *params]))

    expected_fusions = set(active_fusions)
    if seen_fusions != expected_fusions:
        raise ValueError(f"incomplete fusion rewrite: {sorted(expected_fusions - seen_fusions)}")
    if use_c != seen_c:
        raise ValueError("incomplete factor C rewrite")
    removed = len(removed_swishes) + int(use_c)
    output[1] = f"{layer_count - removed} {blob_count - removed}"
    return output, records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tile", type=int, required=True)
    parser.add_argument("--unroll", type=int, required=True)
    args = parser.parse_args()

    lines = args.source.read_text(encoding="utf-8").splitlines()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment_id": "HC-CV24-FACTORIAL-R1",
        "source": str(args.source),
        "source_sha256": sha256(args.source),
        "factors": {
            "A": "exact INT8 dequantize + FP16 SiLU fusion at conv11/12/44",
            "B": "exact SiLU epilogue in high/low promoted FP16 1x1 kernels",
            "C": "cat10-free exact segmented INT8 quantization",
        },
        "hc_cv23_selection": {"spatial_tile": args.tile, "pixel_unroll": args.unroll},
        "variants": {},
    }
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                name = f"a{a}_b{b}_c{c}"
                result, records = rewrite(lines, bool(a), bool(b), bool(c), args.tile, args.unroll)
                path = args.out_dir / f"hc_cv24_{name}.ncnn.param"
                path.write_text("\n".join(result) + "\n", encoding="utf-8")
                manifest["variants"][name] = {
                    "path": str(path),
                    "sha256": sha256(path),
                    "levels": {"A": a, "B": b, "C": c},
                    "rewrites": records,
                }
    (args.out_dir / "HC-CV24-GRAPH-MANIFEST-R1.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
