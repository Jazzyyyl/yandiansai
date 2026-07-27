#!/usr/bin/env python3
"""Patch NCNN Winograd63 fp16 tile selection for exact-shape experiments."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


BEGIN = "    // PHYT_WINOGRAD_TILE_OVERRIDE_BEGIN\n"
END = "    // PHYT_WINOGRAD_TILE_OVERRIDE_END\n"

PRESETS: dict[str, list[tuple[int, int, int, int, int, int]]] = {
    # Top GEMM-heavy shapes: keep N/K, reduce M chunks to test less per-M overhead.
    "m16_top2": [
        (64, 196, 64, 16, 196, 64),
        (64, 16, 64, 16, 16, 64),
        (64, 49, 64, 16, 52, 64),
    ],
    "m32_top2": [
        (64, 196, 64, 32, 196, 64),
        (64, 16, 64, 32, 16, 64),
        (64, 49, 64, 32, 52, 64),
    ],
    # Broader top-4 coverage: includes 16-channel output shape.
    "m16_top4": [
        (64, 196, 64, 16, 196, 64),
        (64, 16, 64, 16, 16, 64),
        (64, 49, 64, 16, 52, 64),
        (16, 196, 32, 16, 196, 32),
    ],
    # Split N for the largest top shape while also testing M=16.
    "m16_n100_top1": [
        (64, 196, 64, 16, 100, 64),
    ],
    # Broader conservative N splitting. N remains a multiple of 4 as NCNN's chooser expects.
    "n100_top1": [
        (64, 196, 64, 8, 100, 64),
    ],
    # GEMM/cache probes that keep TILE_M=8 and only vary N chunking for the top M64/N196/K64 shape.
    "n64_top1": [
        (64, 196, 64, 8, 64, 64),
    ],
    "n84_top1": [
        (64, 196, 64, 8, 84, 64),
    ],
    "n88_top1": [
        (64, 196, 64, 8, 88, 64),
    ],
    "n92_top1": [
        (64, 196, 64, 8, 92, 64),
    ],
    "n96_top1": [
        (64, 196, 64, 8, 96, 64),
    ],
    "n128_top1": [
        (64, 196, 64, 8, 128, 64),
    ],
    "n108_top1": [
        (64, 196, 64, 8, 108, 64),
    ],
    # Probe splitting K for the M64/N49/K128 hot shape while keeping default N and M.
    "k64_m64k128_top1": [
        (64, 49, 128, 8, 52, 64),
    ],
    # Current best full-branch combination plus a K-cache probe for the M64/K128 branch.
    "n100_plus_k64": [
        (64, 196, 64, 8, 100, 64),
        (64, 49, 128, 8, 52, 64),
    ],
    # Image-size 576 probes. The 576 model has different Winograd hot shapes
    # from the 640 path: N=9/36/144/576 dominate instead of N=196.
    "img576_m64k64_n72": [
        (64, 9, 64, 8, 12, 64),
        (64, 36, 64, 8, 36, 64),
        (64, 144, 64, 8, 72, 64),
    ],
    "img576_m64k64_n96": [
        (64, 9, 64, 8, 12, 64),
        (64, 36, 64, 8, 36, 64),
        (64, 144, 64, 8, 96, 64),
    ],
    "img576_m64k64_n100": [
        (64, 9, 64, 8, 12, 64),
        (64, 36, 64, 8, 36, 64),
        (64, 144, 64, 8, 100, 64),
    ],
    "img576_m64k64_n104": [
        (64, 9, 64, 8, 12, 64),
        (64, 36, 64, 8, 36, 64),
        (64, 144, 64, 8, 104, 64),
    ],
    "img576_m64k64_n108": [
        (64, 9, 64, 8, 12, 64),
        (64, 36, 64, 8, 36, 64),
        (64, 144, 64, 8, 108, 64),
    ],
    "img576_m64k64_n112": [
        (64, 9, 64, 8, 12, 64),
        (64, 36, 64, 8, 36, 64),
        (64, 144, 64, 8, 112, 64),
    ],
    "img576_m64k64_m16": [
        (64, 9, 64, 16, 12, 64),
        (64, 36, 64, 16, 36, 64),
        (64, 144, 64, 16, 144, 64),
    ],
    "img576_m64k128_k64": [
        (64, 36, 128, 8, 36, 64),
        (64, 36, 32, 8, 36, 32),
    ],
    "img576_n576_split288": [
        (8, 576, 16, 8, 288, 16),
        (16, 576, 8, 8, 288, 8),
    ],
    "img576_n576_split192": [
        (8, 576, 16, 8, 192, 16),
        (16, 576, 8, 8, 192, 8),
    ],
    "img576_combo_a": [
        (64, 9, 64, 8, 12, 64),
        (64, 36, 64, 8, 36, 64),
        (64, 144, 64, 8, 72, 64),
        (64, 36, 128, 8, 36, 64),
        (8, 576, 16, 8, 288, 16),
        (16, 576, 8, 8, 288, 8),
    ],
    "img576_combo_b": [
        (64, 9, 64, 16, 12, 64),
        (64, 36, 64, 16, 36, 64),
        (64, 144, 64, 16, 144, 64),
        (64, 36, 128, 8, 36, 64),
        (8, 576, 16, 8, 192, 16),
        (16, 576, 8, 8, 192, 8),
    ],
}


def parse_overrides(text: str) -> list[tuple[int, int, int, int, int, int]]:
    rows: list[tuple[int, int, int, int, int, int]] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [int(x.strip()) for x in chunk.split(",")]
        if len(parts) != 6:
            raise ValueError(f"override must have 6 ints M,N,K,TM,TN,TK: {chunk!r}")
        rows.append(tuple(parts))  # type: ignore[arg-type]
    return rows


def find_function_span(text: str, marker: str) -> tuple[int, int]:
    start = text.find(marker)
    if start < 0:
        raise RuntimeError(f"cannot find function marker: {marker}")
    brace = text.find("{", start)
    if brace < 0:
        raise RuntimeError("cannot find function opening brace")
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, i
    raise RuntimeError("cannot find function closing brace")


def remove_existing_block(body: str) -> str:
    b = body.find(BEGIN)
    if b < 0:
        return body
    e = body.find(END, b)
    if e < 0:
        raise RuntimeError("found override begin marker without end marker")
    return body[:b] + body[e + len(END):]


def override_block(overrides: list[tuple[int, int, int, int, int, int]], label: str) -> str:
    kernel_overrides: dict[tuple[int, int], tuple[int, int]] = {}
    for m, _n, k, tm, _tn, tk in overrides:
        kernel_overrides.setdefault((m, k), (tm, tk))
    lines = [
        BEGIN,
        f"    // Variant: {label}. Exact-shape tile override for Phytium experiments.\n",
        "    if (N == 0)\n",
        "    {\n",
    ]
    for (m, k), (tm, tk) in kernel_overrides.items():
        lines.extend(
            [
                f"        if (M == {m} && K == {k})\n",
                "        {\n",
                f"            TILE_M = {tm};\n",
                f"            TILE_K = {tk};\n",
                "        }\n",
            ]
        )
    lines.extend(
        [
            "    }\n",
        "    if (N > 0)\n",
        "    {\n",
        ]
    )
    for m, n, k, tm, tn, tk in overrides:
        lines.extend(
            [
                f"        if (M == {m} && N == {n} && K == {k})\n",
                "        {\n",
                f"            TILE_M = {tm};\n",
                f"            TILE_N = {tn};\n",
                f"            TILE_K = {tk};\n",
                "        }\n",
            ]
        )
    lines.extend(["    }\n", END])
    return "".join(lines)


def patch_file(path: Path, overrides: list[tuple[int, int, int, int, int, int]], label: str) -> bool:
    text = path.read_text(encoding="utf-8")
    marker = "static void conv3x3s1_winograd_get_optimal_tile_mnk_fp16("
    start, end_brace = find_function_span(text, marker)
    body = text[start:end_brace]
    clean_body = remove_existing_block(body)
    block = override_block(overrides, label)
    patched_body = clean_body.rstrip() + "\n\n" + block.rstrip() + "\n"
    patched = text[:start] + patched_body + text[end_brace:]
    if patched == text:
        return False
    backup = path.with_suffix(path.suffix + ".bak_phyt_tile_override")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(patched, encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="m16_top2")
    parser.add_argument("--override", default="", help="custom M,N,K,TM,TN,TK;M,N,K,TM,TN,TK")
    args = parser.parse_args()

    ncnn_root = Path(args.ncnn_root)
    header = ncnn_root / "src/layer/arm/convolution_3x3_winograd_fp16s.h"
    if not header.exists():
        raise SystemExit(f"missing NCNN Winograd header: {header}")
    overrides = parse_overrides(args.override) if args.override else PRESETS[args.preset]
    changed = patch_file(header, overrides, args.override or args.preset)
    print(f"patched={changed} header={header} preset={args.preset} overrides={overrides}")


if __name__ == "__main__":
    main()

