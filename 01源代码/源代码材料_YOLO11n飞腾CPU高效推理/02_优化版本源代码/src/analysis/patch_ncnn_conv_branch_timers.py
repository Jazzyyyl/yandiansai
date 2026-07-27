#!/usr/bin/env python3
"""Patch profiled NCNN convolution source with branch-level timers."""

from __future__ import annotations

import argparse
from pathlib import Path


def insert_include(text: str) -> str:
    lines = text.splitlines()
    lines = [line for line in lines if line.strip() != '#include "phyt_profile.h"']
    for i, line in enumerate(lines):
        if line.strip() == "namespace ncnn {":
            insert_at = i
            while insert_at > 0 and lines[insert_at - 1].strip() == "":
                insert_at -= 1
            lines.insert(insert_at, '#include "phyt_profile.h"')
            return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    last_include = -1
    for i, line in enumerate(lines):
        if line.strip().startswith("#include "):
            last_include = i
    if last_include < 0:
        return '#include "phyt_profile.h"\n' + text
    lines.insert(last_include + 1, '#include "phyt_profile.h"')
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def wrap_call_lines(text: str, call_prefix: str, tag: str, mat_expr: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    scope = f'PHYT_PROFILE_SCOPE_MAT("{tag}", {mat_expr});'
    changed = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(call_prefix):
            recent = "\n".join(out[-4:])
            if scope in recent:
                out.append(line)
                continue
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}{{")
            out.append(f"{indent}    {scope}")
            out.append(f"{indent}    {stripped}")
            out.append(f"{indent}}}")
            changed = True
        else:
            out.append(line)
    if not changed and tag not in text:
        raise ValueError(f"call prefix not found for {tag}: {call_prefix}")
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def patch_convolution_arm(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if '#include "phyt_profile.h"' not in text:
        raise SystemExit("base source timers are not patched; run scripts/74_patch_ncnn_source_timers.sh first")

    replacements = [
        ("return forward_fp16sa(bottom_blob, top_blob, opt);", "Convolution_arm::branch_fp16sa", "bottom_blob"),
        ("return forward_fp16s(bottom_blob, top_blob, opt);", "Convolution_arm::branch_fp16s", "bottom_blob"),
        ("return forward_bf16s(bottom_blob, top_blob, opt);", "Convolution_arm::branch_bf16s", "bottom_blob"),
        ("return forwardDilation_arm(bottom_blob_bordered, top_blob, opt);", "Convolution_arm::branch_dilation", "bottom_blob_bordered"),
        ("conv3x3s1_winograd23(", "Convolution_arm::branch_winograd23", "bottom_blob_bordered"),
        ("conv3x3s1_winograd43(", "Convolution_arm::branch_winograd43", "bottom_blob_bordered"),
        ("conv3x3s1_winograd63(", "Convolution_arm::branch_winograd63", "bottom_blob_bordered"),
        ("convolution_im2col_gemm(", "Convolution_arm::branch_sgemm", "bottom_blob_bordered"),
        ("conv3x3s2_pack4_neon(", "Convolution_arm::branch_direct_conv3x3s2_pack4", "bottom_blob_bordered"),
        ("conv5x5s1_pack4_neon(", "Convolution_arm::branch_direct_conv5x5s1_pack4", "bottom_blob_bordered"),
        ("conv5x5s2_pack4_neon(", "Convolution_arm::branch_direct_conv5x5s2_pack4", "bottom_blob_bordered"),
        ("conv3x3s1_pack1to4_neon(", "Convolution_arm::branch_direct_conv3x3s1_pack1to4", "bottom_blob_bordered"),
        ("conv3x3s2_pack1to4_neon(", "Convolution_arm::branch_direct_conv3x3s2_pack1to4", "bottom_blob_bordered"),
        ("conv7x7s2_pack1to4_neon(", "Convolution_arm::branch_direct_conv7x7s2_pack1to4", "bottom_blob_bordered"),
        ("conv1x1s1_neon(", "Convolution_arm::branch_direct_conv1x1s1", "bottom_blob_bordered"),
        ("conv1x1s2_neon(", "Convolution_arm::branch_direct_conv1x1s2", "bottom_blob_bordered"),
        ("conv3x3s2_packed_neon(", "Convolution_arm::branch_direct_conv3x3s2_pack1", "bottom_blob_bordered"),
        ("conv4x4s4_neon(", "Convolution_arm::branch_direct_conv4x4s4", "bottom_blob_bordered"),
        ("conv5x5s1_neon(", "Convolution_arm::branch_direct_conv5x5s1", "bottom_blob_bordered"),
        ("conv5x5s2_neon(", "Convolution_arm::branch_direct_conv5x5s2", "bottom_blob_bordered"),
        ("conv7x7s1_neon(", "Convolution_arm::branch_direct_conv7x7s1", "bottom_blob_bordered"),
        ("conv7x7s2_neon(", "Convolution_arm::branch_direct_conv7x7s2", "bottom_blob_bordered"),
        ("convolution_packed(", "Convolution_arm::branch_direct_packed_generic", "bottom_blob_bordered"),
        ("op->forward(bottom_blob, top_blob, opt);", "Convolution_arm::branch_dynamic_forward", "bottom_blob"),
    ]
    for call_prefix, tag, mat_expr in replacements:
        text = wrap_call_lines(text, call_prefix, tag, mat_expr)
    path.write_text(text, encoding="utf-8")


def patch_convolution_arm_asimdhp(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = insert_include(text)
    replacements = [
        ("conv3x3s1_winograd23_fp16sa(", "Convolution_arm::branch_fp16sa_winograd23", "bottom_blob_bordered"),
        ("conv3x3s1_winograd43_fp16sa(", "Convolution_arm::branch_fp16sa_winograd43", "bottom_blob_bordered"),
        ("conv3x3s1_winograd63_fp16sa(", "Convolution_arm::branch_fp16sa_winograd63", "bottom_blob_bordered"),
        ("convolution_im2col_gemm_fp16sa(", "Convolution_arm::branch_fp16sa_sgemm", "bottom_blob_bordered"),
        ("conv3x3s1_pack8_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_3x3s1_pack8", "bottom_blob_bordered"),
        ("conv3x3s2_pack8_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_3x3s2_pack8", "bottom_blob_bordered"),
        ("conv5x5s1_pack8_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_5x5s1_pack8", "bottom_blob_bordered"),
        ("conv5x5s2_pack8_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_5x5s2_pack8", "bottom_blob_bordered"),
        ("conv3x3s1_pack1to8_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_3x3s1_pack1to8", "bottom_blob_bordered"),
        ("conv3x3s2_pack1to8_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_3x3s2_pack1to8", "bottom_blob_bordered"),
        ("conv7x7s2_pack1to8_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_7x7s2_pack1to8", "bottom_blob_bordered"),
        ("conv3x3s1_pack4_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_3x3s1_pack4", "bottom_blob_bordered"),
        ("conv3x3s1_pack1to4_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_3x3s1_pack1to4", "bottom_blob_bordered"),
        ("conv3x3s2_pack1to4_fp16sa_neon(", "Convolution_arm::branch_fp16sa_direct_3x3s2_pack1to4", "bottom_blob_bordered"),
        ("convolution_packed_fp16sa(", "Convolution_arm::branch_fp16sa_direct_packed_generic", "bottom_blob_bordered"),
        ("convolution_packed_fp16s(", "Convolution_arm::branch_fp16s_direct_packed_generic", "bottom_blob_bordered"),
    ]
    for call_prefix, tag, mat_expr in replacements:
        text = wrap_call_lines(text, call_prefix, tag, mat_expr)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    args = parser.parse_args()
    root = Path(args.ncnn_root)
    path = root / "src" / "layer" / "arm" / "convolution_arm.cpp"
    if not path.exists():
        raise SystemExit(f"missing convolution source: {path}")
    patch_convolution_arm(path)
    asimdhp_path = root / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp"
    if asimdhp_path.exists():
        patch_convolution_arm_asimdhp(asimdhp_path)
    print(f"patched convolution branch timers: {path}")


if __name__ == "__main__":
    main()

