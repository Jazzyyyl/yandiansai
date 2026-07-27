#!/usr/bin/env python3
"""Upgrade NCNN convolution branch timers with exact kernel/channel metadata."""

from __future__ import annotations

import argparse
from pathlib import Path


EXACT_MACRO = r'''
#ifndef PHYT_CONV_EXACT_TAG_V2
#define PHYT_CONV_EXACT_TAG_V2(base, mat) (std::string(base) \
    + "|kw=" + std::to_string(kernel_w) \
    + "|kh=" + std::to_string(kernel_h) \
    + "|sw=" + std::to_string(stride_w) \
    + "|sh=" + std::to_string(stride_h) \
    + "|dw=" + std::to_string(dilation_w) \
    + "|dh=" + std::to_string(dilation_h) \
    + "|in=" + std::to_string((mat).c * (mat).elempack) \
    + "|out=" + std::to_string(num_output) \
    + "|act=" + std::to_string(activation_type))
#endif
'''


BRANCHES = [
    "Convolution_arm::branch_winograd23",
    "Convolution_arm::branch_winograd43",
    "Convolution_arm::branch_winograd63",
    "Convolution_arm::branch_sgemm",
    "Convolution_arm::branch_direct_conv3x3s2_pack4",
    "Convolution_arm::branch_direct_conv5x5s1_pack4",
    "Convolution_arm::branch_direct_conv5x5s2_pack4",
    "Convolution_arm::branch_direct_conv3x3s1_pack1to4",
    "Convolution_arm::branch_direct_conv3x3s2_pack1to4",
    "Convolution_arm::branch_direct_conv7x7s2_pack1to4",
    "Convolution_arm::branch_direct_conv1x1s1",
    "Convolution_arm::branch_direct_conv1x1s2",
    "Convolution_arm::branch_direct_conv3x3s2_pack1",
    "Convolution_arm::branch_direct_conv4x4s4",
    "Convolution_arm::branch_direct_conv5x5s1",
    "Convolution_arm::branch_direct_conv5x5s2",
    "Convolution_arm::branch_direct_conv7x7s1",
    "Convolution_arm::branch_direct_conv7x7s2",
    "Convolution_arm::branch_direct_packed_generic",
    "Convolution_arm::branch_fp16sa_winograd23",
    "Convolution_arm::branch_fp16sa_winograd43",
    "Convolution_arm::branch_fp16sa_winograd63",
    "Convolution_arm::branch_fp16sa_sgemm",
    "Convolution_arm::branch_fp16sa_direct_3x3s1_pack8",
    "Convolution_arm::branch_fp16sa_direct_3x3s2_pack8",
    "Convolution_arm::branch_fp16sa_direct_5x5s1_pack8",
    "Convolution_arm::branch_fp16sa_direct_5x5s2_pack8",
    "Convolution_arm::branch_fp16sa_direct_3x3s1_pack1to8",
    "Convolution_arm::branch_fp16sa_direct_3x3s2_pack1to8",
    "Convolution_arm::branch_fp16sa_direct_7x7s2_pack1to8",
    "Convolution_arm::branch_fp16sa_direct_3x3s1_pack4",
    "Convolution_arm::branch_fp16sa_direct_3x3s1_pack1to4",
    "Convolution_arm::branch_fp16sa_direct_3x3s2_pack1to4",
    "Convolution_arm::branch_fp16sa_direct_packed_generic",
    "Convolution_arm::branch_fp16s_direct_packed_generic",
]


def ensure_support(text: str) -> str:
    if "#include <string>" not in text:
        marker = '#include "phyt_profile.h"\n'
        if marker in text:
            text = text.replace(marker, marker + "#include <string>\n", 1)
        else:
            text = "#include <string>\n" + text
    if "PHYT_CONV_EXACT_TAG_V2" not in text:
        marker = '#include <string>\n'
        if marker in text:
            text = text.replace(marker, marker + EXACT_MACRO + "\n", 1)
        else:
            text = EXACT_MACRO + "\n" + text
    return text


def patch_file(path: Path) -> int:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = ensure_support(text)
    changed = 0
    for branch in BRANCHES:
        old = f'PHYT_PROFILE_SCOPE_MAT("{branch}", bottom_blob_bordered);'
        old_v1 = f'PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_EXACT_TAG("{branch}"), bottom_blob_bordered);'
        new = f'PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_EXACT_TAG_V2("{branch}", bottom_blob_bordered), bottom_blob_bordered);'
        count = text.count(old)
        if count:
            text = text.replace(old, new)
            changed += count
        count_v1 = text.count(old_v1)
        if count_v1:
            text = text.replace(old_v1, new)
            changed += count_v1
    path.write_text(text, encoding="utf-8")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    args = parser.parse_args()

    root = Path(args.ncnn_root)
    files = [
        root / "src" / "layer" / "arm" / "convolution_arm.cpp",
        root / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp",
    ]
    total = 0
    for path in files:
        if path.exists():
            changed = patch_file(path)
            print(f"patched exact conv tags: {path} replacements={changed}")
            total += changed
    if total == 0:
        existing = any(
            path.exists() and "PHYT_CONV_EXACT_TAG_V2" in path.read_text(encoding="utf-8", errors="ignore")
            for path in files
        )
        if existing:
            print("exact convolution branch tags already present")
            return
        raise SystemExit("no convolution branch scopes were upgraded; run scripts/174_patch_ncnn_conv_branch_timers.sh first")


if __name__ == "__main__":
    main()

