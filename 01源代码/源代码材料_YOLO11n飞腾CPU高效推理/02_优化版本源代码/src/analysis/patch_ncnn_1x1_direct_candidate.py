#!/usr/bin/env python3
"""Patch NCNN fp16sa convolution routing for selected 1x1 direct-path candidates.

This is a narrow experiment. It does not claim a general 1x1 optimization; it
only redirects shapes that were promoted by the standalone BT-bypass microbench.
"""

from __future__ import annotations

import argparse
from pathlib import Path


FORWARD_MARKER = "PHYT_1X1_DIRECT_CANDIDATE: narrow routing experiment"
PIPELINE_MARKER = "PHYT_1X1_DIRECT_CANDIDATE_PIPELINE"


PIPELINE_BOOL_BLOCK = r'''    // PHYT_1X1_DIRECT_CANDIDATE_PIPELINE: keep SGEMM weights and also prepare
    // direct packed weights for layers that may be redirected at forward time.
    const bool phyt_1x1_direct_candidate_layer =
        kernel_w == 1 && kernel_h == 1 &&
        dilation_w == 1 && dilation_h == 1 &&
        stride_w == 1 && stride_h == 1 &&
        elempack == 8 && out_elempack == 8 &&
        ((num_input == 32 && num_output == 32) ||
         (num_input == 80 && num_output == 80));

'''


BOOL_BLOCK = r'''    // PHYT_1X1_DIRECT_CANDIDATE: narrow routing experiment from 1x1 BT-bypass microbench.
    // Only shapes that beat the NCNN layer baseline in the standalone gate are redirected.
    const bool phyt_1x1_direct_candidate =
        kernel_w == 1 && kernel_h == 1 &&
        dilation_w == 1 && dilation_h == 1 &&
        stride_w == 1 && stride_h == 1 &&
        elempack == 8 && out_elempack == 8 &&
        ((bottom_blob_bordered.w == 160 && bottom_blob_bordered.h == 160 && num_input == 32 && num_output == 32) ||
         (bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 80 && num_output == 80));

'''


IF_OLD = "    if ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1))\n"
IF_NEW = "    if (((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1)) && !phyt_1x1_direct_candidate)\n"


PIPELINE_IF_OLD = "    if (opt.use_fp16_arithmetic && ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1)))\n"

PIPELINE_TRANSFORM_OLD = "        convolution_im2col_gemm_transform_kernel_fp16sa(weight_data, weight_sgemm_data, num_input, num_output, kernel_w, kernel_h, opt);\n"
PIPELINE_TRANSFORM_NEW = r'''        convolution_im2col_gemm_transform_kernel_fp16sa(weight_data, weight_sgemm_data, num_input, num_output, kernel_w, kernel_h, opt);
        if (phyt_1x1_direct_candidate_layer)
        {
            convolution_transform_kernel_packed_fp16s_neon(weight_data, weight_data_tm, num_input, num_output, kernel_w, kernel_h, elempack, out_elempack);
        }
'''


def patch_file(path: Path) -> int:
    text = path.read_text(encoding="utf-8", errors="ignore")
    changed = 0

    if PIPELINE_MARKER not in text:
        pipeline_if_count = text.count(PIPELINE_IF_OLD)
        if pipeline_if_count != 1:
            raise SystemExit(f"expected one fp16sa create_pipeline sgemm if block in {path}, found {pipeline_if_count}")
        transform_count = text.count(PIPELINE_TRANSFORM_OLD)
        if transform_count != 1:
            raise SystemExit(f"expected one fp16sa sgemm kernel transform in {path}, found {transform_count}")
        text = text.replace(PIPELINE_IF_OLD, PIPELINE_BOOL_BLOCK + PIPELINE_IF_OLD, 1)
        text = text.replace(PIPELINE_TRANSFORM_OLD, PIPELINE_TRANSFORM_NEW, 1)
        changed += 1

    if FORWARD_MARKER not in text:
        if_count = text.count(IF_OLD)
        if if_count != 1:
            raise SystemExit(f"expected one fp16sa sgemm routing if block in {path}, found {if_count}")
        text = text.replace(IF_OLD, BOOL_BLOCK + IF_NEW, 1)
        changed += 1

    if changed:
        path.write_text(text, encoding="utf-8")
    else:
        print(f"already patched: {path}")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    args = parser.parse_args()

    path = Path(args.ncnn_root) / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp"
    if not path.exists():
        raise SystemExit(f"missing NCNN fp16sa source: {path}")

    changed = patch_file(path)
    print(f"patched 1x1 direct candidate routing: {path} changed={changed}")


if __name__ == "__main__":
    main()

