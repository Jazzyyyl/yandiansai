#!/usr/bin/env python3
"""Add phase timers inside NCNN fp16sa im2col+GEMM convolution."""

from __future__ import annotations

import argparse
from pathlib import Path


PHASE_MACRO = r'''
#ifndef PHYT_CONV_SGEMM_PHASE_TAG
#define PHYT_CONV_SGEMM_PHASE_TAG(base, bottom, top) (std::string(base) \
    + "|kw=" + std::to_string(kernel_w) \
    + "|kh=" + std::to_string(kernel_h) \
    + "|sw=" + std::to_string(stride_w) \
    + "|sh=" + std::to_string(stride_h) \
    + "|dw=" + std::to_string(dilation_w) \
    + "|dh=" + std::to_string(dilation_h) \
    + "|in=" + std::to_string((bottom).c * (bottom).elempack) \
    + "|out=" + std::to_string((top).c * (top).elempack) \
    + "|M=" + std::to_string(M) \
    + "|N=" + std::to_string(N) \
    + "|K=" + std::to_string(K) \
    + "|TM=" + std::to_string(TILE_M) \
    + "|TN=" + std::to_string(TILE_N) \
    + "|TK=" + std::to_string(TILE_K))
#endif
'''


IM2COL_OLD = r'''    #pragma omp parallel for num_threads(nT)
    for (int ppjk = 0; ppjk < nn_NK; ppjk++)
    {
        const int ppj = ppjk / nn_K;
        const int ppk = ppjk % nn_K;

        const int j = ppj * TILE_N;
        const int k = ppk * TILE_K;

        const int max_jj = std::min((N - j), TILE_N);
        const int max_kk = std::min((K - k), TILE_K);

        Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

        // im2col
        convolution_im2col_input_tile_bf16_fp16(bottom_blob, BT_tile, j, max_jj, k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);
    }
'''


IM2COL_NEW = r'''    {
        PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_SGEMM_PHASE_TAG("Convolution_arm::phase_fp16sa_sgemm_im2col", bottom_blob, top_blob), bottom_blob);
        #pragma omp parallel for num_threads(nT)
        for (int ppjk = 0; ppjk < nn_NK; ppjk++)
        {
            const int ppj = ppjk / nn_K;
            const int ppk = ppjk % nn_K;

            const int j = ppj * TILE_N;
            const int k = ppk * TILE_K;

            const int max_jj = std::min((N - j), TILE_N);
            const int max_kk = std::min((K - k), TILE_K);

            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            // im2col
            convolution_im2col_input_tile_bf16_fp16(bottom_blob, BT_tile, j, max_jj, k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);
        }
    }
'''


GEMM_OLD = r'''    #pragma omp parallel for num_threads(nT)
    for (int ppj = 0; ppj < nn_M; ppj++)
    {
        const int i = ppj * TILE_M;

        Mat topT_tile;
        if (K > TILE_K)
            topT_tile = topT_tileX.channel(get_omp_thread_num());

        const int max_ii = std::min((M - i), TILE_M);

        for (int j = 0; j < N; j += TILE_N)
        {
            const int max_jj = std::min((N - j), TILE_N);

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                const Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

                const Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                bool k_end = k + TILE_K >= K;

                convolution_gemm_transB_packed_tile_fp16sa(AT_tile, BT_tile, bias, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, opt.use_a53_a55_optimized_kernel);
            }
        }
    }
'''


GEMM_NEW = r'''    {
        PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_SGEMM_PHASE_TAG("Convolution_arm::phase_fp16sa_sgemm_gemm", bottom_blob, top_blob), bottom_blob);
        #pragma omp parallel for num_threads(nT)
        for (int ppj = 0; ppj < nn_M; ppj++)
        {
            const int i = ppj * TILE_M;

            Mat topT_tile;
            if (K > TILE_K)
                topT_tile = topT_tileX.channel(get_omp_thread_num());

            const int max_ii = std::min((M - i), TILE_M);

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    const Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

                    const Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    bool k_end = k + TILE_K >= K;

                    convolution_gemm_transB_packed_tile_fp16sa(AT_tile, BT_tile, bias, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, opt.use_a53_a55_optimized_kernel);
                }
            }
        }
    }
'''


def patch_once(text: str, old: str, new: str, label: str) -> tuple[str, int]:
    if new in text:
        return text, 0
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"expected one {label} block, found {count}")
    return text.replace(old, new, 1), 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    args = parser.parse_args()

    root = Path(args.ncnn_root)
    path = root / "src" / "layer" / "arm" / "convolution_im2col_gemm_fp16s.h"
    if not path.exists():
        raise SystemExit(f"missing file: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    if "PHYT_PROFILE_SCOPE_MAT" not in text:
        # The macro is normally provided by the including convolution cpp after source-timer patching.
        print("warning: PHYT_PROFILE_SCOPE_MAT not found in header text; verify source timers are patched")
    if "PHYT_CONV_SGEMM_PHASE_TAG" not in text:
        marker = "static void convolution_gemm_transB_packed_tile_fp16sa"
        if marker not in text:
            raise SystemExit("cannot find fp16sa gemm function marker")
        text = text.replace(marker, PHASE_MACRO + "\n" + marker, 1)

    text, im2col_changed = patch_once(text, IM2COL_OLD, IM2COL_NEW, "im2col phase")
    text, gemm_changed = patch_once(text, GEMM_OLD, GEMM_NEW, "gemm phase")
    path.write_text(text, encoding="utf-8")
    print(f"patched sgemm phase timers: {path} im2col={im2col_changed} gemm={gemm_changed}")


if __name__ == "__main__":
    main()

