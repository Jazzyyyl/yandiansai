#!/usr/bin/env python3
"""Add phase timers inside NCNN fp16sa Winograd63 convolution."""

from __future__ import annotations

import argparse
from pathlib import Path


PHASE_MACRO = r'''
#ifndef PHYT_CONV_WINOGRAD_PHASE_TAG
#define PHYT_CONV_WINOGRAD_PHASE_TAG(base, bottom, top) (std::string(base) \
    + "|algo=winograd63" \
    + "|outw=" + std::to_string((top).w) \
    + "|outh=" + std::to_string((top).h) \
    + "|tiles=" + std::to_string(tiles) \
    + "|in=" + std::to_string((bottom).c * (bottom).elempack) \
    + "|out=" + std::to_string((top).c * (top).elempack) \
    + "|M=" + std::to_string(M) \
    + "|N=" + std::to_string(N) \
    + "|K=" + std::to_string(K) \
    + "|B=" + std::to_string(B) \
    + "|TM=" + std::to_string(TILE_M) \
    + "|TN=" + std::to_string(TILE_N) \
    + "|TK=" + std::to_string(TILE_K))
#endif
'''


INPUT_OLD = r'''    if (nT > 1 && nn_NK < nT)
    {
        Mat B_tile(TILE_N * B * TILE_K, 2u, opt.workspace_allocator);

        for (int ppjk = 0; ppjk < nn_NK; ppjk++)
        {
            const int ppj = ppjk / nn_K;
            const int ppk = ppjk % nn_K;

            const int j = ppj * TILE_N;
            const int k = ppk * TILE_K;

            const int max_jj = std::min((N - j), TILE_N);
            const int max_kk = std::min((K - k), TILE_K);

            // transform input
            conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, nT);

            Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

            conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, nT);
        }
    }
    else
    {
        Mat B_tileX(TILE_N * B * TILE_K, 1, nT, 2u, opt.workspace_allocator);

        #pragma omp parallel for num_threads(nT)
        for (int ppjk = 0; ppjk < nn_NK; ppjk++)
        {
            const int ppj = ppjk / nn_K;
            const int ppk = ppjk % nn_K;

            const int j = ppj * TILE_N;
            const int k = ppk * TILE_K;

            const int max_jj = std::min((N - j), TILE_N);
            const int max_kk = std::min((K - k), TILE_K);

            Mat B_tile = B_tileX.channel(get_omp_thread_num());

            // transform input
            conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, 1);

            Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

            conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, 1);
        }
    }
'''


INPUT_NEW = r'''    {
        PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_input_transform_pack_wall", bottom_blob, top_blob), bottom_blob);
        if (nT > 1 && nn_NK < nT)
        {
            Mat B_tile(TILE_N * B * TILE_K, 2u, opt.workspace_allocator);

            for (int ppjk = 0; ppjk < nn_NK; ppjk++)
            {
                const int ppj = ppjk / nn_K;
                const int ppk = ppjk % nn_K;

                const int j = ppj * TILE_N;
                const int k = ppk * TILE_K;

                const int max_jj = std::min((N - j), TILE_N);
                const int max_kk = std::min((K - k), TILE_K);

                // transform input
                {
                    PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_input_transform_worksum", bottom_blob, top_blob), bottom_blob);
                    conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, nT);
                }

                Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

                {
                    PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_input_transpose_pack_worksum", bottom_blob, top_blob), bottom_blob);
                    conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, nT);
                }
            }
        }
        else
        {
            Mat B_tileX(TILE_N * B * TILE_K, 1, nT, 2u, opt.workspace_allocator);

            #pragma omp parallel for num_threads(nT)
            for (int ppjk = 0; ppjk < nn_NK; ppjk++)
            {
                const int ppj = ppjk / nn_K;
                const int ppk = ppjk % nn_K;

                const int j = ppj * TILE_N;
                const int k = ppk * TILE_K;

                const int max_jj = std::min((N - j), TILE_N);
                const int max_kk = std::min((K - k), TILE_K);

                Mat B_tile = B_tileX.channel(get_omp_thread_num());

                // transform input
                {
                    PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_input_transform_worksum", bottom_blob, top_blob), bottom_blob);
                    conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, 1);
                }

                Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

                {
                    PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_input_transpose_pack_worksum", bottom_blob, top_blob), bottom_blob);
                    conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, 1);
                }
            }
        }
    }
'''


GEMM_OUTPUT_OLD = r'''    #pragma omp parallel for num_threads(nT)
    for (int ppj = 0; ppj < nn_M; ppj++)
    {
        const int i = ppj * TILE_M;

        Mat top_tile = top_tileX.channel(get_omp_thread_num());

        const int max_ii = std::min((M - i), TILE_M);

        for (int j = 0; j < N; j += TILE_N)
        {
            const int max_jj = std::min((N - j), TILE_N);

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                const Mat AT_tile = AT.channel(i / TILE_M).depth(k / TILE_K);

                const Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

                conv3x3s1_winograd_gemm_transB_packed_tile_fp16sa(AT_tile, BT_tile, top_tile, B, max_ii, max_jj, k, max_kk, opt.use_a53_a55_optimized_kernel);
            }

            // transform output
            conv3x3s1_winograd63_transform_output_tile_fp16sa(top_tile, top_blob, bias, i, max_ii, j, max_jj);
        }
    }
'''


GEMM_OUTPUT_NEW = r'''    {
        PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_gemm_output_wall", bottom_blob, top_blob), bottom_blob);
        #pragma omp parallel for num_threads(nT)
        for (int ppj = 0; ppj < nn_M; ppj++)
        {
            const int i = ppj * TILE_M;

            Mat top_tile = top_tileX.channel(get_omp_thread_num());

            const int max_ii = std::min((M - i), TILE_M);

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);

                {
                    PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_gemm_worksum", bottom_blob, top_blob), bottom_blob);
                    for (int k = 0; k < K; k += TILE_K)
                    {
                        const int max_kk = std::min((K - k), TILE_K);

                        const Mat AT_tile = AT.channel(i / TILE_M).depth(k / TILE_K);

                        const Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

                        conv3x3s1_winograd_gemm_transB_packed_tile_fp16sa(AT_tile, BT_tile, top_tile, B, max_ii, max_jj, k, max_kk, opt.use_a53_a55_optimized_kernel);
                    }
                }

                // transform output
                {
                    PHYT_PROFILE_SCOPE_MAT(PHYT_CONV_WINOGRAD_PHASE_TAG("Convolution_arm::phase_fp16sa_winograd63_output_transform_worksum", bottom_blob, top_blob), bottom_blob);
                    conv3x3s1_winograd63_transform_output_tile_fp16sa(top_tile, top_blob, bias, i, max_ii, j, max_jj);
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

    path = Path(args.ncnn_root) / "src" / "layer" / "arm" / "convolution_3x3_winograd_fp16s.h"
    if not path.exists():
        raise SystemExit(f"missing file: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    if "PHYT_CONV_WINOGRAD_PHASE_TAG" not in text:
        marker = "static void conv3x3s1_winograd63_fp16sa"
        if marker not in text:
            raise SystemExit("cannot find winograd63 fp16sa function marker")
        text = text.replace(marker, PHASE_MACRO + "\n" + marker, 1)
    text, input_changed = patch_once(text, INPUT_OLD, INPUT_NEW, "winograd input transform phase")
    text, gemm_changed = patch_once(text, GEMM_OUTPUT_OLD, GEMM_OUTPUT_NEW, "winograd gemm/output phase")
    path.write_text(text, encoding="utf-8")
    print(f"patched winograd phase timers: {path} input={input_changed} gemm_output={gemm_changed}")


if __name__ == "__main__":
    main()

