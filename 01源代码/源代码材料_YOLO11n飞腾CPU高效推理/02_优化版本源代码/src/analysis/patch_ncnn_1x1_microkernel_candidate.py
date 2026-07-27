#!/usr/bin/env python3
"""Patch NCNN with a narrow fp16sa pack8 1x1 microkernel candidate."""

from __future__ import annotations

import argparse
from pathlib import Path


MICROKERNEL_MARKER = "PHYT_1X1_MICROKERNEL_CANDIDATE"
PROFILE_INCLUDE_MARKER = "PHYT_1X1_MICROKERNEL_PROFILE_INCLUDES"
PIPELINE_MARKER = "PHYT_1X1_MICROKERNEL_PIPELINE"
FORWARD_MARKER = "PHYT_1X1_MICROKERNEL_FORWARD"


PROFILE_INCLUDE_BLOCK = r'''// PHYT_1X1_MICROKERNEL_PROFILE_INCLUDES: optional hit/timer profile support.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>

'''


MICROKERNEL_BLOCK = r'''
// PHYT_1X1_MICROKERNEL_CANDIDATE: shape-specific pack8 fp16 1x1 direct kernel.
// It bypasses the SGEMM BT input tile for selected pointwise shapes only.
struct Phyt1x1MicrokernelStat
{
    const char* name;
    int w;
    int h;
    int in_channels;
    int out_channels;
    long long calls;
    long long pixels;
    double total_us;
    double max_us;
};

static Phyt1x1MicrokernelStat g_phyt_1x1_microkernel_stats[] = {
    {"160x160_32_32", 160, 160, 32, 32, 0, 0, 0.0, 0.0},
    {"80x80_80_80", 80, 80, 80, 80, 0, 0, 0.0, 0.0},
    {"80x80_96_128", 80, 80, 96, 128, 0, 0, 0.0, 0.0},
    {"other", 0, 0, 0, 0, 0, 0, 0.0, 0.0},
};

static std::mutex& phyt_1x1_microkernel_profile_mutex()
{
    static std::mutex m;
    return m;
}

static const char* phyt_1x1_microkernel_profile_path()
{
    const char* path = std::getenv("PHYT_1X1_MICROKERNEL_PROFILE_OUT");
    return path && path[0] ? path : 0;
}

static void phyt_1x1_microkernel_profile_dump()
{
    const char* path = phyt_1x1_microkernel_profile_path();
    if (!path)
    {
        return;
    }

    FILE* f = std::fopen(path, "w");
    if (!f)
    {
        return;
    }

    const char* label = std::getenv("PHYT_1X1_MICROKERNEL_PROFILE_LABEL");
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"label\": \"%s\",\n", label ? label : "");
    std::fprintf(f, "  \"scope\": \"phyt_1x1_microkernel\",\n");
    std::fprintf(f, "  \"rows\": [\n");
    for (int i = 0; i < 4; i++)
    {
        const Phyt1x1MicrokernelStat& s = g_phyt_1x1_microkernel_stats[i];
        if (i)
        {
            std::fprintf(f, ",\n");
        }
        std::fprintf(f, "    {\"name\": \"%s\", \"w\": %d, \"h\": %d, \"in_channels\": %d, \"out_channels\": %d, \"calls\": %lld, \"pixels\": %lld, \"total_us\": %.6f, \"mean_us\": %.6f, \"max_us\": %.6f}",
            s.name, s.w, s.h, s.in_channels, s.out_channels, s.calls, s.pixels, s.total_us, s.calls > 0 ? s.total_us / s.calls : 0.0, s.max_us);
    }
    std::fprintf(f, "\n  ]\n");
    std::fprintf(f, "}\n");
    std::fclose(f);
}

static bool phyt_1x1_microkernel_profile_enabled()
{
    static int enabled = -1;
    if (enabled < 0)
    {
        enabled = phyt_1x1_microkernel_profile_path() ? 1 : 0;
        if (enabled)
        {
            std::atexit(phyt_1x1_microkernel_profile_dump);
        }
    }
    return enabled != 0;
}

static int phyt_1x1_microkernel_profile_shape_id(int w, int h, int in_channels, int out_channels)
{
    if (w == 160 && h == 160 && in_channels == 32 && out_channels == 32) return 0;
    if (w == 80 && h == 80 && in_channels == 80 && out_channels == 80) return 1;
    if (w == 80 && h == 80 && in_channels == 96 && out_channels == 128) return 2;
    return 3;
}

static void phyt_1x1_microkernel_profile_record(int shape_id, int pixels, double elapsed_us)
{
    if (shape_id < 0 || shape_id >= 4)
    {
        shape_id = 3;
    }
    std::lock_guard<std::mutex> lock(phyt_1x1_microkernel_profile_mutex());
    Phyt1x1MicrokernelStat& s = g_phyt_1x1_microkernel_stats[shape_id];
    s.calls += 1;
    s.pixels += pixels;
    s.total_us += elapsed_us;
    if (elapsed_us > s.max_us)
    {
        s.max_us = elapsed_us;
    }
}

static void phyt_conv1x1s1_pack8_fp16sa_neon(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, const Option& opt)
{
    const int pixels = bottom_blob.w * bottom_blob.h;
    const int in_pack = bottom_blob.c;
    const int out_pack = top_blob.c;
    const int blocks = (pixels + 3) / 4;
    const bool do_profile = phyt_1x1_microkernel_profile_enabled();
    const int profile_shape_id = do_profile ? phyt_1x1_microkernel_profile_shape_id(bottom_blob.w, bottom_blob.h, in_pack * 8, out_pack * 8) : -1;
    const std::chrono::high_resolution_clock::time_point profile_start = do_profile ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point();

    const __fp16* input = (const __fp16*)bottom_blob;
    const __fp16* weights = (const __fp16*)weight_data_tm;
    const __fp16* bias = bias_data.empty() ? 0 : (const __fp16*)bias_data;
    __fp16* output = (__fp16*)top_blob;

    #pragma omp parallel for collapse(2) num_threads(opt.num_threads) schedule(static)
    for (int op = 0; op < out_pack; op++)
    {
        for (int b = 0; b < blocks; b++)
        {
            const int n0 = b * 4;
            const int remain = pixels - n0 >= 4 ? 4 : pixels - n0;
            float16x8_t acc0 = bias ? vld1q_f16(bias + op * 8) : vdupq_n_f16((__fp16)0.f);
            float16x8_t acc1 = acc0;
            float16x8_t acc2 = acc0;
            float16x8_t acc3 = acc0;

            for (int ip = 0; ip < in_pack; ip++)
            {
                const __fp16* in0 = input + ((size_t)ip * pixels + n0) * 8;
                const __fp16* wbase = weights + ((size_t)op * in_pack + ip) * 64;
                for (int lane = 0; lane < 8; lane++)
                {
                    const float16x8_t wv = vld1q_f16(wbase + lane * 8);
                    acc0 = vfmaq_f16(acc0, wv, vdupq_n_f16(in0[lane]));
                    if (remain > 1) acc1 = vfmaq_f16(acc1, wv, vdupq_n_f16(in0[8 + lane]));
                    if (remain > 2) acc2 = vfmaq_f16(acc2, wv, vdupq_n_f16(in0[16 + lane]));
                    if (remain > 3) acc3 = vfmaq_f16(acc3, wv, vdupq_n_f16(in0[24 + lane]));
                }
            }

            __fp16* out0 = output + ((size_t)op * pixels + n0) * 8;
            vst1q_f16(out0, acc0);
            if (remain > 1) vst1q_f16(out0 + 8, acc1);
            if (remain > 2) vst1q_f16(out0 + 16, acc2);
            if (remain > 3) vst1q_f16(out0 + 24, acc3);
        }
    }

    if (do_profile)
    {
        const std::chrono::high_resolution_clock::time_point profile_end = std::chrono::high_resolution_clock::now();
        const double elapsed_us = std::chrono::duration<double, std::micro>(profile_end - profile_start).count();
        phyt_1x1_microkernel_profile_record(profile_shape_id, pixels, elapsed_us);
    }
}

'''


PIPELINE_BOOL_BLOCK = r'''    // PHYT_1X1_MICROKERNEL_PIPELINE: keep SGEMM weights and also prepare
    // direct packed weights for layers that may use the custom microkernel.
    const bool phyt_1x1_microkernel_layer =
        kernel_w == 1 && kernel_h == 1 &&
        dilation_w == 1 && dilation_h == 1 &&
        stride_w == 1 && stride_h == 1 &&
        elempack == 8 && out_elempack == 8 &&
        ((num_input == 32 && num_output == 32) ||
         (num_input == 80 && num_output == 80));

'''


FORWARD_BLOCK = r'''    // PHYT_1X1_MICROKERNEL_FORWARD: only use the custom kernel on promoted exact shapes.
    const bool phyt_1x1_microkernel_candidate =
        kernel_w == 1 && kernel_h == 1 &&
        dilation_w == 1 && dilation_h == 1 &&
        stride_w == 1 && stride_h == 1 &&
        elempack == 8 && out_elempack == 8 &&
        activation_type == 0 &&
        !weight_data_tm.empty() &&
        ((bottom_blob_bordered.w == 160 && bottom_blob_bordered.h == 160 && num_input == 32 && num_output == 32) ||
         (bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 80 && num_output == 80));
    if (phyt_1x1_microkernel_candidate)
    {
        phyt_conv1x1s1_pack8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);
        return 0;
    }

'''


def pipeline_bool_block(include_below_gate: bool) -> str:
    if not include_below_gate:
        return PIPELINE_BOOL_BLOCK
    return PIPELINE_BOOL_BLOCK.replace(
        "(num_input == 80 && num_output == 80));",
        "(num_input == 80 && num_output == 80) ||\n"
        "         (num_input == 96 && num_output == 128));",
    )


def forward_block(include_below_gate: bool) -> str:
    if not include_below_gate:
        return FORWARD_BLOCK
    return FORWARD_BLOCK.replace(
        "(bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 80 && num_output == 80));",
        "(bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 80 && num_output == 80) ||\n"
        "         (bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 96 && num_output == 128));",
    )


MICROKERNEL_INSERT_AFTER = '''static void convolution_transform_kernel_packed_fp16s_neon(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, int kernel_w, int kernel_h, int elempack, int out_elempack)
{
    const int maxk = kernel_w * kernel_h;

    // src = kw-kh-inch-outch
    // dst = pb-pa-kw-kh-inch/pa-outch/pb
    {
        Mat weight_data_r2 = weight_data.reshape(maxk, num_input, num_output);

        weight_data_tm.create(maxk, num_input / elempack, num_output / out_elempack, (size_t)2u * elempack * out_elempack, elempack * out_elempack);

        for (int q = 0; q + (out_elempack - 1) < num_output; q += out_elempack)
        {
            __fp16* g00 = weight_data_tm.channel(q / out_elempack);

            for (int p = 0; p + (elempack - 1) < num_input; p += elempack)
            {
                for (int k = 0; k < maxk; k++)
                {
                    for (int i = 0; i < elempack; i++)
                    {
                        for (int j = 0; j < out_elempack; j++)
                        {
                            const float* k00 = weight_data_r2.channel(q + j).row(p + i);

                            g00[0] = (__fp16)k00[k];

                            g00++;
                        }
                    }
                }
            }
        }
    }
}

'''


PIPELINE_IF_OLD = "    if (opt.use_fp16_arithmetic && ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1)))\n"
PIPELINE_TRANSFORM_OLD = "        convolution_im2col_gemm_transform_kernel_fp16sa(weight_data, weight_sgemm_data, num_input, num_output, kernel_w, kernel_h, opt);\n"
PIPELINE_TRANSFORM_NEW = r'''        convolution_im2col_gemm_transform_kernel_fp16sa(weight_data, weight_sgemm_data, num_input, num_output, kernel_w, kernel_h, opt);
        if (phyt_1x1_microkernel_layer)
        {
            convolution_transform_kernel_packed_fp16s_neon(weight_data, weight_data_tm, num_input, num_output, kernel_w, kernel_h, elempack, out_elempack);
        }
'''
FORWARD_IF_OLD = "    if ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1))\n"


def patch_file(path: Path, include_below_gate: bool) -> int:
    text = path.read_text(encoding="utf-8", errors="ignore")
    changed = 0

    if PROFILE_INCLUDE_MARKER not in text:
        namespace_marker = "namespace ncnn {\n"
        if namespace_marker in text:
            text = text.replace(namespace_marker, PROFILE_INCLUDE_BLOCK + namespace_marker, 1)
        else:
            text = PROFILE_INCLUDE_BLOCK + text
        changed += 1

    if MICROKERNEL_MARKER not in text:
        if MICROKERNEL_INSERT_AFTER not in text:
            raise SystemExit(f"cannot find packed fp16s transform helper in {path}")
        text = text.replace(MICROKERNEL_INSERT_AFTER, MICROKERNEL_INSERT_AFTER + MICROKERNEL_BLOCK, 1)
        changed += 1

    if PIPELINE_MARKER not in text:
        pipeline_if_count = text.count(PIPELINE_IF_OLD)
        if pipeline_if_count != 1:
            raise SystemExit(f"expected one fp16sa create_pipeline sgemm if block in {path}, found {pipeline_if_count}")
        transform_count = text.count(PIPELINE_TRANSFORM_OLD)
        if transform_count != 1:
            raise SystemExit(f"expected one fp16sa sgemm kernel transform in {path}, found {transform_count}")
        text = text.replace(PIPELINE_IF_OLD, pipeline_bool_block(include_below_gate) + PIPELINE_IF_OLD, 1)
        text = text.replace(PIPELINE_TRANSFORM_OLD, PIPELINE_TRANSFORM_NEW, 1)
        changed += 1

    if FORWARD_MARKER not in text:
        forward_if_count = text.count(FORWARD_IF_OLD)
        if forward_if_count != 1:
            raise SystemExit(f"expected one fp16sa forward sgemm if block in {path}, found {forward_if_count}")
        text = text.replace(FORWARD_IF_OLD, forward_block(include_below_gate) + FORWARD_IF_OLD, 1)
        changed += 1

    if changed:
        path.write_text(text, encoding="utf-8")
    else:
        print(f"already patched: {path}")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    parser.add_argument("--include-below-gate", action="store_true", help="also enable the 80x80 96->128 micro-positive shape")
    args = parser.parse_args()

    path = Path(args.ncnn_root) / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp"
    if not path.exists():
        raise SystemExit(f"missing NCNN fp16sa source: {path}")
    changed = patch_file(path, args.include_below_gate)
    print(f"patched 1x1 microkernel candidate: {path} changed={changed}")


if __name__ == "__main__":
    main()

