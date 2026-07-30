// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2022 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#include "convolution_arm.h"

#include "cpu.h"

#include <sched.h>
#include <stdio.h>
#include <stdlib.h>

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

#include "arm_activation.h"
#include "arm_usability.h"

namespace ncnn {

#if __ARM_NEON
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
#include "convolution_packed_fp16s.h"

#include "convolution_3x3_winograd_fp16s.h"

#include "convolution_im2col_gemm_bf16s_fp16s.h"
#include "convolution_im2col_gemm_fp16s.h"

#if NCNN_GNU_INLINE_ASM
#include "convolution_3x3_pack4_fp16s.h"
#include "convolution_3x3_pack1to8_fp16s.h"
#include "convolution_3x3_pack1to4_fp16s.h"
#include "convolution_3x3_pack8_fp16s.h"
#include "convolution_5x5_pack8_fp16s.h"
#include "convolution_7x7_pack1to8_fp16s.h"
#endif // NCNN_GNU_INLINE_ASM
#endif
#endif // __ARM_NEON

#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
static void convolution_transform_kernel_packed_fp16s_neon(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, int kernel_w, int kernel_h, int elempack, int out_elempack)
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


// PHYT_1X1_MICROKERNEL_CANDIDATE: shape-specific pack8 fp16 1x1 direct kernel.
// HC-CV03 adds two-output-pack input reuse.  HC-CV04/05 change only these
// compile-time search constants, preserving the exact accumulation order.
#define PHYT_RT7V2_SPATIAL_TILE 6
#define PHYT_RT7V2_K_UNROLL 1
static NCNN_FORCEINLINE float16x8_t phyt_exact_silu_fp16(float16x8_t _v)
{
    const float16x8_t _one = vdupq_n_f16(1.f);
    return vdivq_f16(_v, vaddq_f16(_one, exp_ps_f16(vnegq_f16(_v))));
}

template<int pixel_unroll>
static int phyt_quantize_fp16sa_segmented_pack8_impl(const std::vector<Mat>& bottom_blobs, Mat& top_blob_int8, float quantize_scale, const Option& opt)
{
    if (bottom_blobs.size() < 2 || top_blob_int8.dims != 3 || top_blob_int8.elempack != 8 ||
        top_blob_int8.elembits() != 8 || !(quantize_scale > 0.f))
        return -233;

    const int w = bottom_blobs[0].w;
    const int h = bottom_blobs[0].h;
    const int size = w * h;
    int total_channels = 0;
    for (size_t segment = 0; segment < bottom_blobs.size(); segment++)
    {
        const Mat& blob = bottom_blobs[segment];
        if (blob.dims != 3 || blob.w != w || blob.h != h || blob.elempack != 8 || blob.elembits() != 16)
            return -233;
        total_channels += blob.c;
    }
    if (top_blob_int8.w != w || top_blob_int8.h != h || top_blob_int8.c != total_channels)
        return -233;

    // Identical to Quantize_arm::forward_fp16sa: fp32 scale is rounded once
    // to fp16 and each fp16 lane is multiplied before float2int8.
    const float16x8_t _scale = vdupq_n_f16((__fp16)quantize_scale);

    #pragma omp parallel for num_threads(opt.num_threads) schedule(static)
    for (int global_q = 0; global_q < total_channels; global_q++)
    {
        int segment_index = 0;
        int local_q = global_q;
        while (local_q >= bottom_blobs[segment_index].c)
        {
            local_q -= bottom_blobs[segment_index].c;
            segment_index++;
        }
        const __fp16* ptr = bottom_blobs[segment_index].channel(local_q);
        signed char* outptr = top_blob_int8.channel(global_q);

        int i = 0;
        if (pixel_unroll == 4)
        {
            for (; i + 3 < size; i += 4)
            {
                vst1_s8(outptr, float2int8(vmulq_f16(vld1q_f16(ptr), _scale)));
                vst1_s8(outptr + 8, float2int8(vmulq_f16(vld1q_f16(ptr + 8), _scale)));
                vst1_s8(outptr + 16, float2int8(vmulq_f16(vld1q_f16(ptr + 16), _scale)));
                vst1_s8(outptr + 24, float2int8(vmulq_f16(vld1q_f16(ptr + 24), _scale)));
                ptr += 32;
                outptr += 32;
            }
        }
        else
        {
            for (; i + 1 < size; i += 2)
            {
                vst1_s8(outptr, float2int8(vmulq_f16(vld1q_f16(ptr), _scale)));
                vst1_s8(outptr + 8, float2int8(vmulq_f16(vld1q_f16(ptr + 8), _scale)));
                ptr += 16;
                outptr += 16;
            }
        }
        for (; i < size; i++)
        {
            vst1_s8(outptr, float2int8(vmulq_f16(vld1q_f16(ptr), _scale)));
            ptr += 8;
            outptr += 8;
        }
    }

    return 0;
}

int phyt_quantize_fp16sa_segmented_pack8(const std::vector<Mat>& bottom_blobs, Mat& top_blob_int8, float quantize_scale, int pixel_unroll, const Option& opt)
{
    if (pixel_unroll == 2)
        return phyt_quantize_fp16sa_segmented_pack8_impl<2>(bottom_blobs, top_blob_int8, quantize_scale, opt);
    if (pixel_unroll == 4)
        return phyt_quantize_fp16sa_segmented_pack8_impl<4>(bottom_blobs, top_blob_int8, quantize_scale, opt);
    return -233;
}

template<int spatial_tile>
static void phyt_conv1x1s1_pack8_fp16sa_neon(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, bool fuse_exact_silu, const Option& opt)
{
    const int pixels = bottom_blob.w * bottom_blob.h;
    const int in_pack = bottom_blob.c;
    const int out_pack = top_blob.c;
    const int blocks = (pixels + spatial_tile - 1) / spatial_tile;
    const int out_pairs = out_pack / 2;

    const __fp16* input = (const __fp16*)bottom_blob;
    const __fp16* weights = (const __fp16*)weight_data_tm;
    const __fp16* bias = bias_data.empty() ? 0 : (const __fp16*)bias_data;
    __fp16* output = (__fp16*)top_blob;

    #pragma omp parallel for collapse(2) num_threads(opt.num_threads) schedule(static)
    for (int pair = 0; pair < out_pairs; pair++)
    {
        for (int b = 0; b < blocks; b++)
        {
            const int op = pair * 2;
            const int n0 = b * spatial_tile;
            const int remain = pixels - n0 >= spatial_tile ? spatial_tile : pixels - n0;
            const float16x8_t bias0 = bias ? vld1q_f16(bias + op * 8) : vdupq_n_f16((__fp16)0.f);
            const float16x8_t bias1 = bias ? vld1q_f16(bias + (op + 1) * 8) : vdupq_n_f16((__fp16)0.f);
            float16x8_t acc0[spatial_tile];
            float16x8_t acc1[spatial_tile];
            #pragma GCC unroll 8
            for (int n = 0; n < spatial_tile; n++)
            {
                acc0[n] = bias0;
                acc1[n] = bias1;
            }

            const auto accumulate_ip = [&](int ip)
            {
                const __fp16* in0 = input + ((size_t)ip * pixels + n0) * 8;
                const __fp16* wbase0 = weights + ((size_t)op * in_pack + ip) * 64;
                const __fp16* wbase1 = weights + ((size_t)(op + 1) * in_pack + ip) * 64;
                #pragma GCC unroll 8
                for (int lane = 0; lane < 8; lane++)
                {
                    const float16x8_t wv0 = vld1q_f16(wbase0 + lane * 8);
                    const float16x8_t wv1 = vld1q_f16(wbase1 + lane * 8);
                    #pragma GCC unroll 8
                    for (int n = 0; n < spatial_tile; n++)
                    {
                        if (n < remain)
                        {
                            const float16x8_t sx = vdupq_n_f16(in0[n * 8 + lane]);
                            acc0[n] = vfmaq_f16(acc0[n], wv0, sx);
                            acc1[n] = vfmaq_f16(acc1[n], wv1, sx);
                        }
                    }
                }
            };
            int ip = 0;
            for (; ip + PHYT_RT7V2_K_UNROLL <= in_pack; ip += PHYT_RT7V2_K_UNROLL)
            {
                accumulate_ip(ip);
#if PHYT_RT7V2_K_UNROLL == 2
                accumulate_ip(ip + 1);
#endif
            }
            for (; ip < in_pack; ip++) accumulate_ip(ip);

            __fp16* out0 = output + ((size_t)op * pixels + n0) * 8;
            __fp16* out1 = output + ((size_t)(op + 1) * pixels + n0) * 8;
            #pragma GCC unroll 8
            for (int n = 0; n < spatial_tile; n++)
            {
                if (n < remain)
                {
                    // acc is already fp16, exactly matching the value that
                    // the unfused path stores and Swish reloads.  Applying
                    // SiLU here therefore removes traffic without moving the
                    // numerical rounding boundary.
                    const float16x8_t outv0 = fuse_exact_silu ? phyt_exact_silu_fp16(acc0[n]) : acc0[n];
                    const float16x8_t outv1 = fuse_exact_silu ? phyt_exact_silu_fp16(acc1[n]) : acc1[n];
                    vst1q_f16(out0 + n * 8, outv0);
                    vst1q_f16(out1 + n * 8, outv1);
                }
            }
        }
    }
}

// HC-CV20: logically concatenate pack8 channel segments inside the K loop.
// Segment order is the original Concat order, so global-ip/lane accumulation
// remains bit-for-bit identical to the materialized tensor path.
static void phyt_conv1x1s1_pack8_fp16sa_segmented_neon(const std::vector<Mat>& bottom_blobs, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, bool fuse_exact_silu, const Option& opt)
{
    const int pixels = bottom_blobs[0].w * bottom_blobs[0].h;
    int in_pack = 0;
    for (size_t segment = 0; segment < bottom_blobs.size(); segment++)
        in_pack += bottom_blobs[segment].c;

    const int out_pack = top_blob.c;
    const int blocks = (pixels + PHYT_RT7V2_SPATIAL_TILE - 1) / PHYT_RT7V2_SPATIAL_TILE;
    const int out_pairs = out_pack / 2;
    const __fp16* weights = (const __fp16*)weight_data_tm;
    const __fp16* bias = bias_data.empty() ? 0 : (const __fp16*)bias_data;
    __fp16* output = (__fp16*)top_blob;

    #pragma omp parallel for collapse(2) num_threads(opt.num_threads) schedule(static)
    for (int pair = 0; pair < out_pairs; pair++)
    {
        for (int b = 0; b < blocks; b++)
        {
            const int op = pair * 2;
            const int n0 = b * PHYT_RT7V2_SPATIAL_TILE;
            const int remain = pixels - n0 >= PHYT_RT7V2_SPATIAL_TILE ? PHYT_RT7V2_SPATIAL_TILE : pixels - n0;
            const float16x8_t bias0 = bias ? vld1q_f16(bias + op * 8) : vdupq_n_f16((__fp16)0.f);
            const float16x8_t bias1 = bias ? vld1q_f16(bias + (op + 1) * 8) : vdupq_n_f16((__fp16)0.f);
            float16x8_t acc0[PHYT_RT7V2_SPATIAL_TILE];
            float16x8_t acc1[PHYT_RT7V2_SPATIAL_TILE];
            #pragma GCC unroll 8
            for (int n = 0; n < PHYT_RT7V2_SPATIAL_TILE; n++)
            {
                acc0[n] = bias0;
                acc1[n] = bias1;
            }

            int global_ip = 0;
            for (size_t segment = 0; segment < bottom_blobs.size(); segment++)
            {
                const Mat& segment_blob = bottom_blobs[segment];
                const __fp16* segment_input = (const __fp16*)segment_blob;
                for (int local_ip = 0; local_ip < segment_blob.c; local_ip++, global_ip++)
                {
                    const __fp16* in0 = segment_input + ((size_t)local_ip * pixels + n0) * 8;
                    const __fp16* wbase0 = weights + ((size_t)op * in_pack + global_ip) * 64;
                    const __fp16* wbase1 = weights + ((size_t)(op + 1) * in_pack + global_ip) * 64;
                    #pragma GCC unroll 8
                    for (int lane = 0; lane < 8; lane++)
                    {
                        const float16x8_t wv0 = vld1q_f16(wbase0 + lane * 8);
                        const float16x8_t wv1 = vld1q_f16(wbase1 + lane * 8);
                        #pragma GCC unroll 8
                        for (int n = 0; n < PHYT_RT7V2_SPATIAL_TILE; n++)
                        {
                            if (n < remain)
                            {
                                const float16x8_t sx = vdupq_n_f16(in0[n * 8 + lane]);
                                acc0[n] = vfmaq_f16(acc0[n], wv0, sx);
                                acc1[n] = vfmaq_f16(acc1[n], wv1, sx);
                            }
                        }
                    }
                }
            }

            __fp16* out0 = output + ((size_t)op * pixels + n0) * 8;
            __fp16* out1 = output + ((size_t)(op + 1) * pixels + n0) * 8;
            #pragma GCC unroll 8
            for (int n = 0; n < PHYT_RT7V2_SPATIAL_TILE; n++)
            {
                if (n < remain)
                {
                    const float16x8_t outv0 = fuse_exact_silu ? phyt_exact_silu_fp16(acc0[n]) : acc0[n];
                    const float16x8_t outv1 = fuse_exact_silu ? phyt_exact_silu_fp16(acc1[n]) : acc1[n];
                    vst1q_f16(out0 + n * 8, outv0);
                    vst1q_f16(out1 + n * 8, outv1);
                }
            }
        }
    }
}

int Convolution_arm::forward_fp16sa_segmented(const std::vector<Mat>& bottom_blobs, Mat& top_blob, const Option& opt) const
{
    if (bottom_blobs.size() < 2 || kernel_w != 1 || kernel_h != 1 || dilation_w != 1 || dilation_h != 1 || stride_w != 1 || stride_h != 1)
        return -233;
    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0)
        return -233;
    if (activation_type != 0 && activation_type != 7)
        return -233;

    const int w = bottom_blobs[0].w;
    const int h = bottom_blobs[0].h;
    int total_in_pack = 0;
    for (size_t segment = 0; segment < bottom_blobs.size(); segment++)
    {
        const Mat& blob = bottom_blobs[segment];
        if (blob.dims != 3 || blob.w != w || blob.h != h || blob.elempack != 8 || blob.elembits() != 16)
            return -233;
        total_in_pack += blob.c;
    }

    const int expected_input = weight_data_size / num_output;
    if (total_in_pack * 8 != expected_input || num_output % 16 != 0)
        return -233;
    const bool promoted_shape =
        (w == 160 && h == 160 && expected_input == 48 && num_output == 64) ||
        (w == 40 && h == 40 && expected_input == 192 && num_output == 128);
    if (!promoted_shape || weight_data_tm.empty())
        return -233;

    top_blob.create(w, h, num_output / 8, (size_t)16u, 8, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    phyt_conv1x1s1_pack8_fp16sa_segmented_neon(bottom_blobs, top_blob, weight_data_tm, bias_data_fp16, activation_type == 7, opt);
    return 0;
}

int Convolution_arm::create_pipeline_fp16s(const Option& opt)
{
    const int maxk = kernel_w * kernel_h;
    const int num_input = weight_data_size / maxk / num_output;

    int elempack = 1;
    int out_elempack = 1;

    if (opt.use_packing_layout)
    {
        elempack = opt.use_fp16_arithmetic && num_input % 8 == 0 ? 8 : num_input % 4 == 0 ? 4 : 1;
        out_elempack = opt.use_fp16_arithmetic && num_output % 8 == 0 ? 8 : num_output % 4 == 0 ? 4 : 1;
    }

    bool prefer_winograd = (opt.use_winograd23_convolution || opt.use_winograd43_convolution || opt.use_winograd63_convolution) && (num_input >= 16 || num_output >= 16);

    if (opt.use_fp16_arithmetic && opt.use_winograd_convolution && prefer_winograd && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
    {
        // dynamic shape
        if (opt.use_winograd63_convolution && (num_input <= 128 && num_output <= 128))
            conv3x3s1_winograd63_transform_kernel_fp16sa(weight_data, weight_winograd63_data, num_input, num_output, opt);
        else if (opt.use_winograd43_convolution && (num_input >= 16 && num_output >= 16))
            conv3x3s1_winograd43_transform_kernel_fp16sa(weight_data, weight_winograd43_data, num_input, num_output, opt);
        else
            conv3x3s1_winograd23_transform_kernel_fp16sa(weight_data, weight_winograd23_data, num_input, num_output, opt);

        if (opt.lightmode)
            weight_data.release();

        if (opt.use_fp16_arithmetic)
        {
            ncnn::cast_float32_to_float16(bias_data, bias_data_fp16, opt);
        }

        return 0;
    }

    int l2_cache_size_fp16 = get_cpu_level2_cache_size() / sizeof(unsigned short);
    bool prefer_sgemm = num_input * num_output * kernel_w * kernel_h * dilation_w * dilation_h * stride_w * stride_h * 2 > l2_cache_size_fp16 || (num_input > 16 || num_output > 16);

#if NCNN_GNU_INLINE_ASM
    if (elempack == 8 && out_elempack == 8)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2 && (num_input < 64 || num_output < 128))
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2 && (num_input < 16 || num_output < 88))
        {
            prefer_sgemm = false;
        }
    }

    if (elempack == 1 && out_elempack == 8)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 7 && kernel_h == 7 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
    }

    if (elempack == 4 && out_elempack == 4)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
    }

    if (elempack == 1 && out_elempack == 4)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        else if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
        else if (kernel_w == 7 && kernel_h == 7 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
    }
#endif // NCNN_GNU_INLINE_ASM

    // PHYT_1X1_MICROKERNEL_PIPELINE: keep SGEMM weights and also prepare
    // direct packed weights for layers that may use the custom microkernel.
    const bool phyt_1x1_microkernel_layer =
        kernel_w == 1 && kernel_h == 1 &&
        dilation_w == 1 && dilation_h == 1 &&
        stride_w == 1 && stride_h == 1 &&
        elempack == 8 && out_elempack == 8 &&
        ((num_input == 32 && num_output == 32) ||
         (num_input == 48 && num_output == 64) ||
         (num_input == 64 && num_output == 64) ||
         (num_input == 80 && num_output == 80) ||
         (num_input == 96 && num_output == 128) ||
         (num_input == 192 && num_output == 128) ||
         (num_input == 256 && num_output == 64));

    if (opt.use_fp16_arithmetic && ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1)))
    {
        convolution_im2col_gemm_transform_kernel_fp16sa(weight_data, weight_sgemm_data, num_input, num_output, kernel_w, kernel_h, opt);
        if (phyt_1x1_microkernel_layer)
        {
            convolution_transform_kernel_packed_fp16s_neon(weight_data, weight_data_tm, num_input, num_output, kernel_w, kernel_h, elempack, out_elempack);
        }

        ncnn::cast_float32_to_float16(bias_data, bias_data_fp16, opt);

        if (opt.lightmode)
            weight_data.release();

        return 0;
    }

#if NCNN_GNU_INLINE_ASM
    if ((elempack == 8 && out_elempack == 8 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
            || (elempack == 8 && out_elempack == 8 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
            || (elempack == 8 && out_elempack == 8 && kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
            || (elempack == 8 && out_elempack == 8 && kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
            || (elempack == 1 && out_elempack == 8 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
            || (elempack == 1 && out_elempack == 8 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
            || (elempack == 1 && out_elempack == 8 && kernel_w == 7 && kernel_h == 7 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
            || (opt.use_fp16_arithmetic && elempack == 4 && out_elempack == 4 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
            || (opt.use_fp16_arithmetic && elempack == 1 && out_elempack == 4 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
            || (opt.use_fp16_arithmetic && elempack == 1 && out_elempack == 4 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2))
    {
        convolution_transform_kernel_packed_fp16s_neon(weight_data, weight_data_tm, num_input, num_output, kernel_w, kernel_h, elempack, out_elempack);
    }
    else
#endif // NCNN_GNU_INLINE_ASM
    {
        convolution_transform_kernel_packed_fp16s(weight_data, weight_data_tm, num_input, num_output, kernel_w, kernel_h);
    }

    if (opt.use_fp16_arithmetic)
    {
        ncnn::cast_float32_to_float16(bias_data, bias_data_fp16, opt);
    }

    if (opt.lightmode)
        weight_data.release();

    return 0;
}

int Convolution_arm::forward_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    // NCNN_LOGE("Convolution input %d x %d  pad = %d %d  ksize=%d %d  stride=%d %d", w, h, pad_w, pad_h, kernel_w, kernel_h, stride_w, stride_h);

    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

    Mat bottom_blob_bordered;
    make_padding(bottom_blob, bottom_blob_bordered, opt);
    if (bottom_blob_bordered.empty())
        return -100;

    w = bottom_blob_bordered.w;
    h = bottom_blob_bordered.h;

    int outw = (w - kernel_extent_w) / stride_w + 1;
    int outh = (h - kernel_extent_h) / stride_h + 1;
    int out_elempack = (opt.use_packing_layout && num_output % 4 == 0) ? 4 : 1;
    size_t out_elemsize = elemsize / elempack * out_elempack;

    top_blob.create(outw, outh, num_output / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // TODO dilated conv for bf16s
    //     if ((!support_packing || !opt.use_packing_layout) && kernel_w == kernel_h && dilation_w != 1 && dilation_h == dilation_w && stride_w == 1 && stride_h == 1)
    //     {
    //         return forwardDilation_arm(bottom_blob_bordered, top_blob, opt);
    //     }

    if (elempack == 4 && out_elempack == 4)
    {
        convolution_packed_fp16s(bottom_blob_bordered, top_blob, weight_data_tm, bias_data, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
    }

    if (elempack == 1 && out_elempack == 4)
    {
        convolution_packed_fp16s(bottom_blob_bordered, top_blob, weight_data_tm, bias_data, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
    }

    if (elempack == 4 && out_elempack == 1)
    {
        convolution_packed_fp16s(bottom_blob_bordered, top_blob, weight_data_tm, bias_data, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
    }

    if (elempack == 1 && out_elempack == 1)
    {
        convolution_packed_fp16s(bottom_blob_bordered, top_blob, weight_data_tm, bias_data, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
    }

    return 0;
}

int Convolution_arm::forward_fp16sa(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    // NCNN_LOGE("Convolution input %d x %d  pad = %d %d  ksize=%d %d  stride=%d %d", w, h, pad_w, pad_h, kernel_w, kernel_h, stride_w, stride_h);

    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

    const bool hc_cv30_target =
        w == 640 && h == 640 && channels == 3 && elempack == 1 && bottom_blob.elembits() == 16 &&
        num_output == 16 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 &&
        stride_w == 2 && stride_h == 2 && pad_left == 1 && pad_right == 1 && pad_top == 1 && pad_bottom == 1 &&
        activation_type == 0 && !weight_data_tm.empty();
    if (hc_cv30_target)
    {
        const size_t out_elemsize = elemsize / elempack * 8;
        top_blob.create(320, 320, 2, out_elemsize, 8, opt.blob_allocator);
        if (top_blob.empty())
            return -100;
        hc_cv30_conv3x3s2_pack1to8_fp16sa_neon_nopad_ho16(bottom_blob, top_blob, weight_data_tm, bias_data_fp16, opt);
        return 0;
    }

    const bool hc_cv39_conv7_target =
        w == 160 && h == 160 && channels == 8 && elempack == 8 && bottom_blob.elembits() == 16 &&
        num_output == 64 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 &&
        stride_w == 2 && stride_h == 2 && pad_left == 1 && pad_right == 1 && pad_top == 1 && pad_bottom == 1 &&
        activation_type == 0 && !weight_data_tm.empty();
    static const bool hc_cv39_conv7_sparse_pad = []() {
        const char* value = getenv("HC_CV39_CONV7_SPARSE_PAD");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    if (hc_cv39_conv7_target && hc_cv39_conv7_sparse_pad)
    {
        Mat hc_cv39_sparse_bordered;
        hc_cv39_sparse_bordered.create(162, 162, 8, elemsize, 8, opt.workspace_allocator);
        if (hc_cv39_sparse_bordered.empty())
            return -100;
        hc_cv39_materialize_conv7_sparse_padding(bottom_blob, hc_cv39_sparse_bordered, opt);

        top_blob.create(80, 80, 8, elemsize, 8, opt.blob_allocator);
        if (top_blob.empty())
            return -100;
        hc_cv39_conv3x3s2_pack8_fp16sa_neon_conv7_sparse_padding(
            bottom_blob, hc_cv39_sparse_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);
        if (getenv("HC_CV39_TRACE_HITS"))
            fprintf(stderr, "HC_CV39_CONV7_HIT sparse_pad=1 workspace_bytes=3359232\n");
        return 0;
    }

    // Keep the promoted conv7 path byte-for-byte ahead of the new dispatcher.
    // With the feature disabled, every convolution pays only one predictable branch.
    static const bool hc_cv43_conv2_outlined = []() {
        const char* value = getenv("HC_CV43_CONV2_OUTLINED");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    if (hc_cv43_conv2_outlined)
    {
        const bool hc_cv43_conv2_target =
            w == 320 && h == 320 && channels == 2 && elempack == 8 && bottom_blob.elembits() == 16 &&
            num_output == 32 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 &&
            stride_w == 2 && stride_h == 2 && pad_left == 1 && pad_right == 1 && pad_top == 1 && pad_bottom == 1 &&
            activation_type == 0 && !weight_data_tm.empty();
        if (hc_cv43_conv2_target)
        {
            // Preserve the stock 322x322x2 allocation order without writing the pad.
            Mat hc_cv43_workspace_reservation;
            hc_cv43_workspace_reservation.create(322, 322, 2, elemsize, 8, opt.workspace_allocator);
            if (hc_cv43_workspace_reservation.empty())
                return -100;

            top_blob.create(160, 160, 4, elemsize, 8, opt.blob_allocator);
            if (top_blob.empty())
                return -100;
            hc_cv43_conv3x3s2_pack8_fp16sa_neon_conv2_outlined_h10(
                bottom_blob, top_blob, weight_data_tm, bias_data_fp16, opt);
            if (getenv("HC_CV43_TRACE_HITS"))
                fprintf(stderr, "HC_CV43_CONV2_HIT tile_rows=10 no_pad=1 reservation=3317888 outlined=1 layout_isolated=1\n");
            return 0;
        }
    }

    Mat bottom_blob_bordered;
    make_padding(bottom_blob, bottom_blob_bordered, opt);
    if (bottom_blob_bordered.empty())
        return -100;

    w = bottom_blob_bordered.w;
    h = bottom_blob_bordered.h;

    int outw = (w - kernel_extent_w) / stride_w + 1;
    int outh = (h - kernel_extent_h) / stride_h + 1;
    int out_elempack = 1;
    if (opt.use_packing_layout)
    {
        out_elempack = num_output % 8 == 0 ? 8 : num_output % 4 == 0 ? 4 : 1;
    }
    size_t out_elemsize = elemsize / elempack * out_elempack;

    top_blob.create(outw, outh, num_output / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // TODO dilated conv for bf16s
    //     if ((!support_packing || !opt.use_packing_layout) && kernel_w == kernel_h && dilation_w != 1 && dilation_h == dilation_w && stride_w == 1 && stride_h == 1)
    //     {
    //         return forwardDilation_arm(bottom_blob_bordered, top_blob, opt);
    //     }

    const int num_input = channels * elempack;

    bool prefer_winograd = (opt.use_winograd23_convolution || opt.use_winograd43_convolution || opt.use_winograd63_convolution) && (num_input >= 16 || num_output >= 16);

    if (opt.use_winograd_convolution && prefer_winograd && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
    {
        bool prefer_winograd63 = false;
        bool prefer_winograd23 = false;
        bool prefer_winograd43 = !prefer_winograd63 && !prefer_winograd23;

        if (prefer_winograd23 && (!opt.use_winograd23_convolution || weight_winograd23_data.empty()))
        {
            // f23 fallback to f43
            prefer_winograd23 = false;
            prefer_winograd43 = true;
        }

        if (prefer_winograd63 && (!opt.use_winograd63_convolution || weight_winograd63_data.empty()))
        {
            // f63 fallback to f43
            prefer_winograd63 = false;
            prefer_winograd43 = true;
        }

        if (prefer_winograd43 && (!opt.use_winograd43_convolution || weight_winograd43_data.empty()))
        {
            // f43 fallback to f63 or f23
            prefer_winograd43 = false;
            if (opt.use_winograd63_convolution && !weight_winograd63_data.empty())
            {
                prefer_winograd63 = true;
            }
            else
            {
                prefer_winograd23 = true;
            }
        }
        // NCNN_LOGE("prefer_winograd %d %d %d", prefer_winograd23, prefer_winograd43, prefer_winograd63);

        int _nT = nT ? nT : opt.num_threads;
        if (nT != 0 && opt.num_threads != nT)
        {
            // force num_threads the same as in create_pipeline
            // so we could use pre-packed A/B from the same tile config
            NCNN_LOGE("opt.num_threads %d changed, convolution winograd will use load-time value %d", opt.num_threads, nT);
        }

        if (prefer_winograd23)
        {
            conv3x3s1_winograd23_fp16sa(bottom_blob_bordered, top_blob, weight_winograd23_data, bias_data_fp16, _nT, opt);
        }
        else if (prefer_winograd43)
        {
            conv3x3s1_winograd43_fp16sa(bottom_blob_bordered, top_blob, weight_winograd43_data, bias_data_fp16, _nT, opt);
        }
        else if (prefer_winograd63)
        {
            conv3x3s1_winograd63_fp16sa(bottom_blob_bordered, top_blob, weight_winograd63_data, bias_data_fp16, _nT, opt);
        }
        else
        {
            // should never reach here
        }

        if (activation)
        {
            activation->forward_inplace(top_blob, opt);
        }
        return 0;
    }

    int l2_cache_size_fp16 = get_cpu_level2_cache_size() / sizeof(unsigned short);
    bool prefer_sgemm = num_input * num_output * kernel_w * kernel_h * dilation_w * dilation_h * stride_w * stride_h * 2 > l2_cache_size_fp16 || (num_input > 16 || num_output > 16);

#if NCNN_GNU_INLINE_ASM
    if (elempack == 8 && out_elempack == 8)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2 && (num_input < 64 || num_output < 128))
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2 && (num_input < 16 || num_output < 88))
        {
            prefer_sgemm = false;
        }
    }

    if (elempack == 1 && out_elempack == 8)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
        if (kernel_w == 7 && kernel_h == 7 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
    }

    if (elempack == 4 && out_elempack == 4)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
    }

    if (elempack == 1 && out_elempack == 4)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            prefer_sgemm = false;
        }
        else if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
        else if (kernel_w == 7 && kernel_h == 7 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            prefer_sgemm = false;
        }
    }
#endif // NCNN_GNU_INLINE_ASM

    // PHYT_1X1_MICROKERNEL_FORWARD: only use the custom kernel on promoted exact shapes.
    const bool phyt_1x1_microkernel_candidate =
        kernel_w == 1 && kernel_h == 1 &&
        dilation_w == 1 && dilation_h == 1 &&
        stride_w == 1 && stride_h == 1 &&
        elempack == 8 && out_elempack == 8 &&
        (activation_type == 0 || activation_type == 7) &&
        !weight_data_tm.empty() &&
        ((bottom_blob_bordered.w == 160 && bottom_blob_bordered.h == 160 && num_input == 32 && num_output == 32) ||
         (bottom_blob_bordered.w == 160 && bottom_blob_bordered.h == 160 && num_input == 48 && num_output == 64) ||
         (bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 64 && num_output == 64) ||
         (bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 80 && num_output == 80) ||
         (bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 96 && num_output == 128) ||
         (bottom_blob_bordered.w == 40 && bottom_blob_bordered.h == 40 && num_input == 192 && num_output == 128) ||
         (bottom_blob_bordered.w == 80 && bottom_blob_bordered.h == 80 && num_input == 256 && num_output == 64));
    if (phyt_1x1_microkernel_candidate)
    {
        if (hc_spatial_tile == 2)
            phyt_conv1x1s1_pack8_fp16sa_neon<2>(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, activation_type == 7, opt);
        else if (hc_spatial_tile == 4)
            phyt_conv1x1s1_pack8_fp16sa_neon<4>(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, activation_type == 7, opt);
        else if (hc_spatial_tile == 6)
            phyt_conv1x1s1_pack8_fp16sa_neon<6>(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, activation_type == 7, opt);
        else if (hc_spatial_tile == 8)
            phyt_conv1x1s1_pack8_fp16sa_neon<8>(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, activation_type == 7, opt);
        else
            return -233;
        return 0;
    }

    if ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1))
    {
        int _nT = nT ? nT : opt.num_threads;
        if (nT != 0 && opt.num_threads != nT)
        {
            // force num_threads the same as in create_pipeline
            // so we could use pre-packed A/B from the same tile config
            NCNN_LOGE("opt.num_threads %d changed, convolution gemm will use load-time value %d", opt.num_threads, nT);
        }

        convolution_im2col_gemm_fp16sa(bottom_blob_bordered, top_blob, weight_sgemm_data, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, _nT, opt);

        if (activation)
        {
            activation->forward_inplace(top_blob, opt);
        }
        return 0;
    }

#if NCNN_GNU_INLINE_ASM
    if (elempack == 8 && out_elempack == 8)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            conv3x3s1_pack8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            conv3x3s2_pack8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else if (kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            conv5x5s1_pack8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else if (kernel_w == 5 && kernel_h == 5 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            conv5x5s2_pack8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 1 && out_elempack == 8)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            conv3x3s1_pack1to8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            conv3x3s2_pack1to8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else if (kernel_w == 7 && kernel_h == 7 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            conv7x7s2_pack1to8_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 4 && out_elempack == 8)
    {
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 8 && out_elempack == 1)
    {
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 8 && out_elempack == 4)
    {
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 4 && out_elempack == 4)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            conv3x3s1_pack4_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 1 && out_elempack == 4)
    {
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 1 && stride_h == 1)
        {
            conv3x3s1_pack1to4_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 && stride_w == 2 && stride_h == 2)
        {
            conv3x3s2_pack1to4_fp16sa_neon(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, opt);

            if (activation)
            {
                activation->forward_inplace(top_blob, opt);
            }
        }
        else
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 4 && out_elempack == 1)
    {
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }

    if (elempack == 1 && out_elempack == 1)
    {
        {
            convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
        }
    }
#else  // NCNN_GNU_INLINE_ASM
    {
        convolution_packed_fp16sa(bottom_blob_bordered, top_blob, weight_data_tm, bias_data_fp16, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, activation_type, activation_params, opt);
    }
#endif // NCNN_GNU_INLINE_ASM

    return 0;
}
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

} // namespace ncnn
