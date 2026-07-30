// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2020 THL A29 Limited, a Tencent company. All rights reserved.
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

static void conv3x3s1_pack1to8_fp16sa_neon(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    int inch = bottom_blob.c;
    int outw = top_blob.w;
    int outh = top_blob.h;
    int outch = top_blob.c;

    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int p = 0; p < outch; p++)
    {
        Mat out0 = top_blob.channel(p);

        float16x8_t _bias0 = bias ? vld1q_f16(bias + p * 8) : vdupq_n_f16((__fp16)0.f);
        out0.fill(_bias0);

        const __fp16* k0 = kernel.channel(p);

        int q = 0;
        for (; q < inch; q++)
        {
            __fp16* outptr0 = out0;

            const Mat img0 = bottom_blob.channel(q);

            const __fp16* r0 = img0.row<const __fp16>(0);
            const __fp16* r1 = img0.row<const __fp16>(1);
            const __fp16* r2 = img0.row<const __fp16>(2);

            float16x8_t _k00 = vld1q_f16(k0);
            float16x8_t _k01 = vld1q_f16(k0 + 8);
            float16x8_t _k02 = vld1q_f16(k0 + 16);
            float16x8_t _k10 = vld1q_f16(k0 + 24);
            float16x8_t _k11 = vld1q_f16(k0 + 32);
            float16x8_t _k12 = vld1q_f16(k0 + 40);
            float16x8_t _k20 = vld1q_f16(k0 + 48);
            float16x8_t _k21 = vld1q_f16(k0 + 56);
            float16x8_t _k22 = vld1q_f16(k0 + 64);

            int i = 0;
            for (; i < outh; i++)
            {
                int j = 0;
                for (; j + 7 < outw; j += 8)
                {
                    asm volatile(
                        "prfm   pldl1keep, [%0, #512]       \n"
                        "ld1    {v24.8h, v25.8h, v26.8h, v27.8h}, [%0], #64 \n" // sum0 sum1 sum2 sum3

                        "prfm   pldl1keep, [%0, #512]       \n"
                        "ld1    {v28.8h, v29.8h, v30.8h, v31.8h}, [%0] \n" // sum4 sum5 sum6 sum7

                        "sub    %0, %0, #64                 \n"

                        "prfm   pldl1keep, [%1, #128]       \n"
                        "ldr    q0, [%1], #16               \n" // r0
                        "ldr    s1, [%1]                    \n"

                        "fmla   v24.8h, %8.8h, v0.h[0]      \n"
                        "fmla   v25.8h, %8.8h, v0.h[1]      \n"
                        "fmla   v26.8h, %8.8h, v0.h[2]      \n"
                        "fmla   v27.8h, %8.8h, v0.h[3]      \n"
                        "fmla   v28.8h, %8.8h, v0.h[4]      \n"
                        "fmla   v29.8h, %8.8h, v0.h[5]      \n"
                        "fmla   v30.8h, %8.8h, v0.h[6]      \n"
                        "fmla   v31.8h, %8.8h, v0.h[7]      \n"

                        "fmla   v24.8h, %9.8h, v0.h[1]      \n"
                        "fmla   v25.8h, %9.8h, v0.h[2]      \n"
                        "fmla   v26.8h, %9.8h, v0.h[3]      \n"
                        "fmla   v27.8h, %9.8h, v0.h[4]      \n"
                        "fmla   v28.8h, %9.8h, v0.h[5]      \n"
                        "fmla   v29.8h, %9.8h, v0.h[6]      \n"
                        "fmla   v30.8h, %9.8h, v0.h[7]      \n"
                        "fmla   v31.8h, %9.8h, v1.h[0]      \n"

                        "fmla   v24.8h, %10.8h, v0.h[2]     \n"
                        "fmla   v25.8h, %10.8h, v0.h[3]     \n"
                        "fmla   v26.8h, %10.8h, v0.h[4]     \n"
                        "fmla   v27.8h, %10.8h, v0.h[5]     \n"
                        "fmla   v28.8h, %10.8h, v0.h[6]     \n"
                        "fmla   v29.8h, %10.8h, v0.h[7]     \n"
                        "fmla   v30.8h, %10.8h, v1.h[0]     \n"
                        "fmla   v31.8h, %10.8h, v1.h[1]     \n"

                        "prfm   pldl1keep, [%2, #128]       \n"
                        "ldr    q2, [%2], #16               \n" // r1
                        "ldr    s3, [%2]                    \n"

                        "fmla   v24.8h, %11.8h, v2.h[0]     \n"
                        "fmla   v25.8h, %11.8h, v2.h[1]     \n"
                        "fmla   v26.8h, %11.8h, v2.h[2]     \n"
                        "fmla   v27.8h, %11.8h, v2.h[3]     \n"
                        "fmla   v28.8h, %11.8h, v2.h[4]     \n"
                        "fmla   v29.8h, %11.8h, v2.h[5]     \n"
                        "fmla   v30.8h, %11.8h, v2.h[6]     \n"
                        "fmla   v31.8h, %11.8h, v2.h[7]     \n"

                        "fmla   v24.8h, %12.8h, v2.h[1]     \n"
                        "fmla   v25.8h, %12.8h, v2.h[2]     \n"
                        "fmla   v26.8h, %12.8h, v2.h[3]     \n"
                        "fmla   v27.8h, %12.8h, v2.h[4]     \n"
                        "fmla   v28.8h, %12.8h, v2.h[5]     \n"
                        "fmla   v29.8h, %12.8h, v2.h[6]     \n"
                        "fmla   v30.8h, %12.8h, v2.h[7]     \n"
                        "fmla   v31.8h, %12.8h, v3.h[0]     \n"

                        "fmla   v24.8h, %13.8h, v2.h[2]     \n"
                        "fmla   v25.8h, %13.8h, v2.h[3]     \n"
                        "fmla   v26.8h, %13.8h, v2.h[4]     \n"
                        "fmla   v27.8h, %13.8h, v2.h[5]     \n"
                        "fmla   v28.8h, %13.8h, v2.h[6]     \n"
                        "fmla   v29.8h, %13.8h, v2.h[7]     \n"
                        "fmla   v30.8h, %13.8h, v3.h[0]     \n"
                        "fmla   v31.8h, %13.8h, v3.h[1]     \n"

                        "prfm   pldl1keep, [%3, #128]       \n"
                        "ldr    q4, [%3], #16               \n" // r2
                        "ldr    s5, [%3]                    \n"

                        "fmla   v24.8h, %14.8h, v4.h[0]     \n"
                        "fmla   v25.8h, %14.8h, v4.h[1]     \n"
                        "fmla   v26.8h, %14.8h, v4.h[2]     \n"
                        "fmla   v27.8h, %14.8h, v4.h[3]     \n"
                        "fmla   v28.8h, %14.8h, v4.h[4]     \n"
                        "fmla   v29.8h, %14.8h, v4.h[5]     \n"
                        "fmla   v30.8h, %14.8h, v4.h[6]     \n"
                        "fmla   v31.8h, %14.8h, v4.h[7]     \n"

                        "fmla   v24.8h, %15.8h, v4.h[1]     \n"
                        "fmla   v25.8h, %15.8h, v4.h[2]     \n"
                        "fmla   v26.8h, %15.8h, v4.h[3]     \n"
                        "fmla   v27.8h, %15.8h, v4.h[4]     \n"
                        "fmla   v28.8h, %15.8h, v4.h[5]     \n"
                        "fmla   v29.8h, %15.8h, v4.h[6]     \n"
                        "fmla   v30.8h, %15.8h, v4.h[7]     \n"
                        "fmla   v31.8h, %15.8h, v5.h[0]     \n"

                        "fmla   v24.8h, %16.8h, v4.h[2]     \n"
                        "fmla   v25.8h, %16.8h, v4.h[3]     \n"
                        "fmla   v26.8h, %16.8h, v4.h[4]     \n"
                        "fmla   v27.8h, %16.8h, v4.h[5]     \n"
                        "fmla   v28.8h, %16.8h, v4.h[6]     \n"
                        "fmla   v29.8h, %16.8h, v4.h[7]     \n"
                        "fmla   v30.8h, %16.8h, v5.h[0]     \n"
                        "fmla   v31.8h, %16.8h, v5.h[1]     \n"

                        "st1    {v24.8h, v25.8h, v26.8h, v27.8h}, [%0], #64 \n"
                        "st1    {v28.8h, v29.8h, v30.8h, v31.8h}, [%0], #64 \n"

                        : "=r"(outptr0), // %0
                        "=r"(r0),      // %1
                        "=r"(r1),      // %2
                        "=r"(r2)       // %3
                        : "0"(outptr0),
                        "1"(r0),
                        "2"(r1),
                        "3"(r2),
                        "w"(_k00), // %8
                        "w"(_k01), // %9
                        "w"(_k02), // %10
                        "w"(_k10), // %11
                        "w"(_k11), // %12
                        "w"(_k12), // %13
                        "w"(_k20), // %14
                        "w"(_k21), // %15
                        "w"(_k22)  // %16
                        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
                }
                for (; j + 3 < outw; j += 4)
                {
                    asm volatile(
                        "prfm   pldl1keep, [%0, #512]       \n"
                        "ld1    {v28.8h, v29.8h, v30.8h, v31.8h}, [%0] \n" // sum0 sum1 sum2 sum3

                        "prfm   pldl1keep, [%1, #128]       \n"
                        "ldr    q0, [%1]                    \n" // r0

                        "fmla   v28.8h, %8.8h, v0.h[0]      \n"
                        "fmla   v29.8h, %8.8h, v0.h[1]      \n"
                        "fmla   v30.8h, %8.8h, v0.h[2]      \n"
                        "fmla   v31.8h, %8.8h, v0.h[3]      \n"

                        "fmla   v28.8h, %9.8h, v0.h[1]      \n"
                        "fmla   v29.8h, %9.8h, v0.h[2]      \n"
                        "fmla   v30.8h, %9.8h, v0.h[3]      \n"
                        "fmla   v31.8h, %9.8h, v0.h[4]      \n"

                        "fmla   v28.8h, %10.8h, v0.h[2]     \n"
                        "fmla   v29.8h, %10.8h, v0.h[3]     \n"
                        "fmla   v30.8h, %10.8h, v0.h[4]     \n"
                        "fmla   v31.8h, %10.8h, v0.h[5]     \n"

                        "prfm   pldl1keep, [%2, #128]       \n"
                        "ldr    q1, [%2]                    \n" // r1

                        "fmla   v28.8h, %11.8h, v1.h[0]     \n"
                        "fmla   v29.8h, %11.8h, v1.h[1]     \n"
                        "fmla   v30.8h, %11.8h, v1.h[2]     \n"
                        "fmla   v31.8h, %11.8h, v1.h[3]     \n"

                        "fmla   v28.8h, %12.8h, v1.h[1]     \n"
                        "fmla   v29.8h, %12.8h, v1.h[2]     \n"
                        "fmla   v30.8h, %12.8h, v1.h[3]     \n"
                        "fmla   v31.8h, %12.8h, v1.h[4]     \n"

                        "fmla   v28.8h, %13.8h, v1.h[2]     \n"
                        "fmla   v29.8h, %13.8h, v1.h[3]     \n"
                        "fmla   v30.8h, %13.8h, v1.h[4]     \n"
                        "fmla   v31.8h, %13.8h, v1.h[5]     \n"

                        "prfm   pldl1keep, [%3, #128]       \n"
                        "ldr    q2, [%3]                    \n" // r2

                        "fmla   v28.8h, %14.8h, v2.h[0]     \n"
                        "fmla   v29.8h, %14.8h, v2.h[1]     \n"
                        "fmla   v30.8h, %14.8h, v2.h[2]     \n"
                        "fmla   v31.8h, %14.8h, v2.h[3]     \n"

                        "fmla   v28.8h, %15.8h, v2.h[1]     \n"
                        "fmla   v29.8h, %15.8h, v2.h[2]     \n"
                        "fmla   v30.8h, %15.8h, v2.h[3]     \n"
                        "fmla   v31.8h, %15.8h, v2.h[4]     \n"

                        "fmla   v28.8h, %16.8h, v2.h[2]     \n"
                        "fmla   v29.8h, %16.8h, v2.h[3]     \n"
                        "fmla   v30.8h, %16.8h, v2.h[4]     \n"
                        "fmla   v31.8h, %16.8h, v2.h[5]     \n"

                        "add    %1, %1, #8                  \n"
                        "add    %2, %2, #8                  \n"
                        "add    %3, %3, #8                  \n"

                        "st1    {v28.8h, v29.8h, v30.8h, v31.8h}, [%0], #64 \n"

                        : "=r"(outptr0), // %0
                        "=r"(r0),      // %1
                        "=r"(r1),      // %2
                        "=r"(r2)       // %3
                        : "0"(outptr0),
                        "1"(r0),
                        "2"(r1),
                        "3"(r2),
                        "w"(_k00), // %8
                        "w"(_k01), // %9
                        "w"(_k02), // %10
                        "w"(_k10), // %11
                        "w"(_k11), // %12
                        "w"(_k12), // %13
                        "w"(_k20), // %14
                        "w"(_k21), // %15
                        "w"(_k22)  // %16
                        : "cc", "memory", "v0", "v1", "v2", "v28", "v29", "v30", "v31");
                }
                for (; j + 1 < outw; j += 2)
                {
                    asm volatile(
                        "prfm   pldl1keep, [%0, #256]       \n"
                        "ld1    {v30.8h, v31.8h}, [%0]      \n" // sum0 sum1

                        "prfm   pldl1keep, [%1, #64]        \n"
                        "ldr    d0, [%1]                    \n" // r0

                        "fmla   v30.8h, %8.8h, v0.h[0]      \n"
                        "fmla   v31.8h, %8.8h, v0.h[1]      \n"
                        "fmla   v30.8h, %9.8h, v0.h[1]      \n"
                        "fmla   v31.8h, %9.8h, v0.h[2]      \n"
                        "fmla   v30.8h, %10.8h, v0.h[2]     \n"
                        "fmla   v31.8h, %10.8h, v0.h[3]     \n"

                        "prfm   pldl1keep, [%2, #64]        \n"
                        "ldr    d1, [%2]                    \n" // r1

                        "fmla   v30.8h, %11.8h, v1.h[0]     \n"
                        "fmla   v31.8h, %11.8h, v1.h[1]     \n"
                        "fmla   v30.8h, %12.8h, v1.h[1]     \n"
                        "fmla   v31.8h, %12.8h, v1.h[2]     \n"
                        "fmla   v30.8h, %13.8h, v1.h[2]     \n"
                        "fmla   v31.8h, %13.8h, v1.h[3]     \n"

                        "prfm   pldl1keep, [%3, #64]        \n"
                        "ldr    d2, [%3]                    \n" // r2

                        "fmla   v30.8h, %14.8h, v2.h[0]     \n"
                        "fmla   v31.8h, %14.8h, v2.h[1]     \n"
                        "fmla   v30.8h, %15.8h, v2.h[1]     \n"
                        "fmla   v31.8h, %15.8h, v2.h[2]     \n"
                        "fmla   v30.8h, %16.8h, v2.h[2]     \n"
                        "fmla   v31.8h, %16.8h, v2.h[3]     \n"

                        "add    %1, %1, #4                  \n"
                        "add    %2, %2, #4                  \n"
                        "add    %3, %3, #4                  \n"

                        "st1    {v30.8h, v31.8h}, [%0], #32 \n"

                        : "=r"(outptr0), // %0
                        "=r"(r0),      // %1
                        "=r"(r1),      // %2
                        "=r"(r2)       // %3
                        : "0"(outptr0),
                        "1"(r0),
                        "2"(r1),
                        "3"(r2),
                        "w"(_k00), // %8
                        "w"(_k01), // %9
                        "w"(_k02), // %10
                        "w"(_k10), // %11
                        "w"(_k11), // %12
                        "w"(_k12), // %13
                        "w"(_k20), // %14
                        "w"(_k21), // %15
                        "w"(_k22)  // %16
                        : "cc", "memory", "v0", "v1", "v2", "v30", "v31");
                }
                for (; j < outw; j++)
                {
                    asm volatile(
                        "prfm   pldl1keep, [%0, #128]       \n"
                        "ldr    q30, [%0]                   \n" // sum0

                        "prfm   pldl1keep, [%1, #64]        \n"
                        "ldr    d0, [%1]                    \n" // r0

                        "fmla   v30.8h, %8.8h, v0.h[0]      \n"
                        "fmla   v30.8h, %9.8h, v0.h[1]      \n"
                        "fmla   v30.8h, %10.8h, v0.h[2]     \n"

                        "prfm   pldl1keep, [%2, #64]        \n"
                        "ldr    d1, [%2]                    \n" // r1

                        "fmla   v30.8h, %11.8h, v1.h[0]     \n"
                        "fmla   v30.8h, %12.8h, v1.h[1]     \n"
                        "fmla   v30.8h, %13.8h, v1.h[2]     \n"

                        "prfm   pldl1keep, [%3, #64]        \n"
                        "ldr    d2, [%3]                    \n" // r2

                        "fmla   v30.8h, %14.8h, v2.h[0]     \n"
                        "fmla   v30.8h, %15.8h, v2.h[1]     \n"
                        "fmla   v30.8h, %16.8h, v2.h[2]     \n"

                        "add    %1, %1, #2                  \n"
                        "add    %2, %2, #2                  \n"
                        "add    %3, %3, #2                  \n"

                        "str    q30, [%0], #16              \n"

                        : "=r"(outptr0), // %0
                        "=r"(r0),      // %1
                        "=r"(r1),      // %2
                        "=r"(r2)       // %3
                        : "0"(outptr0),
                        "1"(r0),
                        "2"(r1),
                        "3"(r2),
                        "w"(_k00), // %8
                        "w"(_k01), // %9
                        "w"(_k02), // %10
                        "w"(_k10), // %11
                        "w"(_k11), // %12
                        "w"(_k12), // %13
                        "w"(_k20), // %14
                        "w"(_k21), // %15
                        "w"(_k22)  // %16
                        : "cc", "memory", "v0", "v1", "v2", "v30");
                }

                r0 += 2;
                r1 += 2;
                r2 += 2;
            }

            k0 += 9 * 8;
        }
    }
}

// HC-CV26: exact FP16 SiLU used only by the guarded conv_1 final-q store
// epilogue.  This matches Swish_arm::forward_inplace_fp16sa exactly.
static NCNN_FORCEINLINE float16x8_t phyt_conv3x3_exact_silu_fp16(float16x8_t _v)
{
    const float16x8_t _one = vdupq_n_f16(1.f);
    return vdivq_f16(_v, vaddq_f16(_one, exp_ps_f16(vnegq_f16(_v))));
}

template<bool fuse_exact_silu>
static void conv3x3s2_pack1to8_fp16sa_neon(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    int w = bottom_blob.w;
    int inch = bottom_blob.c;
    int outw = top_blob.w;
    int outh = top_blob.h;
    int outch = top_blob.c;

    const int tailstep = w - 2 * outw + w;

    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int p = 0; p < outch; p++)
    {
        Mat out0 = top_blob.channel(p);

        float16x8_t _bias0 = bias ? vld1q_f16(bias + p * 8) : vdupq_n_f16((__fp16)0.f);
        out0.fill(_bias0);

        const __fp16* k0 = kernel.channel(p);

        int q = 0;
        for (; q < inch; q++)
        {
            __fp16* outptr0 = out0;

            const Mat img0 = bottom_blob.channel(q);

            const __fp16* r0 = img0.row<const __fp16>(0);
            const __fp16* r1 = img0.row<const __fp16>(1);
            const __fp16* r2 = img0.row<const __fp16>(2);

            float16x8_t _k00 = vld1q_f16(k0);
            float16x8_t _k01 = vld1q_f16(k0 + 8);
            float16x8_t _k02 = vld1q_f16(k0 + 16);
            float16x8_t _k10 = vld1q_f16(k0 + 24);
            float16x8_t _k11 = vld1q_f16(k0 + 32);
            float16x8_t _k12 = vld1q_f16(k0 + 40);
            float16x8_t _k20 = vld1q_f16(k0 + 48);
            float16x8_t _k21 = vld1q_f16(k0 + 56);
            float16x8_t _k22 = vld1q_f16(k0 + 64);

            int i = 0;
            for (; i < outh; i++)
            {
                int j = 0;
                for (; j + 3 < outw; j += 4)
                {
                    // The candidate graph can reach this path only for
                    // conv_1 (642x642x3 -> 320x320x16).  Keep q0/q1 on the
                    // frozen assembly path.  On final q, reproduce the same
                    // nine FP16 FMLAs and apply exact FP16 SiLU while the four
                    // rounded accumulators are still in registers.
                    if (fuse_exact_silu && q + 1 == inch)
                    {
                        float16x8_t _sum0;
                        float16x8_t _sum1;
                        float16x8_t _sum2;
                        float16x8_t _sum3;

                        // Preserve the parent's lane-FMLA instruction form.
                        // Expressing this block with vfmaq_laneq_f16 makes GCC
                        // 9.3 emit 24 lane-dup instructions per four pixels.
                        asm volatile(
                            "prfm   pldl1keep, [%4, #512]       \n"
                            "ld1    {v28.8h, v29.8h, v30.8h, v31.8h}, [%4] \n"

                            "prfm   pldl1keep, [%5, #128]       \n"
                            "ldr    q0, [%5]                    \n"
                            "ldr    h1, [%5, #16]               \n"
                            "fmla   v28.8h, %8.8h, v0.h[0]      \n"
                            "fmla   v29.8h, %8.8h, v0.h[2]      \n"
                            "fmla   v30.8h, %8.8h, v0.h[4]      \n"
                            "fmla   v31.8h, %8.8h, v0.h[6]      \n"
                            "fmla   v28.8h, %9.8h, v0.h[1]      \n"
                            "fmla   v29.8h, %9.8h, v0.h[3]      \n"
                            "fmla   v30.8h, %9.8h, v0.h[5]      \n"
                            "fmla   v31.8h, %9.8h, v0.h[7]      \n"
                            "fmla   v28.8h, %10.8h, v0.h[2]     \n"
                            "fmla   v29.8h, %10.8h, v0.h[4]     \n"
                            "fmla   v30.8h, %10.8h, v0.h[6]     \n"
                            "fmla   v31.8h, %10.8h, v1.h[0]     \n"

                            "prfm   pldl1keep, [%6, #128]       \n"
                            "ldr    q2, [%6]                    \n"
                            "ldr    h3, [%6, #16]               \n"
                            "fmla   v28.8h, %11.8h, v2.h[0]     \n"
                            "fmla   v29.8h, %11.8h, v2.h[2]     \n"
                            "fmla   v30.8h, %11.8h, v2.h[4]     \n"
                            "fmla   v31.8h, %11.8h, v2.h[6]     \n"
                            "fmla   v28.8h, %12.8h, v2.h[1]     \n"
                            "fmla   v29.8h, %12.8h, v2.h[3]     \n"
                            "fmla   v30.8h, %12.8h, v2.h[5]     \n"
                            "fmla   v31.8h, %12.8h, v2.h[7]     \n"
                            "fmla   v28.8h, %13.8h, v2.h[2]     \n"
                            "fmla   v29.8h, %13.8h, v2.h[4]     \n"
                            "fmla   v30.8h, %13.8h, v2.h[6]     \n"
                            "fmla   v31.8h, %13.8h, v3.h[0]     \n"

                            "prfm   pldl1keep, [%7, #128]       \n"
                            "ldr    q4, [%7]                    \n"
                            "ldr    h5, [%7, #16]               \n"
                            "fmla   v28.8h, %14.8h, v4.h[0]     \n"
                            "fmla   v29.8h, %14.8h, v4.h[2]     \n"
                            "fmla   v30.8h, %14.8h, v4.h[4]     \n"
                            "fmla   v31.8h, %14.8h, v4.h[6]     \n"
                            "fmla   v28.8h, %15.8h, v4.h[1]     \n"
                            "fmla   v29.8h, %15.8h, v4.h[3]     \n"
                            "fmla   v30.8h, %15.8h, v4.h[5]     \n"
                            "fmla   v31.8h, %15.8h, v4.h[7]     \n"
                            "fmla   v28.8h, %16.8h, v4.h[2]     \n"
                            "fmla   v29.8h, %16.8h, v4.h[4]     \n"
                            "fmla   v30.8h, %16.8h, v4.h[6]     \n"
                            "fmla   v31.8h, %16.8h, v5.h[0]     \n"

                            "mov    %0.16b, v28.16b             \n"
                            "mov    %1.16b, v29.16b             \n"
                            "mov    %2.16b, v30.16b             \n"
                            "mov    %3.16b, v31.16b             \n"
                            : "=w"(_sum0), "=w"(_sum1), "=w"(_sum2), "=w"(_sum3)
                            : "r"(outptr0), "r"(r0), "r"(r1), "r"(r2),
                            "w"(_k00), "w"(_k01), "w"(_k02), "w"(_k10), "w"(_k11), "w"(_k12), "w"(_k20), "w"(_k21), "w"(_k22)
                            : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v28", "v29", "v30", "v31");

                        _sum0 = phyt_conv3x3_exact_silu_fp16(_sum0);
                        _sum1 = phyt_conv3x3_exact_silu_fp16(_sum1);
                        _sum2 = phyt_conv3x3_exact_silu_fp16(_sum2);
                        _sum3 = phyt_conv3x3_exact_silu_fp16(_sum3);

                        vst1q_f16(outptr0, _sum0);
                        vst1q_f16(outptr0 + 8, _sum1);
                        vst1q_f16(outptr0 + 16, _sum2);
                        vst1q_f16(outptr0 + 24, _sum3);

                        outptr0 += 32;
                        r0 += 8;
                        r1 += 8;
                        r2 += 8;
                        continue;
                    }

                    asm volatile(
                        "prfm   pldl1keep, [%0, #512]       \n"
                        "ld1    {v28.8h, v29.8h, v30.8h, v31.8h}, [%0] \n" // sum0 sum1 sum2 sum3

                        "prfm   pldl1keep, [%1, #128]       \n"
                        "ldr    q0, [%1], #16               \n" // r0
                        "ldr    h1, [%1]                    \n"

                        "fmla   v28.8h, %8.8h, v0.h[0]      \n"
                        "fmla   v29.8h, %8.8h, v0.h[2]      \n"
                        "fmla   v30.8h, %8.8h, v0.h[4]      \n"
                        "fmla   v31.8h, %8.8h, v0.h[6]      \n"

                        "fmla   v28.8h, %9.8h, v0.h[1]      \n"
                        "fmla   v29.8h, %9.8h, v0.h[3]      \n"
                        "fmla   v30.8h, %9.8h, v0.h[5]      \n"
                        "fmla   v31.8h, %9.8h, v0.h[7]      \n"

                        "fmla   v28.8h, %10.8h, v0.h[2]     \n"
                        "fmla   v29.8h, %10.8h, v0.h[4]     \n"
                        "fmla   v30.8h, %10.8h, v0.h[6]     \n"
                        "fmla   v31.8h, %10.8h, v1.h[0]     \n"

                        "prfm   pldl1keep, [%2, #128]       \n"
                        "ldr    q2, [%2], #16               \n" // r1
                        "ldr    h3, [%2]                    \n"

                        "fmla   v28.8h, %11.8h, v2.h[0]     \n"
                        "fmla   v29.8h, %11.8h, v2.h[2]     \n"
                        "fmla   v30.8h, %11.8h, v2.h[4]     \n"
                        "fmla   v31.8h, %11.8h, v2.h[6]     \n"

                        "fmla   v28.8h, %12.8h, v2.h[1]     \n"
                        "fmla   v29.8h, %12.8h, v2.h[3]     \n"
                        "fmla   v30.8h, %12.8h, v2.h[5]     \n"
                        "fmla   v31.8h, %12.8h, v2.h[7]     \n"

                        "fmla   v28.8h, %13.8h, v2.h[2]     \n"
                        "fmla   v29.8h, %13.8h, v2.h[4]     \n"
                        "fmla   v30.8h, %13.8h, v2.h[6]     \n"
                        "fmla   v31.8h, %13.8h, v3.h[0]     \n"

                        "prfm   pldl1keep, [%3, #128]       \n"
                        "ldr    q4, [%3], #16               \n" // r2
                        "ldr    h5, [%3]                    \n"

                        "fmla   v28.8h, %14.8h, v4.h[0]     \n"
                        "fmla   v29.8h, %14.8h, v4.h[2]     \n"
                        "fmla   v30.8h, %14.8h, v4.h[4]     \n"
                        "fmla   v31.8h, %14.8h, v4.h[6]     \n"

                        "fmla   v28.8h, %15.8h, v4.h[1]     \n"
                        "fmla   v29.8h, %15.8h, v4.h[3]     \n"
                        "fmla   v30.8h, %15.8h, v4.h[5]     \n"
                        "fmla   v31.8h, %15.8h, v4.h[7]     \n"

                        "fmla   v28.8h, %16.8h, v4.h[2]     \n"
                        "fmla   v29.8h, %16.8h, v4.h[4]     \n"
                        "fmla   v30.8h, %16.8h, v4.h[6]     \n"
                        "fmla   v31.8h, %16.8h, v5.h[0]     \n"

                        "st1    {v28.8h, v29.8h, v30.8h, v31.8h}, [%0], #64 \n"

                        : "=r"(outptr0), // %0
                        "=r"(r0),      // %1
                        "=r"(r1),      // %2
                        "=r"(r2)       // %3
                        : "0"(outptr0),
                        "1"(r0),
                        "2"(r1),
                        "3"(r2),
                        "w"(_k00), // %8
                        "w"(_k01), // %9
                        "w"(_k02), // %10
                        "w"(_k10), // %11
                        "w"(_k11), // %12
                        "w"(_k12), // %13
                        "w"(_k20), // %14
                        "w"(_k21), // %15
                        "w"(_k22)  // %16
                        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v28", "v29", "v30", "v31");
                }
                for (; j + 1 < outw; j += 2)
                {
                    asm volatile(
                        "prfm   pldl1keep, [%0, #256]       \n"
                        "ld1    {v30.8h, v31.8h}, [%0]      \n" // sum0 sum1

                        "prfm   pldl1keep, [%1, #64]        \n"
                        "ldr    d0, [%1], #8                \n" // r0
                        "ldr    h1, [%1]                    \n"

                        "fmla   v30.8h, %8.8h, v0.h[0]      \n"
                        "fmla   v31.8h, %8.8h, v0.h[2]      \n"
                        "fmla   v30.8h, %9.8h, v0.h[1]      \n"
                        "fmla   v31.8h, %9.8h, v0.h[3]      \n"
                        "fmla   v30.8h, %10.8h, v0.h[2]     \n"
                        "fmla   v31.8h, %10.8h, v1.h[0]     \n"

                        "prfm   pldl1keep, [%2, #64]        \n"
                        "ldr    d2, [%2], #8                \n" // r1
                        "ldr    h3, [%2]                    \n"

                        "fmla   v30.8h, %11.8h, v2.h[0]     \n"
                        "fmla   v31.8h, %11.8h, v2.h[2]     \n"
                        "fmla   v30.8h, %12.8h, v2.h[1]     \n"
                        "fmla   v31.8h, %12.8h, v2.h[3]     \n"
                        "fmla   v30.8h, %13.8h, v2.h[2]     \n"
                        "fmla   v31.8h, %13.8h, v3.h[0]     \n"

                        "prfm   pldl1keep, [%3, #64]        \n"
                        "ldr    d4, [%3], #8                \n" // r2
                        "ldr    h5, [%3]                    \n"

                        "fmla   v30.8h, %14.8h, v4.h[0]     \n"
                        "fmla   v31.8h, %14.8h, v4.h[2]     \n"
                        "fmla   v30.8h, %15.8h, v4.h[1]     \n"
                        "fmla   v31.8h, %15.8h, v4.h[3]     \n"
                        "fmla   v30.8h, %16.8h, v4.h[2]     \n"
                        "fmla   v31.8h, %16.8h, v5.h[0]     \n"

                        "st1    {v30.8h, v31.8h}, [%0], #32 \n"

                        : "=r"(outptr0), // %0
                        "=r"(r0),      // %1
                        "=r"(r1),      // %2
                        "=r"(r2)       // %3
                        : "0"(outptr0),
                        "1"(r0),
                        "2"(r1),
                        "3"(r2),
                        "w"(_k00), // %8
                        "w"(_k01), // %9
                        "w"(_k02), // %10
                        "w"(_k10), // %11
                        "w"(_k11), // %12
                        "w"(_k12), // %13
                        "w"(_k20), // %14
                        "w"(_k21), // %15
                        "w"(_k22)  // %16
                        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v30", "v31");
                }
                for (; j < outw; j++)
                {
                    asm volatile(
                        "prfm   pldl1keep, [%0, #128]       \n"
                        "ldr    q30, [%0]                   \n" // sum0

                        "prfm   pldl1keep, [%1, #64]        \n"
                        "ldr    d0, [%1]                    \n" // r0

                        "fmla   v30.8h, %8.8h, v0.h[0]      \n"
                        "fmla   v30.8h, %9.8h, v0.h[1]      \n"
                        "fmla   v30.8h, %10.8h, v0.h[2]     \n"

                        "prfm   pldl1keep, [%2, #64]        \n"
                        "ldr    d1, [%2]                    \n" // r1

                        "fmla   v30.8h, %11.8h, v1.h[0]     \n"
                        "fmla   v30.8h, %12.8h, v1.h[1]     \n"
                        "fmla   v30.8h, %13.8h, v1.h[2]     \n"

                        "prfm   pldl1keep, [%3, #64]        \n"
                        "ldr    d2, [%3]                    \n" // r2

                        "fmla   v30.8h, %14.8h, v2.h[0]     \n"
                        "fmla   v30.8h, %15.8h, v2.h[1]     \n"
                        "fmla   v30.8h, %16.8h, v2.h[2]     \n"

                        "add    %1, %1, #4                  \n"
                        "add    %2, %2, #4                  \n"
                        "add    %3, %3, #4                  \n"

                        "str    q30, [%0], #16              \n"

                        : "=r"(outptr0), // %0
                        "=r"(r0),      // %1
                        "=r"(r1),      // %2
                        "=r"(r2)       // %3
                        : "0"(outptr0),
                        "1"(r0),
                        "2"(r1),
                        "3"(r2),
                        "w"(_k00), // %8
                        "w"(_k01), // %9
                        "w"(_k02), // %10
                        "w"(_k10), // %11
                        "w"(_k11), // %12
                        "w"(_k12), // %13
                        "w"(_k20), // %14
                        "w"(_k21), // %15
                        "w"(_k22)  // %16
                        : "cc", "memory", "v0", "v1", "v2", "v30");
                }

                r0 += tailstep;
                r1 += tailstep;
                r2 += tailstep;
            }

            k0 += 9 * 8;
        }
    }
}
