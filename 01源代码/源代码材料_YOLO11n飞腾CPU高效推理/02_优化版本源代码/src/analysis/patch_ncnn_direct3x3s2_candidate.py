#!/usr/bin/env python3
"""Patch NCNN with narrow exact-shape direct 3x3 stride-2 kernels."""

from __future__ import annotations

import argparse
from pathlib import Path


MARKER = "PHYT_DIRECT3X3S2_EXACT_KERNEL"


PACK8_HELPER = r"""
// PHYT_DIRECT3X3S2_EXACT_KERNEL: narrow exact-shape direct 3x3/s2 pack8 candidate.
static void phyt_conv3x3s2_pack8_exact_fp16sa(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int w = bottom_blob.w;
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int inch = bottom_blob.c;
    const int outch = top_blob.c;
    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int p = 0; p < outch; p++)
    {
        Mat out0 = top_blob.channel(p);
        const float16x8_t bias0 = bias ? vld1q_f16(bias + p * 8) : vdupq_n_f16((__fp16)0.f);

        for (int i = 0; i < outh; i++)
        {
            for (int j0 = 0; j0 < outw; j0 += 4)
            {
                const int remain = outw - j0 < 4 ? outw - j0 : 4;
                float16x8_t acc0 = bias0;
                float16x8_t acc1 = bias0;
                float16x8_t acc2 = bias0;
                float16x8_t acc3 = bias0;

                for (int q = 0; q < inch; q++)
                {
                    const Mat img0 = bottom_blob.channel(q);
                    const __fp16* in_base = img0;
                    const __fp16* kptr = kernel.channel(p).row<const __fp16>(q);
                    for (int ky = 0; ky < 3; ky++)
                    {
                        const int iy = i * 2 + ky;
                        for (int kx = 0; kx < 3; kx++)
                        {
                            const int k = ky * 3 + kx;
                            const int ix0 = j0 * 2 + kx;
                            for (int lane = 0; lane < 8; lane++)
                            {
                                const float16x8_t wv = vld1q_f16(kptr + (k * 8 + lane) * 8);
                                const __fp16* p0 = in_base + ((size_t)iy * w + ix0) * 8 + lane;
                                acc0 = vfmaq_f16(acc0, wv, vdupq_n_f16(p0[0]));
                                if (remain > 1) acc1 = vfmaq_f16(acc1, wv, vdupq_n_f16(p0[16]));
                                if (remain > 2) acc2 = vfmaq_f16(acc2, wv, vdupq_n_f16(p0[32]));
                                if (remain > 3) acc3 = vfmaq_f16(acc3, wv, vdupq_n_f16(p0[48]));
                            }
                        }
                    }
                }

                __fp16* outptr = out0.row<__fp16>(i) + j0 * 8;
                vst1q_f16(outptr, acc0);
                if (remain > 1) vst1q_f16(outptr + 8, acc1);
                if (remain > 2) vst1q_f16(outptr + 16, acc2);
                if (remain > 3) vst1q_f16(outptr + 24, acc3);
            }
        }
    }
}
"""


PACK1TO8_HELPER = r"""
// PHYT_DIRECT3X3S2_EXACT_KERNEL: narrow exact-shape direct 3x3/s2 pack1to8 candidate.
static void phyt_conv3x3s2_pack1to8_exact_fp16sa(const Mat& bottom_blob, Mat& top_blob, const Mat& kernel, const Mat& _bias, const Option& opt)
{
    const int w = bottom_blob.w;
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int inch = bottom_blob.c;
    const int outch = top_blob.c;
    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int p = 0; p < outch; p++)
    {
        Mat out0 = top_blob.channel(p);
        const float16x8_t bias0 = bias ? vld1q_f16(bias + p * 8) : vdupq_n_f16((__fp16)0.f);
        const __fp16* k0 = kernel.channel(p);

        for (int i = 0; i < outh; i++)
        {
            for (int j0 = 0; j0 < outw; j0 += 4)
            {
                const int remain = outw - j0 < 4 ? outw - j0 : 4;
                float16x8_t acc0 = bias0;
                float16x8_t acc1 = bias0;
                float16x8_t acc2 = bias0;
                float16x8_t acc3 = bias0;

                for (int q = 0; q < inch; q++)
                {
                    const Mat img0 = bottom_blob.channel(q);
                    const __fp16* in_base = img0;
                    const __fp16* kptr = k0 + q * 9 * 8;
                    for (int ky = 0; ky < 3; ky++)
                    {
                        const int iy = i * 2 + ky;
                        for (int kx = 0; kx < 3; kx++)
                        {
                            const int k = ky * 3 + kx;
                            const int ix0 = j0 * 2 + kx;
                            const float16x8_t wv = vld1q_f16(kptr + k * 8);
                            const __fp16* p0 = in_base + (size_t)iy * w + ix0;
                            acc0 = vfmaq_f16(acc0, wv, vdupq_n_f16(p0[0]));
                            if (remain > 1) acc1 = vfmaq_f16(acc1, wv, vdupq_n_f16(p0[2]));
                            if (remain > 2) acc2 = vfmaq_f16(acc2, wv, vdupq_n_f16(p0[4]));
                            if (remain > 3) acc3 = vfmaq_f16(acc3, wv, vdupq_n_f16(p0[6]));
                        }
                    }
                }

                __fp16* outptr = out0.row<__fp16>(i) + j0 * 8;
                vst1q_f16(outptr, acc0);
                if (remain > 1) vst1q_f16(outptr + 8, acc1);
                if (remain > 2) vst1q_f16(outptr + 16, acc2);
                if (remain > 3) vst1q_f16(outptr + 24, acc3);
            }
        }
    }
}
"""


def patch_pack8(text: str) -> str:
    anchor = "static void conv3x3s2_pack8_fp16sa_neon("
    if MARKER not in text:
        text = text.replace(anchor, PACK8_HELPER + "\n" + anchor, 1)

    old = """    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
"""
    new = """    const __fp16* bias = _bias;

    if (w == 322 && bottom_blob.h == 322 && inch == 2)
    {
        phyt_conv3x3s2_pack8_exact_fp16sa(bottom_blob, top_blob, kernel, _bias, opt);
        return;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
"""
    if new not in text:
        idx = text.index(anchor)
        pos = text.find(old, idx)
        if pos < 0:
            raise RuntimeError("pack8 dispatch anchor not found")
        text = text[:pos] + new + text[pos + len(old):]
    return text


def patch_pack1to8(text: str) -> str:
    anchor = "static void conv3x3s2_pack1to8_fp16sa_neon("
    if MARKER not in text:
        text = text.replace(anchor, PACK1TO8_HELPER + "\n" + anchor, 1)

    old = """    const __fp16* bias = _bias;

    #pragma omp parallel for num_threads(opt.num_threads)
"""
    new = """    const __fp16* bias = _bias;

    if (w == 642 && bottom_blob.h == 642 && inch == 3)
    {
        phyt_conv3x3s2_pack1to8_exact_fp16sa(bottom_blob, top_blob, kernel, _bias, opt);
        return;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
"""
    if new not in text:
        idx = text.index(anchor)
        pos = text.find(old, idx)
        if pos < 0:
            raise RuntimeError("pack1to8 dispatch anchor not found")
        text = text[:pos] + new + text[pos + len(old):]
    return text


def patch_file(path: Path, patcher) -> None:
    text = path.read_text(encoding="utf-8")
    patched = patcher(text)
    if patched != text:
        backup = path.with_suffix(path.suffix + ".bak_phyt_direct3x3s2")
        if not backup.exists():
            backup.write_text(text, encoding="utf-8")
        path.write_text(patched, encoding="utf-8")
        print(f"patched {path}")
    else:
        print(f"already patched {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    parser.add_argument("--mode", choices=["both", "pack1to8", "pack8"], default="both")
    args = parser.parse_args()

    root = Path(args.ncnn_root)
    if args.mode in {"both", "pack8"}:
        patch_file(root / "src/layer/arm/convolution_3x3_pack8_fp16s.h", patch_pack8)
    if args.mode in {"both", "pack1to8"}:
        patch_file(root / "src/layer/arm/convolution_3x3_pack1to8_fp16s.h", patch_pack1to8)


if __name__ == "__main__":
    main()

