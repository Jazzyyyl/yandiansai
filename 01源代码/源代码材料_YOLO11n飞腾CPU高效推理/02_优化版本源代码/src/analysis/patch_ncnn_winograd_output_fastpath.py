#!/usr/bin/env python3
"""Patch NCNN Winograd63 fp16 output transform with a narrow pack8 interior fast path."""

from __future__ import annotations

import argparse
from pathlib import Path


MARKER = "PHYT_WINOGRAD63_OUTPUT_PACK8_INTERIOR_FASTPATH"


HELPER = r"""
// PHYT_WINOGRAD63_OUTPUT_PACK8_INTERIOR_FASTPATH: pack8 full-tile output transform/store.
// This helper intentionally handles only non-boundary 6x6 output tiles. Boundary and non-pack8
// cases fall back to NCNN's original implementation.
static inline void phyt_winograd63_transform_output_tile_pack8_inner_jj_fp16sa(
    const Mat& top_tile,
    Mat& top_blob,
    int i,
    int ii,
    int j,
    int jj,
    int max_jj,
    int w_tiles,
    float16x8_t _bias0,
    float16x8_t _coeffs)
{
#ifdef _MSC_VER
    __declspec(align(16))
#else
    __attribute__((aligned(16)))
#endif
    __fp16 tmp[6][8][8];

    const int ti = (j + jj) / w_tiles;
    const int tj = (j + jj) % w_tiles;

    const __fp16* r0 = (const __fp16*)top_tile + ii * max_jj * 64 + jj * 8;
    const __fp16* r1 = r0 + max_jj * 8;
    const __fp16* r2 = r0 + max_jj * 8 * 2;
    const __fp16* r3 = r0 + max_jj * 8 * 3;
    const __fp16* r4 = r0 + max_jj * 8 * 4;
    const __fp16* r5 = r0 + max_jj * 8 * 5;
    const __fp16* r6 = r0 + max_jj * 8 * 6;
    const __fp16* r7 = r0 + max_jj * 8 * 7;

    for (int m = 0; m < 8; m++)
    {
        float16x8_t _r0 = vld1q_f16(r0);
        float16x8_t _r1 = vld1q_f16(r1);
        float16x8_t _r2 = vld1q_f16(r2);
        float16x8_t _r3 = vld1q_f16(r3);
        float16x8_t _r4 = vld1q_f16(r4);
        float16x8_t _r5 = vld1q_f16(r5);
        float16x8_t _r6 = vld1q_f16(r6);
        float16x8_t _r7 = vld1q_f16(r7);

        float16x8_t _tmp024a = vaddq_f16(_r1, _r2);
        float16x8_t _tmp135a = vsubq_f16(_r1, _r2);
        float16x8_t _tmp024b = vaddq_f16(_r3, _r4);
        float16x8_t _tmp135b = vsubq_f16(_r3, _r4);
        float16x8_t _tmp024c = vaddq_f16(_r5, _r6);
        float16x8_t _tmp135c = vsubq_f16(_r5, _r6);

        float16x8_t _tmp0 = vaddq_f16(vaddq_f16(_r0, _tmp024a), vfmaq_laneq_f16(_tmp024b, _tmp024c, _coeffs, 0));
        float16x8_t _tmp1 = vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp135a, _tmp135b, _coeffs, 4), _tmp135c, _coeffs, 1);
        float16x8_t _tmp2 = vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp024a, _tmp024b, _coeffs, 3), _tmp024c, _coeffs, 2);
        float16x8_t _tmp3 = vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp135a, _tmp135b, _coeffs, 2), _tmp135c, _coeffs, 3);
        float16x8_t _tmp4 = vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp024a, _tmp024b, _coeffs, 1), _tmp024c, _coeffs, 4);
        float16x8_t _tmp5 = vaddq_f16(vaddq_f16(_r7, _tmp135a), vfmaq_laneq_f16(_tmp135c, _tmp135b, _coeffs, 0));

        vst1q_f16(tmp[0][m], _tmp0);
        vst1q_f16(tmp[1][m], _tmp1);
        vst1q_f16(tmp[2][m], _tmp2);
        vst1q_f16(tmp[3][m], _tmp3);
        vst1q_f16(tmp[4][m], _tmp4);
        vst1q_f16(tmp[5][m], _tmp5);

        r0 += max_jj * 8 * 8;
        r1 += max_jj * 8 * 8;
        r2 += max_jj * 8 * 8;
        r3 += max_jj * 8 * 8;
        r4 += max_jj * 8 * 8;
        r5 += max_jj * 8 * 8;
        r6 += max_jj * 8 * 8;
        r7 += max_jj * 8 * 8;
    }

    __fp16* outptr0 = top_blob.channel((i + ii) / 8).row<__fp16>(ti * 6) + (tj * 6) * 8;

    for (int m = 0; m < 6; m++)
    {
        float16x8_t _r0 = vld1q_f16(tmp[m][0]);
        float16x8_t _r1 = vld1q_f16(tmp[m][1]);
        float16x8_t _r2 = vld1q_f16(tmp[m][2]);
        float16x8_t _r3 = vld1q_f16(tmp[m][3]);
        float16x8_t _r4 = vld1q_f16(tmp[m][4]);
        float16x8_t _r5 = vld1q_f16(tmp[m][5]);
        float16x8_t _r6 = vld1q_f16(tmp[m][6]);
        float16x8_t _r7 = vld1q_f16(tmp[m][7]);

        float16x8_t _tmp024a = vaddq_f16(_r1, _r2);
        float16x8_t _tmp135a = vsubq_f16(_r1, _r2);
        float16x8_t _tmp024b = vaddq_f16(_r3, _r4);
        float16x8_t _tmp135b = vsubq_f16(_r3, _r4);
        float16x8_t _tmp024c = vaddq_f16(_r5, _r6);
        float16x8_t _tmp135c = vsubq_f16(_r5, _r6);

        float16x8_t _tmp0 = vaddq_f16(_bias0, vaddq_f16(vaddq_f16(_r0, _tmp024a), vfmaq_laneq_f16(_tmp024b, _tmp024c, _coeffs, 0)));
        float16x8_t _tmp1 = vaddq_f16(_bias0, vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp135a, _tmp135b, _coeffs, 4), _tmp135c, _coeffs, 1));
        float16x8_t _tmp2 = vaddq_f16(_bias0, vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp024a, _tmp024b, _coeffs, 3), _tmp024c, _coeffs, 2));
        float16x8_t _tmp3 = vaddq_f16(_bias0, vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp135a, _tmp135b, _coeffs, 2), _tmp135c, _coeffs, 3));
        float16x8_t _tmp4 = vaddq_f16(_bias0, vfmaq_laneq_f16(vfmaq_laneq_f16(_tmp024a, _tmp024b, _coeffs, 1), _tmp024c, _coeffs, 4));
        float16x8_t _tmp5 = vaddq_f16(_bias0, vaddq_f16(vaddq_f16(_r7, _tmp135a), vfmaq_laneq_f16(_tmp135c, _tmp135b, _coeffs, 0)));

        vst1q_f16(outptr0, _tmp0);
        vst1q_f16(outptr0 + 8, _tmp1);
        vst1q_f16(outptr0 + 16, _tmp2);
        vst1q_f16(outptr0 + 24, _tmp3);
        vst1q_f16(outptr0 + 32, _tmp4);
        vst1q_f16(outptr0 + 40, _tmp5);

        outptr0 += top_blob.w * 8;
    }
}
"""


OLD = """            const __fp16* r0 = (const __fp16*)top_tile + ii * max_jj * 64 + jj * 8;
            const __fp16* r1 = r0 + max_jj * 8;
            const __fp16* r2 = r0 + max_jj * 8 * 2;
            const __fp16* r3 = r0 + max_jj * 8 * 3;
            const __fp16* r4 = r0 + max_jj * 8 * 4;
            const __fp16* r5 = r0 + max_jj * 8 * 5;
            const __fp16* r6 = r0 + max_jj * 8 * 6;
            const __fp16* r7 = r0 + max_jj * 8 * 7;
"""


NEW = """            if (out_elempack == 8 && ti * 6 + 5 < outh && tj * 6 + 5 < outw)
            {
                phyt_winograd63_transform_output_tile_pack8_inner_jj_fp16sa(top_tile, top_blob, i, ii, j, jj, max_jj, w_tiles, _bias0, _coeffs);
                continue;
            }

            const __fp16* r0 = (const __fp16*)top_tile + ii * max_jj * 64 + jj * 8;
            const __fp16* r1 = r0 + max_jj * 8;
            const __fp16* r2 = r0 + max_jj * 8 * 2;
            const __fp16* r3 = r0 + max_jj * 8 * 3;
            const __fp16* r4 = r0 + max_jj * 8 * 4;
            const __fp16* r5 = r0 + max_jj * 8 * 5;
            const __fp16* r6 = r0 + max_jj * 8 * 6;
            const __fp16* r7 = r0 + max_jj * 8 * 7;
"""


def patch_text(text: str) -> str:
    if MARKER not in text:
        anchor = "static inline void conv3x3s1_winograd63_transform_output_tile_fp16sa("
        idx = text.index(anchor)
        text = text[:idx] + HELPER + "\n" + text[idx:]
    if NEW not in text:
        count = text.count(OLD)
        if count != 1:
            raise RuntimeError(f"expected exactly one Winograd63 output r-pointer block, found {count}")
        text = text.replace(OLD, NEW, 1)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    args = parser.parse_args()

    header = Path(args.ncnn_root) / "src/layer/arm/convolution_3x3_winograd_fp16s.h"
    text = header.read_text(encoding="utf-8")
    patched = patch_text(text)
    if patched != text:
        backup = header.with_suffix(header.suffix + ".bak_phyt_output_fastpath")
        if not backup.exists():
            backup.write_text(text, encoding="utf-8")
        header.write_text(patched, encoding="utf-8")
        print(f"patched {header}")
    else:
        print(f"already patched {header}")


if __name__ == "__main__":
    main()

