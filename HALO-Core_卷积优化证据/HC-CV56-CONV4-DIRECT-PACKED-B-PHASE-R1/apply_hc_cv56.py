#!/usr/bin/env python3
import argparse
import pathlib


def transform(text: str) -> str:
    signature = 'static inline void conv3x3s1_winograd63_transform_input_tile_fp16sa(const Mat& bottom_blob, Mat& B, int j, int max_jj, int k, int max_kk, int nT)'
    assert text.count(signature) == 1
    text = text.replace(signature, signature[:-1] + ', Mat* hc_cv56_BT = 0)')

    stores = '''                vst1q_f16(p0, _tmp0);
                vst1q_f16(p1, _tmp1);
                vst1q_f16(p2, _tmp2);
                vst1q_f16(p3, _tmp3);
                vst1q_f16(p4, _tmp4);
                vst1q_f16(p5, _tmp5);
                vst1q_f16(p6, _tmp6);
                vst1q_f16(p7, _tmp7);
'''
    assert text.count(stores) == 1
    direct = r'''                if (hc_cv56_BT)
                {
                    // BT packs tiles contiguously inside each input channel.
                    // max_jj is the current 12/8/4/2/1 micro group, and kk is
                    // 0 or 8 for this exact K=16 route.  Lane stores preserve
                    // every FP16 bit while deleting the B -> transpose -> BT path.
                    __fp16* d0 = hc_cv56_BT->row<__fp16>(m * 8) + kk * max_jj + jj;
                    __fp16* d1 = hc_cv56_BT->row<__fp16>(m * 8 + 1) + kk * max_jj + jj;
                    __fp16* d2 = hc_cv56_BT->row<__fp16>(m * 8 + 2) + kk * max_jj + jj;
                    __fp16* d3 = hc_cv56_BT->row<__fp16>(m * 8 + 3) + kk * max_jj + jj;
                    __fp16* d4 = hc_cv56_BT->row<__fp16>(m * 8 + 4) + kk * max_jj + jj;
                    __fp16* d5 = hc_cv56_BT->row<__fp16>(m * 8 + 5) + kk * max_jj + jj;
                    __fp16* d6 = hc_cv56_BT->row<__fp16>(m * 8 + 6) + kk * max_jj + jj;
                    __fp16* d7 = hc_cv56_BT->row<__fp16>(m * 8 + 7) + kk * max_jj + jj;

#define HC_CV56_STORE8(ptr, value)                  \
                    vst1q_lane_f16(ptr + max_jj * 0, value, 0); \
                    vst1q_lane_f16(ptr + max_jj * 1, value, 1); \
                    vst1q_lane_f16(ptr + max_jj * 2, value, 2); \
                    vst1q_lane_f16(ptr + max_jj * 3, value, 3); \
                    vst1q_lane_f16(ptr + max_jj * 4, value, 4); \
                    vst1q_lane_f16(ptr + max_jj * 5, value, 5); \
                    vst1q_lane_f16(ptr + max_jj * 6, value, 6); \
                    vst1q_lane_f16(ptr + max_jj * 7, value, 7)
                    HC_CV56_STORE8(d0, _tmp0);
                    HC_CV56_STORE8(d1, _tmp1);
                    HC_CV56_STORE8(d2, _tmp2);
                    HC_CV56_STORE8(d3, _tmp3);
                    HC_CV56_STORE8(d4, _tmp4);
                    HC_CV56_STORE8(d5, _tmp5);
                    HC_CV56_STORE8(d6, _tmp6);
                    HC_CV56_STORE8(d7, _tmp7);
#undef HC_CV56_STORE8
                }
                else
                {
                    vst1q_f16(p0, _tmp0);
                    vst1q_f16(p1, _tmp1);
                    vst1q_f16(p2, _tmp2);
                    vst1q_f16(p3, _tmp3);
                    vst1q_f16(p4, _tmp4);
                    vst1q_f16(p5, _tmp5);
                    vst1q_f16(p6, _tmp6);
                    vst1q_f16(p7, _tmp7);
                }
'''
    text = text.replace(stores, direct)

    flag = '    const bool hc_cv51_alloc_preserve = hc_cv50_micro_pack && getenv("HC_CV51_CONV4_ALLOC_PRESERVE") != 0;\n'
    assert text.count(flag) == 1
    text = text.replace(
        flag,
        flag
        + '    // HC-CV56: direct Winograd transform output into packed BT while\n'
        + '    // retaining the full allocation as an untouched topology control.\n'
        + '    const bool hc_cv56_direct_pack = hc_cv51_alloc_preserve && getenv("HC_CV56_CONV4_DIRECT_PACK") != 0;\n'
        + '    const bool hc_cv56_trace = hc_cv46_conv4_shape && getenv("HC_CV56_TRACE") != 0;\n',
    )

    allocate = '        Mat B_microX(scratch_n * B * TILE_K, 1, nT, 2u, opt.workspace_allocator);\n'
    assert text.count(allocate) == 1
    text = text.replace(
        allocate,
        allocate
        + '        if (hc_cv56_trace)\n'
        + '            fprintf(stderr, "HC_CV56_ALLOC dummy_bytes=%zu direct_pack=%d\\n", B_microX.total() * B_microX.elemsize, hc_cv56_direct_pack ? 1 : 0);\n',
    )

    old_call = '''                conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_micro, j + local_j, micro_jj, k, max_kk, 1);

                // Preserve BT's original row stride while advancing every
                // row to the next packed tile group.
                Mat BT_micro = BT_tile;
                BT_micro.data = (unsigned char*)BT_tile.data + packed_offset * 2u;
                conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_micro, BT_micro, B, micro_jj, max_kk, 1);
'''
    assert text.count(old_call) == 1
    new_call = '''                // Preserve BT's original row stride while advancing every
                // row to the next packed tile group.
                Mat BT_micro = BT_tile;
                BT_micro.data = (unsigned char*)BT_tile.data + packed_offset * 2u;
                if (hc_cv56_direct_pack)
                {
                    conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_micro, j + local_j, micro_jj, k, max_kk, 1, &BT_micro);
                }
                else
                {
                    conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_micro, j + local_j, micro_jj, k, max_kk, 1);
                    conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_micro, BT_micro, B, micro_jj, max_kk, 1);
                }
'''
    text = text.replace(old_call, new_call)

    fmt_old = (
        '"HC_CV46_CONV4_F63 tile_n=%d micro_pack=%d alloc_preserve=%d M=%d N=%d K=%d B=%d TILE_M=%d TILE_N=%d TILE_K=%d nn_M=%d nn_N=%d nn_K=%d input_tasks=%d output_tasks=%d input_ns=%llu gemm_output_ns=%llu\\n",\n'
        '                hc_cv46_tile_n, hc_cv50_micro_pack ? 1 : 0, hc_cv51_alloc_preserve ? 1 : 0, M, N, K, B, TILE_M, TILE_N, TILE_K, nn_M, nn_N, nn_K,\n'
    )
    fmt_new = (
        '"HC_CV46_CONV4_F63 tile_n=%d micro_pack=%d alloc_preserve=%d direct_pack=%d M=%d N=%d K=%d B=%d TILE_M=%d TILE_N=%d TILE_K=%d nn_M=%d nn_N=%d nn_K=%d input_tasks=%d output_tasks=%d input_ns=%llu gemm_output_ns=%llu\\n",\n'
        '                hc_cv46_tile_n, hc_cv50_micro_pack ? 1 : 0, hc_cv51_alloc_preserve ? 1 : 0, hc_cv56_direct_pack ? 1 : 0, M, N, K, B, TILE_M, TILE_N, TILE_K, nn_M, nn_N, nn_K,\n'
    )
    assert text.count(fmt_old) == 1
    text = text.replace(fmt_old, fmt_new)
    assert text.count('HC_CV56_CONV4_DIRECT_PACK') == 1
    assert text.count('HC_CV56_STORE8') == 10
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('header')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    p = pathlib.Path(args.header)
    source = p.read_text()
    changed = transform(source)
    if args.check:
        print('HC56_PATCH_CHECK_OK', len(source), len(changed))
    else:
        p.write_text(changed)
        print('HC56_PATCH_APPLIED', p)


if __name__ == '__main__':
    main()
