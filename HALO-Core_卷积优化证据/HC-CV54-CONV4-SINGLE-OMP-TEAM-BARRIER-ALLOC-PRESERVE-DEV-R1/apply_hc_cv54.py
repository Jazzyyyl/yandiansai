#!/usr/bin/env python3
import argparse
import pathlib


SIGNATURE = "static void conv3x3s1_winograd63_fp16sa(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, const Mat& bias, int nT, const Option& opt)"


def transform(text: str) -> str:
    start = text.index(SIGNATURE)
    end = text.find("\nstatic ", start + len(SIGNATURE))
    if end < 0:
        end = len(text)
    body = text[start:end]

    flag_anchor = (
        "    const bool hc_cv51_alloc_preserve = hc_cv50_micro_pack && getenv(\"HC_CV51_CONV4_ALLOC_PRESERVE\") != 0;\n"
    )
    assert body.count(flag_anchor) == 1
    body = body.replace(
        flag_anchor,
        flag_anchor
        + "    // HC-CV54: retain T92 + allocation-preserved micro12, but execute\n"
        + "    // input-pack and GEMM-output in one OpenMP team.  The barriers keep\n"
        + "    // the original stage ordering and the master preserves allocator order.\n"
        + "    const bool hc_cv54_single_team = hc_cv51_alloc_preserve && getenv(\"HC_CV54_CONV4_SINGLE_TEAM\") != 0;\n"
        + "    const bool hc_cv54_trace = hc_cv54_single_team && getenv(\"HC_CV54_TRACE\") != 0;\n",
    )

    input_anchor = "    if (hc_cv50_micro_pack)\n    {"
    assert body.count(input_anchor) == 1
    special = r'''    Mat hc_cv54_top_tileX;
    if (hc_cv54_single_team)
    {
        const int MICRO_N = 12;
        Mat B_microX(TILE_N * B * TILE_K, 1, nT, 2u, opt.workspace_allocator);
        int input_owner[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        int output_owner[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

        if (hc_cv54_trace)
        {
            fprintf(stderr, "HC_CV54_ALLOC event=bt_live bytes=%zu\n", BT.total() * BT.elemsize);
            fprintf(stderr, "HC_CV54_ALLOC event=b_micro_create bytes=%zu\n", B_microX.total() * B_microX.elemsize);
        }

        #pragma omp parallel num_threads(nT) shared(B_microX, hc_cv54_top_tileX, input_owner, output_owner)
        {
            #pragma omp for schedule(static)
            for (int ppjk = 0; ppjk < nn_NK; ppjk++)
            {
                const int ppj = ppjk / nn_K;
                const int ppk = ppjk % nn_K;

                const int j = ppj * TILE_N;
                const int k = ppk * TILE_K;

                const int max_jj = std::min((N - j), TILE_N);
                const int max_kk = std::min((K - k), TILE_K);

                if (hc_cv54_trace)
                    input_owner[ppjk] = get_omp_thread_num();

                Mat B_micro = B_microX.channel(get_omp_thread_num());
                Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

                int local_j = 0;
                size_t packed_offset = 0;
                while (local_j < max_jj)
                {
                    const int remain_jj = max_jj - local_j;
                    const int micro_jj = remain_jj >= 12 ? 12 : remain_jj >= 8 ? 8 : remain_jj >= 4 ? 4 : remain_jj >= 2 ? 2 : 1;

                    conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_micro, j + local_j, micro_jj, k, max_kk, 1);

                    Mat BT_micro = BT_tile;
                    BT_micro.data = (unsigned char*)BT_tile.data + packed_offset * 2u;
                    conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_micro, BT_micro, B, micro_jj, max_kk, 1);

                    packed_offset += (size_t)micro_jj * max_kk;
                    local_j += micro_jj;
                }
            }

            // The implicit worksharing barrier above proves every thread has
            // dropped its B_micro view before the master releases the buffer.
            #pragma omp master
            {
                const size_t b_micro_bytes = B_microX.total() * B_microX.elemsize;
                B_microX.release();
                if (hc_cv54_trace)
                    fprintf(stderr, "HC_CV54_ALLOC event=b_micro_release bytes=%zu\n", b_micro_bytes);
                if (hc_cv46_phase_trace)
                    clock_gettime(CLOCK_MONOTONIC_RAW, &hc_cv46_t1);
                hc_cv54_top_tileX.create(TILE_N * B * TILE_M, 1, nT, 2u, opt.workspace_allocator);
                if (hc_cv54_trace)
                    fprintf(stderr, "HC_CV54_ALLOC event=top_tile_create bytes=%zu\n", hc_cv54_top_tileX.total() * hc_cv54_top_tileX.elemsize);
            }

            #pragma omp barrier

            #pragma omp for schedule(static)
            for (int ppij = 0; ppij < nn_M * nn_N; ppij++)
            {
                const int ppj = ppij / nn_N;
                const int ppn = ppij % nn_N;
                const int i = ppj * TILE_M;
                const int j = ppn * TILE_N;

                if (hc_cv54_trace)
                    output_owner[ppij] = get_omp_thread_num();

                Mat top_tile = hc_cv54_top_tileX.channel(get_omp_thread_num());

                const int max_ii = std::min((M - i), TILE_M);
                const int max_jj = std::min((N - j), TILE_N);

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    const Mat AT_tile = AT.channel(i / TILE_M).depth(k / TILE_K);
                    const Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

                    conv3x3s1_winograd_gemm_transB_packed_tile_fp16sa(AT_tile, BT_tile, top_tile, B, max_ii, max_jj, k, max_kk, opt.use_a53_a55_optimized_kernel);
                }

                conv3x3s1_winograd63_transform_output_tile_fp16sa(top_tile, top_blob, bias, i, max_ii, j, max_jj);
            }

            #pragma omp master
            {
                if (hc_cv54_trace)
                {
                    fprintf(stderr,
                            "HC_CV54_TASK_MAP input=%d,%d,%d,%d,%d,%d,%d,%d output=%d,%d,%d,%d,%d,%d,%d,%d\n",
                            input_owner[0], input_owner[1], input_owner[2], input_owner[3],
                            input_owner[4], input_owner[5], input_owner[6], input_owner[7],
                            output_owner[0], output_owner[1], output_owner[2], output_owner[3],
                            output_owner[4], output_owner[5], output_owner[6], output_owner[7]);
                }
            }
        }
    }

    if (!hc_cv54_single_team)
    {
'''
    body = body.replace(input_anchor, special + input_anchor, 1)

    phase_tail = "    if (hc_cv46_phase_trace)\n    {\n        struct timespec hc_cv46_t2;"
    assert body.count(phase_tail) == 1
    body = body.replace(phase_tail, "    }\n\n" + phase_tail, 1)

    format_old = (
        '"HC_CV46_CONV4_F63 tile_n=%d micro_pack=%d alloc_preserve=%d M=%d N=%d K=%d B=%d TILE_M=%d TILE_N=%d TILE_K=%d nn_M=%d nn_N=%d nn_K=%d input_tasks=%d output_tasks=%d input_ns=%llu gemm_output_ns=%llu\\n",\n'
        "                hc_cv46_tile_n, hc_cv50_micro_pack ? 1 : 0, hc_cv51_alloc_preserve ? 1 : 0, M, N, K, B, TILE_M, TILE_N, TILE_K, nn_M, nn_N, nn_K,\n"
    )
    format_new = (
        '"HC_CV46_CONV4_F63 tile_n=%d micro_pack=%d alloc_preserve=%d single_team=%d M=%d N=%d K=%d B=%d TILE_M=%d TILE_N=%d TILE_K=%d nn_M=%d nn_N=%d nn_K=%d input_tasks=%d output_tasks=%d input_ns=%llu gemm_output_ns=%llu\\n",\n'
        "                hc_cv46_tile_n, hc_cv50_micro_pack ? 1 : 0, hc_cv51_alloc_preserve ? 1 : 0, hc_cv54_single_team ? 1 : 0, M, N, K, B, TILE_M, TILE_N, TILE_K, nn_M, nn_N, nn_K,\n"
    )
    assert body.count(format_old) == 1
    body = body.replace(format_old, format_new, 1)

    transformed = text[:start] + body + text[end:]
    assert transformed.count("HC_CV54_CONV4_SINGLE_TEAM") == 1
    assert transformed.count("#pragma omp parallel num_threads(nT) shared(B_microX") == 1
    assert transformed.count("HC_CV54_TASK_MAP") == 1
    return transformed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("header")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    path = pathlib.Path(args.header)
    original = path.read_text()
    changed = transform(original)
    if args.check:
        print("HC54_PATCH_CHECK_OK", len(original), len(changed))
        return
    path.write_text(changed)
    print("HC54_PATCH_APPLIED", path)


if __name__ == "__main__":
    main()
