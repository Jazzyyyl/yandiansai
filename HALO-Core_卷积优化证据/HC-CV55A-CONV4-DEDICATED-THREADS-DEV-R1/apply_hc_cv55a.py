#!/usr/bin/env python3
import argparse
import pathlib


def transform(text: str) -> str:
    flag = '    const bool hc_cv54_trace = hc_cv54_single_team && getenv("HC_CV54_TRACE") != 0;\n'
    assert text.count(flag) == 1
    text = text.replace(
        flag,
        flag
        + '    // HC-CV55A: isolate conv4 team size while nT and all physical\n'
        + '    // workspace extents remain eight-thread sized.\n'
        + '    int hc_cv55_team_threads = nT;\n'
        + '    if (hc_cv54_single_team)\n'
        + '    {\n'
        + '        const char* hc_cv55_threads_env = getenv("HC_CV55_CONV4_THREADS");\n'
        + '        if (hc_cv55_threads_env)\n'
        + '        {\n'
        + '            const int requested = atoi(hc_cv55_threads_env);\n'
        + '            if (requested == 4 || requested == 6 || requested == 8)\n'
        + '                hc_cv55_team_threads = requested;\n'
        + '        }\n'
        + '    }\n',
    )
    pragma = '#pragma omp parallel num_threads(nT) shared(B_microX, hc_cv54_top_tileX, input_owner, output_owner)'
    assert text.count(pragma) == 1
    text = text.replace(pragma, '#pragma omp parallel num_threads(hc_cv55_team_threads) shared(B_microX, hc_cv54_top_tileX, input_owner, output_owner)')

    old = (
        '"HC_CV46_CONV4_F63 tile_n=%d micro_pack=%d alloc_preserve=%d single_team=%d M=%d N=%d K=%d B=%d TILE_M=%d TILE_N=%d TILE_K=%d nn_M=%d nn_N=%d nn_K=%d input_tasks=%d output_tasks=%d input_ns=%llu gemm_output_ns=%llu\\n",\n'
        '                hc_cv46_tile_n, hc_cv50_micro_pack ? 1 : 0, hc_cv51_alloc_preserve ? 1 : 0, hc_cv54_single_team ? 1 : 0, M, N, K, B, TILE_M, TILE_N, TILE_K, nn_M, nn_N, nn_K,\n'
    )
    new = (
        '"HC_CV46_CONV4_F63 tile_n=%d micro_pack=%d alloc_preserve=%d single_team=%d team_threads=%d M=%d N=%d K=%d B=%d TILE_M=%d TILE_N=%d TILE_K=%d nn_M=%d nn_N=%d nn_K=%d input_tasks=%d output_tasks=%d input_ns=%llu gemm_output_ns=%llu\\n",\n'
        '                hc_cv46_tile_n, hc_cv50_micro_pack ? 1 : 0, hc_cv51_alloc_preserve ? 1 : 0, hc_cv54_single_team ? 1 : 0, hc_cv55_team_threads, M, N, K, B, TILE_M, TILE_N, TILE_K, nn_M, nn_N, nn_K,\n'
    )
    assert text.count(old) == 1
    text = text.replace(old, new)
    assert text.count('HC_CV55_CONV4_THREADS') == 1
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('header')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    path = pathlib.Path(args.header)
    source = path.read_text()
    changed = transform(source)
    if args.check:
        print('HC55A_PATCH_CHECK_OK', len(source), len(changed))
    else:
        path.write_text(changed)
        print('HC55A_PATCH_APPLIED', path)


if __name__ == '__main__':
    main()
