#!/usr/bin/env python3
import argparse
import pathlib


def replace_exact(text, old, new, expected=1):
    if text.count(old) != expected:
        raise SystemExit(f'expected {expected} occurrence(s): {old!r}; got {text.count(old)}')
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r1-runner', required=True)
    ap.add_argument('--r2-runner')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    text = pathlib.Path(args.r1_runner).read_text()
    replacements = [
        ('RUN_ID=HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R1', 'RUN_ID=HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R2', 1),
        ('STAGE=${PROJECT}/scripts/conv_optimization/HC-CV56\n', 'STAGE=${PROJECT}/scripts/conv_optimization/HC-CV56-R2\n', 1),
        ('SRC=/home/thtf/opt/halo_conv_20260729/HC-CV56-conv4-direct-packed-b-r1', 'SRC=/home/thtf/opt/halo_conv_20260729/HC-CV56-conv4-direct-packed-b-r2', 1),
        ('build-release-hc-cv56-r1', 'build-release-hc-cv56-r2', 1),
        ('"${STAGE}/protocol_r1.json"', '"${STAGE}/protocol_r2.json"', 2),
        ('"${STAGE}/HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R1.sh"', '"${STAGE}/HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R2.sh"', 1),
        ('"${OUT}/protocol.json"\ncp "${STAGE}/apply_hc_cv56.py"', '"${OUT}/protocol.json"\ncp "${STAGE}/prepare_hc_cv56_r2.py" "${OUT}/"\ncp "${STAGE}/apply_hc_cv56.py"', 1),
        ('"${OUT}/HC-CV56-INCREMENTAL-SOURCE-R1.patch"', '"${OUT}/HC-CV56-INCREMENTAL-SOURCE-R2.patch"', 1),
        ("'arithmetic_expressions_single_copy':s.count('float16x8_t _tmp12a = vfmaq_laneq_f16(vaddq_f16(_r2, _r6)') == 1,", "'arithmetic_expression_count_matches_parent':s.count('float16x8_t _tmp12a = vfmaq_laneq_f16(vaddq_f16(_r2, _r6)') == 2,", 1),
        ('python3 "${STAGE}/analyze_hc_cv56_phase_r1.py" --out-dir "${OUT}"', 'python3 "${STAGE}/analyze_hc_cv56_phase_r1.py" --out-dir "${OUT}" --experiment-id "${RUN_ID}"', 1),
    ]
    for old, new, expected in replacements:
        text = replace_exact(text, old, new, expected)
    if args.check:
        print('HC56_R2_RUNNER_CHECK_OK', len(text))
        return
    if not args.r2_runner:
        raise SystemExit('--r2-runner is required unless --check is used')
    pathlib.Path(args.r2_runner).write_text(text)
    print('HC56_R2_RUNNER_PREPARED', args.r2_runner)


if __name__ == '__main__':
    main()
