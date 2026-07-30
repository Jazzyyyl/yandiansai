#!/usr/bin/env python3
import argparse
import json
import math
import pathlib
import re
import statistics


def percentile95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1]


def parse(path, direct):
    pattern = re.compile(r'tile_n=92 micro_pack=1 alloc_preserve=1 direct_pack=(\d).*input_ns=(\d+) gemm_output_ns=(\d+)')
    rows = []
    for line in pathlib.Path(path).read_text().splitlines():
        m = pattern.search(line)
        if m and int(m.group(1)) == direct:
            rows.append((int(m.group(2)) / 1e6, int(m.group(3)) / 1e6))
    if len(rows) != 110:
        raise SystemExit(f'expected 110 rows in {path}, got {len(rows)}')
    rows = rows[10:]
    totals = [a + b for a, b in rows]
    return {
        'samples': 100,
        'input_median_ms': statistics.median(a for a, _ in rows),
        'input_p95_ms': percentile95([a for a, _ in rows]),
        'gemm_output_median_ms': statistics.median(b for _, b in rows),
        'total_median_ms': statistics.median(totals),
        'total_p95_ms': percentile95(totals),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--experiment-id', default='HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R1')
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    pairs = []
    for block in sorted((out / 'phase').glob('block*')):
        c3 = parse(next(block.glob('*_c3.stderr.log')), 0)
        direct = parse(next(block.glob('*_direct.stderr.log')), 1)
        pairs.append({
            'c3': c3,
            'direct': direct,
            'input_median_saving_ms': c3['input_median_ms'] - direct['input_median_ms'],
            'input_p95_saving_ms': c3['input_p95_ms'] - direct['input_p95_ms'],
            'total_median_saving_ms': c3['total_median_ms'] - direct['total_median_ms'],
            'total_p95_saving_ms': c3['total_p95_ms'] - direct['total_p95_ms'],
        })
    if len(pairs) != 3:
        raise SystemExit(f'expected three phase pairs, got {len(pairs)}')
    input_savings = [x['input_median_saving_ms'] for x in pairs]
    total_savings = [x['total_median_saving_ms'] for x in pairs]
    source = json.loads((out / 'source_audit.json').read_text())
    trace_text = (out / 'trace/direct.stderr.log').read_text()
    gates = {
        'correctness_pass': (out / 'correctness/PASS.txt').exists(),
        'source_audit_all_true': all(source.values()),
        'dummy_allocation_exact': 'HC_CV56_ALLOC dummy_bytes=1507328 direct_pack=1' in trace_text,
        'input_median_saving_ge_0p08': statistics.median(input_savings) >= 0.08,
        'input_saving_3_of_3': sum(x > 0 for x in input_savings) == 3,
        'total_median_nonregress': statistics.median(total_savings) >= 0.0,
    }
    decision = 'SELECT_HC56_DIRECT_PACK_FOR_NETWORK' if all(gates.values()) else 'DROP_HC56_DIRECT_PACK_PHASE'
    report = {
        'experiment_id': args.experiment_id,
        'status': 'PASS',
        'decision': decision,
        'phase_pairs': pairs,
        'aggregate': {
            'input_median_saving_ms': statistics.median(input_savings),
            'input_savings_ms': input_savings,
            'total_median_saving_ms': statistics.median(total_savings),
            'total_savings_ms': total_savings,
        },
        'gates': gates,
        'claim_policy': 'phase oracle only; SELECT requires a separate paired whole-network gate',
    }
    (out / 'HC-CV56-PHASE-SUMMARY-R1.json').write_text(json.dumps(report, indent=2) + '\n')
    (out / 'decision.txt').write_text(decision + '\n')
    print(decision)


if __name__ == '__main__':
    main()
