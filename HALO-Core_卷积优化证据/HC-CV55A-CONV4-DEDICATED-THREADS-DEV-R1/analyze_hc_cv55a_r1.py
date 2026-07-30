#!/usr/bin/env python3
import argparse
import json
import math
import pathlib
import re
import statistics


ROUTES = ('parent', 'c3', 't8', 't6', 't4')


def p95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1]


def delta(blocks, left, right):
    mean = [float(b[left]['mean_ms']) - float(b[right]['mean_ms']) for b in blocks]
    p95s = [float(b[left]['p95_ms']) - float(b[right]['p95_ms']) for b in blocks]
    return {
        'definition': f'{left} minus {right}; positive means {right} is faster',
        'mean_savings_ms': mean,
        'mean_saving_median_ms': statistics.median(mean),
        'mean_saving_20pct_trimmed_ms': statistics.mean(sorted(mean)[1:-1]),
        'mean_wins': sum(x > 0 for x in mean),
        'p95_savings_ms': p95s,
        'p95_saving_median_ms': statistics.median(p95s),
        'p95_wins': sum(x > 0 for x in p95s),
    }


def phase(path, threads, single):
    pattern = re.compile(r'tile_n=92 micro_pack=1 alloc_preserve=1 single_team=(\d) team_threads=(\d).*input_ns=(\d+) gemm_output_ns=(\d+)')
    rows = []
    for line in pathlib.Path(path).read_text().splitlines():
        m = pattern.search(line)
        if m and int(m.group(1)) == single and int(m.group(2)) == threads:
            rows.append((int(m.group(3)) / 1e6, int(m.group(4)) / 1e6))
    if len(rows) != 110:
        raise SystemExit(f'expected 110 phase rows for {path}, got {len(rows)}')
    rows = rows[10:]
    totals = [a + b for a, b in rows]
    return {
        'input_median_ms': statistics.median(a for a, _ in rows),
        'gemm_output_median_ms': statistics.median(b for _, b in rows),
        'total_median_ms': statistics.median(totals),
        'total_p95_ms': p95(totals),
    }


def trace(path, expected_threads):
    text = pathlib.Path(path).read_text()
    events = re.findall(r'HC_CV54_ALLOC event=(\w+) bytes=(\d+)', text)
    expected_events = [('bt_live', '1507328'), ('b_micro_create', '1507328'), ('b_micro_release', '1507328'), ('top_tile_create', '753664')]
    m = re.search(r'HC_CV54_TASK_MAP input=([0-9,]+) output=([0-9,]+)', text)
    if not m:
        return {'pass': False, 'reason': 'mapping missing', 'events': events}
    ins = [int(x) for x in m.group(1).split(',')]
    outs = [int(x) for x in m.group(2).split(',')]
    result = {
        'events': events,
        'events_exact': events == expected_events,
        'input_owner': ins,
        'output_owner': outs,
        'same_iteration_owner': ins == outs,
        'unique_threads': sorted(set(ins)),
        'expected_threads_used': sorted(set(ins)) == list(range(expected_threads)),
    }
    result['pass'] = all((result['events_exact'], result['same_iteration_owner'], result['expected_threads_used']))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    blocks = []
    for directory in sorted((out / 'raw').glob('block*')):
        rows = {p.stem.split('_')[-1]: json.loads(p.read_text()) for p in directory.glob('seq*_*.json')}
        if set(rows) == set(ROUTES) and all(float(x['mean_ms']) / float(x['p50_ms']) <= 1.10 for x in rows.values()):
            blocks.append(rows)
    if len(blocks) != 5:
        raise SystemExit(f'expected five valid blocks, got {len(blocks)}')

    summaries = {}
    for route in ROUTES:
        means = [float(b[route]['mean_ms']) for b in blocks]
        summaries[route] = {
            'mean_of_block_means_ms': statistics.mean(means),
            'median_of_block_means_ms': statistics.median(means),
            'cv_percent': statistics.pstdev(means) / statistics.mean(means) * 100,
        }
    comparisons = {}
    for route in ('c3', 't8', 't6', 't4'):
        comparisons[f'parent_vs_{route}'] = delta(blocks, 'parent', route)
    for route in ('t6', 't4'):
        comparisons[f't8_vs_{route}'] = delta(blocks, 't8', route)

    phases = {
        'c3': phase(out / 'phase/c3.stderr.log', 8, 0),
        't8': phase(out / 'phase/t8.stderr.log', 8, 1),
        't6': phase(out / 'phase/t6.stderr.log', 6, 1),
        't4': phase(out / 'phase/t4.stderr.log', 4, 1),
    }
    traces = {route: trace(out / f'trace/{route}.stderr.log', int(route[1:])) for route in ('t8', 't6', 't4')}
    common = {
        'correctness_pass': (out / 'correctness/PASS.txt').exists(),
        'source_audit_all_true': all(json.loads((out / 'source_audit.json').read_text()).values()),
        'all_trace_audits_pass': all(x['pass'] for x in traces.values()),
        'all_route_cv_le_1p5': all(x['cv_percent'] <= 1.5 for x in summaries.values()),
    }
    eligibility = {}
    for route in ('t6', 't4'):
        parent = comparisons[f'parent_vs_{route}']
        vs_t8 = comparisons[f't8_vs_{route}']
        eligibility[route] = {
            'parent_median_gain_ge_0p30': parent['mean_saving_median_ms'] >= 0.30,
            'parent_trimmed_gain_ge_0p30': parent['mean_saving_20pct_trimmed_ms'] >= 0.30,
            'parent_mean_wins_ge_4': parent['mean_wins'] >= 4,
            'p95_signal_vs_t8_positive': vs_t8['p95_saving_median_ms'] > 0.0,
            'p95_wins_vs_t8_ge_3': vs_t8['p95_wins'] >= 3,
        }
    eligible = [r for r in ('t6', 't4') if all(eligibility[r].values())]
    selected = max(eligible, key=lambda r: (comparisons[f't8_vs_{r}']['p95_saving_median_ms'], comparisons[f'parent_vs_{r}']['mean_saving_median_ms'])) if eligible and all(common.values()) else None
    decision = f'SELECT_HC55A_{selected.upper()}_FOR_SLOVENSKA600' if selected else 'DROP_HC55A_DEDICATED_THREADS'
    report = {
        'experiment_id': 'HC-CV55A-CONV4-DEDICATED-THREADS-DEV-R1',
        'status': 'PASS',
        'decision': decision,
        'selected_route': selected,
        'valid_blocks': len(blocks),
        'route_summary': summaries,
        'comparisons': comparisons,
        'phase': phases,
        'trace': traces,
        'common_gates': common,
        'candidate_eligibility': eligibility,
        'claim_policy': 'thread-count screen only; selected route requires Slovenska600 before HC55B or formal work',
    }
    (out / 'HC-CV55A-DEV-SUMMARY-R1.json').write_text(json.dumps(report, indent=2) + '\n')
    (out / 'decision.txt').write_text(decision + '\n')
    print(decision)


if __name__ == '__main__':
    main()
