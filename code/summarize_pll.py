"""Audit replay against the original RMSEs and summarize continuous test PLL."""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from summarize_scale import DATASETS, METHODS, SEEDS, SIZES, read_csv, save_csv


def summarize(work, output):
    original_rows = read_csv(work / 'analysis_scale' / 'all_test_runs.csv')
    original = {
        (r['dataset'], int(r['n_train']), int(r['seed']), r['method']): r
        for r in original_rows
    }
    output.mkdir(parents=True, exist_ok=True)
    records, summary, comparisons = [], [], []
    for dataset, _, _ in DATASETS:
        for size in SIZES:
            scores = {method: [] for method in METHODS}
            for seed in SEEDS:
                directory = work / 'pll' / f'{dataset}-{size}-{seed}'
                rows = read_csv(directory / 'summary.csv')
                assert tuple(row['method'] for row in rows) == METHODS
                for row in rows:
                    method = row['method']
                    reference = original[dataset, size, seed, method]
                    assert int(row['seed']) == seed and int(row['n_train']) == size
                    assert int(row['q']) == 392 and int(row['k']) == 25
                    assert row['opf_groups'] == reference['groups']
                    rmse = float(row['test_rmse'])
                    pll = float(row['test_pll_nats_per_pixel'])
                    assert math.isfinite(pll)
                    difference = rmse - float(reference['test_rmse'])
                    scores[method].append(pll)
                    records.append({
                        'dataset': dataset, 'n_train': size, 'seed': seed, 'method': method,
                        'test_pll_nats_per_pixel': pll, 'test_rmse_replay': rmse,
                        'test_rmse_original': reference['test_rmse'],
                        'test_rmse_difference': difference,
                    })
            for method, values in scores.items():
                summary.append({
                    'dataset': dataset, 'n_train': size, 'method': method,
                    'pll_mean': mean(values), 'pll_sd': stdev(values),
                })
            for control in ('rigl', 'opf_shuffled_rigl'):
                deltas = [opf - ref for opf, ref in zip(scores['opf_rigl'], scores[control])]
                comparisons.append({
                    'dataset': dataset, 'n_train': size, 'control': control,
                    'mean_opf_minus_control': mean(deltas), 'sd_opf_minus_control': stdev(deltas),
                    'opf_wins': sum(x > 0 for x in deltas), 'n_pairs': len(deltas),
                })
    assert len(records) == len(original) == 135
    save_csv(output / 'pll_by_seed.csv', records)
    save_csv(output / 'pll_summary.csv', summary)
    save_csv(output / 'pll_paired_summary.csv', comparisons)
    largest_change = max(abs(row['test_rmse_difference']) for row in records)
    print(f'Maximum absolute test RMSE replay difference: {largest_change:.9g}')
    if largest_change > 5e-7:
        raise RuntimeError('Replay RMSE differs materially from the original; inspect pll_by_seed.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summarize(args.work, args.output)
