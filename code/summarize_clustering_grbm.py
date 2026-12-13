"""Aggregate the five paired clustering runs and existing matched references."""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from summarize_scale import DATASETS, SEEDS, read_csv, save_csv

SHARED = ('opf_knn_rigl', 'kmeans_rigl', 'spectral_rigl', 'dbscan_rigl')
REFERENCES = {'rigl': 'rigl', 'opf_rigl': 'opf_forest_rigl'}
METRICS = ('test_rmse', 'test_pll_nats_per_pixel')


def analyze(work, output):
    original = {
        (r['dataset'], int(r['seed']), r['method']): r
        for r in read_csv(work / 'analysis_pll' / 'pll_by_seed.csv')
        if r['n_train'] == '2000'
    }
    raw, summary, comparisons = [], [], []
    for dataset, _, _ in DATASETS:
        groups_by_seed = {}
        scores = {m: [] for m in (*SHARED, *REFERENCES.values())}
        for seed in SEEDS:
            directory = work / 'clustering' / f'{dataset}-{seed}'
            new = read_csv(directory / 'summary.csv')
            assert tuple(r['method'] for r in new) == SHARED
            groups_by_seed[seed] = int(new[0]['groups'])
            assert all(int(r['groups']) == groups_by_seed[seed] for r in new[:3])
            search = [r for r in read_csv(directory / 'dbscan_search.csv') if r['validation_rmse']]
            selected = min(search, key=lambda r: (float(r['validation_rmse']),
                          float(r['noise_fraction']), int(r['min_samples']), float(r['eps'])))
            assert all(selected[key] == new[-1][key] for key in ('groups', 'min_samples', 'eps', 'noise_fraction'))
            for row in new:
                assert row['dataset'] == dataset and int(row['seed']) == seed
                history = read_csv(directory / f"{row['method']}_history.csv")
                assert [int(r['epoch']) for r in history] == list(range(1, 101))
                assert [int(r['rewired_edges']) for r in history] == [
                    512 if n % 5 == 0 and n <= 90 else 0 for n in range(1, 101)
                ]
            for before, after in REFERENCES.items():
                reference = original[dataset, seed, before]
                new.append({
                    'dataset': dataset, 'seed': seed, 'method': after,
                    'groups': groups_by_seed[seed] if before == 'opf_rigl' else '',
                    'noise_fraction': '', 'min_samples': '', 'eps': '',
                    'test_rmse': reference['test_rmse_original'],
                    'test_pll_nats_per_pixel': reference['test_pll_nats_per_pixel'],
                })
            for row in new:
                for metric in METRICS:
                    row[metric] = float(row[metric])
                    assert math.isfinite(row[metric])
                scores[row['method']].append(row)
                raw.append(row)
        for method, rows in scores.items():
            summary.append({'dataset': dataset, 'method': method,
                            **{f'{metric}_{stat}': reducer([r[metric] for r in rows])
                               for metric in METRICS
                               for stat, reducer in [('mean', mean), ('sd', stdev)]}})
        for control in (*SHARED[1:], *REFERENCES.values()):
            for metric in METRICS:
                deltas = [a[metric] - b[metric]
                          for a, b in zip(scores[SHARED[0]], scores[control])]
                wins = sum(d > 0 if metric == METRICS[1] else d < 0 for d in deltas)
                comparisons.append({'dataset': dataset, 'control': control, 'metric': metric,
                                    'opf_kNN_mean_difference': mean(deltas), 'opf_kNN_wins': wins,
                                    'n_pairs': len(deltas)})
    assert len(raw) == 90
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / 'by_seed.csv', raw)
    save_csv(output / 'summary.csv', summary)
    save_csv(output / 'paired.csv', comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    analyze(args.work, args.output)
