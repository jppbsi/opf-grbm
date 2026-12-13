"""Audit paired runs, aggregate test RMSE and plot the training-size study."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = ('rigl', 'opf_rigl', 'opf_shuffled_rigl')
LABELS = ('Random–RigL', 'OPF–RigL', 'OPF-Shuffled–RigL')
SIZES = (2000, 5000, 10000)
SEEDS = range(43, 48)
DATASETS = (
    ('fashion_mnist', 'scale', 'Fashion-MNIST'),
    ('mnist', 'mnist', 'MNIST'),
    ('emnist_balanced', 'emnist', 'EMNIST Balanced'),
)


def read_csv(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def save_csv(path, rows):
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(work):
    raw = []
    for dataset, folder, _ in DATASETS:
        for size in SIZES:
            for seed in SEEDS:
                if dataset == 'fashion_mnist' and size == 2000:
                    directory = work / 'repeated' / str(seed)
                else:
                    directory = work / folder / f'{size}-{seed}'
                rows = read_csv(directory / 'summary.csv')
                assert tuple(row['method'] for row in rows) == METHODS
                for row in rows:
                    assert int(row['seed']) == seed and int(row['q']) == 392
                    assert int(row.get('n_train', size)) == size
                    assert math.isfinite(float(row['test_rmse']))
                    history = read_csv(directory / f"{row['method']}_history.csv")
                    assert [int(r['epoch']) for r in history] == list(range(1, 101))
                    assert all(math.isfinite(float(r['validation_rmse'])) for r in history)
                    assert [int(r['rewired_edges']) for r in history] == [
                        512 if epoch % 5 == 0 and epoch <= 90 else 0
                        for epoch in range(1, 101)
                    ]
                    raw.append({'dataset': dataset, 'n_train': size, 'seed': seed,
                                'method': row['method'], 'groups': row['opf_groups'],
                                'mask_seconds': row.get('mask_seconds', ''),
                                'test_rmse': float(row['test_rmse'])})
    return raw


def summarize(raw):
    stats = []
    paired = []
    for dataset, size in dict.fromkeys((r['dataset'], r['n_train']) for r in raw):
        block = [r for r in raw if (r['dataset'], r['n_train']) == (dataset, size)]
        scores = {m: {r['seed']: r['test_rmse'] for r in block if r['method'] == m}
                  for m in METHODS}
        for m, label in zip(METHODS, LABELS):
            values = list(scores[m].values())
            times = [float(r['mask_seconds']) for r in block if r['method'] == m and r['mask_seconds']]
            stats.append({'dataset': dataset, 'n_train': size, 'method': m, 'label': label,
                          'rmse_mean': mean(values), 'rmse_sd': stdev(values),
                          'mask_seconds_mean': mean(times) if times else ''})
        for control in (METHODS[0], METHODS[2]):
            deltas = [scores['opf_rigl'][seed] - scores[control][seed] for seed in SEEDS]
            for seed, delta in zip(SEEDS, deltas):
                paired.append({'dataset': dataset, 'n_train': size, 'seed': seed,
                               'control': control, 'opf_minus_control': delta})
            print(dataset, size, control, f'delta={mean(deltas):+.6f}',
                  f'sd={stdev(deltas):.6f}', f'wins={sum(d < 0 for d in deltas)}/5')
    return stats, paired


def plot(stats, paired, path):
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    colors = ('#46536b', '#006f66', '#a24d0d')
    markers = ('s', 'o', '^')
    fig, grid = plt.subplots(3, 2, figsize=(5.4, 5.2), sharex=True,
                             sharey='col', layout='constrained')
    for index, (dataset, _, name) in enumerate(DATASETS):
        left, right = grid[index]
        for method, label, color, marker in zip(METHODS, LABELS, colors, markers):
            rows = [r for r in stats if r['dataset'] == dataset and r['method'] == method]
            left.errorbar(SIZES, [r['rmse_mean'] for r in rows],
                          yerr=[r['rmse_sd'] for r in rows], marker=marker,
                          color=color, capsize=3, label=label)
        left.set_title(name)
        for control, color, marker, offset, label in (
            (METHODS[0], colors[0], 'o', -185, 'vs. random'),
            (METHODS[2], colors[2], '^', 185, 'vs. shuffled'),
        ):
            for size in SIZES:
                values = [r['opf_minus_control'] for r in paired if r['dataset'] == dataset
                          and r['n_train'] == size and r['control'] == control]
                right.scatter([size + offset + j * 38 for j in range(-2, 3)], values,
                              color=color, marker=marker, alpha=.68, s=12,
                              label=label if size == SIZES[0] else None)
                right.scatter(size + offset, mean(values), marker='_', color=color,
                              s=105, linewidths=1.6, zorder=3)
        right.set_title(name)
        right.axhline(0, color='#46536b', linewidth=.8, linestyle=':')
        left.set_ylabel('Test RMSE')
        right.set_ylabel('Paired difference')
        for axes in (left, right):
            axes.set_xticks(SIZES, ('2,000', '5,000', '10,000'))
            axes.spines[['top', 'right']].set_visible(False)
            axes.grid(axis='y', alpha=.2)
            axes.tick_params(labelbottom=True)
    grid[0, 0].legend(frameon=False, loc='upper right', fontsize=6.5)
    grid[0, 1].legend(frameon=False, loc='upper right', fontsize=6.5)
    for axes in grid[-1]:
        axes.set_xlabel('Training images')
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = audit(args.work)
    stats, paired = summarize(raw)
    save_csv(args.output / 'all_test_runs.csv', raw)
    save_csv(args.output / 'summary.csv', stats)
    save_csv(args.output / 'paired_differences.csv', paired)
    plot(stats, paired, args.output / 'training_size.pdf')


if __name__ == '__main__':
    main()
