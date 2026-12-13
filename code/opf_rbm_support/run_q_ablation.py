"""Run the paired initial-connectivity ablation using existing OPF selections."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from rigl_rbm_q_pilot import cumulative_rewire_count, fit_rigl
from run_v03 import random_mask
from run_v17 import masks_for_seed
from run_v139 import (
    DATASETS, data_array, filehash, indexhash, load_split_and_choice, maskhash,
    test_metrics, validate_mask,
)
from run_v140 import degree_preserving_shuffle

SIZES = {'mnist': (60000, 10000), **DATASETS}
Q_VALUES = (25, 49, 98, 196, 392)
SEEDS = tuple(range(42, 52))
MODELS = ('rigl', 'opf_rigl', 'opf_shuffled_rigl')
METRICS = ('mse', 'bce', 'pll')
HIDDEN, EPOCHS, EVERY, FREEZE_LAST = 128, 100, 5, 10
FRACTION = .01


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, newline='', delete=False) as stream:
        temp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_csv(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if rows:
        atomic_write(path, write)


def opf_mask(args, dataset, x, seed, q):
    if dataset == 'mnist':
        masks, (training, validation), sources = masks_for_seed(
            x, seed, args.topology_root, args.selection_root, HIDDEN, q,
        )
        source = next(item for item in sources if item['model'] == 'opf_uniform')
        mask = masks['opf_uniform']
    else:
        source_args = argparse.Namespace(
            dataset=dataset, existing_root=args.existing_root,
            output_root=args.v139_root, opf_count=2000, val_count=2000,
            shrinkage=10.0, hidden=HIDDEN, q=q,
        )
        mask, training, validation, source = load_split_and_choice(source_args, x, seed)
    if len(training) != 2000 or len(validation) != 2000 or np.intersect1d(training, validation).size:
        raise ValueError(f'Unexpected training/validation split: {dataset}, seed {seed}')
    return mask, training, validation, source


def verify_history(history, q):
    if [row['epoch'] for row in history] != list(range(1, EPOCHS + 1)):
        raise ValueError('Training history is incomplete')
    for row in history:
        epoch = row['epoch']
        scheduled = epoch % EVERY == 0 and epoch <= EPOCHS - FREEZE_LAST
        expected = HIDDEN * cumulative_rewire_count(q, FRACTION, epoch // EVERY) if scheduled else 0
        if row['rewired_edges'] != expected or row['edges'] != HIDDEN * q:
            raise ValueError(f'Rewiring quota or total degree mismatch at epoch {epoch}')


def run_model(path, config, train_data, val_data, test, bits, mask):
    q = config['q']
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['configuration'] != config:
            raise ValueError(f'Configuration changed for {path}. Use a new --output.')
        verify_history(saved['history'], q)
        print(f'Reuse {path}', flush=True)
        return saved['result']

    model, history = fit_rigl(
        train_data, val_data, mask.copy(), config['seed'], epochs=EPOCHS,
        fraction=FRACTION, every=EVERY, freeze_last=FREEZE_LAST, cumulative_quota=True,
    )
    verify_history(history, q)
    metrics = test_metrics(test, {'state_dict': model.state_dict()}, bits, 256)
    if not all(np.isfinite(metrics[metric]) for metric in METRICS):
        raise ValueError(f'Non-finite test metric: {path}')
    result = {
        **{key: config[key] for key in ('dataset', 'seed', 'q', 'model', 'k', 'lambda')},
        'rewired_edges_total': sum(row['rewired_edges'] for row in history), **metrics,
    }
    bundle = {'configuration': config, 'result': result, 'history': history}
    atomic_write(path, lambda stream: json.dump(bundle, stream, allow_nan=False))
    print(result, flush=True)
    return result


def summarize(output, rows):
    groups = {}
    for row in rows:
        key = (row['dataset'], row['q'])
        groups.setdefault(key, {}).setdefault(row['model'], {})[row['seed']] = row
    summary, paired, paired_summary = [], [], []
    for (dataset, q), models in sorted(groups.items()):
        group = {'dataset': dataset, 'q': q}
        for model in MODELS:
            cases = models[model]
            row = {**group, 'model': model, 'n_seeds': len(cases)}
            for metric in METRICS:
                values = [case[metric] for case in cases.values()]
                row[f'{metric}_mean'] = float(np.mean(values))
                row[f'{metric}_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else ''
            summary.append(row)
        for control in ('rigl', 'opf_shuffled_rigl'):
            opf, baseline = models['opf_rigl'], models[control]
            seeds = sorted(opf.keys() & baseline.keys())
            for metric in METRICS:
                # A positive difference favors OPF-RigL for every metric.
                sign = 1 if metric == 'pll' else -1
                delta = np.array([sign * (opf[s][metric] - baseline[s][metric]) for s in seeds])
                info = {**group, 'control': control, 'metric': metric}
                paired.extend({**info, 'seed': s, 'opf_advantage': float(d)}
                              for s, d in zip(seeds, delta))
                low, high = '', ''
                if len(seeds) > 1:
                    rng = np.random.default_rng(42)
                    sample = rng.choice(delta, size=(10000, len(seeds)), replace=True)
                    low, high = map(float, np.quantile(sample.mean(axis=1), [.025, .975]))
                paired_summary.append({
                    **info, 'n_pairs': len(seeds), 'mean_opf_advantage': float(delta.mean()),
                    'ci95_low': low, 'ci95_high': high, 'opf_wins': int((delta > 0).sum()),
                })
    write_csv(output / 'comparison.csv', rows)
    write_csv(output / 'summary.csv', summary)
    write_csv(output / 'paired_seed_differences.csv', paired)
    write_csv(output / 'paired_summary.csv', paired_summary)


def run(args):
    rows = []
    torch.set_num_threads(args.threads)
    for dataset in args.datasets:
        data = args.data_root / f'{dataset}_with_test.npz'
        digest = filehash(data)
        x, test = data_array(data, 'x_train'), data_array(data, 'x_test')
        if (len(x), len(test)) != SIZES[dataset]:
            raise ValueError(f'Unexpected {dataset} train/test sizes: {len(x)}, {len(test)}')
        bits = np.random.RandomState(42).randint(0, 784, size=(len(test), 8)).astype(np.int64)
        for seed in args.seeds:
            expected_source = None
            for q in args.q_values:
                initial, training, validation, source = opf_mask(args, dataset, x, seed, q)
                source_key = (indexhash(training), indexhash(validation), int(source['k']), float(source['lambda']))
                if expected_source is not None and source_key != expected_source:
                    raise ValueError(f'OPF settings or split changed across q: {dataset}, seed {seed}')
                expected_source = source_key
                train_data, val_data = (torch.from_numpy(x[idx]) for idx in (training, validation))
                random = random_mask(784, HIDDEN, q, np.random.default_rng(seed + 1))
                shuffled, _ = degree_preserving_shuffle(initial, seed)
                for name, mask in zip(MODELS, (random, initial, shuffled)):
                    validate_mask(mask, HIDDEN, q)
                    config = {
                        'dataset': dataset, 'seed': seed, 'q': q, 'model': name,
                        'data_sha256': digest, 'train_hash': source_key[0], 'validation_hash': source_key[1],
                        'k': source_key[2], 'lambda': source_key[3], 'mask_hash': maskhash(mask),
                        'protocol': 'cumulative-rigl-v1', 'threads': args.threads,
                        'torch_version': str(torch.__version__), 'numpy_version': np.__version__,
                    }
                    path = args.output / 'runs' / dataset / f'seed_{seed}' / f'q_{q}' / f'{name}.json'
                    rows.append(run_model(path, config, train_data, val_data, test, bits, mask))
    summaries = args.output / 'reports'
    if set(args.datasets) != set(SIZES) or set(args.seeds) != set(SEEDS) or set(args.q_values) != set(Q_VALUES):
        tag = '__'.join(('_'.join(sorted(args.datasets)),
                         'seeds_' + '_'.join(map(str, sorted(args.seeds))),
                         'q_' + '_'.join(map(str, sorted(args.q_values)))))
        summaries = summaries / tag
    summarize(summaries, rows)
    print(f'{len(rows)} completed runs; reports in {summaries}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=tuple(SIZES), default=list(SIZES))
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument('--q-values', nargs='+', type=int, choices=Q_VALUES, default=list(Q_VALUES))
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--topology-root', type=Path, default=Path('results/v042'))
    parser.add_argument('--selection-root', type=Path, default=Path('results/v09'))
    parser.add_argument('--existing-root', type=Path, default=Path('results/v11'))
    parser.add_argument('--v139-root', type=Path, default=Path('results/v139'))
    parser.add_argument('--output', type=Path, default=Path('results/q_ablation'))
    args = parser.parse_args()
    if args.threads < 1 or any(len(values) != len(set(values)) for values in
                              (args.datasets, args.seeds, args.q_values)):
        parser.error('Use unique datasets, seeds and q values, and at least one thread')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another process is using this --output directory')
        run(args)


if __name__ == '__main__':
    main()
