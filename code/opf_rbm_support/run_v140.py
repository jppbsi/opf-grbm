"""v1.40: degree-preserving OPF connectivity null control for 1%-RigL RBMs.

Run from OPF-RBM root, alongside run_v139.py / rigl_rbm.py.
The null destroys the particular feature-to-hidden arrangement learned by OPF
while preserving EVERY visible and hidden node degree exactly.
Training/validation indices, random seed, edge budget, rewiring rate and all
other model settings are matched to previously trained OPF-RigL checkpoints.

Modes: preflight, audit, train, evaluate. No official test is read before
evaluate; no existing historical output/checkpoint is overwritten.
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from rigl_rbm import fit_rigl
from run_v03 import reconstruction_metrics
from run_v139 import (
    data_array, filehash, indexhash, load_checkpoint, load_split_and_choice, maskhash,
    nested_indices as nested_v139, test_metrics, validate_mask, write_rows,
)


MODEL = 'opf_shuffled_rigl'
METRICS = ('mse', 'bce', 'pll')
BENCHMARKS = ('rigl', 'opf_rigl', MODEL)
DEFAULT_SIZES = (2000,)
SEEDS = tuple(range(42, 52))


def degree_preserving_shuffle(original, seed, swaps_per_edge=2.0):
    """Double-edge switches preserve every row and column sum exactly.

    Pick active (i,j), (k,l); replace with inactive (i,l), (k,j).
    Only distinct rows/columns and nonedges are accepted. Track successful
    switches and report attempts to quantify actual mixing.
    """
    binary = np.asarray(original, dtype=np.uint8)
    if binary.ndim != 2 or not np.isin(binary, [0, 1]).all():
        raise ValueError('Expected binary 2D mask')
    if not np.isfinite(swaps_per_edge) or swaps_per_edge <= 0:
        raise ValueError('swaps_per_edge must be finite and positive')
    out = binary.copy()
    edges = np.argwhere(out).astype(np.int32)
    edge_count = len(edges)
    target = max(1, int(round(edge_count * swaps_per_edge)))
    rng = np.random.default_rng(seed + 140000)
    attempts = 0
    accepted = 0
    max_attempts = target * 100
    while accepted < target and attempts < max_attempts:
        p, q = rng.integers(0, edge_count, size=2)
        attempts += 1
        i, j = edges[p]
        k, l = edges[q]
        if i == k or j == l or out[i, l] or out[k, j]:
            continue
        if not out[i, j] or not out[k, l]:
            raise AssertionError('Edge-tracking invariant broken')
        out[i, j] = 0
        out[k, l] = 0
        out[i, l] = 1
        out[k, j] = 1
        edges[p, 1] = l
        edges[q, 1] = j
        accepted += 1
    if accepted != target:
        raise RuntimeError('Could not complete degree-preserving swaps: %d/%d' %
                           (accepted, target))
    if not np.array_equal(out.sum(axis=0), binary.sum(axis=0)):
        raise AssertionError('Hidden degrees changed')
    if not np.array_equal(out.sum(axis=1), binary.sum(axis=1)):
        raise AssertionError('Visible degrees changed')
    retained = int(np.logical_and(out, binary).sum())
    retention = retained / edge_count
    if np.array_equal(out, binary):
        raise AssertionError('Null mask is unchanged')
    return out.astype(np.float32), {
        'switches': accepted, 'attempts': attempts,
        'edge_count': edge_count, 'retained_edges': retained,
        'retention': retention, 'initial_mask_hash': maskhash(binary),
        'shuffled_mask_hash': maskhash(out),
        'visible_degree_hash': hashlib.sha256(
            binary.sum(axis=1).astype(np.int64).tobytes()).hexdigest(),
    }


def paths(args):
    root = Path(args.output_root) / args.dataset
    return root, root / 'audit', root / 'train'


def original_checkpoint(args, seed, n):
    if args.dataset == 'mnist':
        root = Path(args.mnist_checkpoint_root)
    else:
        root = Path(args.v139_root) / args.dataset / 'train'
    return root / ('seed_%d' % seed) / ('n_%d' % n) / 'opf_rigl_checkpoint.pt'


def reference_csv(args):
    if args.reference_csv is not None:
        return Path(args.reference_csv)
    if args.dataset == 'mnist':
        return Path(args.mnist_evaluation) / 'comparison.csv'
    return Path(args.v139_root) / args.dataset / 'evaluation_01' / 'comparison.csv'


def source_context(args, seed, x):
    if args.dataset == 'mnist':
        from run_v17 import masks_for_seed
        from run_v131 import nested_indices as nested_v131
        masks, (original, validation), origin = masks_for_seed(
            x, seed, Path(args.topology_root), Path(args.selection_root),
            args.hidden, args.q)
        initial = masks['opf_uniform']
        subsets = nested_v131(len(x), original, validation, seed, [2000, 4000, 10000])
        description = {'source': 'v135_f001', 'topology': origin}
    else:
        # Historical v1.39 selections for seeds 47..51 live under v139_root;
        # v140_root is only for NEW null-mask outputs.
        source_args = argparse.Namespace(**vars(args))
        source_args.output_root = args.v139_root
        initial, original, validation, origin = load_split_and_choice(
            source_args, x, seed)
        subsets = nested_v139(len(x), original, validation, seed, [2000, 4000, 10000])
        description = origin
    validate_mask(initial, args.hidden, args.q)
    if len(original) != 2000 or len(validation) != 2000:
        raise ValueError('Controlled protocol expects 2000 OPF + 2000 validation')
    if np.intersect1d(original, validation).size:
        raise AssertionError('Training/validation overlap')
    for n in args.sizes:
        indices = subsets[n]
        path = original_checkpoint(args, seed, n)
        if not path.is_file():
            raise FileNotFoundError('Missing original 1% OPF-RigL checkpoint: %s' % path)
        checkpoint = load_checkpoint(path)
        if (checkpoint.get('model') != 'opf_rigl' or
            checkpoint.get('seed') != seed or
            checkpoint.get('train_examples') != n or
            checkpoint.get('fraction') != 0.01 or
            checkpoint.get('train_hash') != indexhash(indices) or
            checkpoint.get('validation_hash') != indexhash(validation)):
            raise ValueError('Checkpoint/split mismatch: %s' % path)
        mask_state = checkpoint['state_dict']['mask']
        if tuple(mask_state.shape) != (784, args.hidden) or int(mask_state.sum()) != args.hidden * args.q:
            raise ValueError('Original checkpoint has unexpected mask shape/budget')
        saved_initial = checkpoint.get('initial_mask_hash')
        if saved_initial and saved_initial != maskhash(initial):
            raise ValueError('Reconstructed OPF mask mismatch: %s' % path)
    return initial, original, validation, subsets, description


def audit(args, x):
    root, audit_dir, _ = paths(args)
    if audit_dir.exists():
        raise FileExistsError('Audit output already exists: %s; choose new --output-root' %
                              audit_dir)
    rows = []
    masks_to_write = []
    for seed in args.seeds:
        initial, original, validation, subsets, provenance = source_context(args, seed, x)
        null, stats = degree_preserving_shuffle(initial, seed, args.swaps_per_edge)
        validate_mask(null, args.hidden, args.q)
        seed_dir = root / 'masks' / ('seed_%d' % seed)
        if seed_dir.exists():
            raise FileExistsError('Mask directory exists: %s' % seed_dir)
        masks_to_write.append((seed_dir, null, stats))
        for n in args.sizes:
            indices = subsets[n]
            rows.append({'dataset': args.dataset, 'seed': seed, 'n_train': n,
                         'training_hash': indexhash(indices),
                         'validation_hash': indexhash(validation),
                         'reference_checkpoint': str(original_checkpoint(args, seed, n)),
                         'opf_initial_mask_hash': maskhash(initial),
                         'null_initial_mask_hash': maskhash(null),
                         'retained_initial_edges': stats['retained_edges'],
                         'retention': stats['retention'],
                         'successful_switches': stats['switches'],
                         'attempts': stats['attempts'],
                         'selection_provenance': provenance.get('source', 'mnist_v135')})
        print('AUDIT PASS', args.dataset, seed,
              'degree-preserving switches=%d' % stats['switches'],
              'OPF retention=%.2f%%' % (100 * stats['retention']), flush=True)
    for seed_dir, null, stats in masks_to_write:
        seed_dir.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(seed_dir / 'degree_preserving_null.npz',
                            mask=null, **stats)
    audit_dir.mkdir(parents=True)
    write_rows(audit_dir / 'structural_null_audit.csv', rows)
    (audit_dir / 'configuration.json').write_text(json.dumps(vars(args), indent=2))
    print('Output:', audit_dir, flush=True)


def train(args, x):
    root, audit_dir, train_dir = paths(args)
    if not (audit_dir / 'structural_null_audit.csv').is_file():
        raise FileNotFoundError('Run --mode audit first')
    config_path = train_dir / 'configuration.json'
    config = vars(args).copy()
    if config_path.is_file():
        previous = json.loads(config_path.read_text())
        for key in ('dataset', 'data', 'fraction', 'epochs', 'batch_size', 'hidden',
                    'q', 'lr', 'swaps_per_edge', 'every', 'freeze_last'):
            if previous.get(key) != config[key]:
                raise RuntimeError('Existing training configuration differs; use new --output-root')
    else:
        train_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2))
    rows = []
    for seed in args.seeds:
        initial, original, validation, subsets, _ = source_context(args, seed, x)
        mask_file = root / 'masks' / ('seed_%d' % seed) / 'degree_preserving_null.npz'
        if not mask_file.is_file():
            raise FileNotFoundError('Missing structural control mask: %s' % mask_file)
        with np.load(mask_file) as z:
            null = z['mask'].copy()
            original_hash = str(z['initial_mask_hash'])
        if original_hash != maskhash(initial):
            raise ValueError('OPF mask changed between audit and training')
        validate_mask(null, args.hidden, args.q)
        if not np.array_equal(null.sum(axis=1), initial.sum(axis=1)):
            raise ValueError('Visible degree constraint lost')
        for n in args.sizes:
            checkpoint = train_dir / ('seed_%d' % seed) / ('n_%d' % n) / (MODEL + '_checkpoint.pt')
            if checkpoint.is_file():
                ck = load_checkpoint(checkpoint)
                if (ck.get('train_hash') == indexhash(subsets[n]) and
                    ck.get('initial_mask_hash') == maskhash(null) and
                    ck.get('model') == MODEL and ck.get('fraction') == args.fraction):
                    print('REUSE', checkpoint, flush=True)
                    continue
                raise ValueError('Incompatible existing checkpoint: %s' % checkpoint)
            t0 = time.perf_counter()
            model, history = fit_rigl(
                torch.from_numpy(x[subsets[n]]), torch.from_numpy(x[validation]),
                null.copy(), seed, epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, fraction=args.fraction, every=args.every,
                freeze_last=args.freeze_last)
            elapsed = time.perf_counter() - t0
            validate_mask(model.mask.detach().cpu().numpy(), args.hidden, args.q)
            validation_metrics = reconstruction_metrics(
                model, torch.from_numpy(x[validation]))
            ck = {
                'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'model': MODEL, 'dataset': args.dataset, 'seed': seed,
                'train_examples': n, 'train_hash': indexhash(subsets[n]),
                'validation_hash': indexhash(validation), 'epochs': args.epochs,
                'batch_size': args.batch_size, 'lr': args.lr, 'fraction': args.fraction,
                'every': args.every, 'freeze_last': args.freeze_last,
                'hidden': args.hidden, 'q': args.q, 'initial_mask_hash': maskhash(null),
                'initial_mask_source': 'degree_preserving_OPF_shuffle',
                'rewiring': 'rigl', 'data_path': str(args.data),
                'test_evaluated': False,
            }
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ck, checkpoint)
            write_rows(checkpoint.with_name(MODEL + '_history.csv'), history)
            record = {'dataset': args.dataset, 'seed': seed, 'n_train': n,
                      'validation_mse': validation_metrics['mse'],
                      'validation_bce': validation_metrics['bce'],
                      'training_seconds': elapsed}
            rows.append(record)
            print('DONE', record, flush=True)
    if rows:
        write_rows(train_dir / ('session_%d.csv' % int(time.time())), rows)
    print('Output:', train_dir, flush=True)


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def summarise(rows, seeds, sizes):
    means, contrasts = [], []
    seedset = set(seeds)
    for n in sizes:
        grouped = {}
        for model in BENCHMARKS:
            data = {int(r['seed']): r for r in rows
                    if int(r['n_train']) == n and r['model'] == model}
            if set(data) != seedset:
                raise ValueError('Incomplete %s seed grid for %d' % (model, n))
            grouped[model] = data
            record = {'n_train': n, 'model': model, 'n_seeds': len(data)}
            for metric in METRICS:
                v = np.array([float(data[s][metric]) for s in seeds])
                record[metric + '_mean'] = float(v.mean())
                record[metric + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            means.append(record)
        for candidate, benchmark in ((MODEL, 'opf_rigl'), (MODEL, 'rigl')):
            for metric in METRICS:
                delta = np.array([
                    float(grouped[candidate][s][metric]) -
                    float(grouped[benchmark][s][metric]) for s in seeds])
                rng = np.random.default_rng(
                    140000 + n + METRICS.index(metric) + (0 if benchmark == 'rigl' else 1000))
                boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
                lo, hi = np.percentile(boot, (2.5, 97.5))
                wins = int((delta > 0).sum()) if metric == 'pll' else int((delta < 0).sum())
                contrasts.append({
                    'n_train': n, 'candidate': candidate, 'reference': benchmark,
                    'metric': metric, 'delta_mean': float(delta.mean()),
                    'delta_sd': float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                    'ci95_low': float(lo), 'ci95_high': float(hi),
                    'candidate_wins': wins, 'n_seeds': len(delta),
                })
    return means, contrasts


def evaluate(args):
    root, _, train_dir = paths(args)
    out = root / args.evaluation_tag
    if out.exists():
        raise FileExistsError('Output exists: %s; choose --evaluation-tag' % out)
    source = reference_csv(args)
    if not source.is_file():
        raise FileNotFoundError('Missing original controlled evaluation: %s' % source)
    reference_protocol = {}
    if (source.parent / 'configuration.json').is_file():
        reference_protocol = json.loads((source.parent / 'configuration.json').read_text())
        if ('pll_bits' in reference_protocol and
            int(reference_protocol['pll_bits']) != args.pll_bits):
            raise ValueError('Reference used a different number of PLL bits')
        ref_seed = reference_protocol.get('pll_seed', reference_protocol.get('seed'))
        if ref_seed is not None and int(ref_seed) != args.pll_seed:
            raise ValueError('Reference used a different PLL sampling seed')
        if reference_protocol.get('split', 'test') != 'test':
            raise ValueError('Reference did not evaluate the official test split')
        ref_hash = reference_protocol.get('data_file_sha256')
        if ref_hash is not None and ref_hash != filehash(args.data):
            raise ValueError('Reference used a different dataset file')
        if args.dataset == 'mnist':
            if int(reference_protocol.get('max_samples', 10000)) not in (0, 10000):
                raise ValueError('MNIST reference used unexpected test truncation')
        elif int(reference_protocol.get('max_test', 0)) != 0:
            raise ValueError('Reference did not evaluate the complete test set')
    original_rows = read_csv(source)
    baseline = {}
    expected = {(n, seed, name) for n in args.sizes
                for seed in args.seeds for name in ('rigl', 'opf_rigl')}
    for r in original_rows:
        key = (int(r['n_train']), int(r['seed']), r['model'])
        if key in expected:
            if key in baseline:
                raise ValueError('Duplicate source comparison row: %s' % str(key))
            baseline[key] = r
    if set(baseline) != expected:
        raise ValueError('Reference comparison is missing %d requested rows' %
                         len(expected - set(baseline)))
    test = data_array(args.data, 'x_test')
    test_count = len(test)
    if len({int(r['n_test']) for r in baseline.values()}) != 1 or (
            int(next(iter(baseline.values()))['n_test']) != test_count):
        raise ValueError('Reference uses a different number of test samples')
    rand = np.random.RandomState(args.pll_seed)
    bits = rand.randint(0, 784, size=(len(test), args.pll_bits)).astype(np.int64)
    checkpoints = []
    for n in args.sizes:
        for seed in args.seeds:
            file = train_dir / ('seed_%d' % seed) / ('n_%d' % n) / (MODEL + '_checkpoint.pt')
            if not file.is_file():
                raise FileNotFoundError('Missing control checkpoint: %s' % file)
            checkpoints.append((n, seed, file))
    out.mkdir(parents=True)
    (out / 'configuration.json').write_text(json.dumps(
        {**vars(args), 'reference_comparison': str(source), 'n_test': test_count,
         'metric_note': 'PLL is approximate bit-flip pseudo-log-likelihood, not log Z.'},
        indent=2))
    rows = []
    for n in args.sizes:
        for seed in args.seeds:
            for model in ('rigl', 'opf_rigl'):
                orig = baseline[(n, seed, model)]
                rows.append({'dataset': args.dataset, 'n_train': n, 'seed': seed,
                             'model': model, 'n_test': test_count,
                             **{m: float(orig[m]) for m in METRICS},
                             'checkpoint': orig['checkpoint']})
    for i, (n, seed, path) in enumerate(checkpoints, 1):
        ck = load_checkpoint(path)
        if (ck.get('model') != MODEL or ck.get('seed') != seed or
            ck.get('train_examples') != n or ck.get('fraction') != args.fraction or
            ck.get('dataset') != args.dataset):
            raise ValueError('Control checkpoint metadata mismatch: %s' % path)
        reference_ck = load_checkpoint(original_checkpoint(args, seed, n))
        for key in ('train_hash', 'validation_hash', 'seed', 'train_examples',
                    'epochs', 'batch_size', 'lr', 'fraction'):
            if ck.get(key) != reference_ck.get(key):
                raise ValueError('Control/reference protocol mismatch (%s): %s' %
                                 (key, path))
        scores = test_metrics(test, ck, bits, args.eval_batch_size)
        rows.append({'dataset': args.dataset, 'n_train': n, 'seed': seed,
                     'model': MODEL, 'n_test': test_count, **scores,
                     'checkpoint': str(path)})
        print('TEST %d/%d' % (i, len(checkpoints)),
              args.dataset, seed, n, scores, flush=True)
        write_rows(out / 'comparison.csv', rows)
    summary, paired = summarise(rows, args.seeds, args.sizes)
    write_rows(out / 'summary.csv', summary)
    write_rows(out / 'paired_structural_null.csv', paired)
    print('EVALUATION PASS:', out, flush=True)
    for row in paired:
        print(row, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('mnist', 'fashion_mnist', 'emnist_balanced'),
                   required=True)
    p.add_argument('--mode', choices=('preflight', 'audit', 'train', 'evaluate'),
                   default='preflight')
    p.add_argument('--data', default=None)
    p.add_argument('--output-root', default='results/v140')
    p.add_argument('--v139-root', default='results/v139')
    p.add_argument('--existing-root', default='results/v11')
    p.add_argument('--mnist-checkpoint-root', default='results/v135_f001/train')
    p.add_argument('--mnist-evaluation', default='results/v138/evaluation_01')
    p.add_argument('--reference-csv', default=None)
    p.add_argument('--topology-root', default='results/v042')
    p.add_argument('--selection-root', default='results/v09')
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--sizes', type=int, nargs='+', default=list(DEFAULT_SIZES))
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--q', type=int, default=392)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--fraction', type=float, default=0.01)
    p.add_argument('--every', type=int, default=5)
    p.add_argument('--freeze-last', type=int, default=10)
    p.add_argument('--swaps-per-edge', type=float, default=2.0)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--evaluation-tag', default='evaluation_01')
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--pll-bits', type=int, default=8)
    p.add_argument('--pll-seed', type=int, default=42)
    # run_v139.load_split_and_choice reconstructs the historical OPF mask with
    # these frozen parameters (its original defaults).
    p.add_argument('--opf-count', type=int, default=2000)
    p.add_argument('--val-count', type=int, default=2000)
    p.add_argument('--shrinkage', type=float, default=10.0)
    args = p.parse_args()
    if args.data is None:
        args.data = 'data/%s_with_test.npz' % args.dataset
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds) or
        not args.sizes or sorted(set(args.sizes)) != args.sizes or
        any(n not in (2000, 4000, 10000) for n in args.sizes) or
        args.hidden != 128 or args.q != 392 or args.fraction != 0.01 or
        args.epochs != 100 or args.batch_size != 128 or args.lr != 0.01 or
        args.every != 5 or args.freeze_last != 10 or args.opf_count != 2000 or
        args.val_count != 2000 or args.shrinkage != 10.0 or
        args.threads < 1 or args.pll_bits != 8 or args.pll_seed != 42 or
        not np.isfinite(args.swaps_per_edge) or args.swaps_per_edge <= 0 or
        args.eval_batch_size < 1):
        p.error('Invalid frozen controlled protocol')
    if not Path(args.data).is_file():
        p.error('Dataset missing: %s' % args.data)
    torch.set_num_threads(args.threads)
    if args.mode == 'evaluate':
        evaluate(args)
        return
    x = data_array(args.data, 'x_train')
    if args.mode == 'preflight':
        for seed in args.seeds:
            source_context(args, seed, x)
        print('PREFLIGHT PASS:', args.dataset, 'seeds=%d' % len(args.seeds),
              'sizes=%s' % args.sizes, 'baseline checkpoints=%d' %
              (len(args.seeds) * len(args.sizes)), flush=True)
    elif args.mode == 'audit':
        audit(args, x)
    elif args.mode == 'train':
        train(args, x)


if __name__ == '__main__':
    main()
