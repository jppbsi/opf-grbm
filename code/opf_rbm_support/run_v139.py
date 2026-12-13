"""v1.39: cross-dataset controlled OPF-RigL(1%) versus RigL(1%).

Place this file in the existing OPF-RBM project root (next to rigl_rbm.py).
It reuses v1.1 dataset-specific OPF topology/selection when available,
reconstructs missing selections using the original v0.4/v0.9 protocol,
and NEVER uses official test data for training or hyperparameter selection.

Steps: preflight -> prepare -> audit -> train -> evaluate.
Python >=3.8. Requires numpy, torch, opfython (for missing topologies).
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from opf_rbm import Forest, topq_mask
from rigl_rbm import fit_rigl
from run_v03 import expand_relevance, reconstruction_metrics
from run_v04 import build_masks, fit_fixed_k, train as fit_static
from run_v06 import relevance_scores
from run_v08 import mixture_scores
from run_v12_set import initial_mask


DATASETS = {'fashion_mnist': (60000, 10000),
            'emnist_balanced': (112800, 18800)}
MODELS = ('rigl', 'opf_rigl')
METRICS = ('mse', 'bce', 'pll')


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda: f.read(1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def indexhash(indices):
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def maskhash(mask):
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def data_array(path, key):
    with np.load(path) as z:
        if key not in z:
            raise ValueError('Missing %s in %s' % (key, path))
        raw = np.asarray(z[key])
    if raw.ndim == 3 and raw.shape[1:] == (28, 28):
        raw = raw.reshape(-1, 784)
    if raw.ndim != 2 or raw.shape[1] != 784 or len(raw) == 0:
        raise ValueError('Expected N x 784 for %s' % key)
    if not np.isfinite(raw).all():
        raise ValueError('Non-finite input in %s' % key)
    x = raw.astype(np.float32)
    if x.max() > 1:
        x /= 255.0
    return (x >= 0.5).astype(np.float32)


def split_indices(count, seed, opf_count, val_count):
    if count < opf_count + val_count:
        raise ValueError('Training pool too small for disjoint split')
    perm = np.random.default_rng(seed).permutation(count)
    return (perm[:opf_count].astype(np.int64),
            perm[opf_count:opf_count + val_count].astype(np.int64))


def nested_indices(count, original, validation, seed, sizes):
    """All subsets contain the original OPF images; validation stays disjoint."""
    if sizes[0] != len(original) or sorted(set(sizes)) != list(sizes):
        raise ValueError('Sizes must be unique, increasing, and start with 2000')
    available = np.setdiff1d(np.arange(count, dtype=np.int64),
                             validation, assume_unique=True)
    remaining = np.setdiff1d(available, original, assume_unique=True)
    rng = np.random.default_rng(seed + 139000)
    shuffled = rng.permutation(remaining)
    result = {}
    for size in sizes:
        if size > len(available):
            raise ValueError('Size exceeds training pool excluding validation')
        subset = np.concatenate([original, shuffled[:size - len(original)]])
        if len(np.unique(subset)) != size or np.intersect1d(subset, validation).size:
            raise AssertionError('Invalid nested subset')
        result[size] = subset
    return result


def sources(args, seed):
    historical = (Path(args.existing_root) / args.dataset)
    old_selection = historical / 'final' / ('seed_%d' % seed) / 'selection.json'
    if old_selection.is_file():
        return historical / 'topologies', old_selection, 'v11_existing'
    local = Path(args.output_root) / args.dataset
    return local / 'topologies', local / 'selection' / ('seed_%d' % seed) / 'selection.json', 'v139_new'


def stored_topology(args, seed, k):
    topology_root, _, _ = sources(args, seed)
    return topology_root / ('seed_%d' % seed) / ('k_%03d' % k) / 'topology.npz'


def load_split_and_choice(args, x, seed):
    _, selection_path, provenance = sources(args, seed)
    if not selection_path.is_file():
        raise FileNotFoundError('Missing selection for seed %d: %s; run --mode prepare' %
                                (seed, selection_path))
    choices = json.loads(selection_path.read_text())
    if 'opf_uniform' not in choices:
        raise ValueError('Selection lacks opf_uniform: %s' % selection_path)
    choice = choices['opf_uniform']
    k, lam = int(choice['k']), float(choice['lambda'])
    topology = stored_topology(args, seed, k)
    with np.load(topology) as z:
        original = z['train_idx'].copy()
        validation = z['val_idx'].copy()
        forest = Forest(z['predecessor'].copy(), z['root'].copy())
        roots = z['roots'].copy()
        chosen = z['selected_region_indices'].copy()
        allocation = z['allocation_uniform'].copy()
    expected_original, expected_validation = split_indices(
        len(x), seed, args.opf_count, args.val_count)
    if not (np.array_equal(original, expected_original) and
            np.array_equal(validation, expected_validation)):
        raise ValueError('Split mismatch for seed %d; do not reuse MNIST topology' % seed)
    if int(allocation.sum()) != args.hidden or len(chosen) != len(allocation):
        raise ValueError('Hidden unit allocation mismatch')
    scores = relevance_scores(x[original], forest, roots,
                              shrinkage=args.shrinkage)
    relevance = mixture_scores(scores['original'], scores['variance'], lam)
    mask = topq_mask(expand_relevance(relevance[:, chosen], allocation), args.q)
    validate_mask(mask, args.hidden, args.q)
    meta = {'source': provenance, 'selection': str(selection_path),
            'topology': str(topology), 'k': k, 'lambda': lam}
    return mask, original, validation, meta


def validate_mask(mask, hidden, q):
    mask = np.asarray(mask)
    if mask.shape != (784, hidden) or not np.isin(mask, [0, 1]).all():
        raise AssertionError('Mask dimension or binary values invalid')
    if not np.all(mask.sum(axis=0) == q) or int(mask.sum()) != hidden * q:
        raise AssertionError('Mask violates constant degree / edge budget')


def write_rows(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def create_topologies(args, x, seed, root):
    original, validation = split_indices(len(x), seed,
                                         args.opf_count, args.val_count)
    folder = root / ('seed_%d' % seed)
    for k in args.k_values:
        path = folder / ('k_%03d' % k) / 'topology.npz'
        if path.exists():
            with np.load(path) as z:
                if not (np.array_equal(z['train_idx'], original) and
                        np.array_equal(z['val_idx'], validation)):
                    raise RuntimeError('Existing topology has incompatible split: %s' % path)
            print('REUSE TOPOLOGY', path, flush=True)
            continue
        print('OPF seed=%d fixed k=%d' % (seed, k), flush=True)
        forest, relevance, roots = fit_fixed_k(x[original], k)
        masks, sizes, allocations, selected = build_masks(
            x[original], forest, relevance, roots, args.hidden, args.q,
            seed, return_selection=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(path), predecessor=forest.predecessor,
                            root=forest.root, train_idx=original,
                            val_idx=validation, roots=roots, sizes=sizes,
                            selected_region_indices=selected,
                            **{'allocation_' + a: v for a, v in allocations.items()},
                            **{'mask_' + a: v for a, v in masks.items()})


def create_selection(args, x, seed, root, selection_path):
    if selection_path.exists():
        print('REUSE SELECTION', selection_path, flush=True)
        return
    original, validation = split_indices(len(x), seed,
                                         args.opf_count, args.val_count)
    train_x = torch.from_numpy(x[original])
    val_x = torch.from_numpy(x[validation])
    best = None
    rows = []
    for k in args.k_values:
        path = root / ('seed_%d' % seed) / ('k_%03d' % k) / 'topology.npz'
        with np.load(path) as z:
            if not (np.array_equal(z['train_idx'], original) and
                    np.array_equal(z['val_idx'], validation)):
                raise ValueError('Inconsistent selection split')
            forest = Forest(z['predecessor'].copy(), z['root'].copy())
            roots = z['roots'].copy()
            chosen = z['selected_region_indices'].copy()
            alloc = z['allocation_uniform'].copy()
            original_mask = z['mask_opf_uniform'].copy()
        scores = relevance_scores(x[original], forest, roots,
                                  shrinkage=args.shrinkage)
        for lam in args.lambdas:
            rel = mixture_scores(scores['original'], scores['variance'], lam)
            mask = topq_mask(expand_relevance(rel[:, chosen], alloc), args.q)
            if lam == 0 and not np.array_equal(mask, original_mask):
                raise AssertionError('Original mask mismatch with v0.4 protocol')
            _, hist = fit_static(mask, train_x, val_x, args.search_epochs,
                                 args.batch_size, args.lr, seed)
            row = {'seed': seed, 'model': 'opf_uniform', 'k': k,
                   'lambda': lam, 'search_bce': hist[-1]['bce'],
                   'search_mse': hist[-1]['mse']}
            rows.append(row)
            if best is None or (row['search_bce'], k, lam) < (
                    best['search_bce'], best['k'], best['lambda']):
                best = row
        print('SELECTION seed=%d k=%d completed' % (seed, k), flush=True)
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(selection_path.parent / 'search_results.csv', rows)
    selection_path.write_text(json.dumps({'opf_uniform': best}, indent=2))
    print('SELECTED', best, flush=True)


def prepare(args, x):
    out = Path(args.output_root) / args.dataset
    for seed in args.seeds:
        root, sel, provenance = sources(args, seed)
        if provenance == 'v11_existing':
            load_split_and_choice(args, x, seed)  # validates historical files
            print('REUSE v1.1 seed', seed, flush=True)
            continue
        create_topologies(args, x, seed, root)
        create_selection(args, x, seed, root, sel)
        load_split_and_choice(args, x, seed)
    print('PREPARE PASS:', args.dataset, flush=True)


def audit(args, x):
    rows = []
    for seed in args.seeds:
        opf_mask, original, validation, meta = load_split_and_choice(args, x, seed)
        subsets = nested_indices(len(x), original, validation, seed, args.sizes)
        random = initial_mask(784, args.hidden, args.q,
                              np.random.default_rng(seed + 1))
        validate_mask(random, args.hidden, args.q)
        for size, indices in subsets.items():
            rows.append({'dataset': args.dataset, 'seed': seed, 'n_train': size,
                         'train_hash': indexhash(indices),
                         'validation_hash': indexhash(validation),
                         'opf_mask_hash': maskhash(opf_mask),
                         'random_mask_hash': maskhash(random),
                         'selection_source': meta['source'],
                         'selection_k': meta['k'], 'selection_lambda': meta['lambda']})
        print('AUDIT PASS', seed, [(n, len(v)) for n, v in subsets.items()], flush=True)
    out = Path(args.output_root) / args.dataset / 'audit'
    if out.exists():
        raise FileExistsError('Audit exists; choose a new --output-root')
    write_rows(out / 'split_audit.csv', rows)
    (out / 'configuration.json').write_text(json.dumps(vars(args), indent=2))
    print('Output:', out, flush=True)


def fit_models(args, x):
    out = Path(args.output_root) / args.dataset / 'train'
    config = dict(vars(args))
    config['protocol'] = 'same 1% rewiring, same random seed, same minibatch settings'
    config_path = out / 'configuration.json'
    if config_path.exists():
        prior = json.loads(config_path.read_text())
        keys = ('dataset', 'data', 'fraction', 'every', 'freeze_last',
                'epochs', 'batch_size', 'hidden', 'q', 'lr')
        if any(prior.get(k) != config.get(k) for k in keys):
            raise RuntimeError('Existing training configuration differs; new --output-root required')
    else:
        out.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2))
    rows = []
    for seed in args.seeds:
        opf_mask, original, validation, meta = load_split_and_choice(args, x, seed)
        random_mask = initial_mask(784, args.hidden, args.q,
                                   np.random.default_rng(seed + 1))
        validate_mask(random_mask, args.hidden, args.q)
        subsets = nested_indices(len(x), original, validation, seed, args.sizes)
        validation_data = torch.from_numpy(x[validation])
        for size, indices in subsets.items():
            train_data = torch.from_numpy(x[indices])
            for name, mask in (('rigl', random_mask), ('opf_rigl', opf_mask)):
                nd = out / ('seed_%d' % seed) / ('n_%d' % size)
                ck_path = nd / (name + '_checkpoint.pt')
                if ck_path.exists():
                    try:
                        existing = load_checkpoint(ck_path)
                        if (existing.get('seed') == seed and
                            existing.get('train_examples') == size and
                            existing.get('model') == name and
                            existing.get('fraction') == args.fraction and
                            existing.get('train_hash') == indexhash(indices)):
                            print('REUSE CHECKPOINT', ck_path, flush=True)
                            continue
                    except Exception:
                        pass
                    raise RuntimeError('Existing incompatible checkpoint: %s' % ck_path)
                t0 = time.perf_counter()
                model, hist = fit_rigl(train_data, validation_data,
                                       mask.copy(), seed, args.epochs,
                                       args.batch_size, args.lr,
                                       args.fraction, args.every, args.freeze_last)
                elapsed = time.perf_counter() - t0
                final_mask = model.mask.detach().cpu().numpy()
                validate_mask(final_mask, args.hidden, args.q)
                vm = reconstruction_metrics(model, validation_data)
                ck = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      'model': name, 'dataset': args.dataset, 'seed': seed,
                      'train_examples': size, 'train_hash': indexhash(indices),
                      'validation_hash': indexhash(validation),
                      'epochs': args.epochs, 'batch_size': args.batch_size,
                      'lr': args.lr, 'fraction': args.fraction, 'every': args.every,
                      'freeze_last': args.freeze_last, 'hidden': args.hidden, 'q': args.q,
                      'initial_mask_source': 'opf_uniform' if name == 'opf_rigl' else 'random',
                      'initial_mask_hash': maskhash(mask), 'rewiring': 'rigl',
                      'topology_selection': meta if name == 'opf_rigl' else None,
                      'data_path': str(args.data), 'test_evaluated': False}
                nd.mkdir(parents=True, exist_ok=True)
                torch.save(ck, ck_path)
                write_rows(nd / (name + '_history.csv'), hist)
                row = {'dataset': args.dataset, 'seed': seed, 'n_train': size,
                       'model': name, 'validation_mse': vm['mse'],
                       'validation_bce': vm['bce'], 'train_seconds': elapsed}
                rows.append(row)
                print('DONE', row, flush=True)
    if rows:
        write_rows(out / ('session_%d.csv' % int(time.time())), rows)
    print('Output:', out, flush=True)


def load_checkpoint(path):
    # Python 3.8 can have an older PyTorch which does not know weights_only.
    try:
        return torch.load(str(path), map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location='cpu')  # trusted local checkpoints


def free_energy(v, weight, visible_bias, hidden_bias):
    return -v @ visible_bias - F.softplus(v @ weight + hidden_bias).sum(dim=1)


@torch.no_grad()
def test_metrics(x, ck, bits, batch_size):
    st = ck['state_dict']
    weight = (st['weight'] * st['mask']).to(torch.float64)
    a = st['visible_bias'].to(torch.float64)
    b = st['hidden_bias'].to(torch.float64)
    if weight.ndim != 2 or weight.shape != (784, b.numel()) or a.numel() != 784:
        raise ValueError('Invalid checkpoint dimensions')
    totals = np.zeros(3, dtype=float)
    d = weight.shape[0]
    for start in range(0, len(x), batch_size):
        v = torch.from_numpy(x[start:start + batch_size].astype(np.float64))
        ph = torch.sigmoid(v @ weight + b)
        pv = torch.sigmoid(ph @ weight.T + a).clamp(1e-12, 1 - 1e-12)
        totals[0] += ((v - pv) ** 2).mean(dim=1).sum().item()
        totals[1] += F.binary_cross_entropy(pv, v, reduction='none').mean(dim=1).sum().item()
        base = free_energy(v, weight, a, b)
        pl = torch.zeros(len(v), dtype=torch.float64)
        rows = torch.arange(len(v))
        for j in range(bits.shape[1]):
            flip = v.clone()
            columns = torch.from_numpy(bits[start:start + len(v), j].copy())
            flip[rows, columns] = 1.0 - flip[rows, columns]
            pl += d * F.logsigmoid(free_energy(flip, weight, a, b) - base)
        totals[2] += (pl / bits.shape[1]).sum().item()
    return {m: float(totals[i] / len(x)) for i, m in enumerate(METRICS)}


def aggregate_test(rows, seed_count):
    summary, paired = [], []
    for size in sorted(set(r['n_train'] for r in rows)):
        for name in MODELS:
            group = [r for r in rows if r['n_train'] == size and r['model'] == name]
            if len(group) != seed_count:
                raise ValueError('Missing seed for %d, %s' % (size, name))
            item = {'n_train': size, 'model': name, 'n_seeds': len(group)}
            for metric in METRICS:
                vals = np.array([r[metric] for r in group], dtype=float)
                item[metric + '_mean'] = float(vals.mean())
                item[metric + '_sd'] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            summary.append(item)
        base = {r['seed']: r for r in rows if r['n_train'] == size and r['model'] == 'rigl'}
        opf = {r['seed']: r for r in rows if r['n_train'] == size and r['model'] == 'opf_rigl'}
        common = sorted(set(base) & set(opf))
        if len(common) != seed_count:
            raise ValueError('Missing paired seeds at size %d' % size)
        for metric in METRICS:
            delta = np.array([opf[s][metric] - base[s][metric] for s in common])
            rng = np.random.default_rng(20261117 + size + METRICS.index(metric))
            boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            wins = int((delta > 0).sum()) if metric == 'pll' else int((delta < 0).sum())
            paired.append({'n_train': size, 'metric': metric,
                           'delta_opf_minus_rigl': float(delta.mean()),
                           'sd': float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                           'ci95_low': float(lo), 'ci95_high': float(hi),
                           'opf_wins': wins, 'n_seeds': len(delta)})
    return summary, paired


def evaluate(args):
    base = Path(args.output_root) / args.dataset
    out = base / args.evaluation_tag
    if out.exists():
        raise FileExistsError('Refusing overwrite: %s; set --evaluation-tag' % out)
    train = base / 'train'
    checkpoints = []
    for size in args.sizes:
        for seed in args.seeds:
            for name in MODELS:
                path = train / ('seed_%d' % seed) / ('n_%d' % size) / (name + '_checkpoint.pt')
                if not path.is_file():
                    raise FileNotFoundError('Missing checkpoint: %s' % path)
                checkpoints.append((size, seed, name, path))
    x = data_array(args.data, 'x_test')
    if args.max_test > 0:
        x = x[:args.max_test]
    rng = np.random.RandomState(args.pll_seed)
    bits = rng.randint(0, 784, size=(len(x), args.pll_bits)).astype(np.int64)
    out.mkdir(parents=True)
    (out / 'configuration.json').write_text(json.dumps({**vars(args),
        'test_count': len(x), 'data_file_sha256': filehash(args.data)}, indent=2))
    rows = []
    for i, (size, seed, name, path) in enumerate(checkpoints, 1):
        ck = load_checkpoint(path)
        if (ck['model'] != name or ck['seed'] != seed or
                ck['train_examples'] != size or ck['dataset'] != args.dataset or
                ck['fraction'] != args.fraction or ck['test_evaluated']):
            raise ValueError('Checkpoint metadata mismatch: %s' % path)
        if ck['state_dict']['mask'].sum().item() != args.hidden * args.q:
            raise ValueError('Invalid edge count: %s' % path)
        scores = test_metrics(x, ck, bits, args.eval_batch_size)
        row = {'dataset': args.dataset, 'n_train': size, 'seed': seed,
               'model': name, 'n_test': len(x), **scores,
               'checkpoint': str(path)}
        rows.append(row)
        print('[%d/%d]' % (i, len(checkpoints)), row, flush=True)
        write_rows(out / 'comparison.csv', rows)
    summary, paired = aggregate_test(rows, len(args.seeds))
    write_rows(out / 'summary.csv', summary)
    write_rows(out / 'paired_opf_vs_rigl.csv', paired)
    print('EVALUATION PASS:', out, flush=True)
    for row in paired:
        print(row, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=sorted(DATASETS))
    p.add_argument('--mode', default='preflight',
                   choices=('preflight', 'prepare', 'audit', 'train', 'evaluate'))
    p.add_argument('--data', default=None)
    p.add_argument('--existing-root', default='results/v11')
    p.add_argument('--output-root', default='results/v139')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(42, 52)))
    p.add_argument('--sizes', type=int, nargs='+', default=[2000, 4000, 10000])
    p.add_argument('--k-values', type=int, nargs='+', default=[10, 15, 20, 25, 30])
    p.add_argument('--lambdas', type=float, nargs='+', default=[0, .25, .4, .5, .6, .75, 1.0])
    p.add_argument('--opf-count', type=int, default=2000)
    p.add_argument('--val-count', type=int, default=2000)
    p.add_argument('--search-epochs', type=int, default=30)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--q', type=int, default=392)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--shrinkage', type=float, default=10.0)
    p.add_argument('--fraction', type=float, default=0.01)
    p.add_argument('--every', type=int, default=5)
    p.add_argument('--freeze-last', type=int, default=10)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--evaluation-tag', default='evaluation_01')
    p.add_argument('--max-test', type=int, default=0, help='0: complete official test split')
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--pll-bits', type=int, default=8)
    p.add_argument('--pll-seed', type=int, default=42)
    args = p.parse_args()
    if args.data is None:
        args.data = 'data/%s_with_test.npz' % args.dataset
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds) or
            sorted(set(args.sizes)) != args.sizes or
            args.sizes[0] != args.opf_count or not args.k_values or
            not args.lambdas or args.q != 392 or args.hidden != 128 or
            args.opf_count != 2000 or args.val_count != 2000 or
            args.epochs <= args.freeze_last or args.batch_size < 1 or
            args.search_epochs < 1 or args.lr <= 0 or args.every < 1 or
            args.fraction != 0.01 or args.threads < 1 or args.pll_bits < 1 or
            args.max_test < 0 or args.eval_batch_size < 1 or
            any(not 0 <= lam <= 1 for lam in args.lambdas)):
        p.error('Invalid controlled protocol parameters')
    if not Path(args.data).is_file():
        p.error('Missing data: %s; run prepare_datasets_v11.py' % args.data)
    torch.set_num_threads(args.threads)
    if args.mode == 'evaluate':
        evaluate(args)
        return
    x = data_array(args.data, 'x_train')
    if len(x) != DATASETS[args.dataset][0]:
        p.error('Unexpected %s train size: %d' % (args.dataset, len(x)))
    if args.mode == 'preflight':
        reused = sum(sources(args, seed)[2] == 'v11_existing' for seed in args.seeds)
        print('PREFLIGHT PASS:', args.dataset, 'training=%d' % len(x),
              'seeds=%d' % len(args.seeds), 'v11 selections available=%d' % reused,
              'new selections needed=%d' % (len(args.seeds) - reused), flush=True)
    elif args.mode == 'prepare':
        prepare(args, x)
    elif args.mode == 'audit':
        audit(args, x)
    else:
        fit_models(args, x)


if __name__ == '__main__':
    main()
