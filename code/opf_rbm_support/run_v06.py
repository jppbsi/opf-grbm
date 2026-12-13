"""OPF-RBM v0.6: controlled relevance ablation on v0.4.2 selected topologies.

Uses EXACT v0.4.2 splits, forests, region selection and k per seed/allocator.
No topology fitting or k tuning is performed. Outputs validation metrics; x_test,
when present, is evaluated only after fitting. These remain exploratory results
because k was chosen using the same validation split in v0.4.2.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from opf_rbm import Forest, edge_relevance, topq_mask
from run_v03 import expand_relevance, random_mask, reconstruction_metrics
from run_v04 import train


def relevance_scores(x, forest, roots, alpha=1.0, beta=1.0, shrinkage=10.0, eps=1e-8):
    """Return original, local variance, hybrid relevance (d x K).

    Hybrid = (shrunk local variance + eps)^alpha * exp(-beta*S/(shrunk variance+eps)).
    Shrinkage blends local variance with global variance to stabilize small trees.
    For singleton regions, local variance has no evidence and falls back to global.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite 2D data with at least two samples')
    if alpha < 0 or beta < 0 or shrinkage < 0:
        raise ValueError('alpha, beta and shrinkage must be nonnegative')
    original, actual_roots = edge_relevance(x, forest, eps=eps)
    if not np.array_equal(actual_roots, roots):
        raise ValueError('Roots in saved topology do not match the forest')
    global_var = np.var(x, axis=0)
    parent = np.asarray(forest.predecessor, dtype=int)
    membership = np.asarray(forest.root, dtype=int)
    global_children = np.flatnonzero(parent >= 0)
    global_s = (np.mean((x[global_children] - x[parent[global_children]]) ** 2, axis=0)
                if len(global_children) else global_var)
    variance = np.empty_like(original)
    hybrid = np.empty_like(original)
    for j, root in enumerate(roots):
        ids = np.flatnonzero(membership == root)
        count = len(ids)
        if not count:
            raise ValueError('Empty OPF region')
        local_var = np.var(x[ids], axis=0)
        # effective evidence for variance is n-1, zero for singleton regions
        evidence = max(0, count - 1)
        weight = evidence / (evidence + shrinkage) if (evidence + shrinkage) else 1.0
        shrunk_var = weight * local_var + (1 - weight) * global_var
        children = ids[parent[ids] >= 0]
        smooth = (np.mean((x[children] - x[parent[children]]) ** 2, axis=0)
                  if len(children) else global_s)
        variance[:, j] = shrunk_var
        hybrid[:, j] = (shrunk_var + eps) ** alpha * np.exp(-beta * smooth / (shrunk_var + eps))
    return {'original': original, 'variance': variance, 'hybrid': hybrid}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def prepare_data(path):
    with np.load(path) as z:
        x = np.asarray(z['x_train'], dtype=np.float32).reshape(-1, 784)
        test = np.asarray(z['x_test'], dtype=np.float32).reshape(-1, 784) if 'x_test' in z else None
    x = (x / 255.0 if x.max() > 1 else x)
    x = (x >= .5).astype(np.float32)
    if test is not None:
        test = test / 255.0 if test.max() > 1 else test
        test = (test >= .5).astype(np.float32)
    return x, test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mnist', default='data/mnist.npz')
    p.add_argument('--previous', default='results/v042')
    p.add_argument('--output', default='results/v06')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--q', type=int, default=392)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--beta', type=float, default=1.0)
    p.add_argument('--shrinkage', type=float, default=10.0)
    args = p.parse_args()
    if args.hidden < 1 or not 1 <= args.q <= 784 or args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        p.error('Invalid budget or training settings')
    if min(args.alpha, args.beta, args.shrinkage) < 0:
        p.error('Relevance hyperparameters must be nonnegative')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_x, test_x = prepare_data(args.mnist)
    all_rows = []
    for seed in args.seeds:
        prev = Path(args.previous) / f'seed_{seed}'
        selected = json.loads((prev / 'selection.json').read_text())['winners']
        seed_dir = out / f'seed_{seed}'
        seed_dir.mkdir(exist_ok=True)
        masks = {}
        indices = None
        for allocator in ('uniform', 'complexity'):
            winner = selected[f'opf_{allocator}']
            k = int(winner['k'])
            with np.load(prev / f'k_{k:03d}' / 'topology.npz') as z:
                train_idx, val_idx = z['train_idx'].copy(), z['val_idx'].copy()
                forest = Forest(z['predecessor'].copy(), z['root'].copy())
                roots = z['roots'].copy()
                chosen = z['selected_region_indices'].copy()
                allocation = z[f'allocation_{allocator}'].copy()
                saved_original_mask = z[f'mask_opf_{allocator}'].copy()
            if indices is None:
                indices = (train_idx, val_idx)
            elif not (np.array_equal(indices[0], train_idx) and np.array_equal(indices[1], val_idx)):
                raise ValueError(f'Split mismatch within seed {seed}')
            if len(allocation) != len(chosen) or int(allocation.sum()) != args.hidden:
                raise ValueError('Hidden-unit budget mismatch: use original --hidden')
            x = all_x[train_idx]
            scores = relevance_scores(x, forest, roots, args.alpha, args.beta, args.shrinkage)
            for method, relevance in scores.items():
                mask = topq_mask(expand_relevance(relevance[:, chosen], allocation), args.q)
                if method == 'original' and not np.array_equal(mask, saved_original_mask):
                    raise ValueError('Original mask differs from v0.4.2; check --q and topology')
                masks[f'{allocator}_{method}'] = mask
        train_idx, val_idx = indices
        x_train = torch.from_numpy(all_x[train_idx])
        x_val = torch.from_numpy(all_x[val_idx])
        masks['random'] = random_mask(784, args.hidden, args.q, np.random.default_rng(seed + 1))
        # Training seed matches v0.4.2; original and random should reproduce results.
        for name, mask in masks.items():
            print(f'seed={seed}, model={name}', flush=True)
            model, hist = train(mask, x_train, x_val, args.epochs, args.batch_size, args.lr, seed)
            row = {'seed': seed, 'model': name, 'edges': int(mask.sum()),
                   'validation_bce': hist[-1]['bce'], 'validation_mse': hist[-1]['mse']}
            if test_x is not None:
                metrics = reconstruction_metrics(model, torch.from_numpy(test_x))
                row.update(test_bce=metrics['bce'], test_mse=metrics['mse'])
            all_rows.append(row)
            write_csv(seed_dir / 'results.csv', [r for r in all_rows if r['seed'] == seed])
            if name.endswith('hybrid') or name.endswith('variance'):
                np.save(seed_dir / f'mask_{name}.npy', mask)
    write_csv(out / 'all_results.csv', all_rows)
    summary = []
    for name in sorted({r['model'] for r in all_rows}):
        group = [r for r in all_rows if r['model'] == name]
        item = {'model': name, 'n_seeds': len(group)}
        for key in ('validation_bce', 'validation_mse', 'test_bce', 'test_mse'):
            values = [float(r[key]) for r in group if key in r]
            if values:
                item[f'{key}_mean'] = np.mean(values)
                item[f'{key}_std'] = np.std(values, ddof=1) if len(values) > 1 else 0.
        summary.append(item)
    write_csv(out / 'aggregate_summary.csv', summary)
    print('\nAGGREGATE SUMMARY')
    for item in summary:
        print(item)
    if test_x is None:
        print('NOTE: x_test missing: validation-only results. Prior k selection used validation.')


if __name__ == '__main__':
    main()
