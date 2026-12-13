"""OPF-RBM v0.4: fixed-k topology search, selection validation and held-out test.

Selection validation is never used for gradient updates; test is evaluated only
for selected candidates after retraining. Fixed k uses OPFython min_k=max_k.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from opf_rbm import edge_relevance, topq_mask, MaskedBernoulliRBM
from opfython_adapter import forest_from_opf
from run_v03 import allocate, expand_relevance, random_mask, reconstruction_metrics


def fit_fixed_k(x, k, distance='log_squared_euclidean'):
    from opfython.models import UnsupervisedOPF
    if not 1 <= k < len(x):
        raise ValueError('Fixed k must satisfy 1 <= k < n')
    opf = UnsupervisedOPF(min_k=k, max_k=k, distance=distance)
    opf.fit(x)
    reported = getattr(opf, 'best_k', None)
    if reported is not None and int(reported) != k:
        raise RuntimeError(f'OPFython did not honor fixed k={k}: best_k={reported}')
    forest = forest_from_opf(opf, len(x))
    relevance, roots = edge_relevance(x, forest)
    return forest, relevance, roots


def select_regions(sizes, roots, hidden):
    """Retain the largest hidden OPF regions, breaking ties by root ID.

    Every retained region receives at least one hidden unit. This is a
    size-based truncation, not a merger of trees or a reassignment of samples.
    """
    sizes = np.asarray(sizes, dtype=int)
    roots = np.asarray(roots)
    if len(sizes) != len(roots) or hidden < 1:
        raise ValueError('Invalid region metadata or hidden budget')
    order = np.lexsort((roots, -sizes))
    chosen = order[:min(hidden, len(roots))]
    return np.sort(chosen)


def build_masks(x, forest, relevance, roots, hidden, q, seed, return_selection=False):
    K = len(roots)
    sizes = np.array([(forest.root == r).sum() for r in roots], dtype=int)
    selected = select_regions(sizes, roots, hidden)
    retained_sizes = sizes[selected]
    retained_relevance = relevance[:, selected]
    retained_K = len(selected)
    allocations = {'uniform': allocate(retained_K, hidden),
                   'complexity': allocate(retained_K, hidden, retained_sizes)}
    masks = {
        'opf_uniform': topq_mask(expand_relevance(retained_relevance, allocations['uniform']), q),
        'opf_complexity': topq_mask(expand_relevance(retained_relevance, allocations['complexity']), q),
    }
    if return_selection:
        return masks, sizes, allocations, selected
    return masks, sizes, allocations


def train(mask, train_data, val_data, epochs, batch_size, lr, seed, verbose=False):
    torch.manual_seed(seed)
    model = MaskedBernoulliRBM(mask)
    history = []
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(train_data))
        for ids in order.split(batch_size):
            model.cd1_step(train_data[ids], learning_rate=lr)
        metrics = reconstruction_metrics(model, val_data)
        history.append({'epoch': epoch, **metrics})
        if verbose:
            print(f'  epoch={epoch:3d} val_BCE={metrics["bce"]:.6f} val_MSE={metrics["mse"]:.6f}', flush=True)
    return model, history


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mnist', default='data/mnist.npz')
    p.add_argument('--n', type=int, default=2000)
    p.add_argument('--val-size', type=int, default=2000)
    p.add_argument('--k-values', type=int, nargs='+', default=[5, 10, 15, 20, 30, 40, 50])
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--q', type=int, default=392)
    p.add_argument('--search-epochs', type=int, default=30)
    p.add_argument('--final-epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', default='results/v04')
    p.add_argument('--skip-final', action='store_true')
    args = p.parse_args()
    if args.n < 3 or args.val_size < 1 or args.hidden < 1 or not 1 <= args.q <= 784:
        p.error('Invalid sample count, hidden size or q')
    if args.search_epochs < 1 or args.final_epochs < 1 or args.batch_size < 1:
        p.error('Epochs and batch size must be positive')
    ks = sorted(set(args.k_values))
    if not ks or ks[0] < 1 or ks[-1] >= args.n:
        p.error('Require 1 <= k < n')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.mnist) as data:
        all_x = np.asarray(data['x_train'], dtype=np.float32).reshape(-1, 784)
        test_x = np.asarray(data['x_test'], dtype=np.float32).reshape(-1, 784) if 'x_test' in data else None
    if all_x.max() > 1:
        all_x /= 255.
    all_x = (all_x >= .5).astype(np.float32)
    if len(all_x) < args.n + args.val_size:
        raise ValueError('Not enough samples for disjoint training/validation splits')
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(all_x))
    train_idx, val_idx = perm[:args.n], perm[args.n:args.n + args.val_size]
    x = all_x[train_idx]
    train_data, val_data = torch.from_numpy(x), torch.from_numpy(all_x[val_idx])
    rows, histories, candidate_masks = [], {}, {}
    for k in ks:
        print(f'\nFIXED k={k}', flush=True)
        start = time.perf_counter()
        forest, relevance, roots = fit_fixed_k(x, k)
        elapsed = time.perf_counter() - start
        K = len(roots)
        print(f'  regions K={K}, OPF seconds={elapsed:.2f}', flush=True)
        masks, sizes, allocations, selected = build_masks(
            x, forest, relevance, roots, args.hidden, args.q, args.seed,
            return_selection=True)
        print(f'  retained regions={len(selected)}/{K}; retained samples={int(sizes[selected].sum())}/{len(x)}', flush=True)
        kdir = out / f'k_{k:03d}'
        kdir.mkdir(exist_ok=True)
        np.savez_compressed(kdir / 'topology.npz', predecessor=forest.predecessor, root=forest.root,
                            train_idx=train_idx, val_idx=val_idx, roots=roots, sizes=sizes, selected_region_indices=selected,
                            selected_roots=roots[selected], selected_sizes=sizes[selected],
                            **{f'mask_{name}': mask for name, mask in masks.items()},
                            **{f'allocation_{name}': a for name, a in allocations.items()})
        for name, mask in masks.items():
            print(f'  {name}:', flush=True)
            _, history = train(mask, train_data, val_data, args.search_epochs, args.batch_size, args.lr, args.seed, True)
            histories[f'k={k}/{name}'] = history
            candidate_masks[(k, name)] = mask
            score = history[-1]
            rows.append({'k': k, 'K': K, 'model': name, 'retained_K': len(selected),
                         'retained_samples': int(sizes[selected].sum()), 'bce': score['bce'], 'mse': score['mse'], 'opf_seconds': round(elapsed, 3)})
            save_csv(kdir / f'{name}_search_history.csv', history)
    save_csv(out / 'search_results.csv', rows)
    valid = rows
    if not valid:
        raise RuntimeError('No valid topology candidates')
    # Pick the best k independently for each allocation method.
    winners = {name: min((r for r in valid if r['model'] == name), key=lambda r: r['bce'])
               for name in ('opf_uniform', 'opf_complexity')}
    (out / 'selection.json').write_text(json.dumps({'winners': winners, 'search_epochs': args.search_epochs,
        'selection_criterion': 'last-epoch validation BCE', 'seed': args.seed,
        'warning': 'Official test requires x_test in MNIST npz; never select k on test.'}, indent=2))
    print('\nWINNERS (validation only):', winners, flush=True)
    if args.skip_final:
        return
    final_masks = {
        'dense': np.ones((x.shape[1], args.hidden), dtype=np.float32),
        'random': random_mask(x.shape[1], args.hidden, args.q, np.random.default_rng(args.seed + 1)),
    }
    for name, row in winners.items():
        final_masks[name] = candidate_masks[(row['k'], name)]
    final_rows = []
    for name, mask in final_masks.items():
        print(f'\nFINAL {name}', flush=True)
        model, history = train(mask, train_data, val_data, args.final_epochs, args.batch_size, args.lr, args.seed, True)
        torch.save(model.state_dict(), out / f'{name}_final_state.pt')
        save_csv(out / f'{name}_final_history.csv', history)
        result = {'model': name, 'selected_k': winners[name]['k'] if name in winners else '',
                  'edges': int(mask.sum()), 'validation_bce': history[-1]['bce'],
                  'validation_mse': history[-1]['mse']}
        if test_x is not None:
            if test_x.max() > 1:
                test_x /= 255.
            test_data = torch.from_numpy((test_x >= .5).astype(np.float32))
            test_metrics = reconstruction_metrics(model, test_data)
            result.update(test_bce=test_metrics['bce'], test_mse=test_metrics['mse'])
        final_rows.append(result)
    save_csv(out / 'final_results.csv', final_rows)
    print('\nFINAL SUMMARY')
    for row in final_rows:
        print(row)
    if test_x is None:
        print('NOTE: x_test missing from NPZ; no held-out test metrics were computed.')
    print(f'Results saved to {out}')


if __name__ == '__main__':
    main()
