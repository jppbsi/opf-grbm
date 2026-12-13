"""OPF-RBM v0.8: validation-guided mixtures of original and variance relevance.

Reuses v0.4.2 OPF topology and k (selected under original relevance).
For each seed and allocation, trains five lambda masks with identical training seed.
Reports all validation results, selects lambda by BCE, and optionally evaluates
only the selected models on x_test. Validation-selected performance is optimistic.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from opf_rbm import Forest, topq_mask
from run_v03 import expand_relevance, random_mask, reconstruction_metrics
from run_v04 import train
from run_v06 import relevance_scores, prepare_data, write_csv


def normalize_columns(a):
    """Min-max normalize each region independently, with constant columns -> zeros."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('Scores must be a finite 2D array')
    low = a.min(axis=0, keepdims=True)
    width = a.max(axis=0, keepdims=True) - low
    return np.divide(a - low, width, out=np.zeros_like(a), where=width > 0)


def mixture_scores(original, variance, lam):
    if not 0 <= lam <= 1:
        raise ValueError('lambda must be between zero and one')
    if lam == 0:
        return original  # exact original endpoint, no normalization-induced ties
    if lam == 1:
        return variance  # exact variance endpoint
    return (1 - lam) * normalize_columns(original) + lam * normalize_columns(variance)


def aggregate(rows, group_key, metrics):
    summary = []
    for name in sorted({r[group_key] for r in rows}):
        subset = [r for r in rows if r[group_key] == name]
        item = {group_key: name, 'n_seeds': len(subset)}
        for metric in metrics:
            v = np.asarray([float(r[metric]) for r in subset if metric in r], dtype=float)
            if len(v):
                item[metric + '_mean'] = float(v.mean())
                item[metric + '_std'] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        summary.append(item)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mnist', default='data/mnist.npz')
    p.add_argument('--previous', default='results/v042')
    p.add_argument('--output', default='results/v08')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    p.add_argument('--lambdas', nargs='+', type=float, default=[0, .25, .5, .75, 1])
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--q', type=int, default=392)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--shrinkage', type=float, default=10.)
    args = p.parse_args()
    if not args.seeds or not args.lambdas or len(set(args.lambdas)) != len(args.lambdas):
        p.error('Seeds and unique lambda values required')
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in args.lambdas):
        p.error('All lambdas must be within [0, 1]')
    if args.hidden < 1 or not 1 <= args.q <= 784 or args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.shrinkage < 0:
        p.error('Invalid model or training parameters')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_x, test_x = prepare_data(args.mnist)
    all_rows, selected_rows = [], []
    for seed in args.seeds:
        prev = Path(args.previous) / f'seed_{seed}'
        winners = json.loads((prev / 'selection.json').read_text())['winners']
        seed_dir = out / f'seed_{seed}'
        seed_dir.mkdir(exist_ok=True)
        indices = None
        seed_results = []
        for allocator in ('uniform', 'complexity'):
            k = int(winners[f'opf_{allocator}']['k'])
            with np.load(prev / f'k_{k:03d}' / 'topology.npz') as z:
                train_idx, val_idx = z['train_idx'].copy(), z['val_idx'].copy()
                forest = Forest(z['predecessor'].copy(), z['root'].copy())
                roots = z['roots'].copy()
                chosen = z['selected_region_indices'].copy()
                allocation = z[f'allocation_{allocator}'].copy()
                original_mask = z[f'mask_opf_{allocator}'].copy()
            if indices is None:
                indices = (train_idx, val_idx)
            elif not (np.array_equal(indices[0], train_idx) and np.array_equal(indices[1], val_idx)):
                raise ValueError('Inconsistent split across allocators')
            if len(allocation) != len(chosen) or int(allocation.sum()) != args.hidden:
                raise ValueError('Hidden budget does not match saved topology')
            x_train = torch.from_numpy(all_x[train_idx])
            x_val = torch.from_numpy(all_x[val_idx])
            scores = relevance_scores(all_x[train_idx], forest, roots, shrinkage=args.shrinkage)
            for lam in args.lambdas:
                mixed = mixture_scores(scores['original'], scores['variance'], lam)
                mask = topq_mask(expand_relevance(mixed[:, chosen], allocation), args.q)
                if lam == 0 and not np.array_equal(mask, original_mask):
                    raise ValueError('Original mask mismatch: check topology and --q')
                model, history = train(mask, x_train, x_val, args.epochs, args.batch_size, args.lr, seed)
                last = history[-1]
                row = {'seed': seed, 'model': f'opf_{allocator}', 'k': k, 'lambda': lam,
                       'edges': int(mask.sum()), 'validation_bce': last['bce'], 'validation_mse': last['mse']}
                seed_results.append(row)
                all_rows.append(row)
                print(row, flush=True)
                # Save only best-so-far checkpoint by validation BCE for optional test evaluation.
                best_path = seed_dir / f'best_{allocator}.pt'
                best = min((r for r in seed_results if r['model'] == f'opf_{allocator}'), key=lambda r: (r['validation_bce'], r['lambda']))
                if row is best:
                    torch.save({'state_dict': model.state_dict(), 'mask': mask}, best_path)
            winner = min((r for r in seed_results if r['model'] == f'opf_{allocator}'), key=lambda r: (r['validation_bce'], r['lambda']))
            chosen_row = dict(winner)
            if test_x is not None:
                # Reconstruct from the selected checkpoint, never inspect test for lambda selection.
                from opf_rbm import MaskedBernoulliRBM
                checkpoint = torch.load(seed_dir / f'best_{allocator}.pt', map_location='cpu', weights_only=True)
                chosen_model = MaskedBernoulliRBM(checkpoint['mask'])
                chosen_model.load_state_dict(checkpoint['state_dict'])
                m = reconstruction_metrics(chosen_model, torch.from_numpy(test_x))
                chosen_row.update(test_bce=m['bce'], test_mse=m['mse'])
            selected_rows.append(chosen_row)
        train_idx, val_idx = indices
        mask = random_mask(784, args.hidden, args.q, np.random.default_rng(seed + 1))
        random_model, hist = train(mask, torch.from_numpy(all_x[train_idx]), torch.from_numpy(all_x[val_idx]), args.epochs, args.batch_size, args.lr, seed)
        baseline = {'seed': seed, 'model': 'random', 'k': '', 'lambda': '', 'edges': int(mask.sum()),
                    'validation_bce': hist[-1]['bce'], 'validation_mse': hist[-1]['mse']}
        if test_x is not None:
            m = reconstruction_metrics(random_model, torch.from_numpy(test_x))
            baseline.update(test_bce=m['bce'], test_mse=m['mse'])
        selected_rows.append(baseline)
        write_csv(seed_dir / 'search_results.csv', seed_results)
        print('seed', seed, 'completed', flush=True)
        write_csv(out / 'all_search_results.csv', all_rows)
        write_csv(out / 'selected_results.csv', selected_rows)
    write_csv(out / 'aggregate_selected.csv', aggregate(selected_rows, 'model', ['validation_bce','validation_mse','test_bce','test_mse']))
    print('\nSELECTED RESULTS')
    for r in aggregate(selected_rows, 'model', ['validation_bce','validation_mse','test_bce','test_mse']):
        print(r)
    print('WARNING: k and lambda were selected on validation. Validation results are exploratory and selection-biased.')
    if test_x is None:
        print('No x_test found: no independent held-out test evaluation.')


if __name__ == '__main__':
    main()
