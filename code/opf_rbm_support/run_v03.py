"""OPF-RBM v0.3: matched-capacity baseline experiment, training/validation only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from opf_rbm import Forest, edge_relevance, topq_mask, MaskedBernoulliRBM
from opfython_adapter import fit_opf_topology


def allocate(k, budget, sizes=None):
    if budget < k:
        raise ValueError('Hidden budget must be >= number of OPF regions')
    if sizes is None:
        sizes = np.ones(k)
    sizes = np.asarray(sizes, dtype=np.float64)
    if sizes.shape != (k,) or np.any(sizes < 0):
        raise ValueError('Invalid complexity scores')
    if sizes.sum() == 0:
        sizes = np.ones(k)
    quota = (budget - k) * sizes / sizes.sum()
    extra = np.floor(quota).astype(int)
    remaining = budget - k - int(extra.sum())
    order = np.argsort(-(quota - extra), kind='stable')
    extra[order[:remaining]] += 1
    return extra + 1


def expand_relevance(relevance, allocation):
    return np.repeat(relevance, allocation, axis=1)


def random_mask(d, m, q, rng):
    mask = np.zeros((d, m), dtype=np.float32)
    for j in range(m):
        mask[rng.choice(d, size=q, replace=False), j] = 1
    return mask


@torch.no_grad()
def reconstruction_metrics(model, data, batch_size=256):
    """Deterministic mean-field one-step reconstruction; NOT log likelihood."""
    total_bce, total_mse, n = 0., 0., 0
    for batch in data.split(batch_size):
        p = model.visible_prob(model.hidden_prob(batch)).clamp(1e-7, 1 - 1e-7)
        total_bce += torch.nn.functional.binary_cross_entropy(p, batch, reduction='sum').item()
        total_mse += torch.square(p - batch).sum().item()
        n += batch.numel()
    return {'bce': total_bce / n, 'mse': total_mse / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mnist', default='data/mnist.npz')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--max-k', type=int, default=100)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--q', type=int, default=392)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output', default='results/v03')
    ap.add_argument('--reuse-topology', action='store_true')
    args = ap.parse_args()
    if args.n < 3 or args.hidden < 1:
        ap.error('Require n >= 3 and hidden >= 1')
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.mnist) as data:
        all_x = np.asarray(data['x_train'], dtype=np.float32)
    all_x = all_x.reshape(len(all_x), -1)
    if all_x.max() > 1:
        all_x /= 255.
    all_x = (all_x >= .5).astype(np.float32)
    if len(all_x) < args.n + 1:
        raise ValueError('Need more than n examples to reserve validation data')
    # Fixed split from official MNIST training data; official test remains untouched.
    perm = rng.permutation(len(all_x))
    train_idx = perm[:args.n]
    val_idx = perm[args.n:args.n + min(2000, len(all_x) - args.n)]
    x = all_x[train_idx]
    x_val = all_x[val_idx]
    cache = out / 'opf_cache.npz'
    start = time.perf_counter()
    if args.reuse_topology:
        if not cache.exists():
            raise FileNotFoundError(f'Cache not found: {cache}; run once without --reuse-topology')
        with np.load(cache) as c:
            if not np.array_equal(c['train_idx'], train_idx):
                raise ValueError('Cache training indices differ; do not reuse with another seed or n')
            if int(c['max_k']) != args.max_k:
                raise ValueError('Cache max_k mismatch')
            forest = Forest(c['predecessor'], c['root'])
            relevance, prototypes = edge_relevance(x, forest)
            best_k = int(c['best_k'])
        print('Reusing OPF forest from cache.')
    else:
        opf, forest, relevance, prototypes, _ = fit_opf_topology(x, args.max_k, args.q)
        best_k = getattr(opf, 'best_k', None)
        if best_k is None:
            best_k = getattr(opf, 'max_k', -1)
        best_k = int(best_k)
        np.savez_compressed(cache, train_idx=train_idx, max_k=args.max_k,
                            predecessor=forest.predecessor, root=forest.root, best_k=best_k)
    opf_seconds = time.perf_counter() - start
    k = len(prototypes)
    if args.hidden < k:
        raise ValueError(f'--hidden must be >= K={k}')
    sizes = np.array([(forest.root == r).sum() for r in prototypes], dtype=int)
    allocations = {'uniform': allocate(k, args.hidden),
                   'complexity': allocate(k, args.hidden, sizes)}
    masks = {'dense': np.ones((x.shape[1], args.hidden), dtype=np.float32),
             'random': random_mask(x.shape[1], args.hidden, args.q, np.random.default_rng(args.seed + 1))}
    for name, counts in allocations.items():
        masks['opf_' + name] = topq_mask(expand_relevance(relevance, counts), args.q)
    np.savez_compressed(out / 'topologies.npz', prototypes=prototypes, sizes=sizes,
                        relevance=relevance, **{f'allocation_{key}': val for key, val in allocations.items()},
                        **{f'mask_{key}': val for key, val in masks.items()})
    train = torch.from_numpy(x)
    val = torch.from_numpy(x_val)
    histories = {}
    # Reinitialize RNG for each model: identical initial weights and minibatch permutations.
    for name, mask in masks.items():
        torch.manual_seed(args.seed)
        model = MaskedBernoulliRBM(mask)
        history = []
        started = time.perf_counter()
        for epoch in range(args.epochs):
            order = torch.randperm(len(train))
            for ids in order.split(args.batch_size):
                model.cd1_step(train[ids], learning_rate=args.lr)
            train_metrics = reconstruction_metrics(model, train)
            val_metrics = reconstruction_metrics(model, val)
            history.append({'epoch': epoch + 1, 'train': train_metrics, 'validation': val_metrics})
            print(f'{name:15s} epoch={epoch + 1:3d} val_BCE={val_metrics["bce"]:.6f} val_MSE={val_metrics["mse"]:.6f}', flush=True)
        elapsed = time.perf_counter() - started
        torch.save(model.state_dict(), out / f'{name}_state.pt')
        histories[name] = {'active_edges': int(mask.sum()), 'training_seconds': elapsed,
                           'history': history}
    report = {'seed': args.seed, 'n_train': len(train), 'n_validation': len(val),
              'd': x.shape[1], 'max_k': args.max_k, 'best_k_reported': best_k,
              'K': k, 'M': args.hidden, 'q': args.q, 'tree_sizes': sizes.tolist(),
              'allocations': {name: a.tolist() for name, a in allocations.items()},
              'opf_seconds_this_run': opf_seconds, 'models': histories,
              'note': 'Validation BCE/MSE are deterministic mean-field one-step reconstructions; not NLL or AIS. Shared relevance may produce identical masks across hidden units.'}
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    print('\nSUMMARY')
    for name, entry in histories.items():
        v = entry['history'][-1]['validation']
        print(f'{name:15s} edges={entry["active_edges"]:6d} val_BCE={v["bce"]:.6f} val_MSE={v["mse"]:.6f}')
    print(f'Results saved to {out}')

if __name__ == '__main__':
    main()
