"""v1.2 experimental SET-inspired adaptive sparse RBM baseline.

Maintains exactly q active edges per hidden unit (not an exact reproduction of
Mocanu et al.'s global SET algorithm). Fixed hyperparameters; no test tuning.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from opf_rbm import MaskedBernoulliRBM
from run_v03 import reconstruction_metrics
from run_v06 import prepare_data
from run_v09 import aggregate


def initial_mask(d, h, q, rng):
    mask = np.zeros((d, h), dtype=np.float32)
    for j in range(h):
        mask[rng.choice(d, size=q, replace=False), j] = 1.
    return mask


def rewire(model, fraction, rng):
    """Magnitude-prune and uniformly regrow per column, preserving exact degree."""
    m = model.mask.detach().cpu().numpy().copy()
    w = model.weight.detach().cpu().numpy()
    d, h = m.shape
    changed = 0
    for j in range(h):
        active = np.flatnonzero(m[:, j])
        count = min(len(active), max(0, int(round(len(active) * fraction))))
        if count == 0:
            continue
        # Stable tie break by feature index.
        to_remove = active[np.argsort(np.abs(w[active, j]), kind='stable')[:count]]
        m[to_remove, j] = 0.
        # Regrow from previously inactive edges; do not immediately reselect pruned edges.
        available = np.flatnonzero((m[:, j] == 0) & ~np.isin(np.arange(d), to_remove))
        if len(available) < count:
            raise ValueError('Not enough inactive edges for nontrivial rewiring')
        to_add = rng.choice(available, size=count, replace=False)
        m[to_add, j] = 1.
        with torch.no_grad():
            model.weight[to_remove, j] = 0.
            model.weight[to_add, j] = torch.as_tensor(rng.normal(0, .01, count), dtype=model.weight.dtype)
        changed += count
    with torch.no_grad():
        model.mask.copy_(torch.as_tensor(m, dtype=model.mask.dtype))
    return changed


def fit(train_x, val_x, mask, seed, epochs, batch_size, lr, fraction, rewire_every):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1701)
    model = MaskedBernoulliRBM(mask)
    history = []
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(train_x))
        for idx in order.split(batch_size):
            model.cd1_step(train_x[idx], learning_rate=lr)
        changed = 0
        if epoch % rewire_every == 0 and epoch < epochs:
            changed = rewire(model, fraction, rng)
        metric = reconstruction_metrics(model, val_x)
        history.append({'epoch':epoch, 'validation_bce':metric['bce'],
                        'validation_mse':metric['mse'], 'rewired_per_column':changed // mask.shape[1],
                        'edges':int(model.mask.sum().item())})
    return model, history


def write_csv(path, rows):
    if not rows: return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['fashion_mnist','emnist_balanced','mnist'], required=True)
    p.add_argument('--data')
    p.add_argument('--topology-root', default='results/v11')
    p.add_argument('--output-root', default='results/v12_set')
    p.add_argument('--seeds', type=int, nargs='+', default=[42,43,44,45,46])
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--q', type=int, default=392)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--rewire-fraction', type=float, default=.1)
    p.add_argument('--rewire-every', type=int, default=1)
    a = p.parse_args()
    if not (a.seeds and len(a.seeds)==len(set(a.seeds)) and a.hidden>0 and 0<a.q<784 and
            a.epochs>0 and a.batch_size>0 and a.lr>0 and 0<=a.rewire_fraction<1 and a.rewire_every>0):
        p.error('Invalid parameters')
    data = Path(a.data or ('data/mnist_with_test.npz' if a.dataset=='mnist' else f'data/{a.dataset}_with_test.npz'))
    x, test = prepare_data(data)
    if test is None: p.error('Independent test split required')
    out = Path(a.output_root)/a.dataset
    if (out/'all_final_results.csv').exists(): p.error('Output exists; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for seed in a.seeds:
        root = (Path('results/v042') if a.dataset=='mnist' else Path(a.topology_root)/a.dataset/'topologies')
        path = root/f'seed_{seed}'/'k_010'/'topology.npz'
        if not path.exists():
            p.error(f'Missing saved train/validation split: {path}')
        with np.load(path) as z:
            tr, va = z['train_idx'].copy(), z['val_idx'].copy()
        if len(set(tr).intersection(set(va))): raise ValueError('Overlapping train/validation indices')
        rng = np.random.default_rng(seed + 1)
        mask = initial_mask(784, a.hidden, a.q, rng)
        t0 = time.perf_counter()
        model, history = fit(torch.from_numpy(x[tr]), torch.from_numpy(x[va]), mask,
                             seed, a.epochs, a.batch_size, a.lr,
                             a.rewire_fraction, a.rewire_every)
        seconds = time.perf_counter()-t0
        metrics = reconstruction_metrics(model, torch.from_numpy(test))
        row = {'seed':seed,'model':'set_inspired','edges':int(model.mask.sum().item()),
               'validation_bce':history[-1]['validation_bce'],
               'validation_mse':history[-1]['validation_mse'],
               'test_bce':metrics['bce'],'test_mse':metrics['mse'],
               'training_seconds':seconds}
        rows.append(row)
        sd=out/f'seed_{seed}'; sd.mkdir(exist_ok=True)
        write_csv(sd/'history.csv',history)
        torch.save(model.state_dict(),sd/'set_inspired_final_state.pt')
        print('FINAL',row,flush=True)
        write_csv(out/'all_final_results.csv',rows)
        write_csv(out/'aggregate_summary.csv',aggregate(rows))
    (out/'configuration.json').write_text(json.dumps(vars(a),indent=2))

if __name__=='__main__': main()
