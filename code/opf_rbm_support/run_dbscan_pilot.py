"""Select DBSCAN on validation BCE and evaluate its shared-graph RBM mask."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from run_clustering_pilot import Q, common_graph, common_mask
from run_q_ablation import HIDDEN, opf_mask, run_model, write_csv
from run_v04 import train as fit_static
from run_v139 import data_array, filehash, indexhash, maskhash, validate_mask

MIN_SAMPLES = (3, 5, 10, 15)
QUANTILES = (.10, .25, .40, .55, .70, .85, .95)
SEARCH_EPOCHS = 30


def select_mask(x, graph, lam, train_x, val_x, seed):
    distances = NearestNeighbors(n_neighbors=max(MIN_SAMPLES)).fit(x).kneighbors(x)[0]
    best, rows = None, []
    for m in MIN_SAMPLES:
        # The query includes each point itself, as does DBSCAN's min_samples.
        radii = np.unique(np.quantile(distances[:, m - 1], QUANTILES, method='nearest'))
        for radius in radii[radii > 0]:
            # Include points at exactly the selected distance despite roundoff.
            eps = float(radius) + 1e-10
            labels = DBSCAN(eps=eps, min_samples=m, metric='euclidean').fit_predict(x)
            groups = len(np.unique(labels[labels >= 0]))
            noise = float(np.mean(labels < 0))
            row = {'min_samples': m, 'eps': eps, 'groups': groups,
                   'noise_fraction': noise, 'validation_bce': '', 'validation_mse': ''}
            if groups >= 2:
                mask = common_mask(x, graph, labels, lam)
                _, history = fit_static(mask, train_x, val_x, SEARCH_EPOCHS, 128, .01, seed)
                row.update(validation_bce=history[-1]['bce'], validation_mse=history[-1]['mse'])
                key = (row['validation_bce'], noise, m, eps)
                if best is None or key < best[0]:
                    best = (key, mask, row)
            rows.append(row)
            print(row, flush=True)
    return rows, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--topology-root', type=Path, default=Path('results/v042'))
    parser.add_argument('--selection-root', type=Path, default=Path('results/v09'))
    parser.add_argument('--output', type=Path, default=Path('results/dbscan_pilot'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = args.data_root / 'mnist_with_test.npz'
    x = data_array(data, 'x_train')
    _, training, validation, source = opf_mask(args, 'mnist', x, args.seed, Q)
    k, lam = int(source['k']), float(source['lambda'])
    x_train = x[training]
    train_x, val_x = (torch.from_numpy(x[idx]) for idx in (training, validation))
    graph = common_graph(x_train, k)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, best = select_mask(x_train, graph, lam, train_x, val_x, args.seed)
    write_csv(args.output / 'validation_search.csv', rows)
    if best is None:
        raise ValueError('The DBSCAN grid produced no partitions with at least two groups')
    _, mask, choice = best
    validate_mask(mask, HIDDEN, Q)
    test = data_array(data, 'x_test')
    bits = np.random.RandomState(42).randint(0, 784, size=(len(test), 8)).astype(np.int64)
    config = {
        'dataset': 'mnist', 'seed': args.seed, 'q': Q, 'model': 'dbscan_rigl',
        'k': k, 'lambda': lam, 'dbscan': choice, 'data_sha256': filehash(data),
        'train_hash': indexhash(training), 'validation_hash': indexhash(validation),
        'mask_hash': maskhash(mask), 'protocol': 'dbscan-common-knn-v1', 'threads': 2,
        'torch_version': str(torch.__version__), 'numpy_version': np.__version__,
    }
    result = run_model(args.output / 'dbscan_rigl.json', config, train_x, val_x, test, bits, mask)
    write_csv(args.output / 'comparison.csv', [{**result, **choice}])
    print('Selected DBSCAN:', choice)


if __name__ == '__main__':
    main()
