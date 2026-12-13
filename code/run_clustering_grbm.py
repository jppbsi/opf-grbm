"""Compare four partitions with shared-graph feature scoring for grayscale GRBMs."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN, KMeans, SpectralClustering
from sklearn.neighbors import NearestNeighbors
import torch

from run_clustering_pilot import common_graph, common_mask
from run_dbscan_pilot import MIN_SAMPLES, QUANTILES, SEARCH_EPOCHS
from run_grbm_pilot import (
    GaussianRBM, K_NN, MIX, Q, continuous_pll, fit, fit_fixed_k, images, rmse,
    save_csv, train_epoch,
)

DATASETS = {
    'fashion_mnist': ('data', 60000, 10000),
    'mnist': ('mnist_data', 60000, 10000),
    'emnist_balanced': ('emnist_data', 112800, 18800),
}


def select_dbscan(x, graph, train, val, scale, seed):
    distances = NearestNeighbors(n_neighbors=max(MIN_SAMPLES)).fit(x).kneighbors(x)[0]
    best, rows, cached = None, [], {}
    for minimum in MIN_SAMPLES:
        radii = np.unique(np.quantile(distances[:, minimum - 1], QUANTILES, method='nearest'))
        for radius in radii[radii > 0]:
            eps = float(radius) + 1e-10
            partition = DBSCAN(eps=eps, min_samples=minimum, metric='euclidean').fit_predict(x)
            groups = len(np.unique(partition[partition >= 0]))
            noise = float(np.mean(partition < 0))
            row = {'min_samples': minimum, 'eps': eps, 'groups': groups,
                   'noise_fraction': noise, 'validation_rmse': ''}
            if groups >= 2:
                mask = common_mask(x, graph, partition, MIX)
                key = mask.tobytes()
                if key not in cached:
                    torch.manual_seed(seed)
                    model = GaussianRBM(mask, train.mean(0))
                    for _ in range(SEARCH_EPOCHS):
                        train_epoch(model, train)
                    cached[key] = rmse(model, val, scale)
                value = cached[key]
                if not np.isfinite(value):
                    raise FloatingPointError('Non-finite DBSCAN validation RMSE')
                row['validation_rmse'] = value
                rank = (value, noise, minimum, eps)
                if best is None or rank < best[0]:
                    best = (rank, mask, row)
            rows.append(row)
    if best is None:
        raise RuntimeError('No valid DBSCAN candidate with at least two groups')
    return rows, best[1], best[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)

    folder, train_count, test_count = DATASETS[args.dataset]
    raw = images(args.work / folder / 'train.gz', train_count)
    ids = np.random.default_rng(args.seed).permutation(train_count)
    original = raw[ids[:2000]]
    center, scale = float(original.mean()), float(original.std())
    x = (original - center) / scale
    train, val = torch.from_numpy(x), torch.from_numpy((raw[ids[2000:4000]] - center) / scale)
    forest, _, roots = fit_fixed_k(x, K_NN)
    groups = len(roots)
    graph = common_graph(x, K_NN)
    kmeans = KMeans(n_clusters=groups, init='k-means++', n_init=10, max_iter=300,
                    tol=1e-4, algorithm='lloyd', random_state=args.seed).fit_predict(x)
    spectral = SpectralClustering(n_clusters=groups, eigen_solver='arpack', eigen_tol='auto',
                                 affinity='precomputed', assign_labels='kmeans', n_init=10,
                                 random_state=args.seed).fit_predict(graph)
    candidates, dbscan, selection = select_dbscan(x, graph, train, val, scale, args.seed)
    save_csv(args.output / 'dbscan_search.csv', candidates)
    models = {}
    metadata = {}
    variants = [
        ('opf_knn_rigl', common_mask(x, graph, forest.root, MIX), groups, 0.),
        ('kmeans_rigl', common_mask(x, graph, kmeans, MIX), len(np.unique(kmeans)), 0.),
        ('spectral_rigl', common_mask(x, graph, spectral, MIX), len(np.unique(spectral)), 0.),
        ('dbscan_rigl', dbscan, selection['groups'], selection['noise_fraction']),
    ]
    for method, mask, count, noise in variants:
        if not np.all(mask.sum(axis=0) == Q):
            raise AssertionError(f'Unexpected mask degree for {method}')
        if method != 'dbscan_rigl' and count != groups:
            raise RuntimeError(f'{method} returned {count} groups, expected {groups}')
        models[method], history = fit(train, val, mask, scale, args.seed)
        metadata[method] = (count, noise)
        save_csv(args.output / f'{method}_history.csv', history)
        print(method, history[-1], flush=True)

    test = torch.from_numpy((images(args.work / folder / 'test.gz', test_count) - center) / scale)
    results = []
    for method, model in models.items():
        count, noise = metadata[method]
        is_dbscan = method == 'dbscan_rigl'
        results.append({
            'dataset': args.dataset, 'seed': args.seed, 'method': method,
            'groups': count, 'noise_fraction': noise,
            'min_samples': selection['min_samples'] if is_dbscan else '',
            'eps': selection['eps'] if is_dbscan else '',
            'test_rmse': rmse(model, test, scale),
            'test_pll_nats_per_pixel': continuous_pll(model, test, scale),
        })
    save_csv(args.output / 'summary.csv', results)


if __name__ == '__main__':
    main()
