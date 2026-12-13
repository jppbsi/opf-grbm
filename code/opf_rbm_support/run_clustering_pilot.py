"""Paired pilot for partition methods under a common k-NN feature-score graph."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, SpectralClustering

from opf_rbm import topq_mask
from run_q_ablation import HIDDEN, opf_mask, run_model, write_csv
from run_v03 import allocate, expand_relevance
from run_v04 import select_regions
from run_v08 import mixture_scores
from run_v139 import data_array, filehash, indexhash, maskhash, validate_mask

Q = 392


def common_graph(x, k):
    dist = cdist(x, x, metric='sqeuclidean')
    np.fill_diagonal(dist, np.inf)
    neighbors = np.argsort(dist, axis=1, kind='stable')[:, :k].ravel()
    graph = csr_matrix((np.ones(len(neighbors)), (np.repeat(np.arange(len(x)), k),
                                                  neighbors)), shape=dist.shape)
    return graph.maximum(graph.T)


def canonical_labels(labels):
    return np.unique(labels, return_inverse=True)[1]


def common_mask(x, graph, labels, lam):
    groups, counts = np.unique(labels, return_counts=True)
    retained = groups >= 0
    groups, counts = groups[retained], counts[retained]
    u, v = graph.nonzero()
    edges = u < v
    u, v = u[edges], v[edges]
    global_var = x.var(axis=0, dtype=np.float64)
    edge_delta = (x[u] - x[v]).astype(np.float64) ** 2
    fallback = edge_delta.mean(axis=0)
    relevance = np.empty((x.shape[1], len(groups)))
    variance = np.empty_like(relevance)
    for j, group in enumerate(groups):
        within = (labels[u] == group) & (labels[v] == group)
        smooth = edge_delta[within].mean(axis=0) if within.any() else fallback
        relevance[:, j] = np.exp(-smooth / (global_var + 1e-8))
        weight = (counts[j] - 1) / (counts[j] - 1 + 10)
        variance[:, j] = weight * x[labels == group].var(axis=0, dtype=np.float64) + (1 - weight) * global_var
    selected = select_regions(counts, groups, HIDDEN)
    score = mixture_scores(relevance, variance, lam)[:, selected]
    return topq_mask(expand_relevance(score, allocate(len(selected), HIDDEN)), Q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--topology-root', type=Path, default=Path('results/v042'))
    parser.add_argument('--selection-root', type=Path, default=Path('results/v09'))
    parser.add_argument('--output', type=Path, default=Path('results/clustering_pilot'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = args.data_root / 'mnist_with_test.npz'
    x, test = data_array(data, 'x_train'), data_array(data, 'x_test')
    original, train, val, _ = opf_mask(args, 'mnist', x, args.seed, Q)
    x_train = x[train]
    choice = json.loads((args.selection_root / f'seed_{args.seed}' / 'selection.json').read_text())['opf_uniform']
    k, lam = int(choice['k']), float(choice['lambda'])
    topology = args.topology_root / f'seed_{args.seed}' / f'k_{k:03d}' / 'topology.npz'
    with np.load(topology) as saved:
        opf_labels = saved['root'].copy()
    count = len(np.unique(opf_labels))
    graph = common_graph(x_train, k)
    kmeans = KMeans(n_clusters=count, n_init=10, random_state=args.seed).fit_predict(x_train)
    spectral = SpectralClustering(
        n_clusters=count, affinity='precomputed', assign_labels='kmeans',
        n_init=10, random_state=args.seed,
    ).fit_predict(graph)
    masks = {'opf_forest_rigl': original}
    for model, labels in [('opf_knn_rigl', opf_labels), ('kmeans_rigl', kmeans),
                          ('spectral_rigl', spectral)]:
        if len(np.unique(labels)) != count:
            raise ValueError(f'{model} returned fewer than {count} groups')
        # OPF keeps its original root order. Other methods use cluster-label order.
        masks[model] = common_mask(x_train, graph, canonical_labels(labels), lam)

    bits = np.random.RandomState(42).randint(0, 784, size=(len(test), 8)).astype(np.int64)
    train_data, val_data = (torch.from_numpy(x[idx]) for idx in (train, val))
    digest = filehash(data)
    rows = []
    for model, mask in masks.items():
        validate_mask(mask, HIDDEN, Q)
        config = {
            'dataset': 'mnist', 'seed': args.seed, 'q': Q, 'model': model, 'k': k, 'lambda': lam,
            'clusters': count, 'data_sha256': digest, 'train_hash': indexhash(train),
            'validation_hash': indexhash(val), 'mask_hash': maskhash(mask),
            'protocol': 'clustering-common-knn-v1', 'threads': 2,
            'torch_version': str(torch.__version__), 'numpy_version': np.__version__,
        }
        rows.append(run_model(args.output / f'{model}.json', config, train_data, val_data, test, bits, mask))
    write_csv(args.output / 'comparison.csv', rows)


if __name__ == '__main__':
    main()
