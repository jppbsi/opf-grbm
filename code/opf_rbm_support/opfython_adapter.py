"""OPFython adapter; requires a locally installed OPFython package.

The adapter intentionally validates the forest rather than silently assuming
that node identifiers are positional indices. Compatible with node.pred or
node.predecessor where these are positional indices (as in classic OPFython).
"""
import numpy as np
from opf_rbm import Forest, edge_relevance, topq_mask, MaskedBernoulliRBM


def forest_from_opf(model, n_samples):
    graph = getattr(model, 'subgraph', None)
    nodes = getattr(graph, 'nodes', None)
    if nodes is None or len(nodes) != n_samples:
        raise ValueError('Expected model.subgraph.nodes in training-row order')
    parent = []
    for node in nodes:
        value = getattr(node, 'pred', None)
        if value is None:
            value = getattr(node, 'predecessor', None)
        if value is None:
            raise ValueError('Node lacks pred/predecessor; inspect installed OPFython API')
        parent.append(int(value))
    parent = np.asarray(parent, dtype=np.int64)
    n = len(parent)
    if np.any((parent < -1) | (parent >= n)):
        raise ValueError('Predecessor values are not positional training indices')
    roots = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        path, visited, u = [], set(), i
        while roots[u] < 0 and parent[u] != -1:
            if u in visited:
                raise ValueError('Cycle detected in OPF predecessor forest')
            visited.add(u)
            path.append(u)
            u = int(parent[u])
        root = int(roots[u]) if roots[u] >= 0 else u
        roots[u] = root
        for v in path:
            roots[v] = root
    for i, p in enumerate(parent):
        if p >= 0 and roots[i] != roots[p]:
            raise ValueError('Inconsistent tree roots')
    return Forest(predecessor=parent, root=roots)


def fit_opf_topology(x, max_k=100, q=392, distance='log_squared_euclidean'):
    """Fit unsupervised OPF on training data only; return model and topology."""
    from opfython.models import UnsupervisedOPF
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 3:
        raise ValueError('Expected training matrix with >=3 rows')
    if not np.all((x == 0) | (x == 1)):
        raise ValueError('Expected binarized features')
    if not (1 <= max_k < x.shape[0]):
        raise ValueError('Require 1 <= max_k < number of samples')
    model = UnsupervisedOPF(min_k=1, max_k=max_k, distance=distance)
    model.fit(x)
    forest = forest_from_opf(model, len(x))
    relevance, prototypes = edge_relevance(x, forest)
    mask = topq_mask(relevance, q)
    return model, forest, relevance, prototypes, mask
