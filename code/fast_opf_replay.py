"""Compile OPFython's exact nearest-neighbor search for experiment replay."""
from functools import wraps

import numpy as np
from numba import njit
from opfython.math.distance import log_squared_euclidean_distance
from opfython.subgraphs.knn import KNNSubgraph
from opfython.utils import constants


@njit(cache=True)
def nearest(features, k):
    n = len(features)
    indices = np.empty((n, k), dtype=np.int64)
    distances = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        best = distances[i]
        neighbors = indices[i]
        best[:] = constants.FLOAT_MAX
        for j in range(n):
            if i == j:
                continue
            distance = log_squared_euclidean_distance(features[i], features[j])
            pos = k
            while pos > 0 and distance < best[pos - 1]:
                if pos < k:
                    best[pos] = best[pos - 1]
                    neighbors[pos] = neighbors[pos - 1]
                pos -= 1
            if pos < k:
                best[pos] = distance
                neighbors[pos] = j
    return indices, distances


def enable_exact_replay():
    original = KNNSubgraph.create_arcs

    @wraps(original)
    def create_arcs(self, k, distance_function, pre_computed_distance=False, pre_distances=None):
        if pre_computed_distance or distance_function is not log_squared_euclidean_distance:
            return original(self, k, distance_function, pre_computed_distance, pre_distances)
        if getattr(self, '_replay_neighbor_k', None) != k:
            features = np.stack([node.features for node in self.nodes])
            self._replay_neighbor_data = nearest(features, k)
            self._replay_neighbor_k = k
        indices, distances = self._replay_neighbor_data
        self.destroy_arcs()
        max_distances = distances.max(axis=0)
        self.density = float(max_distances.max())
        if self.density < 0.00001:
            self.density = 1.0
        for node, neighbors, values in zip(self.nodes, indices, distances):
            node.radius = float(values[-1])
            node.n_plateaus = 0
            node.adjacency.extend(neighbors.tolist())
        return max_distances

    KNNSubgraph.create_arcs = create_arcs
