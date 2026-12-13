"""Minimal binary OPF-guided RBM. OPF training is supplied by the caller."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

@dataclass
class Forest:
    """predecessor[i] = -1 for roots, otherwise parent index; root[i] = root index."""
    predecessor: np.ndarray
    root: np.ndarray


def edge_relevance(x, forest, eps=1e-8):
    """Return d x K relevance and ordered root indices; fallback for singleton trees."""
    x = np.asarray(x, dtype=float)
    n, d = x.shape
    parent = np.asarray(forest.predecessor, dtype=int)
    roots = np.asarray(forest.root, dtype=int)
    if parent.shape != (n,) or roots.shape != (n,):
        raise ValueError('Forest arrays must have one entry per sample')
    if not np.all((parent == -1) | ((parent >= 0) & (parent < n))):
        raise ValueError('Invalid predecessor indices')
    if not np.all((roots >= 0) & (roots < n)):
        raise ValueError('Invalid root indices')
    unique = np.unique(roots)
    global_var = np.var(x, axis=0)
    global_s = np.mean((x[parent >= 0] - x[parent[parent >= 0]]) ** 2, axis=0) if np.any(parent >= 0) else global_var
    relevance = np.zeros((d, len(unique)), dtype=float)
    for j, r in enumerate(unique):
        child = np.where((roots == r) & (parent >= 0))[0]
        smoothness = np.mean((x[child] - x[parent[child]]) ** 2, axis=0) if len(child) else global_s
        relevance[:, j] = np.exp(-smoothness / (global_var + eps))
    return relevance, unique


def topq_mask(relevance, q):
    d, k = relevance.shape
    if not 1 <= q <= d:
        raise ValueError('q must be between 1 and d')
    mask = np.zeros((d, k), dtype=np.float32)
    # Stable tie breaking by feature index
    for j in range(k):
        idx = np.argsort(-relevance[:, j], kind='stable')[:q]
        mask[idx, j] = 1
    return mask


class MaskedBernoulliRBM(nn.Module):
    def __init__(self, mask):
        super().__init__()
        mask = torch.as_tensor(mask, dtype=torch.float32)
        d, k = mask.shape
        self.register_buffer('mask', mask)
        self.weight = nn.Parameter(torch.randn(d, k) * 0.01)
        self.visible_bias = nn.Parameter(torch.zeros(d))
        self.hidden_bias = nn.Parameter(torch.zeros(k))

    def hidden_prob(self, v):
        return torch.sigmoid(v @ (self.weight * self.mask) + self.hidden_bias)

    def visible_prob(self, h):
        return torch.sigmoid(h @ (self.weight * self.mask).T + self.visible_bias)

    @torch.no_grad()
    def cd1_step(self, v, learning_rate=0.01):
        """CD-1 with sampled hidden/visible states and mean-field statistics."""
        if not torch.all((v == 0) | (v == 1)):
            raise ValueError('Binary RBM expects 0/1 inputs')
        ph0 = self.hidden_prob(v)
        h0 = torch.bernoulli(ph0)
        pv1 = self.visible_prob(h0)
        v1 = torch.bernoulli(pv1)
        ph1 = self.hidden_prob(v1)
        batch = v.shape[0]
        delta = (v.T @ ph0 - v1.T @ ph1) / batch
        self.weight.add_(learning_rate * self.mask * delta)
        self.visible_bias.add_(learning_rate * (v - v1).mean(0))
        self.hidden_bias.add_(learning_rate * (ph0 - ph1).mean(0))
        return torch.mean((v - pv1) ** 2).item()
