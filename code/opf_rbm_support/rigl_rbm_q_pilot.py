"""RigL-inspired sparse Bernoulli RBM: magnitude pruning, CD-1 gradient regrowth.

This is an adaptation, not a faithful reproduction of the original RigL schedule.
"""
from fractions import Fraction

import numpy as np
import torch
from opf_rbm import MaskedBernoulliRBM

@torch.no_grad()
def cd1_step_with_dense_gradient(model, v, learning_rate=0.01):
    """Perform the same CD-1 update as MaskedBernoulliRBM and return full CD gradient.

    The dense gradient is computed from the same sampled CD chain as the update.
    Inactive connections are never updated except when subsequently activated.
    """
    if not torch.all((v == 0) | (v == 1)):
        raise ValueError('Binary RBM expects 0/1 inputs')
    ph0 = model.hidden_prob(v)
    h0 = torch.bernoulli(ph0)
    pv1 = model.visible_prob(h0)
    v1 = torch.bernoulli(pv1)
    ph1 = model.hidden_prob(v1)
    gradient = (v.T @ ph0 - v1.T @ ph1) / v.shape[0]
    model.weight.add_(learning_rate * model.mask * gradient)
    model.visible_bias.add_(learning_rate * (v - v1).mean(0))
    model.hidden_bias.add_(learning_rate * (ph0 - ph1).mean(0))
    return gradient

def cumulative_rewire_count(degree, fraction, update):
    """Integer quota for this one-based update, carrying its remainder forward."""
    target = degree * Fraction(str(fraction))
    return int(update * target) - int((update - 1) * target)


@torch.no_grad()
def rigl_rewire(model, dense_gradient, fraction, *, update=None):
    """Per-hidden-unit prune and grow, preserving exact degree and disjoint positions."""
    if not 0 <= fraction < 1:
        raise ValueError('fraction must be in [0, 1)')
    if dense_gradient.shape != model.weight.shape:
        raise ValueError('gradient shape mismatch')
    mask = model.mask
    weights = model.weight
    count_total = 0
    for j in range(mask.shape[1]):
        active = torch.where(mask[:, j] > 0)[0]
        count = (
            int(round(active.numel() * fraction)) if update is None
            else cumulative_rewire_count(active.numel(), fraction, update)
        )
        if count == 0:
            continue
        inactive = torch.where(mask[:, j] == 0)[0]
        if inactive.numel() < count:
            raise ValueError('insufficient inactive edges')
        # Deterministic tie-breaking by feature index (torch stable sorting).
        pruned = active[torch.argsort(weights[active, j].abs(), stable=True)[:count]]
        grown = inactive[torch.argsort(dense_gradient[inactive, j].abs(), descending=True, stable=True)[:count]]
        mask[pruned, j] = 0
        mask[grown, j] = 1
        weights[pruned, j] = 0
        weights[grown, j] = 0  # standard zero initialization for gradient-grown connections
        count_total += count
    return count_total


def fit_rigl(train_x, val_x, mask, seed, epochs=100, batch_size=128,
             lr=0.01, fraction=0.05, every=5, freeze_last=10, *, cumulative_quota=False):
    from run_v03 import reconstruction_metrics
    if not (epochs > 0 and batch_size > 0 and lr > 0 and every > 0 and 0 <= freeze_last < epochs):
        raise ValueError('Invalid training parameters')
    torch.manual_seed(seed)
    model = MaskedBernoulliRBM(mask)
    history = []
    if cumulative_quota:
        initial_degrees = model.mask.sum(dim=0).clone()
    for epoch in range(1, epochs + 1):
        last_gradient = None
        for indices in torch.randperm(len(train_x)).split(batch_size):
            last_gradient = cd1_step_with_dense_gradient(model, train_x[indices], lr)
        changed = 0
        if epoch % every == 0 and epoch <= epochs - freeze_last and epoch < epochs:
            # Full training-set CD gradient estimate, not just the final minibatch.
            # Evaluated without changing weights; consumes RNG consistently.
            total = torch.zeros_like(model.weight)
            n = 0
            with torch.no_grad():
                for indices in torch.arange(len(train_x)).split(batch_size):
                    batch = train_x[indices]
                    ph0 = model.hidden_prob(batch)
                    h0 = torch.bernoulli(ph0)
                    v1 = torch.bernoulli(model.visible_prob(h0))
                    ph1 = model.hidden_prob(v1)
                    total += batch.T @ ph0 - v1.T @ ph1
                    n += len(batch)
            changed = rigl_rewire(
                model, total / n, fraction,
                update=epoch // every if cumulative_quota else None,
            )
        metrics = reconstruction_metrics(model, val_x)
        if cumulative_quota:
            degrees = model.mask.sum(dim=0)
            if not torch.equal(degrees, initial_degrees):
                raise AssertionError(f'Hidden degree changed at epoch {epoch}')
        history.append({'epoch': epoch, 'validation_bce': metrics['bce'],
                        'validation_mse': metrics['mse'], 'rewired_edges': changed,
                        'edges': int(model.mask.sum().item())})
    return model, history
