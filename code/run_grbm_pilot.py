"""Paired sparse-initialization comparison for fixed-variance grayscale GRBMs."""
import argparse
import csv
import gzip
from pathlib import Path
import struct
from time import perf_counter

import numpy as np
import torch

from rigl_rbm import rigl_rewire
from run_v03 import allocate, expand_relevance, random_mask
from run_v04 import fit_fixed_k, select_regions
from run_v06 import relevance_scores
from run_v08 import mixture_scores
from run_v140 import degree_preserving_shuffle
from opf_rbm import topq_mask

D, M, Q = 784, 128, 392
K_NN, MIX, SEED = 25, .4, 42
EPOCHS, BATCH, LR = 100, 128, .005


def images(file, n):
    with gzip.open(file, 'rb') as stream:
        if struct.unpack('>4I', stream.read(16)) != (2051, n, 28, 28):
            raise ValueError(f'Unexpected image dimensions: {file}')
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(n, D).astype(np.float32) / 255


class GaussianRBM:
    def __init__(self, mask, visible_bias):
        self.mask = torch.tensor(mask)
        self.weight = torch.randn(D, M) * .01 * self.mask
        self.visible = visible_bias.clone()
        self.hidden = torch.zeros(M)

    def ph(self, v):
        return torch.sigmoid(v @ (self.weight * self.mask) + self.hidden)

    def mean(self, h):
        return self.visible + h @ (self.weight * self.mask).T

    def chain(self, v):
        p0 = self.ph(v)
        mean = self.mean(torch.bernoulli(p0))
        v1 = mean + torch.randn_like(mean)
        p1 = self.ph(v1)
        return (v.T @ p0 - v1.T @ p1) / len(v), (v-v1).mean(0), (p0-p1).mean(0)


def rmse(model, data, scale):
    squared = sum((x-model.mean(model.ph(x))).square().sum().item() for x in data.split(256))
    return (squared / data.numel()) ** .5 * scale


@torch.no_grad()
def continuous_pll(model, data, scale):
    """Mean log conditional density in original intensity units (nats/pixel)."""
    rng = np.random.default_rng(2027)
    coordinates = torch.from_numpy(rng.integers(data.shape[1], size=len(data)))
    weight = (model.weight * model.mask).double()
    visible = model.visible.double()
    hidden = model.hidden.double()
    rules = {}
    for order in (16, 32, 64, 128, 256):
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        rules[order] = (torch.from_numpy(np.sqrt(2) * nodes),
                        torch.from_numpy(np.log(weights) - .5 * np.log(np.pi)))

    total = 0.
    for batch, selected in zip(data.split(256), coordinates.split(256)):
        batch = batch.double()
        pixel = batch.gather(1, selected[:, None]).squeeze(1)
        w = weight[selected]
        center = visible[selected]
        shifted = pixel - center
        logits = batch @ weight + hidden

        # Substitute the selected pixel by the mean of its Gaussian base factor.
        base_logits = logits - shifted[:, None] * w
        previous = None
        for nodes, log_weights in rules.values():
            hidden_term = torch.nn.functional.softplus(
                base_logits[:, None, :] + nodes[None, :, None] * w[:, None, :]
            ).sum(dim=2)
            normalization = torch.logsumexp(hidden_term + log_weights, dim=1)
            if previous is not None and (normalization - previous).abs().max() < 1e-7:
                break
            previous = normalization
        else:
            raise FloatingPointError('Continuous PLL quadrature did not converge')

        numerator = torch.nn.functional.softplus(logits).sum(dim=1)
        log_conditional = (numerator - normalization - .5 * shifted.square()
                           - .5 * np.log(2 * np.pi) - np.log(scale))
        total += log_conditional.sum().item()
    return total / len(data)


def train_epoch(model, train):
    for ids in torch.randperm(len(train)).split(BATCH):
        w, a, b = model.chain(train[ids])
        model.weight.add_(LR * w * model.mask)
        model.visible.add_(LR * a)
        model.hidden.add_(LR * b)


def fit(train, val, mask, scale, seed):
    torch.manual_seed(seed)
    model = GaussianRBM(mask, train.mean(0))
    history = []
    for epoch in range(1, EPOCHS + 1):
        train_epoch(model, train)
        rewired = 0
        if epoch % 5 == 0 and epoch <= 90:
            grad = sum(model.chain(batch)[0] * len(batch) for batch in train.split(BATCH)) / len(train)
            rewired = rigl_rewire(model, grad, .01)
        assert torch.all(model.mask.sum(0) == Q)
        value = rmse(model, val, scale)
        if not np.isfinite(value):
            raise FloatingPointError(f'Non-finite RMSE at epoch {epoch}')
        history.append({'epoch': epoch, 'validation_rmse': value, 'rewired_edges': rewired})
    return model, history


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--n-train', type=int, choices=(2000, 5000, 10000), default=2000)
    parser.add_argument('--dataset', choices=('mnist', 'fashion_mnist', 'emnist_balanced'),
                        default='fashion_mnist')
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--fast-replay', action='store_true')
    parser.add_argument('--reconstruction-panel', action='store_true')
    args = parser.parse_args()
    if args.fast_replay:
        from fast_opf_replay import enable_exact_replay
        enable_exact_replay()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    train_count, test_count = (112800, 18800) if args.dataset == "emnist_balanced" else (60000, 10000)
    all_train = images(args.train, train_count)
    order = np.random.default_rng(args.seed).permutation(len(all_train))
    train_ids = np.concatenate((order[:2000], order[4000:args.n_train + 2000]))
    original = all_train[train_ids]
    center, scale = float(original.mean()), float(original.std())
    x = (original-center)/scale
    train, val = torch.from_numpy(x), torch.from_numpy((all_train[order[2000:4000]]-center)/scale)

    start = perf_counter()
    forest, _, roots = fit_fixed_k(x, K_NN)
    scores = relevance_scores(x, forest, roots, shrinkage=10)
    counts = np.array([np.count_nonzero(forest.root == root) for root in roots])
    chosen = select_regions(counts, roots, M)
    combined = mixture_scores(scores['original'], scores['variance'], MIX)[:, chosen]
    opf = topq_mask(expand_relevance(combined, allocate(len(chosen), M)), Q)
    opf_seconds = perf_counter() - start
    start = perf_counter()
    shuffled, _ = degree_preserving_shuffle(opf, args.seed)
    shuffle_seconds = perf_counter() - start
    assert np.array_equal(opf.sum(0), shuffled.sum(0))
    assert np.array_equal(opf.sum(1), shuffled.sum(1))
    start = perf_counter()
    random = random_mask(D, M, Q, np.random.default_rng(args.seed + 1))
    random_seconds = perf_counter() - start
    opf_groups = len(roots)
    mask_seconds = np.array([random_seconds, opf_seconds, opf_seconds + shuffle_seconds])
    models = {}
    for name, mask in [('rigl', random), ('opf_rigl', opf), ('opf_shuffled_rigl', shuffled)]:
        models[name], hist = fit(train, val, mask, scale, args.seed)
        save_csv(args.output/f'{name}_history.csv', hist)
        print(name, hist[-1], flush=True)

    test = torch.from_numpy((images(args.test, test_count)-center)/scale)
    if args.reconstruction_panel:
        indices = np.random.default_rng(2027).choice(len(test), size=8, replace=False)
        inputs = test[indices]
        reconstructions = {
            name: (model.mean(model.ph(inputs)) * scale + center).numpy()
            for name, model in models.items()
        }
        np.savez_compressed(args.output / 'reconstruction_panel.npz', indices=indices,
                            original=(inputs * scale + center).numpy(), **reconstructions)
    save_csv(args.output/'summary.csv', [
        {'method': name, 'seed': args.seed, 'k': K_NN, 'lambda': MIX,
         'opf_groups': opf_groups, 'q': Q, 'n_train': args.n_train,
         'mask_seconds': seconds, 'test_rmse': rmse(model, test, scale),
         'test_pll_nats_per_pixel': continuous_pll(model, test, scale)}
        for (name, model), seconds in zip(models.items(), mask_seconds)
    ])


if __name__ == '__main__':
    main()
