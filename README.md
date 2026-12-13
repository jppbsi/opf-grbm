# Optimum-Path Forest-Guided Sparse Initialization of Gaussian–Bernoulli Restricted Boltzmann Machines

João Paulo Papa and Kelton Augusto Pontara da Costa · São Paulo State University (UNESP)

This repository contains experiment code, test metrics and figures for OPF-guided sparse GRBMs on Fashion-MNIST, MNIST and EMNIST Balanced.

## Repository layout

- `code/` — training and analysis scripts plus the OPF-RBM routines they reuse.
- `docs/` — static GitHub Pages site, paper figures and downloadable CSV results.
- `docs/results/` — training-size, continuous PLL and clustering results.

## Reproduce a Fashion-MNIST run

Use Python 3 and a PyTorch installation appropriate for your platform. The experiments used PyTorch 2.15.0 CPU and OPFython 2.0.1. Install the other dependencies with `python -m pip install numpy scipy scikit-learn matplotlib numba opfython==2.0.1`.

Download the official Fashion-MNIST training and test images in compressed IDX format and place them at the paths below. The run uses 2,000 training examples and seed 43. It produces test RMSE and continuous PLL for the random, OPF and shuffled OPF masks.

```bash
PYTHONPATH="$PWD/code/opf_rbm_support" python code/run_grbm_pilot.py \
  --dataset fashion_mnist --seed 43 --n-train 2000 \
  --train data/train-images-idx3-ubyte.gz \
  --test data/t10k-images-idx3-ubyte.gz \
  --output runs/fashion-mnist-2000-43
```

The supported dataset identifiers are `fashion_mnist`, `mnist` and `emnist_balanced`. Use the original grayscale IDX files for each dataset. For comparisons between clustering methods, run `python code/run_clustering_grbm.py --help` with the same `PYTHONPATH` to see the inputs.

## GitHub Pages

In the repository settings, under **Pages**, select **Deploy from a branch**, then **main** and **/docs**.
