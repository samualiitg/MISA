# MISA & MISA-CT

![tests](https://github.com/OWNER/REPO/actions/workflows/tests.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

A from-scratch NumPy/SciPy implementation of **Multidataset Independent
Subspace Analysis (MISA)**, plus **MISA-CT**, a cross-transformation
extension for quantifying and exploiting linkage between subspaces
recovered from different datasets/modalities.

> Replace `OWNER/REPO` in the badge URL above with your actual GitHub
> path once you've pushed this repo.

## What is MISA?

MISA jointly analyzes multiple datasets (e.g. different neuroimaging
modalities, or any group of related datasets) and learns one unmixing
matrix per dataset such that the resulting components can be grouped into
**subspaces**. Components within a subspace are allowed to be statistically
dependent; components across subspaces are (approximately) independent. A
subspace can live entirely within one dataset, or span several datasets.

Depending on how you define the subspace structure, MISA specializes to:

| Subspace structure | Recovers |
|---|---|
| Every component its own subspace, single dataset | classical **ICA** |
| One subspace per component index, linked across all datasets | **IVA** |
| Multi-component subspaces within a single dataset | **ISA** |
| Multi-component subspaces spanning datasets | multimodal / cross-dataset fusion |

This is a practical re-implementation based on the model described in:

> Silva, R. F., Plis, S. M., Adalı, T., Pattichis, M. S., & Calhoun, V. D.
> (2019/2021). *Multidataset Independent Subspace Analysis with Application
> to Multimodal Fusion.* IEEE Transactions on Image Processing.
> [arXiv:1911.04048](https://arxiv.org/abs/1911.04048)

**Honesty note:** the original paper uses the full multivariate Kotz
distribution family and a `fmincon`-based interior-point optimizer in
MATLAB (reference implementation: [rsilva8/MISA](https://github.com/rsilva8/MISA);
see also the newer [trendscenter/MISA-pytorch](https://github.com/trendscenter/MISA-pytorch)).
This repository is an independent, simplified re-implementation: it uses
the L2-spherically-symmetric special case of the Kotz family (a standard
practical choice for subspace/ISA models), and optimizes on the Stiefel
manifold with a projected-gradient method instead of `fmincon`. It also
implements the paper's *combinatorial optimization* idea as a greedy
local-search swap heuristic rather than the original algorithm. It is
meant to be a clear, hackable, dependency-light implementation of the core
ideas, not a drop-in numerical match for the reference MATLAB/PyTorch code.

## What is MISA-CT?

**MISA-CT (Cross-Transformation)** is this repository's name for a small
utility built on top of a fitted `MISA` model: for every subspace that
spans two datasets, it estimates an explicit linear map between the two
datasets' contribution to that subspace (both an orthogonal Procrustes
rotation and a general ridge-regularized affine map), and reports how much
variance each map explains (R²). This lets you:

- Quantify how tight a cross-modal link really is (not just that MISA
  *grouped* the components together, but how *linearly predictable* one
  side is from the other).
- Predict/translate one dataset's subspace scores directly from another's.

`MISA-CT` is **not** a name used in the original MISA papers — it's this
project's name for this add-on analysis, built in the same spirit as the
cross-modal-subspace evaluations used in follow-up MISA-based work (e.g.
MMIVA/MSIVA).

## Installation

```bash
git clone <your-repo-url> misa
cd misa
pip install -e .
# or, without installing:
pip install -r requirements.txt
```

Requires Python 3.9+, NumPy, and SciPy.

## Quick start

```python
from misa import MISA, SubspaceStructure, MISACT, simulate_misa_data

# Two datasets, 3 components each: components 0 & 1 are linearly linked
# across datasets (IVA-style), component 2 is private to each dataset.
dataset_sizes = [3, 3]
groups = [
    [0, 3],   # linked subspace (dataset0 comp0 <-> dataset1 comp0)
    [1, 4],   # linked subspace (dataset0 comp1 <-> dataset1 comp1)
    [2],      # private to dataset 0
    [5],      # private to dataset 1
]
structure = SubspaceStructure(groups=groups, dataset_sizes=dataset_sizes)

# Simulate data with a known ground truth (for testing/demoing).
X_list, A_list, S_true = simulate_misa_data(structure, n_samples=8000, seed=0)

# Fit MISA.
model = MISA(structure, eta=0.7, max_iter=500, combinatorial_every=50)
model.fit(X_list)
sources = model.sources_by_dataset()   # list of (n_components_m, n_samples)

# Fit MISA-CT to quantify/exploit the cross-dataset linkage.
ct = MISACT(model, ridge=1e-2)
ct.fit()
print(ct.summary())

# Predict dataset 1's linked source from dataset 0's.
Y0 = sources[0][[0], :]
Y1_pred = ct.predict(subspace_idx=0, from_dataset=0, to_dataset=1, Y_from=Y0)
```

Runnable end-to-end scripts:

```bash
python examples/simulate_and_run.py       # basic MISA fit + recovery check
python examples/cross_transform_demo.py   # MISA-CT cross-modal prediction demo
```

## Package layout

```
misa/
  core.py            MISA model: whitening, Stiefel-manifold optimization, fit/transform
  subspace.py         SubspaceStructure: defines component-to-subspace grouping (+ ICA/IVA/ISA factory helpers)
  losses.py            L2-spherically-symmetric subspace negative log-likelihood + gradient
  combinatorial.py     Greedy local-search reassignment of components to subspaces
  cross_transform.py   MISACT: cross-dataset transformation estimation on top of a fitted MISA model
  utils.py             Whitening, synthetic data simulation, MISI recovery metric
examples/
  simulate_and_run.py       Basic MISA fit on simulated data
  cross_transform_demo.py   MISA-CT cross-modal prediction demo
tests/
  test_misa.py
  test_cross_transform.py
```

## Identifiability caveat

Inside a subspace of dimension > 1, individual components are only
identifiable **up to an internal rotation**, not a 1-to-1 permutation (this
is inherent to ISA-type models, not a bug). Metrics like MISI that assume
1-to-1 source correspondence can look misleadingly poor for such
components even when the subspace as a whole is recovered correctly — see
the comments in `examples/simulate_and_run.py` for a concrete illustration.
Linearly-linked (IVA-style) subspaces, where each dataset contributes
exactly one component, remain fully identifiable and are what
`examples/cross_transform_demo.py` uses to demonstrate `MISA-CT`.

## Running tests

```bash
pip install -e ".[dev]"
pytest tests/
```

## License

MIT — see `LICENSE`.
