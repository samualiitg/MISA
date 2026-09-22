"""Utility functions: whitening, synthetic data generation, evaluation metrics."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def whiten(X: np.ndarray, n_components: int | None = None, eps: float = 1e-8):
    """PCA-whiten a (features x samples) data matrix.

    Returns
    -------
    Z : ndarray, shape (n_components, n_samples)
        Whitened data with (approximately) identity sample covariance.
    whitening_matrix : ndarray, shape (n_components, n_features)
        Matrix such that ``Z = whitening_matrix @ (X - mean)``.
    mean : ndarray, shape (n_features, 1)
    """
    X = np.asarray(X, dtype=float)
    d, n = X.shape
    mean = X.mean(axis=1, keepdims=True)
    Xc = X - mean

    cov = (Xc @ Xc.T) / n
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    k = n_components if n_components is not None else d
    eigvals_k = np.clip(eigvals[:k], eps, None)
    eigvecs_k = eigvecs[:, :k]

    whitening_matrix = (eigvecs_k / np.sqrt(eigvals_k)).T  # (k, d)
    Z = whitening_matrix @ Xc
    return Z, whitening_matrix, mean


def random_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random n x n orthogonal matrix (Haar measure) via QR."""
    A = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    return Q


def simulate_misa_data(
    structure,
    n_samples: int = 5000,
    seed: int | None = 0,
    link_noise_std: float = 0.15,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Simulate synthetic multi-dataset data with a known subspace structure.

    Sources are placed at their correct *global* index (dataset-contiguous,
    matching ``SubspaceStructure``'s indexing), then each dataset's block of
    sources is mixed with an independent random invertible matrix. Two
    generative patterns are used depending on the group, so that both
    "MISA" and "MISA-CT" style examples have a meaningful ground truth:

    - **IVA-style linked subspace**: a cross-dataset group that contributes
      *exactly one* component per dataset (e.g. ``[[comp_k of dataset A,
      comp_k of dataset B], ...]``, as produced by
      ``SubspaceStructure.iva``) is generated as a shared heavy-tailed
      latent plus small independent per-dataset noise. This gives a
      genuinely (near-)linear cross-dataset relationship, which is what
      ``MISACT`` is designed to recover and quantify.
    - **ISA-style subspace** (single-dataset, or a cross-dataset group
      contributing more than one component from some dataset): generated
      as a shared random radius times an independent random direction on
      the unit sphere (an L2-spherically-symmetric / "Kotz-like"
      generator). This couples the components' *magnitude* without a
      linear relationship, matching the identifiability of a general
      multi-dimensional MISA/ISA subspace (components are only
      identifiable up to an internal rotation, not a linear map to
      another dataset).

    Parameters
    ----------
    structure : SubspaceStructure
        Defines both the dataset sizes and the (possibly cross-dataset)
        subspace grouping to simulate.
    n_samples : int
        Number of samples to generate.
    seed : int or None
        RNG seed.
    link_noise_std : float
        Standard deviation of the per-dataset noise added around the
        shared latent for IVA-style linked subspaces (smaller = tighter
        cross-dataset linkage).

    Returns
    -------
    X_list : list of ndarray
        Observed (mixed) data per dataset, each shaped
        (dataset_sizes[m], n_samples).
    A_list : list of ndarray
        Ground-truth mixing matrices per dataset.
    S : ndarray, shape (sum(dataset_sizes), n_samples)
        Ground-truth sources in *global* index order (dataset-contiguous),
        i.e. ``S[i]`` corresponds to the same global index ``i`` used by
        ``structure``.
    """
    rng = np.random.default_rng(seed)
    total = structure.n_total
    S = np.zeros((total, n_samples))

    for k, group in enumerate(structure.groups):
        datasets_here = structure.datasets_in_subspace(k)
        counts = {m: sum(1 for idx in group if structure.dataset_of(idx) == m) for m in datasets_here}
        is_iva_style = len(datasets_here) > 1 and all(c == 1 for c in counts.values())

        if is_iva_style:
            latent = rng.laplace(loc=0.0, scale=1.0, size=n_samples)
            for idx in group:
                noise = rng.normal(0.0, link_noise_std, size=n_samples)
                S[idx, :] = latent + noise
        else:
            size = len(group)
            # Direction: uniform on the unit sphere in R^size.
            directions = rng.standard_normal((size, n_samples))
            directions /= np.linalg.norm(directions, axis=0, keepdims=True) + 1e-12
            # Radius: heavy-tailed (Laplace-like via Gamma(shape<1)) so the
            # subspace is super-Gaussian -- this is what makes sources
            # within a subspace statistically dependent while remaining
            # uncorrelated under an L2-symmetric law.
            radius = rng.gamma(shape=0.7, scale=2.0, size=n_samples)
            S[group, :] = directions * radius  # place at correct global rows

    # Mix per dataset with an independent random invertible matrix.
    X_list = []
    A_list = []
    doffset = 0
    for size in structure.dataset_sizes:
        S_m = S[doffset:doffset + size, :]
        A = rng.standard_normal((size, size))
        # ensure well-conditioned
        while np.linalg.cond(A) > 50:
            A = rng.standard_normal((size, size))
        X_m = A @ S_m
        X_list.append(X_m)
        A_list.append(A)
        doffset += size

    return X_list, A_list, S


def misi_score(A_true: np.ndarray, W_est: np.ndarray) -> float:
    """Moreau-style Inter-Symbol Interference (MISI) index.

    Measures how close ``W_est @ A_true`` is to a scaled permutation matrix
    (perfect recovery up to scale/permutation gives a score near 0).
    Lower is better; values below ~0.1 typically indicate successful
    recovery.
    """
    G = np.abs(W_est @ A_true)
    n = G.shape[0]
    row_term = ((G.sum(axis=1) / (G.max(axis=1) + 1e-12)) - 1).sum()
    col_term = ((G.sum(axis=0) / (G.max(axis=0) + 1e-12)) - 1).sum()
    return (row_term + col_term) / (2 * n * (n - 1)) if n > 1 else 0.0
