"""
MISA subspace loss.

Each subspace k of dimension r_k is modeled with an L2-spherically-symmetric
density (a practical, widely-used special case of the Kotz distribution
family used in the original MISA paper):

    p(y_k) = c_k * exp( -beta_k * ||y_k||_2 ^ (2 * eta_k) )

where ``||y_k||_2`` is the Euclidean norm across the r_k components of the
subspace (evaluated per sample), ``eta_k`` controls the shape (eta=1 reduces
each subspace to an isotropic multivariate Gaussian; eta<1 gives heavier
tails / super-Gaussian sparse subspaces, matching the "independent subspace"
behaviour used for ICA/IVA/ISA sub-cases), and ``beta_k`` is a scale
parameter.

The total negative log-likelihood (up to additive constants independent of
W) summed over N samples is:

    L(W) = sum_k sum_n beta_k * ||y_k(n)||_2 ^ (2 eta_k)
           - N * sum_m log|det W^(m)|

When each ``W^(m)`` is constrained to be orthogonal (standard after
whitening the data), ``log|det W^(m)}| = 0`` and that term drops out; we
still support the general (non-orthogonal) case for completeness.
"""
from __future__ import annotations

from typing import List

import numpy as np

from .subspace import SubspaceStructure


def subspace_energy(Y: np.ndarray, groups: List[List[int]]) -> List[np.ndarray]:
    """Per-subspace L2 norms across samples.

    Y : ndarray, shape (n_total_components, n_samples)
    Returns a list of arrays, each shape (n_samples,), one per subspace.
    """
    energies = []
    for g in groups:
        block = Y[g, :]
        e = np.sqrt(np.sum(block ** 2, axis=0) + 1e-12)
        energies.append(e)
    return energies


def misa_loss_and_grad(
    Y: np.ndarray,
    structure: SubspaceStructure,
    eta,
    beta,
):
    """Compute the MISA negative log-likelihood loss (per-sample averaged)
    and its gradient with respect to Y (i.e. d Loss / d Y), for the fixed
    orthogonal-W case (det term omitted -- see module docstring).

    Parameters
    ----------
    Y : ndarray, shape (n_total, n_samples)
    structure : SubspaceStructure
    eta : float or array-like of length n_subspaces
    beta : float or array-like of length n_subspaces

    Returns
    -------
    loss : float
    grad : ndarray, shape (n_total, n_samples)
        Gradient of the average per-sample loss w.r.t. Y.
    """
    n_total, n_samples = Y.shape
    n_sub = structure.n_subspaces
    eta_arr = np.full(n_sub, eta, dtype=float) if np.isscalar(eta) else np.asarray(eta, dtype=float)
    beta_arr = np.full(n_sub, beta, dtype=float) if np.isscalar(beta) else np.asarray(beta, dtype=float)

    grad = np.zeros_like(Y)
    loss = 0.0
    for k, g in enumerate(structure.groups):
        block = Y[g, :]                       # (r_k, n_samples)
        e = np.sqrt(np.sum(block ** 2, axis=0) + 1e-12)   # (n_samples,)
        eta_k, beta_k = eta_arr[k], beta_arr[k]

        # loss contribution: beta_k * e^(2 eta_k)
        loss += beta_k * np.sum(e ** (2 * eta_k))

        # d/d block [ beta_k * e^(2 eta_k) ]
        #   = beta_k * 2 * eta_k * e^(2 eta_k - 2) * block
        coeff = beta_k * 2 * eta_k * (e ** (2 * eta_k - 2))  # (n_samples,)
        grad[g, :] += coeff[None, :] * block

    loss /= n_samples
    grad /= n_samples
    return loss, grad


def fit_beta_closed_form(Y: np.ndarray, structure: SubspaceStructure, eta) -> np.ndarray:
    """Moment-matching closed-form update for beta_k given current eta_k,
    such that the average per-sample energy term is O(1) (keeps the scale
    well-conditioned during optimization). This is a practical stand-in for
    the maximum-likelihood beta update.
    """
    n_sub = structure.n_subspaces
    eta_arr = np.full(n_sub, eta, dtype=float) if np.isscalar(eta) else np.asarray(eta, dtype=float)
    beta = np.zeros(n_sub)
    for k, g in enumerate(structure.groups):
        r_k = len(g)
        block = Y[g, :]
        e = np.sqrt(np.sum(block ** 2, axis=0) + 1e-12)
        eta_k = eta_arr[k]
        mean_pow = np.mean(e ** (2 * eta_k)) + 1e-12
        # sets beta_k so that E[beta_k * e^(2 eta_k)] ~= r_k / (2 eta_k)
        # (matches the Gaussian case r_k/2 when eta_k=1)
        beta[k] = (r_k / (2 * eta_k)) / mean_pow
    return beta
