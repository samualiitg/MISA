"""Core MISA (Multidataset Independent Subspace Analysis) model."""
from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
from scipy.linalg import expm, polar

from .subspace import SubspaceStructure
from .losses import misa_loss_and_grad, fit_beta_closed_form
from .combinatorial import greedy_reassign
from .utils import whiten, random_orthogonal


class MISA:
    """Multidataset Independent Subspace Analysis.

    Fits one orthogonal unmixing matrix ``W^(m)`` per dataset (applied
    after PCA whitening) such that the resulting sources, grouped according
    to ``subspace_structure``, maximize an L2-spherically-symmetric
    (Kotz-family) subspace likelihood. See ``misa.losses`` for the exact
    model. Reduces to classical ICA / IVA / ISA for the corresponding
    special-case subspace structures (see ``SubspaceStructure`` factory
    methods).

    Parameters
    ----------
    subspace_structure : SubspaceStructure
        Grouping of global (concatenated-across-datasets) component indices
        into subspaces.
    eta : float or array-like
        Shape parameter(s) of the subspace density, one per subspace (or a
        single scalar shared across all subspaces). eta=1 -> Gaussian
        subspace; eta<1 -> heavier-tailed / sparser (typical for ICA-like
        sources), e.g. eta=0.5 is a common default.
    lr : float
        Step size for the Riemannian (Stiefel manifold) gradient descent.
    max_iter : int
        Maximum number of gradient iterations.
    tol : float
        Stop when the relative loss change falls below this threshold.
    combinatorial_every : int or None
        Run the greedy combinatorial reassignment step every this many
        iterations. Set to ``None`` to disable.
    reorthonormalize_every : int
        Re-project each W^(m) back onto the Stiefel manifold (via polar
        decomposition) every this many iterations, to counter numerical
        drift.
    beta_update_every : int
        Recompute the closed-form beta (scale) parameters every this many
        iterations.
    random_state : int or None
        Seed for reproducible initialization.
    verbose : bool
    """

    def __init__(
        self,
        subspace_structure: SubspaceStructure,
        eta: Union[float, np.ndarray] = 0.5,
        lr: float = 0.05,
        max_iter: int = 500,
        tol: float = 1e-7,
        combinatorial_every: Optional[int] = 50,
        reorthonormalize_every: int = 5,
        beta_update_every: int = 10,
        random_state: Optional[int] = None,
        verbose: bool = False,
    ):
        self.structure = subspace_structure
        self.eta = eta
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.combinatorial_every = combinatorial_every
        self.reorthonormalize_every = reorthonormalize_every
        self.beta_update_every = beta_update_every
        self.random_state = random_state
        self.verbose = verbose

        # fitted attributes
        self.W_list_: List[np.ndarray] = []
        self.whitening_matrices_: List[np.ndarray] = []
        self.means_: List[np.ndarray] = []
        self.beta_: Optional[np.ndarray] = None
        self.loss_history_: List[float] = []
        self.final_structure_: Optional[SubspaceStructure] = None
        self.Y_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def fit(self, X_list: List[np.ndarray]) -> "MISA":
        """Fit MISA to a list of (n_features_m, n_samples) data matrices,
        one per dataset. n_samples must match across datasets.
        """
        rng = np.random.default_rng(self.random_state)
        dataset_sizes = self.structure.dataset_sizes

        Z_list = []
        for X, k in zip(X_list, dataset_sizes):
            Z, wmat, mean = whiten(X, n_components=k)
            Z_list.append(Z)
            self.whitening_matrices_.append(wmat)
            self.means_.append(mean)

        self.W_list_ = [random_orthogonal(k, rng) for k in dataset_sizes]
        structure = self.structure

        def loss_only(Y, struct):
            l, _ = misa_loss_and_grad(Y, struct, self.eta, self._beta_for(struct))
            return l

        prev_loss = None
        for it in range(1, self.max_iter + 1):
            Y = np.vstack([W @ Z for W, Z in zip(self.W_list_, Z_list)])

            if self.beta_ is None or it % self.beta_update_every == 0:
                self.beta_ = fit_beta_closed_form(Y, structure, self.eta)

            loss, grad = misa_loss_and_grad(Y, structure, self.eta, self.beta_)
            self.loss_history_.append(loss)

            # Riemannian gradient step per dataset (Stiefel manifold).
            offset = 0
            for m, (W, Z, size) in enumerate(zip(self.W_list_, Z_list, dataset_sizes)):
                grad_block = grad[offset:offset + size, :]          # dL/dY_m
                G = grad_block @ Z.T                                  # dL/dW_m (Euclidean)
                skew = G @ W.T - W @ G.T                               # project to tangent space
                W_new = expm(-self.lr * skew) @ W
                if it % self.reorthonormalize_every == 0:
                    W_new, _ = polar(W_new)
                self.W_list_[m] = W_new
                offset += size

            if self.combinatorial_every and it % self.combinatorial_every == 0:
                Y_cur = np.vstack([W @ Z for W, Z in zip(self.W_list_, Z_list)])
                structure = greedy_reassign(Y_cur, structure, loss_only)

            if self.verbose and (it % max(1, self.max_iter // 10) == 0 or it == 1):
                print(f"[MISA] iter {it:4d}  loss = {loss:.6f}")

            if prev_loss is not None:
                rel_change = abs(prev_loss - loss) / (abs(prev_loss) + 1e-12)
                if rel_change < self.tol:
                    if self.verbose:
                        print(f"[MISA] converged at iter {it} (rel change {rel_change:.2e})")
                    break
            prev_loss = loss

        self.final_structure_ = structure
        self.Y_ = np.vstack([W @ Z for W, Z in zip(self.W_list_, Z_list)])
        return self

    # ------------------------------------------------------------------
    def _beta_for(self, structure: SubspaceStructure) -> np.ndarray:
        if self.beta_ is None:
            n_sub = structure.n_subspaces
            return np.ones(n_sub)
        return self.beta_

    # ------------------------------------------------------------------
    def transform(self, X_list: List[np.ndarray]) -> List[np.ndarray]:
        """Apply the fitted whitening + unmixing matrices to new data,
        returning a list of source estimates (one array per dataset)."""
        if not self.W_list_:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        Y_list = []
        for X, wmat, mean, W in zip(X_list, self.whitening_matrices_, self.means_, self.W_list_):
            Z = wmat @ (X - mean)
            Y_list.append(W @ Z)
        return Y_list

    def fit_transform(self, X_list: List[np.ndarray]) -> List[np.ndarray]:
        self.fit(X_list)
        return self.sources_by_dataset()

    # ------------------------------------------------------------------
    def sources_by_dataset(self) -> List[np.ndarray]:
        """Split the concatenated fitted sources ``self.Y_`` back into a
        list of per-dataset arrays."""
        if self.Y_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        out = []
        offset = 0
        for size in self.structure.dataset_sizes:
            out.append(self.Y_[offset:offset + size, :])
            offset += size
        return out

    def unmixing_matrix(self, dataset_idx: int) -> np.ndarray:
        """Full unmixing matrix (whitening + orthogonal rotation) mapping
        raw data of dataset ``dataset_idx`` directly to its sources."""
        return self.W_list_[dataset_idx] @ self.whitening_matrices_[dataset_idx]
