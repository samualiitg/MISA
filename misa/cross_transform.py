"""
MISA-CT: Cross-Transformation extension for MISA.

Once a MISA model has been fit and cross-dataset subspaces have been
recovered (subspaces whose components come from more than one dataset --
e.g. a subspace linking one dataset's sources to another's, the same kind
of cross-modal linkage exploited by multimodal MISA-based methods such as
MMIVA/MSIVA), it is often useful to have an *explicit* transformation that
maps one dataset's subspace scores onto another's. Use cases include:

    - Predicting/translating a subspace's expression in modality B directly
      from modality A (e.g. imputation, cross-modal decoding).
    - Quantifying how well two datasets' subspaces align (a rotation-only
      Procrustes fit close to a rescaled identity indicates a very tight
      cross-modal link; a poor fit indicates weak/no real linkage).

For every subspace that spans exactly two datasets, MISA-CT estimates, for
each ordered pair (source dataset -> target dataset):

    1. An orthogonal Procrustes rotation ``T_orth`` (only when both
       datasets contribute the same number of components to the subspace),
       minimizing ``||Y_target - T_orth @ Y_source||_F`` subject to
       ``T_orth`` being orthogonal.
    2. A general ridge-regularized affine map ``T_affine`` (no orthogonality
       constraint, and works even when the two datasets contribute
       different numbers of components to the subspace), minimizing
       ``||Y_target - T_affine @ Y_source||^2 + ridge * ||T_affine||^2``.

and reports the fraction of target variance explained (R^2) by each map, so
you can see whether the linkage found by MISA is actually a strong,
usable cross-modal relationship.

Note: "MISA-CT" is this repository's name for this cross-modal-alignment
utility; it is not a name used in the original MISA papers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import svd

from .core import MISA


@dataclass
class PairTransform:
    subspace_idx: int
    from_dataset: int
    to_dataset: int
    T_orth: Optional[np.ndarray]
    r2_orth: Optional[float]
    T_affine: np.ndarray
    r2_affine: float


class MISACT:
    """Cross-transformation analysis built on top of a fitted MISA model.

    Parameters
    ----------
    model : MISA
        A fitted ``MISA`` instance (``model.fit(...)`` already called).
    ridge : float
        L2 regularization strength for the affine cross-transform fit.
    """

    def __init__(self, model: MISA, ridge: float = 1e-3):
        if model.Y_ is None or model.final_structure_ is None:
            raise RuntimeError("MISACT requires a fitted MISA model (call model.fit(...) first).")
        self.model = model
        self.ridge = ridge
        self.transforms_: Dict[Tuple[int, int, int], PairTransform] = {}

    # ------------------------------------------------------------------
    def fit(self, X_list: Optional[List[np.ndarray]] = None) -> "MISACT":
        """Estimate cross-transformations for every two-dataset subspace.

        By default uses the sources the MISA model was fit on
        (``model.sources_by_dataset()``). Optionally pass new data
        (``X_list``) to compute transforms from held-out data instead.
        """
        structure = self.model.final_structure_
        Y_by_dataset = (
            self.model.transform(X_list) if X_list is not None else self.model.sources_by_dataset()
        )

        self.transforms_.clear()
        for k, group in enumerate(structure.groups):
            datasets = structure.datasets_in_subspace(k)
            if len(datasets) < 2:
                continue  # single-dataset subspace, nothing to cross-transform

            blocks: Dict[int, np.ndarray] = {}
            for m in datasets:
                local_rows = sorted(
                    structure.local_index(idx) for idx in group if structure.dataset_of(idx) == m
                )
                blocks[m] = Y_by_dataset[m][local_rows, :]

            for a in datasets:
                for b in datasets:
                    if a == b:
                        continue
                    Ya, Yb = blocks[a], blocks[b]
                    pt = self._fit_pair(k, a, b, Ya, Yb)
                    self.transforms_[(k, a, b)] = pt
        return self

    # ------------------------------------------------------------------
    @staticmethod
    def _r2(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
        ss_res = np.sum((Y_true - Y_pred) ** 2)
        ss_tot = np.sum((Y_true - Y_true.mean(axis=1, keepdims=True)) ** 2) + 1e-12
        return float(1.0 - ss_res / ss_tot)

    def _fit_pair(self, k: int, a: int, b: int, Ya: np.ndarray, Yb: np.ndarray) -> PairTransform:
        r_a, n = Ya.shape
        r_b, _ = Yb.shape

        # --- Affine (ridge) map: T = Yb @ Ya.T @ inv(Ya @ Ya.T + ridge*I)
        gram = Ya @ Ya.T + self.ridge * np.eye(r_a)
        T_affine = Yb @ Ya.T @ np.linalg.inv(gram)
        r2_affine = self._r2(Yb, T_affine @ Ya)

        # --- Orthogonal Procrustes (only defined cleanly for r_a == r_b)
        T_orth = None
        r2_orth = None
        if r_a == r_b:
            M = Yb @ Ya.T
            U, _, Vt = svd(M)
            T_orth = U @ Vt
            r2_orth = self._r2(Yb, T_orth @ Ya)

        return PairTransform(
            subspace_idx=k,
            from_dataset=a,
            to_dataset=b,
            T_orth=T_orth,
            r2_orth=r2_orth,
            T_affine=T_affine,
            r2_affine=r2_affine,
        )

    # ------------------------------------------------------------------
    def predict(self, subspace_idx: int, from_dataset: int, to_dataset: int, Y_from: np.ndarray, use: str = "affine") -> np.ndarray:
        """Map subspace scores from one dataset onto another using the
        fitted cross-transformation.

        Parameters
        ----------
        use : {"affine", "orth"}
            Which fitted transform to apply.
        """
        key = (subspace_idx, from_dataset, to_dataset)
        if key not in self.transforms_:
            raise KeyError(f"No fitted transform for subspace {subspace_idx}, {from_dataset} -> {to_dataset}")
        pt = self.transforms_[key]
        if use == "affine":
            return pt.T_affine @ Y_from
        elif use == "orth":
            if pt.T_orth is None:
                raise ValueError("Orthogonal transform unavailable (dataset subspace sizes differ).")
            return pt.T_orth @ Y_from
        raise ValueError("use must be 'affine' or 'orth'")

    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Human-readable summary of every fitted cross-transformation."""
        lines = ["MISA-CT cross-transformation summary", "=" * 40]
        if not self.transforms_:
            lines.append("(no cross-dataset subspaces found)")
            return "\n".join(lines)
        for (k, a, b), pt in sorted(self.transforms_.items()):
            orth_str = f"{pt.r2_orth:.3f}" if pt.r2_orth is not None else "n/a"
            lines.append(
                f"subspace {k}: dataset {a} -> dataset {b}  "
                f"R2(affine)={pt.r2_affine:.3f}  R2(orthogonal)={orth_str}"
            )
        return "\n".join(lines)
