"""
Combinatorial optimization step for MISA.

The continuous (gradient-based) optimization of the unmixing matrices can
get stuck in local minima where the *assignment* of extracted components to
subspaces is suboptimal (e.g. two components that should be linked in the
same subspace end up in different subspaces). The original MISA paper
addresses this with a combinatorial search over component-to-subspace
assignments interleaved with the continuous optimization.

This module implements a practical greedy local-search version: repeatedly
try swapping pairs of components that live in *different* subspaces of the
*same size profile position* and keep the swap if it reduces the loss. This
is far cheaper than exhaustive search over all assignments while still
escaping many bad local minima in practice.
"""
from __future__ import annotations

import copy
from typing import Callable, List

import numpy as np

from .subspace import SubspaceStructure


def greedy_reassign(
    Y: np.ndarray,
    structure: SubspaceStructure,
    loss_fn: Callable[[np.ndarray, SubspaceStructure], float],
    max_passes: int = 3,
) -> SubspaceStructure:
    """Greedily try swapping components between subspaces (within the same
    dataset, to keep the linear model well-posed) to reduce the loss.

    Returns a new SubspaceStructure with (possibly) permuted group
    membership. ``Y`` itself is not modified -- the caller should reorder
    rows of W to reflect the accepted swaps if desired, or simply reuse the
    returned structure going forward (loss/gradient functions only care
    about group membership, not row order).
    """
    groups = copy.deepcopy(structure.groups)
    base_loss = loss_fn(Y, SubspaceStructure(groups=groups, dataset_sizes=structure.dataset_sizes))

    for _ in range(max_passes):
        improved = False
        for k1 in range(len(groups)):
            for k2 in range(k1 + 1, len(groups)):
                for i, idx1 in enumerate(groups[k1]):
                    for j, idx2 in enumerate(groups[k2]):
                        # Only swap components from the same dataset, so
                        # each dataset keeps contributing the same number
                        # of components to each subspace slot.
                        if structure.dataset_of(idx1) != structure.dataset_of(idx2):
                            continue
                        # try the swap
                        groups[k1][i], groups[k2][j] = idx2, idx1
                        trial_struct = SubspaceStructure(groups=copy.deepcopy(groups), dataset_sizes=structure.dataset_sizes)
                        trial_loss = loss_fn(Y, trial_struct)
                        if trial_loss < base_loss - 1e-9:
                            base_loss = trial_loss
                            improved = True
                        else:
                            # revert
                            groups[k1][i], groups[k2][j] = idx1, idx2
        if not improved:
            break

    return SubspaceStructure(groups=groups, dataset_sizes=structure.dataset_sizes)
