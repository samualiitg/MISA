"""
Subspace structure definitions for MISA.

A subspace structure describes how the individual latent components
extracted from all datasets are grouped into subspaces. Components in the
same subspace are modeled jointly (allowed to be statistically dependent);
components in different subspaces are modeled as independent.

Components are indexed *globally* across all concatenated datasets. If
dataset 1 contributes ``d1`` components and dataset 2 contributes ``d2``
components, then global indices ``0..d1-1`` belong to dataset 1 and
``d1..d1+d2-1`` belong to dataset 2.

Special cases recovered by this framework:
    - All subspaces of size 1, single dataset            -> ICA
    - All subspaces of size 1, one component per dataset
      linked across datasets                              -> IVA
    - Subspaces of size > 1 within a single dataset        -> ISA
    - Subspaces spanning multiple datasets                 -> multimodal /
                                                               cross-dataset
                                                               MISA
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence


@dataclass
class SubspaceStructure:
    """Defines a grouping of global component indices into subspaces.

    Parameters
    ----------
    groups : list of list of int
        Each inner list contains the global component indices that belong
        to that subspace. Every global index must appear in exactly one
        group (a valid partition).
    dataset_sizes : list of int
        Number of components contributed by each dataset, in order. Used
        to validate groups and to map global indices back to
        (dataset, local_index) pairs.
    """

    groups: List[List[int]]
    dataset_sizes: List[int]

    def __post_init__(self) -> None:
        total = sum(self.dataset_sizes)
        seen = set()
        for g in self.groups:
            for idx in g:
                if idx in seen:
                    raise ValueError(f"Index {idx} appears in more than one subspace group.")
                if not (0 <= idx < total):
                    raise ValueError(f"Index {idx} out of range [0, {total}).")
                seen.add(idx)
        if seen != set(range(total)):
            missing = sorted(set(range(total)) - seen)
            raise ValueError(f"Every component must belong to exactly one subspace. Missing: {missing}")

        # Precompute offsets for each dataset within the global index space.
        offsets = [0]
        for s in self.dataset_sizes:
            offsets.append(offsets[-1] + s)
        self._offsets = offsets

    @property
    def n_total(self) -> int:
        return sum(self.dataset_sizes)

    @property
    def n_subspaces(self) -> int:
        return len(self.groups)

    def subspace_sizes(self) -> List[int]:
        return [len(g) for g in self.groups]

    def dataset_of(self, global_idx: int) -> int:
        """Return which dataset a global component index belongs to."""
        for m, (start, end) in enumerate(zip(self._offsets[:-1], self._offsets[1:])):
            if start <= global_idx < end:
                return m
        raise ValueError(f"Index {global_idx} not found in any dataset range.")

    def local_index(self, global_idx: int) -> int:
        """Return the within-dataset index of a global component index."""
        m = self.dataset_of(global_idx)
        return global_idx - self._offsets[m]

    def datasets_in_subspace(self, subspace_idx: int) -> List[int]:
        """Unique dataset ids contributing to a given subspace."""
        return sorted({self.dataset_of(i) for i in self.groups[subspace_idx]})

    def is_cross_dataset(self, subspace_idx: int) -> bool:
        return len(self.datasets_in_subspace(subspace_idx)) > 1

    @classmethod
    def all_ica(cls, dataset_sizes: Sequence[int]) -> "SubspaceStructure":
        """Every component is its own subspace (classical per-dataset ICA)."""
        total = sum(dataset_sizes)
        groups = [[i] for i in range(total)]
        return cls(groups=groups, dataset_sizes=list(dataset_sizes))

    @classmethod
    def iva(cls, n_datasets: int, n_components: int) -> "SubspaceStructure":
        """One subspace per component index, linked across all datasets
        (classical Independent Vector Analysis)."""
        dataset_sizes = [n_components] * n_datasets
        groups = []
        for k in range(n_components):
            groups.append([m * n_components + k for m in range(n_datasets)])
        return cls(groups=groups, dataset_sizes=dataset_sizes)

    @classmethod
    def blockwise(cls, dataset_sizes: Sequence[int], block_size: int) -> "SubspaceStructure":
        """Chop each dataset's components into contiguous blocks of
        ``block_size`` (single-dataset ISA style subspaces)."""
        groups: List[List[int]] = []
        offset = 0
        for size in dataset_sizes:
            for start in range(0, size, block_size):
                end = min(start + block_size, size)
                groups.append(list(range(offset + start, offset + end)))
            offset += size
        return cls(groups=groups, dataset_sizes=list(dataset_sizes))
