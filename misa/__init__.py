"""
MISA: Multidataset Independent Subspace Analysis
==================================================

A practical NumPy/SciPy implementation of Multidataset Independent Subspace
Analysis (MISA), following the model described in:

    Silva, R. F., Plis, S. M., Adali, T., Pattichis, M. S., & Calhoun, V. D.
    (2019/2021). "Multidataset Independent Subspace Analysis with
    Application to Multimodal Fusion." IEEE Transactions on Image
    Processing.

MISA generalizes ICA, IVA and ISA in a single framework: it jointly learns
an unmixing matrix per dataset such that the resulting sources are grouped
into "subspaces" (which may span one or more datasets), sources within a
subspace are allowed to be statistically dependent, and sources across
subspaces are independent.

This package also includes MISA-CT (Cross-Transformation), an extension
built on top of a fitted MISA model that estimates explicit linear
transformations between corresponding subspaces recovered from different
datasets/modalities. This is useful for cross-modal prediction/translation
and for quantifying how well two datasets' subspaces align. MISA-CT is not
an official name from the original MISA papers -- it is this repository's
name for a cross-modal-alignment utility built around a fitted MISA model
(same spirit as the subspace-linkage analyses in follow-up work such as
MMIVA/MSIVA).

Quick start
-----------
>>> from misa import MISA, SubspaceStructure
>>> model = MISA(subspace_structure=structure, eta=0.5)
>>> model.fit([X1, X2])
>>> Y1, Y2 = model.transform([X1, X2])

See examples/ for runnable end-to-end scripts.
"""

from .core import MISA
from .subspace import SubspaceStructure
from .cross_transform import MISACT
from .utils import simulate_misa_data, misi_score

__all__ = [
    "MISA",
    "SubspaceStructure",
    "MISACT",
    "simulate_misa_data",
    "misi_score",
]

__version__ = "0.1.0"
