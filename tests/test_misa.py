import numpy as np
import pytest

from misa import MISA, SubspaceStructure, simulate_misa_data, misi_score


def test_subspace_structure_validation():
    # valid
    SubspaceStructure(groups=[[0], [1], [2]], dataset_sizes=[3])
    # invalid: duplicate index
    with pytest.raises(ValueError):
        SubspaceStructure(groups=[[0, 0], [1]], dataset_sizes=[2])
    # invalid: missing index
    with pytest.raises(ValueError):
        SubspaceStructure(groups=[[0]], dataset_sizes=[2])


def test_subspace_structure_factories():
    s = SubspaceStructure.all_ica([2, 3])
    assert s.n_subspaces == 5
    assert all(len(g) == 1 for g in s.groups)

    s2 = SubspaceStructure.iva(n_datasets=2, n_components=3)
    assert s2.n_subspaces == 3
    assert all(len(g) == 2 for g in s2.groups)

    s3 = SubspaceStructure.blockwise([4], block_size=2)
    assert s3.n_subspaces == 2


def test_misa_recovers_ica_like_sources():
    """Single dataset, all 1-D subspaces == classical ICA. Check that MISA
    recovers the mixing matrix up to scale/permutation (low MISI)."""
    dataset_sizes = [3]
    structure = SubspaceStructure.all_ica(dataset_sizes)
    X_list, A_list, S_true = simulate_misa_data(structure, n_samples=6000, seed=0)
    model = MISA(structure, eta=0.5, max_iter=300, combinatorial_every=None, random_state=0)
    model.fit(X_list)

    W_full = model.unmixing_matrix(0)
    score = misi_score(A_list[0], W_full)
    assert score < 0.3  # loose bound; stochastic optimization


def test_misa_output_shapes():
    dataset_sizes = [2, 3]
    structure = SubspaceStructure(groups=[[0, 1], [2, 3, 4]], dataset_sizes=dataset_sizes)
    X_list, A_list, S_true = simulate_misa_data(structure, n_samples=1000, seed=0)
    model = MISA(structure, eta=0.5, max_iter=20, combinatorial_every=None, random_state=0)
    model.fit(X_list)

    sources = model.sources_by_dataset()
    assert sources[0].shape == (2, 1000)
    assert sources[1].shape == (3, 1000)

    Y_new = model.transform(X_list)
    assert Y_new[0].shape == sources[0].shape

    assert len(model.loss_history_) > 0


def test_loss_decreases():
    # Fix beta after the first update (large beta_update_every) so the loss
    # trajectory is directly comparable across iterations -- otherwise the
    # closed-form beta re-normalizes the average loss back to a fixed
    # target at every update, which masks genuine optimization progress.
    dataset_sizes = [3]
    structure = SubspaceStructure.all_ica(dataset_sizes)
    X_list, _, _ = simulate_misa_data(structure, n_samples=3000, seed=2)
    model = MISA(
        structure,
        eta=0.5,
        max_iter=200,
        combinatorial_every=None,
        beta_update_every=10_000,
        random_state=1,
    )
    model.fit(X_list)
    # loss at the end should be lower than at the start
    assert model.loss_history_[-1] < model.loss_history_[0]
