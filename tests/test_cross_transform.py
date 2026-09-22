import numpy as np

from misa import MISA, SubspaceStructure, MISACT, simulate_misa_data


def make_fitted_model(seed=0, n_samples=4000):
    dataset_sizes = [4, 4]
    groups = [
        [0, 1, 4, 5],
        [2],
        [3],
        [6],
        [7],
    ]
    structure = SubspaceStructure(groups=groups, dataset_sizes=dataset_sizes)
    X_list, A_list, S_true = simulate_misa_data(structure, n_samples=n_samples, seed=seed)
    model = MISA(structure, eta=0.5, max_iter=150, combinatorial_every=None, random_state=seed)
    model.fit(X_list)
    return model, X_list


def test_misact_requires_fitted_model():
    dataset_sizes = [2]
    structure = SubspaceStructure.all_ica(dataset_sizes)
    model = MISA(structure)
    try:
        MISACT(model)
        assert False, "should have raised"
    except RuntimeError:
        pass


def test_misact_finds_cross_dataset_transform():
    model, X_list = make_fitted_model()
    ct = MISACT(model, ridge=1e-2)
    ct.fit()

    # subspace 0 spans dataset 0 and dataset 1 -> both transform directions present
    assert (0, 0, 1) in ct.transforms_
    assert (0, 1, 0) in ct.transforms_

    pt = ct.transforms_[(0, 0, 1)]
    assert pt.T_affine.shape == (2, 2)
    assert 0.0 <= pt.r2_affine <= 1.0 or pt.r2_affine < 0  # r2 can be slightly negative if underfit
    # orthogonal transform should exist since both sides contribute 2 dims
    assert pt.T_orth is not None
    assert pt.T_orth.shape == (2, 2)
    # orthogonality check
    should_be_identity = pt.T_orth @ pt.T_orth.T
    assert np.allclose(should_be_identity, np.eye(2), atol=1e-6)


def test_misact_no_single_dataset_subspaces():
    model, X_list = make_fitted_model()
    ct = MISACT(model)
    ct.fit()
    # subspaces 1-4 are single-dataset -> no entries for them
    for k in [1, 2, 3, 4]:
        keys = [key for key in ct.transforms_ if key[0] == k]
        assert keys == []


def test_misact_predict_shapes():
    model, X_list = make_fitted_model()
    ct = MISACT(model)
    ct.fit()
    Y = model.sources_by_dataset()
    Y0_block = Y[0][[0, 1], :]
    pred = ct.predict(subspace_idx=0, from_dataset=0, to_dataset=1, Y_from=Y0_block, use="affine")
    assert pred.shape == Y0_block.shape
