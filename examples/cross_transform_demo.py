"""
Demo of MISA-CT: after fitting MISA to two "modalities" that share two
linearly-linked (IVA-style) latent sources plus their own private sources,
estimate explicit cross-transformations between the shared subspaces and
use them to predict one modality's source from the other's, on held-out
data.

Run with: python examples/cross_transform_demo.py
"""
import numpy as np

from misa import MISA, SubspaceStructure, MISACT, simulate_misa_data


def main():
    # Dataset 0 and dataset 1 each have 3 components: components 0 and 1
    # are linked one-to-one across datasets (shared latent + small private
    # noise per dataset -- classic IVA-style linkage); component 2 is
    # private to each dataset (independent, unlinked).
    dataset_sizes = [3, 3]
    groups = [
        [0, 3],  # linked subspace: dataset0 comp0 <-> dataset1 comp0
        [1, 4],  # linked subspace: dataset0 comp1 <-> dataset1 comp1
        [2],     # private to dataset 0
        [5],     # private to dataset 1
    ]
    structure = SubspaceStructure(groups=groups, dataset_sizes=dataset_sizes)

    X_list, A_list, S_true = simulate_misa_data(
        structure, n_samples=8000, seed=1, link_noise_std=0.15
    )

    # Train/test split
    n = X_list[0].shape[1]
    n_train = int(n * 0.8)
    X_train = [X[:, :n_train] for X in X_list]
    X_test = [X[:, n_train:] for X in X_list]

    model = MISA(structure, eta=0.7, max_iter=500, combinatorial_every=50, random_state=0)
    model.fit(X_train)

    ct = MISACT(model, ridge=1e-2)
    ct.fit()  # uses training sources by default
    print(ct.summary())

    # Use the fitted transform to predict dataset 1's linked source from
    # dataset 0's, on held-out test data.
    Y_test = model.transform(X_test)
    structure_final = model.final_structure_

    for k in range(len(structure_final.groups)):
        if not structure_final.is_cross_dataset(k):
            continue
        group = structure_final.groups[k]
        if structure_final.dataset_of(group[0]) != 0:
            continue  # only report each linked pair once (0 -> 1)

        local0 = [structure_final.local_index(i) for i in group if structure_final.dataset_of(i) == 0]
        local1 = [structure_final.local_index(i) for i in group if structure_final.dataset_of(i) == 1]
        Y0_test = Y_test[0][local0, :]
        Y1_test = Y_test[1][local1, :]

        Y1_pred = ct.predict(subspace_idx=k, from_dataset=0, to_dataset=1, Y_from=Y0_test, use="affine")
        test_r2 = ct._r2(Y1_test, Y1_pred)
        print(f"\nHeld-out prediction R^2 for subspace {k} (dataset 0 -> dataset 1): {test_r2:.3f}")


if __name__ == "__main__":
    main()
