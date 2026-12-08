import numpy as np

from varclus_ace.clustering import _cluster_factors, _eigendecomposition, _ensure_eigen


def test_partial_eigensolver_matches_full_numpy_reference():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(64, 64))
    corr = raw @ raw.T

    ref_values, ref_vectors = np.linalg.eigh(corr)
    order = np.argsort(ref_values)[::-1]
    values, vectors = _eigendecomposition(corr)

    np.testing.assert_allclose(values, ref_values[order][:2], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.abs(vectors),
        np.abs(ref_vectors[:, order][:, :2]),
        rtol=1e-8,
        atol=1e-8,
    )


def test_one_decomposition_supplies_top_two_and_the_dominant_component():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(40, 40))
    corr = raw @ raw.T
    cluster = list(range(40))
    factors = _ensure_eigen(_cluster_factors(corr, cluster, {}))

    assert factors.top_values is not None and factors.top_vectors is not None
    assert np.isclose(factors.dominant_value, factors.top_values[0])
    np.testing.assert_allclose(
        np.abs(factors.dominant_vector),
        np.abs(factors.top_vectors[:, 0]),
    )


def test_fast_vectorized_refinement_recovers_obvious_two_block_structure():
    rng = np.random.default_rng(99)
    rows = 2_000
    a = rng.normal(size=rows)
    b = rng.normal(size=rows)
    X = np.column_stack([
        a + rng.normal(scale=0.05, size=rows),
        a + rng.normal(scale=0.05, size=rows),
        a + rng.normal(scale=0.05, size=rows),
        b + rng.normal(scale=0.05, size=rows),
        b + rng.normal(scale=0.05, size=rows),
        b + rng.normal(scale=0.05, size=rows),
    ])
    from varclus_ace.clustering import cluster_variables

    model = cluster_variables(
        X,
        max_second_eigenvalue=0.8,
        max_clusters=2,
        quality="fast",
        backend="python",
    )
    groups = {frozenset(cluster) for cluster in model.clusters}
    assert groups == {frozenset({0, 1, 2}), frozenset({3, 4, 5})}
