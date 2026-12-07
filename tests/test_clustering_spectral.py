import numpy as np

from varclus_ace.clustering import _SpectralWorkspace, _eigendecomposition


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


def test_spectral_workspace_reuses_top_two_for_leading_component():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(40, 40))
    corr = raw @ raw.T
    workspace = _SpectralWorkspace(corr)
    cluster = list(range(40))

    values, vectors = workspace.top_two(cluster)
    vector, value = workspace.leading(cluster)

    assert np.isclose(value, values[0])
    np.testing.assert_allclose(np.abs(vector), np.abs(vectors[:, 0]))
