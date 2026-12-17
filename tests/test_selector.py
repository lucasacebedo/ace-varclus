import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from varclus_ace import VarClusACE


def _correlated_mixed_frame(n=700, seed=17):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "x1": latent + rng.normal(scale=0.08, size=n),
            "x2": latent + rng.normal(scale=0.10, size=n),
            "x3": -latent + rng.normal(scale=0.10, size=n),
            "noise": rng.normal(size=n),
            "segment": np.where(latent > 0, "positive", "negative"),
        }
    )
    X.loc[rng.choice(n, 30, replace=False), "x1"] = np.nan
    X.loc[rng.choice(n, 20, replace=False), "segment"] = None
    y = (latent + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return X, y


def test_selector_reduces_redundant_features_and_transforms_new_data():
    X, y = _correlated_mixed_frame()
    selector = VarClusACE(optimization="fast", n_jobs=1, random_state=3)
    transformed = selector.fit_transform(X, y)

    assert 1 <= len(selector.selected_features_) < X.shape[1]
    assert transformed.shape[1] == len(selector.selected_encoded_features_)
    assert selector.transform(X.head()).shape == (5, transformed.shape[1])
    assert np.isfinite(transformed).all()
    assert selector.get_support().sum() == len(selector.selected_features_)


def test_selector_is_pipeline_compatible_without_manual_preprocessing():
    X, y = _correlated_mixed_frame(n=500)
    model = make_pipeline(
        VarClusACE(optimization="fast", n_jobs=1, random_state=4),
        LogisticRegression(max_iter=500),
    )
    scores = cross_val_score(model, X, y, cv=3, scoring="roc_auc")
    assert np.isfinite(scores).all()
    assert scores.mean() > 0.75


def test_output_original_preserves_dataframe_columns_for_native_models():
    X, y = _correlated_mixed_frame()
    selector = VarClusACE(
        output="original",
        optimization="fast",
        n_jobs=1,
        random_state=5,
    )
    selected = selector.fit_transform(X, y)

    assert isinstance(selected, pd.DataFrame)
    assert list(selected.columns) == list(selector.selected_features_)
    assert selected.shape[1] == selector.get_support().sum()


def test_multiclass_selection_operates_on_original_feature_groups():
    rng = np.random.default_rng(12)
    n = 450
    X = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "x_copy": rng.normal(size=n),
            "cat": rng.choice(["a", "b", "c"], size=n),
        }
    )
    X["x_copy"] = X["x"] + rng.normal(scale=0.05, size=n)
    y = np.digitize(X["x"] + rng.normal(scale=0.5, size=n), [-0.5, 0.5])
    selector = VarClusACE(optimization="fast", n_jobs=1)
    transformed = selector.fit_transform(X, y)

    assert len(selector.preprocessor_.get_feature_names_out()) == X.shape[1] * 3
    assert selector.get_support().shape == (X.shape[1],)
    assert transformed.shape[1] >= len(selector.selected_features_)


def test_cloneability():
    estimator = VarClusACE(max_bins=10, quality="fast", output="encoded")
    cloned = clone(estimator)
    assert cloned.get_params() == estimator.get_params()


def test_selector_reports_stage_timings():
    X, y = _correlated_mixed_frame(n=300)
    selector = VarClusACE(optimization="fast", quality="fast", n_jobs=1)
    selector.fit(X, y)

    assert selector.timings_["total_fit"] >= 0.0
    assert selector.timings_["preprocessing"] >= 0.0
    assert selector.timings_["clustering"] >= 0.0
    assert selector.diagnostics_["timings_seconds"] == selector.timings_


def test_selector_fit_does_not_materialize_discarded_selected_output(monkeypatch):
    X, y = _correlated_mixed_frame(n=300)
    selector = VarClusACE(
        output="original",
        optimization="fast",
        quality="fast",
        n_jobs=1,
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("fit() must not materialize a discarded selected output")

    monkeypatch.setattr(selector, "_select_original", fail_if_called)
    returned = selector.fit(X, y)

    assert returned is selector
    assert selector.timings_["output_slice"] >= 0.0


def test_invalid_integer_selector_parameters_fail_early():
    X, y = _correlated_mixed_frame(n=160)

    for kwargs in (
        {"max_clusters": 1.5},
        {"representatives_per_cluster": 1.5},
        {"clustering_sample_size": 2.5},
    ):
        selector = VarClusACE(optimization="fast", quality="fast", n_jobs=1, **kwargs)
        with np.testing.assert_raises(ValueError):
            selector.fit(X, y)


def test_supervised_selection_reports_incremental_complementarity():
    X, y = _correlated_mixed_frame(n=900, seed=33)
    rng = np.random.default_rng(33)
    X["incremental_signal"] = (
        (rng.normal(size=len(X)) > 0).astype(float)
        + 0.8 * y
        + rng.normal(scale=0.15, size=len(X))
    )
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        n_jobs=1,
        random_state=33,
    )
    selector.fit(X, y)
    diagnostics = selector.feature_diagnostics()
    assert "incremental_score" in diagnostics.columns
    assert "complementarity_weight" in diagnostics.columns
    assert selector.best_params_["complementarity_weight"] > 0.0
    selected = diagnostics.loc[diagnostics["selected"]]
    assert (selected["incremental_score"] >= 0.0).all()


def test_unsupervised_selection_disables_complementarity():
    X, _ = _correlated_mixed_frame(n=300)
    selector = VarClusACE(optimization="fast", quality="fast", n_jobs=1)
    selector.fit(X)
    assert selector.best_params_["complementarity_weight"] == 0.0


def test_binary_supervised_guardrail_preserves_strong_correlated_predictors():
    rng = np.random.default_rng(2026)
    n = 1400
    latent = rng.normal(size=n)
    y = (latent + rng.normal(scale=0.35, size=n) > 0).astype(int)
    X = pd.DataFrame(
        {
            **{
                f"strong_{i}": latent + rng.normal(scale=0.05 + 0.01 * i, size=n)
                for i in range(6)
            },
            **{f"noise_{i}": rng.normal(size=n) for i in range(10)},
        }
    )
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        n_jobs=1,
        random_state=2026,
    )
    selector.fit(X, y)

    guard = set(selector.predictive_guardrail_features_.tolist())
    selected = set(selector.selected_features_.tolist())
    assert guard
    assert guard <= selected
    assert selector.best_params_["predictive_guardrail_count"] == len(guard)
    assert selector.diagnostics_["predictive_guardrail_count"] == len(guard)
    assert len(guard.intersection({f"strong_{i}" for i in range(6)})) >= 3


def test_supervised_auto_weights_prioritize_prediction_and_complementarity():
    X, y = _correlated_mixed_frame(n=800, seed=41)
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        n_jobs=1,
        random_state=41,
    )
    selector.fit(X, y)
    assert selector.supervised_weight_ >= 0.55
    assert selector.best_params_["complementarity_weight"] >= 0.25


def test_selector_transform_matches_legacy_full_encoding_slice():
    X, y = _correlated_mixed_frame(n=640, seed=303)
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        n_jobs=1,
        random_state=303,
    ).fit(X, y)
    sample = X.head(43)

    expected = selector.preprocessor_.transform(sample)[
        :, selector.selected_encoded_indices_
    ]
    actual = selector.transform(sample)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_selector_transform_encodes_only_selected_original_features(monkeypatch):
    X, y = _correlated_mixed_frame(n=700, seed=304)
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        n_jobs=1,
        random_state=304,
    ).fit(X, y)
    calls = 0
    original = selector.preprocessor_._transform_feature

    def counted(series, state):
        nonlocal calls
        calls += 1
        return original(series, state)

    monkeypatch.setattr(selector.preprocessor_, "_transform_feature", counted)
    selector.transform(X.head(25))

    assert calls == len(selector.selected_feature_indices_)
    assert calls <= selector.n_features_in_


def test_fused_collapse_projection_reuses_exact_training_axis():
    X, y = _correlated_mixed_frame(n=520, seed=305)
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        n_jobs=1,
        random_state=305,
    ).fit(X, y)
    encoded = selector.preprocessor_.transform(X)
    projected = selector.collapse_projector_.transform(encoded)
    reference = selector._collapse_groups(
        encoded,
        selector.preprocessor_.feature_groups_,
        selector.n_features_in_,
    )

    np.testing.assert_allclose(
        np.abs(projected),
        np.abs(reference),
        rtol=1e-10,
        atol=1e-10,
    )


def test_identity_collapse_reuses_encoded_matrix_without_copy():
    from varclus_ace.selector import _CollapseProjector

    encoded = np.arange(600, dtype=np.float32).reshape(120, 5)
    groups = np.arange(5, dtype=np.int64)

    projector, projected = _CollapseProjector.fit_transform(
        encoded,
        groups,
        n_groups=5,
    )

    assert np.shares_memory(projected, encoded)
    assert projected.dtype == encoded.dtype
    np.testing.assert_array_equal(projected, encoded)
    rescored = projector.transform(encoded)
    np.testing.assert_allclose(rescored, encoded.astype(np.float64), rtol=0.0, atol=0.0)


def test_selector_reuses_preprocessor_profile_without_rescanning(monkeypatch):
    X, y = _correlated_mixed_frame(n=800, seed=306)
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        n_jobs=1,
        random_state=306,
    )

    original = selector._profile_input

    def cached_only(data):
        assert hasattr(selector.preprocessor_, "input_profile_")
        return original(data)

    monkeypatch.setattr(selector, "_profile_input", cached_only)
    selector.fit(X, y)

    pd.testing.assert_frame_equal(
        selector.input_profile_.reset_index(drop=True),
        selector.preprocessor_.input_profile_.reset_index(drop=True),
    )


def test_fit_large_dataset_uses_bounded_clustering_sample():
    rng = np.random.default_rng(20261209)
    n = 30000
    X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(12)})
    y = (X["x0"] + 0.3 * X["x1"] > 0).astype(int).to_numpy()
    selector = VarClusACE(
        optimization="fast",
        clustering_sample_size=5000,
        n_jobs=1,
        random_state=7,
    )
    selector.fit(X, y)
    assert selector.n_samples_fit_ == n
    assert selector.clustering_sample_rows_ == 5000
    assert len(selector.selected_feature_indices_) > 0


def test_clustering_sample_indices_are_deterministic_and_stratified():
    n = 40000
    y = np.zeros(n, dtype=int)
    y[-4000:] = 1
    selector = VarClusACE(clustering_sample_size=5000, random_state=123)
    a = selector._clustering_sample_indices(y, n, 5000)
    b = selector._clustering_sample_indices(y, n, 5000)
    np.testing.assert_array_equal(a, b)
    assert len(a) == 5000
    assert 450 <= int(y[a].sum()) <= 550



def test_large_fit_uses_bounded_preprocessing_sample():
    rng = np.random.default_rng(77)
    n = 60000
    X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(20)})
    y = (X["x0"] + 0.2 * X["x1"] > 0).astype(int).to_numpy()

    selector = VarClusACE(
        preprocessing_sample_size="auto",
        clustering_sample_size=5000,
        optimization="fast",
        n_jobs=1,
        random_state=77,
    )
    selector.fit(X, y)

    assert selector.n_samples_fit_ == n
    assert selector.preprocessing_sample_rows_ == 20000
    assert selector.clustering_sample_rows_ == 5000
    assert selector.preprocessing_sample_rows_ < selector.n_samples_fit_


def test_preprocessing_sample_none_keeps_full_fit_rows():
    rng = np.random.default_rng(78)
    n = 12000
    X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(8)})
    y = (X["x0"] > 0).astype(int).to_numpy()

    selector = VarClusACE(
        preprocessing_sample_size=None,
        clustering_sample_size=3000,
        optimization="fast",
        n_jobs=1,
        random_state=78,
    )
    selector.fit(X, y)

    assert selector.preprocessing_sample_rows_ == n
    assert selector.clustering_sample_rows_ == 3000



def test_structural_cluster_diagnostics_are_exposed():
    rng = np.random.default_rng(20261209)
    n = 4000
    latent_a = rng.normal(size=n)
    latent_b = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "a1": latent_a + rng.normal(scale=0.15, size=n),
            "a2": latent_a + rng.normal(scale=0.15, size=n),
            "a3": latent_a + rng.normal(scale=0.20, size=n),
            "b1": latent_b + rng.normal(scale=0.15, size=n),
            "b2": latent_b + rng.normal(scale=0.15, size=n),
            "b3": latent_b + rng.normal(scale=0.20, size=n),
        }
    )
    selector = VarClusACE(
        encoding="unsupervised",
        screening="none",
        random_state=7,
    )
    selector.fit(X)

    summary = selector.structure_summary()
    assert summary["mean_abs_within_cluster_correlation"] > (
        summary["mean_abs_between_cluster_correlation"]
    )
    assert summary["maximum_second_eigenvalue"] <= 1.0 + 1e-8
    inter = selector.intercluster_correlations()
    assert inter.shape[0] == len(selector.cluster_model_.clusters)
    np.testing.assert_allclose(np.diag(inter), 1.0, atol=1e-12)


def test_auto_quality_prioritizes_interactive_runtime_for_large_or_wide_data():
    selector = VarClusACE()
    assert selector._resolve_quality(40, 1_000_000) == "fast"
    assert selector._resolve_quality(240, 1_000_000) == "fast"
    assert selector._resolve_quality(40, 10_000) == "balanced"
    assert selector._resolve_quality(1500, 10_000) == "fast"



def test_default_selection_preserves_global_predictive_guardrail():
    rng = np.random.default_rng(20261210)
    n = 5000
    latent = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "x1": latent + rng.normal(scale=0.05, size=n),
            "x2": latent + rng.normal(scale=0.05, size=n),
            "x3": latent + rng.normal(scale=0.05, size=n),
            "z1": rng.normal(size=n),
            "z2": rng.normal(size=n),
        }
    )
    y = (latent + rng.normal(scale=0.5, size=n) > 0).astype(int)

    selector = VarClusACE(random_state=7)
    selector.fit(X, y)

    assert selector.predictive_guardrail is True
    assert set(selector.predictive_guardrail_features_).issubset(
        set(selector.feature_names_in_[selector.selected_feature_indices_])
    )
    assert len(selector.selected_feature_indices_) >= len(selector.cluster_model_.clusters)


def test_predictive_guardrail_remains_explicitly_available():
    rng = np.random.default_rng(20261211)
    n = 3000
    X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(12)})
    y = (X["x0"] + X["x1"] > 0).astype(int).to_numpy()

    selector = VarClusACE(
        predictive_guardrail=True,
        random_state=8,
    )
    selector.fit(X, y)
    assert selector.predictive_guardrail is True
