import warnings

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


def test_selected_transform_matches_full_encoding_with_unknown_categories():
    X, y = _correlated_mixed_frame()
    selector = VarClusACE(optimization="fast", n_jobs=1, random_state=3)
    selector.fit(X, y)
    new_rows = X.head(12).copy()
    new_rows.loc[new_rows.index[0], "segment"] = "unseen"
    new_rows.loc[new_rows.index[1], "segment"] = None

    expected = selector.preprocessor_.transform(new_rows)[
        :, selector.selected_encoded_indices_
    ]
    actual = selector.transform(new_rows)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype


def test_selector_transform_and_scores_accept_reordered_dataframe_and_array():
    X, y = _correlated_mixed_frame(n=180)
    selector = VarClusACE(optimization="fast", n_jobs=1).fit(X, y)
    expected_transform = selector.transform(X.head(8))
    expected_scores = selector.score_observations(X.head(8))
    reordered = X.head(8)[list(reversed(X.columns))]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reordered_transform = selector.transform(reordered)
        array_transform = selector.transform(X.head(8).to_numpy())
        reordered_scores = selector.score_observations(reordered)
        array_scores = selector.score_observations(X.head(8).to_numpy())

    np.testing.assert_array_equal(reordered_transform, expected_transform)
    np.testing.assert_array_equal(array_transform, expected_transform)
    np.testing.assert_allclose(reordered_scores, expected_scores)
    np.testing.assert_allclose(array_scores, expected_scores)
    assert not caught


def test_selector_original_output_accepts_reordered_dataframe_without_warning():
    X, y = _correlated_mixed_frame(n=180)
    selector = VarClusACE(output="original", optimization="fast", n_jobs=1).fit(X, y)
    expected = selector.transform(X.head(8))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = selector.transform(X.head(8)[list(reversed(X.columns))])

    pd.testing.assert_frame_equal(actual, expected)
    assert not caught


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
        {"max_clusters": True},
        {"representatives_per_cluster": 1.5},
        {"representatives_per_cluster": True},
        {"clustering_sample_size": 2.5},
        {"clustering_sample_size": True},
        {"n_jobs": True},
        {"optimization": "invalid"},
        {"integer_as_categorical": 1},
        {"add_missing_indicators": 0},
        {"max_second_eigenvalue": None},
        {"max_second_eigenvalue": np.nan},
        {"max_second_eigenvalue": np.inf},
        {"supervised_weight": np.nan},
        {"proportion": np.inf},
    ):
        params = {"optimization": "fast", "quality": "fast", "n_jobs": 1}
        params.update(kwargs)
        selector = VarClusACE(**params)
        with np.testing.assert_raises(ValueError):
            selector.fit(X, y)
