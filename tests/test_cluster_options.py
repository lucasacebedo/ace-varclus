"""Clustering options on the Python reference engine.

The frozen fixture remains the principal-correlation default. These tests cover
centroid components, covariance, the second-eigenvalue and proportion stop, own
and nearest R², and observation scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from varclus_ace import VarClusACE
from varclus_ace.clustering import _safe_correlation, cluster_variables
from varclus_ace.selector import _CollapseProjector

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "cluster_variables_parity.json"
TABLE_COLUMNS = [
    "feature_index",
    "feature",
    "cluster",
    "rs_own",
    "rs_nearest",
    "rs_ratio",
    "component_loading",
]


def _fixture_case(case_id: str) -> dict:
    document = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for case in document["cases"]:
        if case["id"] == case_id:
            return case
    raise AssertionError(case_id)


def _matrix(seed: int = 7, rows: int = 80) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent_a = rng.normal(size=rows)
    latent_b = rng.normal(size=rows)
    return np.column_stack(
        [
            latent_a + rng.normal(scale=0.05, size=rows),
            0.8 * latent_a + rng.normal(scale=0.05, size=rows),
            latent_b + rng.normal(scale=0.05, size=rows),
            -1.4 * latent_b + rng.normal(scale=0.05, size=rows),
            rng.normal(size=rows),
        ]
    )


def _population_correlation(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    scales = np.where(scales > np.finfo(np.float64).eps, scales, 1.0)
    standardized = centered / scales
    corr = standardized.T @ standardized / values.shape[0]
    corr = np.clip((corr + corr.T) * 0.5, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _population_covariance(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    cov = centered.T @ centered / values.shape[0]
    return (cov + cov.T) * 0.5


def _squared_correlation(
    association: np.ndarray,
    feature: int,
    members: list[int],
    vector: np.ndarray,
) -> float:
    covariance = float(association[feature, members] @ vector)
    component_variance = float(vector @ association[np.ix_(members, members)] @ vector)
    variable_variance = float(association[feature, feature])
    return (covariance * covariance) / (variable_variance * component_variance)


def test_default_call_keeps_the_principal_correlation_contract() -> None:
    values = _matrix()
    default = cluster_variables(values, backend="python")
    explicit = cluster_variables(
        values,
        backend="python",
        component="principal",
        matrix="correlation",
        max_second_eigenvalue=1.0,
        proportion=None,
        max_clusters=None,
        quality="balanced",
    )

    assert default.component == "principal"
    assert default.matrix == "correlation"
    assert default.max_second_eigenvalue == 1.0
    assert default.proportion is None
    assert default.clusters == explicit.clusters
    assert list(default.feature_table.columns) == TABLE_COLUMNS
    assert "score" not in default.feature_table.columns
    pd.testing.assert_frame_equal(default.feature_table, explicit.feature_table)
    pd.testing.assert_frame_equal(default.cluster_table, explicit.cluster_table)
    np.testing.assert_allclose(default.correlation, _population_correlation(values))

    for cluster_id, members in enumerate(default.clusters):
        loadings = default.feature_table.set_index("feature_index").loc[members]
        eigenvalue = float(
            default.cluster_table.loc[
                default.cluster_table["cluster"] == cluster_id, "eigenvalue_1"
            ].iloc[0]
        )
        expected = loadings["component_loading"].to_numpy() / np.sqrt(eigenvalue)
        np.testing.assert_allclose(
            default.score_coefficients[members, cluster_id],
            expected,
        )
        outside = [index for index in range(values.shape[1]) if index not in members]
        assert np.all(default.score_coefficients[outside, cluster_id] == 0.0)


def test_covariance_is_the_centered_gram_and_does_not_reuse_threshold_1() -> None:
    values = _matrix(seed=11)
    values = values * np.array([1.0, 12.0, 0.05, 7.0, 0.3])
    model = cluster_variables(values, matrix="covariance", backend="python")
    covariance = _population_covariance(values)
    average_variance = float(np.mean(np.diag(covariance)))

    np.testing.assert_allclose(model.correlation, covariance, rtol=0.0, atol=1e-12)
    assert model.max_second_eigenvalue == pytest.approx(average_variance)
    assert model.max_second_eigenvalue != pytest.approx(1.0)
    assert model.proportion is None
    assert not np.allclose(covariance, _population_correlation(values))

    scaled = values * np.array([3.0, 0.5, 9.0, 0.25, 4.0])
    scaled_model = cluster_variables(scaled, matrix="covariance", backend="python")
    assert not np.allclose(scaled_model.correlation, model.correlation)

    with pytest.raises(ValueError, match="Python reference"):
        cluster_variables(values, matrix="covariance", backend="rust")


def test_centroid_uses_equal_weights_for_variance_r2_and_scores() -> None:
    case = _fixture_case("two_latent_groups")
    values = np.asarray(case["X"], dtype=np.float64)
    principal = cluster_variables(values, backend="python", **{
        key: case["parameters"][key]
        for key in ("quality", "max_second_eigenvalue", "max_clusters", "feature_names")
    })
    centroid = cluster_variables(
        values,
        backend="python",
        component="centroid",
        quality="exact",
        max_clusters=2,
    )

    assert centroid.proportion == 1.0
    assert centroid.max_second_eigenvalue is None
    assert len(centroid.clusters) == 2
    association = centroid.correlation
    differed = False
    for cluster_id, members in enumerate(centroid.clusters):
        width = len(members)
        vector = np.full(width, 1.0 / np.sqrt(width))
        np.testing.assert_allclose(
            centroid.score_coefficients[members, cluster_id],
            vector,
        )
        sub = association[np.ix_(members, members)]
        explained = float(np.ones(width) @ sub @ np.ones(width) / width)
        total = float(np.trace(sub))
        row = centroid.cluster_table.loc[
            centroid.cluster_table["cluster"] == cluster_id
        ].iloc[0]
        assert float(row["variance_proportion"]) == pytest.approx(explained / total)
        if abs(explained - float(row["eigenvalue_1"])) > 1e-6:
            differed = True
        for feature, weight in zip(members, vector, strict=True):
            own = _squared_correlation(association, feature, members, vector)
            recorded = float(
                centroid.feature_table.set_index("feature_index").loc[feature, "rs_own"]
            )
            assert recorded == pytest.approx(own)
            loading = float(
                centroid.feature_table.set_index("feature_index").loc[
                    feature, "component_loading"
                ]
            )
            assert loading == pytest.approx(weight * np.sqrt(explained))
    assert differed
    assert principal.clusters == [[0, 1, 2], [3, 4, 5]]
    assert any(
        abs(
            float(centroid.feature_table.set_index("feature_index").loc[index, "rs_own"])
            - float(principal.feature_table.set_index("feature_index").loc[index, "rs_own"])
        )
        > 1e-6
        for index in range(values.shape[1])
    )


def test_proportion_splits_when_the_default_second_eigenvalue_stops() -> None:
    case = _fixture_case("proportion_does_not_split")
    values = np.asarray(case["X"], dtype=np.float64)
    parameters = {
        "backend": "python",
        "quality": case["parameters"]["quality"],
        "feature_names": case["parameters"]["feature_names"],
    }
    stopped = cluster_variables(values, max_second_eigenvalue=1.0, **parameters)
    assert stopped.clusters == [[0, 1, 2, 3, 4, 5]]
    assert float(stopped.cluster_table.iloc[0]["eigenvalue_2"]) <= 1.0
    assert float(stopped.cluster_table.iloc[0]["variance_proportion"]) < 0.75

    split = cluster_variables(values, proportion=0.75, **parameters)
    assert split.max_second_eigenvalue is None
    assert split.proportion == pytest.approx(0.75)
    assert len(split.clusters) > 1
    for row, members in zip(split.cluster_table.itertuples(index=False), split.clusters, strict=True):
        if len(members) > 1:
            assert float(row.variance_proportion) >= 0.75 - 1e-8


def test_second_eigenvalue_is_tried_before_proportion() -> None:
    case = _fixture_case("proportion_does_not_split")
    values = np.asarray(case["X"], dtype=np.float64)
    parameters = {
        "backend": "python",
        "quality": case["parameters"]["quality"],
        "feature_names": case["parameters"]["feature_names"],
    }

    proportion_only = cluster_variables(values, proportion=0.30, **parameters)
    second_eigenvalue_only = cluster_variables(values, max_second_eigenvalue=0.5, **parameters)
    both = cluster_variables(
        values,
        max_second_eigenvalue=0.5,
        proportion=0.30,
        **parameters,
    )
    assert len(proportion_only.clusters) == 1
    assert both.clusters == second_eigenvalue_only.clusters
    assert len(both.clusters) > 1
    assert both.max_second_eigenvalue == pytest.approx(0.5)
    assert both.proportion == pytest.approx(0.30)

    no_eigen_failure = cluster_variables(values, max_second_eigenvalue=2.0, **parameters)
    proportion_fallback = cluster_variables(values, proportion=0.75, **parameters)
    both_fallback = cluster_variables(
        values,
        max_second_eigenvalue=2.0,
        proportion=0.75,
        **parameters,
    )
    assert len(no_eigen_failure.clusters) == 1
    assert both_fallback.clusters == proportion_fallback.clusters
    assert len(both_fallback.clusters) > 1


def test_proportion_above_one_is_a_percentage_and_centroid_rejects_second_eigenvalue() -> None:
    values = _matrix(seed=19)
    percent = cluster_variables(values, proportion=75, backend="python", quality="fast")
    fraction = cluster_variables(values, proportion=0.75, backend="python", quality="fast")
    assert percent.proportion == pytest.approx(0.75)
    assert percent.clusters == fraction.clusters

    centroid = cluster_variables(values, component="centroid", backend="python", quality="fast")
    assert centroid.proportion == pytest.approx(0.75)
    assert centroid.max_second_eigenvalue is None
    capped = cluster_variables(
        values,
        component="centroid",
        max_clusters=2,
        backend="python",
        quality="fast",
    )
    assert capped.proportion == pytest.approx(1.0)
    assert len(capped.clusters) <= 2

    with pytest.raises(
        ValueError,
        match=(
            "^component='centroid' cannot be combined with "
            "max_second_eigenvalue. Use proportion.$"
        ),
    ):
        cluster_variables(values, component="centroid", max_second_eigenvalue=1.0)


def test_max_clusters_caps_splits_without_zeroing_the_historical_threshold() -> None:
    case = _fixture_case("proportion_does_not_split")
    values = np.asarray(case["X"], dtype=np.float64)
    capped = cluster_variables(values, max_clusters=5, backend="python", quality="balanced")
    assert capped.max_second_eigenvalue == 1.0
    assert capped.clusters == [[0, 1, 2, 3, 4, 5]]

    forced = cluster_variables(
        values,
        proportion=0.99,
        max_clusters=1,
        backend="python",
        quality="fast",
    )
    assert len(forced.clusters) == 1


def test_scoring_standardizes_correlation_and_only_centers_covariance() -> None:
    values = _matrix(seed=23)
    scales = np.array([1.0, 8.0, 0.2, 5.0, 0.4])
    scaled = values * scales
    correlation = cluster_variables(values, backend="python", quality="exact")
    correlation_scaled = cluster_variables(scaled, backend="python", quality="exact")
    scores = correlation.score_observations(values)
    scaled_scores = correlation_scaled.score_observations(scaled)

    assert scores.shape == (values.shape[0], len(correlation.clusters))
    np.testing.assert_allclose(scores, scaled_scores, rtol=1e-8, atol=1e-8)
    centered_scores = scores - scores.mean(axis=0)
    for cluster_id, _members in enumerate(correlation.clusters):
        variance = float(np.mean(centered_scores[:, cluster_id] ** 2))
        eigenvalue = float(
            correlation.cluster_table.loc[
                correlation.cluster_table["cluster"] == cluster_id, "eigenvalue_1"
            ].iloc[0]
        )
        assert variance == pytest.approx(eigenvalue, rel=1e-6, abs=1e-8)

    covariance = cluster_variables(
        values * scales,
        matrix="covariance",
        backend="python",
        quality="exact",
    )
    raw_centered = values * scales - covariance.means
    np.testing.assert_allclose(
        covariance.score_observations(values * scales),
        raw_centered @ covariance.score_coefficients,
    )
    standardized = raw_centered / _population_correlation_scales(values * scales)
    assert not np.allclose(
        covariance.score_observations(values * scales),
        standardized @ covariance.score_coefficients,
    )


def _population_correlation_scales(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    return np.where(scales > np.finfo(np.float64).eps, scales, 1.0)


def test_own_and_nearest_r2_follow_the_fitted_component() -> None:
    values = _matrix(seed=29) * np.array([1.0, 6.0, 0.3, 4.0, 0.8])
    for component in ("principal", "centroid"):
        for matrix in ("correlation", "covariance"):
            kwargs: dict[str, object] = {
                "backend": "python",
                "quality": "exact",
                "component": component,
                "matrix": matrix,
            }
            if component == "principal" and matrix == "correlation":
                kwargs["max_second_eigenvalue"] = 0.2
            model = cluster_variables(values, **kwargs)
            association = model.correlation
            table = model.feature_table.set_index("feature_index")
            assert list(model.feature_table.columns) == TABLE_COLUMNS
            for feature in range(values.shape[1]):
                own_cluster = int(table.loc[feature, "cluster"])
                members = model.clusters[own_cluster]
                vector = model.score_coefficients[members, own_cluster]
                own = _squared_correlation(association, feature, members, vector)
                assert float(table.loc[feature, "rs_own"]) == pytest.approx(own, rel=1e-8, abs=1e-8)
                competitors = []
                for other_id, other in enumerate(model.clusters):
                    if other_id == own_cluster:
                        continue
                    other_vector = model.score_coefficients[other, other_id]
                    competitors.append(
                        _squared_correlation(association, feature, other, other_vector)
                    )
                nearest = max(competitors) if competitors else 0.0
                assert float(table.loc[feature, "rs_nearest"]) == pytest.approx(
                    nearest, rel=1e-8, abs=1e-8
                )
                assert 0.0 <= float(table.loc[feature, "rs_own"]) <= 1.0
                assert 0.0 <= float(table.loc[feature, "rs_nearest"]) <= 1.0


def test_each_ordered_cluster_is_decomposed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from varclus_ace import clustering as clustering_mod

    formed: list[tuple[int, ...]] = []
    real_sub = clustering_mod._take_submatrix

    def spy_sub(matrix, cluster):
        formed.append(tuple(cluster))
        return real_sub(matrix, cluster)

    eig_widths: list[int] = []
    real_eigh = np.linalg.eigh

    def spy_eigh(matrix, *args, **kwargs):
        eig_widths.append(int(matrix.shape[0]))
        return real_eigh(matrix, *args, **kwargs)

    monkeypatch.setattr(clustering_mod, "_take_submatrix", spy_sub)
    monkeypatch.setattr(np.linalg, "eigh", spy_eigh)
    values = np.random.default_rng(19).normal(size=(60, 12))
    cluster_variables(
        values,
        backend="python",
        quality="exact",
        max_second_eigenvalue=0.0,
        max_clusters=4,
    )

    assert formed
    assert len(formed) == len(set(formed))
    assert eig_widths == [len(members) for members in formed if len(members) > 1]


def test_empty_matrix_scores_zero_columns() -> None:
    model = cluster_variables(np.empty((4, 0)), backend="python")
    assert model.clusters == []
    assert model.score_observations(np.empty((3, 0))).shape == (3, 0)


def test_zero_row_clustering_uses_finite_training_location() -> None:
    values = np.empty((0, 3), dtype=np.float64)
    np.testing.assert_array_equal(_safe_correlation(values), np.eye(3))
    model = cluster_variables(values, backend="python")
    np.testing.assert_array_equal(model.correlation, np.eye(3))
    np.testing.assert_array_equal(model.means, np.zeros(3))
    np.testing.assert_array_equal(model.scales, np.ones(3))
    covariance = cluster_variables(values, matrix="covariance", backend="python")
    np.testing.assert_array_equal(covariance.correlation, np.zeros((3, 3)))
    np.testing.assert_array_equal(covariance.means, np.zeros(3))


@pytest.mark.parametrize("max_clusters", [True, np.bool_(True), 0, 1.5])
def test_cluster_variables_rejects_non_integer_cluster_caps(max_clusters) -> None:
    with pytest.raises(ValueError, match="max_clusters"):
        cluster_variables(np.eye(3), max_clusters=max_clusters)


def test_cluster_variables_rejects_wrong_feature_name_count() -> None:
    with pytest.raises(ValueError, match="feature_names has 2 entries; expected 3"):
        cluster_variables(np.eye(3), feature_names=["first", "second"])


def test_varclusace_defaults_stay_principal_correlation_and_score_is_separate() -> None:
    rng = np.random.default_rng(31)
    rows = 90
    latent = rng.normal(size=rows)
    frame = pd.DataFrame(
        {
            "a": latent + rng.normal(scale=0.05, size=rows),
            "b": latent + rng.normal(scale=0.05, size=rows),
            "c": rng.normal(size=rows),
            "d": rng.normal(size=rows),
        }
    )
    selector = VarClusACE(
        encoding="unsupervised",
        screening="none",
        quality="exact",
        backend="python",
        n_jobs=1,
        random_state=0,
    )
    assert selector.component == "principal"
    assert selector.matrix == "correlation"
    assert selector.proportion is None
    assert selector.max_second_eigenvalue == "auto"
    assert selector.max_clusters is None

    transformed = selector.fit_transform(frame)
    scores = selector.score_observations(frame)
    assert selector.best_params_["component"] == "principal"
    assert selector.best_params_["matrix"] == "correlation"
    assert selector.best_params_["max_second_eigenvalue"] == 1.0
    assert selector.best_params_["proportion"] is None
    assert scores.shape == (rows, len(selector.cluster_model_.clusters))
    assert scores.shape[1] != transformed.shape[1] or not np.allclose(scores, transformed)
    assert np.isfinite(scores).all()

    encoded = selector.preprocessor_.transform(frame)
    collapsed = selector._collapse_groups(
        encoded,
        selector.preprocessor_.feature_groups_,
        selector.n_features_in_,
    )
    np.testing.assert_allclose(
        selector.collapse_projector_.transform(encoded),
        collapsed,
    )
    active = collapsed[:, selector.active_feature_indices_]
    np.testing.assert_allclose(
        scores,
        selector.cluster_model_.score_observations(active),
    )
    head_scores = selector.score_observations(frame.head(4))
    assert head_scores.shape == (4, scores.shape[1])

    with pytest.raises(ValueError, match="centroid"):
        VarClusACE(component="centroid", max_second_eigenvalue=1.0).fit(frame)

    centroid = VarClusACE(
        encoding="unsupervised",
        screening="none",
        component="centroid",
        quality="fast",
        backend="python",
        n_jobs=1,
        random_state=0,
    ).fit(frame)
    assert centroid.cluster_model_.component == "centroid"
    assert centroid.cluster_model_.proportion == pytest.approx(0.75)
    assert centroid.score_observations(frame).shape[1] == len(centroid.cluster_model_.clusters)

    covariance = VarClusACE(
        encoding="unsupervised",
        screening="none",
        matrix="covariance",
        quality="fast",
        backend="python",
        n_jobs=1,
        random_state=0,
    ).fit(frame)
    assert covariance.cluster_model_.matrix == "covariance"
    assert covariance.best_params_["max_second_eigenvalue"] == pytest.approx(
        float(np.mean(np.diag(covariance.cluster_model_.correlation)))
    )


def test_collapse_projector_matches_multiclass_training_blocks() -> None:
    rng = np.random.default_rng(12)
    n = 80
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "x_copy": rng.normal(size=n),
            "cat": rng.choice(["a", "b", "c"], size=n),
        }
    )
    frame["x_copy"] = frame["x"] + rng.normal(scale=0.05, size=n)
    target = np.digitize(frame["x"], [-0.5, 0.5])
    selector = VarClusACE(
        optimization="fast",
        quality="fast",
        backend="python",
        n_jobs=1,
    ).fit(frame, target)
    encoded = selector.preprocessor_.transform(frame)
    groups = selector.preprocessor_.feature_groups_
    collapsed = selector._collapse_groups(
        encoded,
        groups,
        selector.n_features_in_,
    )
    fresh = _CollapseProjector.fit(encoded, groups, selector.n_features_in_)
    np.testing.assert_allclose(fresh.transform(encoded), collapsed)
    scores = selector.score_observations(frame)
    assert scores.shape == (n, len(selector.cluster_model_.clusters))
    assert np.isfinite(scores).all()
