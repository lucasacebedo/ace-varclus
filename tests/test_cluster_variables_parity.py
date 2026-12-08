"""Frozen principal-correlation output of ``cluster_variables``.

The JSON fixture is the Python reference oracle (``backend="python"``).
``test_frozen_partition_matches_the_backend_varclus_ace_selects`` replays
that partition with ``backend="auto"``.
See ``docs/CLUSTERING_OPTIONS.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from varclus_ace._backend import _python_correlation, native_available
from varclus_ace._native_kernels import (
    _RUST_GRAM_MAX_COLUMNS,
    _RUST_GRAM_MAX_ROWS,
    prefer_rust_gram,
)
from varclus_ace.clustering import _quartimax_two, _safe_correlation, cluster_variables

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "cluster_variables_parity.json"

FEATURE_COLUMNS = [
    "feature_index",
    "feature",
    "cluster",
    "rs_own",
    "rs_nearest",
    "rs_ratio",
    "component_loading",
]
CLUSTER_COLUMNS = [
    "cluster",
    "n_features",
    "eigenvalue_1",
    "eigenvalue_2",
    "variance_proportion",
]


def _document() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _case(document: dict, case_id: str) -> dict:
    for case in document["cases"]:
        if case["id"] == case_id:
            return case
    raise AssertionError(f"missing fixture case {case_id}")


def _fit(case: dict, **overrides: object):
    parameters = dict(case["parameters"])
    parameters.update(overrides)
    values = np.asarray(case["X"], dtype=np.float64)
    return cluster_variables(values, **parameters)


def _close(actual: float, expected: float, *, rtol: float, atol: float) -> bool:
    return bool(np.isclose(actual, expected, rtol=rtol, atol=atol))


def _assert_frozen(
    model,
    expected: dict,
    *,
    rtol: float,
    atol: float,
    backend: str = "python",
) -> None:
    assert model.backend == backend
    assert model.clusters == expected["partition"]
    assert len(model.cluster_table) == len(expected["clusters"])
    for row, wanted, members in zip(
        model.cluster_table.itertuples(index=False),
        expected["clusters"],
        model.clusters,
        strict=True,
    ):
        assert int(row.cluster) == wanted["cluster"]
        assert _close(row.eigenvalue_1, wanted["eigenvalue_1"], rtol=rtol, atol=atol)
        assert _close(row.eigenvalue_2, wanted["eigenvalue_2"], rtol=rtol, atol=atol)
        assert _close(
            row.variance_proportion,
            wanted["variance_proportion"],
            rtol=rtol,
            atol=atol,
        )
        assert _close(
            row.variance_proportion,
            row.eigenvalue_1 / max(len(members), 1),
            rtol=rtol,
            atol=atol,
        )

    assert len(model.feature_table) == len(expected["variables"])
    if expected["variables"]:
        assert list(model.feature_table.columns) == FEATURE_COLUMNS
        assert "score" not in model.feature_table.columns
        ordered = model.feature_table.sort_values("feature_index").reset_index(drop=True)
        for row, wanted in zip(
            ordered.itertuples(index=False),
            expected["variables"],
            strict=True,
        ):
            assert int(row.feature_index) == wanted["feature_index"]
            assert row.feature == wanted["feature"]
            assert int(row.cluster) == wanted["cluster"]
            assert _close(row.rs_own, wanted["rs_own"], rtol=rtol, atol=atol)
            assert _close(row.rs_nearest, wanted["rs_nearest"], rtol=rtol, atol=atol)
    else:
        assert model.feature_table.empty
    if len(model.cluster_table):
        assert list(model.cluster_table.columns) == CLUSTER_COLUMNS


def _clip_symmetric(raw: np.ndarray) -> np.ndarray:
    clipped = np.clip((raw + raw.T) * 0.5, -1.0, 1.0)
    np.fill_diagonal(clipped, 1.0)
    return clipped


def test_fixture_records_the_current_algorithm_contract() -> None:
    document = _document()
    spec = document["frozen_algorithm"]

    assert document["oracle"] == "backend=python"
    assert spec["component"] == "leading_eigenvector"
    assert spec["matrix"] == "correlation"
    assert spec["correlation_divisor"] == "n"
    assert spec["scale"] == "population_standard_deviation"
    assert spec["quartimax_angles"] == 181
    assert spec["quartimax_angle_min"] == "-pi/4"
    assert spec["quartimax_angle_max"] == "pi/4"
    assert spec["refine_max_iterations"] == 30
    assert spec["local_move_tolerance"] == 1e-10
    assert spec["default_max_second_eigenvalue"] == 1.0
    assert spec["default_max_clusters"] is None
    assert spec["default_quality"] == "balanced"
    assert spec["centroid"] is False
    assert spec["covariance"] is False
    assert spec["proportion_stopping_rule"] is False
    assert spec["observation_scoring"] is False
    assert document["comparison"] == {"partition": "exact", "rtol": 1e-8, "atol": 1e-8}


def test_safe_correlation_divides_by_n() -> None:
    case = _case(_document(), "population_correlation_divisor")
    values = np.asarray(case["X"], dtype=np.float64)
    n_rows = values.shape[0]
    centered = values - values.mean(axis=0)
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    standardized = centered / scales
    divided_by_n = _clip_symmetric(standardized.T @ standardized / n_rows)
    divided_by_n_minus_1 = _clip_symmetric(standardized.T @ standardized / (n_rows - 1))

    actual = _safe_correlation(values)
    python_reference = _python_correlation(values)
    expected = np.asarray(case["correlation"], dtype=np.float64)
    rejected = np.asarray(
        case["correlation_if_population_gram_divided_by_n_minus_1"],
        dtype=np.float64,
    )

    np.testing.assert_allclose(actual, divided_by_n, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(python_reference, actual, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(divided_by_n_minus_1, rejected, rtol=0.0, atol=1e-12)
    assert not np.allclose(actual, rejected)


def test_quartimax_initializer_uses_the_frozen_181_angle_grid() -> None:
    spec = _document()["frozen_algorithm"]
    loadings = np.array(
        [
            [0.90, 0.10],
            [0.20, 0.80],
            [-0.70, 0.40],
            [0.30, -0.60],
        ],
        dtype=np.float64,
    )
    angles = np.linspace(-np.pi / 4.0, np.pi / 4.0, spec["quartimax_angles"])
    cosines = np.cos(angles)
    sines = np.sin(angles)
    first = loadings[:, 0][:, None] * cosines + loadings[:, 1][:, None] * sines
    second = -loadings[:, 0][:, None] * sines + loadings[:, 1][:, None] * cosines
    index = int(np.argmax(np.sum(first**4 + second**4, axis=0)))
    rotation = np.array(
        [[cosines[index], -sines[index]], [sines[index], cosines[index]]],
        dtype=np.float64,
    )

    np.testing.assert_allclose(_quartimax_two(loadings), loadings @ rotation, rtol=0.0, atol=0.0)


def test_frozen_partition_matches_the_backend_varclus_ace_selects() -> None:
    """Replay the frozen partition with the backend ``VarClusACE()`` selects.

    The JSON oracle stays ``backend="python"`` and its numbers are not
    replaced. This replay passes ``backend="auto"``. At or below 3,000 rows
    and 16 columns that choice is the Rust pair-dot kernel. Above either
    limit it is NumPy BLAS. Every matrix in this fixture is inside the Rust
    limit, so the run uses Rust.
    """
    assert _RUST_GRAM_MAX_ROWS == 3_000
    assert _RUST_GRAM_MAX_COLUMNS == 16
    assert native_available()

    document = _document()
    rtol = document["comparison"]["rtol"]
    atol = document["comparison"]["atol"]
    used: set[str] = set()

    for case in document["cases"]:
        values = np.asarray(case["X"], dtype=np.float64)
        rows, cols = values.shape
        selected = "rust" if prefer_rust_gram(rows, cols) else "python"
        assert rows <= _RUST_GRAM_MAX_ROWS
        assert cols <= _RUST_GRAM_MAX_COLUMNS
        assert selected == "rust"

        jobs: list[tuple[str | None, dict]] = []
        if "qualities" in case:
            jobs.extend((quality, case["qualities"][quality]) for quality in case["qualities"])
        else:
            jobs.append((None, case["expected"]))
            jobs.extend(
                (quality, case["expected"]) for quality in case.get("qualities_agree", [])
            )

        for quality, expected in jobs:
            overrides: dict[str, object] = {"backend": "auto"}
            if quality is not None:
                overrides["quality"] = quality
            model = _fit(case, **overrides)
            assert model.backend_reason is not None
            assert "Rust" in model.backend_reason
            _assert_frozen(model, expected, rtol=rtol, atol=atol, backend=selected)
            used.add(model.backend)

    assert used == {"rust"}


def test_cluster_variables_matches_frozen_output() -> None:
    document = _document()
    rtol = document["comparison"]["rtol"]
    atol = document["comparison"]["atol"]

    for case in document["cases"]:
        if "qualities" in case:
            for quality, expected in case["qualities"].items():
                _assert_frozen(_fit(case, quality=quality), expected, rtol=rtol, atol=atol)
            continue

        expected = case["expected"]
        _assert_frozen(_fit(case), expected, rtol=rtol, atol=atol)
        for quality in case.get("qualities_agree", []):
            _assert_frozen(_fit(case, quality=quality), expected, rtol=rtol, atol=atol)


def test_proportion_is_not_a_split_rule_and_centroid_is_not_the_component() -> None:
    document = _document()
    rtol = document["comparison"]["rtol"]
    atol = document["comparison"]["atol"]

    proportion = _case(document, "proportion_does_not_split")
    proportion_model = _fit(proportion)
    assert proportion_model.clusters == [[0, 1, 2, 3, 4, 5]]
    proportion_row = proportion_model.cluster_table.iloc[0]
    assert float(proportion_row["eigenvalue_2"]) <= 1.0
    assert float(proportion_row["variance_proportion"]) < 0.75

    groups = _case(document, "two_latent_groups")
    groups_model = _fit(groups)
    members = groups_model.clusters[0]
    submatrix = groups_model.correlation[np.ix_(members, members)]
    ones = np.ones(len(members))
    centroid_variance = float(ones @ submatrix @ ones / len(members))
    principal = float(groups_model.cluster_table.iloc[0]["eigenvalue_1"])
    assert _close(
        centroid_variance,
        groups["centroid_component_variance_cluster_0"],
        rtol=rtol,
        atol=atol,
    )
    assert abs(centroid_variance - principal) > 0.5

    capped = _fit(_case(document, "three_groups_max_clusters"))
    assert len(capped.clusters) == 2
    assert float(capped.cluster_table["eigenvalue_2"].max()) > 1.0
    assert float(capped.cluster_table["variance_proportion"].min()) < 0.75


def test_default_path_is_correlation_not_covariance() -> None:
    document = _document()
    case = _case(document, "two_latent_groups")
    rtol = document["comparison"]["rtol"]
    atol = document["comparison"]["atol"]
    scales = np.asarray(case["column_scales"], dtype=np.float64)
    scaled = np.asarray(case["X"], dtype=np.float64) * scales
    baseline = _fit(case)
    rescaled = cluster_variables(scaled, **case["parameters"])

    assert rescaled.clusters == baseline.clusters
    np.testing.assert_allclose(rescaled.correlation, baseline.correlation, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        rescaled.cluster_table[["eigenvalue_1", "eigenvalue_2", "variance_proportion"]],
        baseline.cluster_table[["eigenvalue_1", "eigenvalue_2", "variance_proportion"]],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        rescaled.feature_table[["rs_own", "rs_nearest"]].to_numpy(),
        baseline.feature_table[["rs_own", "rs_nearest"]].to_numpy(),
        rtol=rtol,
        atol=atol,
    )


def test_local_search_partition_differs_from_fast_assignment() -> None:
    case = _case(_document(), "local_search_quality")
    fast = case["qualities"]["fast"]["partition"]
    balanced = case["qualities"]["balanced"]["partition"]
    exact = case["qualities"]["exact"]["partition"]

    assert fast != exact
    assert balanced == exact
    assert balanced != fast
    assert _fit(case, quality="fast").clusters == fast
    assert _fit(case, quality="balanced").clusters == balanced
    assert _fit(case, quality="exact").clusters == exact
