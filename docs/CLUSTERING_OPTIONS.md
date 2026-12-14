# Clustering options

Version documented: **0.4.0a5**.

The default `cluster_variables` call is divisive principal-component clustering of a correlation matrix. The numerical fixtures in `tests/fixtures/cluster_variables_parity.json` freeze that Python reference output. The options below do not change that default path.

## What the default call does

`cluster_variables(..., backend="python")` with no component, matrix, or proportion override builds the correlation with `_python_correlation`. `_safe_correlation` is the same formula and is still in `clustering.py`. Both of them:

1. center each column;
2. divide by the population standard deviation, replacing a zero scale with one;
3. form $Z^\top Z / n$;
4. symmetrize, clip to $[-1, 1]$, and set the diagonal to one.

The component of a cluster is the leading eigenvector of that correlation submatrix. $\lambda_1$ and $\lambda_2$ are the first two eigenvalues. The split candidate is the cluster with the largest $\lambda_2$. Splitting stops when every remaining $\lambda_2$ is at or below `max_second_eigenvalue` (default 1), when `max_clusters` is reached, or when every cluster is a singleton. The initial bipartition searches 181 quartimax-style angles on $[-\pi/4, \pi/4]$. `fast` uses vectorized nearest-component reassignment for at most 4 passes. `balanced` uses that reassignment for at most 10 passes and then keeps a bounded ambiguous move only when $J$ improves by more than $10^{-10}$. `exact` may run up to 30 passes, and it keeps a local move only when

```math
J=\lambda_1(L)+\lambda_1(R)
```

improves by more than $10^{-10}$.

Reported columns are the partition, $\lambda_1$, $\lambda_2$, `rs_own`, `rs_nearest`, and

```math
\mathrm{variance\_proportion}=\lambda_1/m,
```

where $m$ is the number of variables in the cluster. `rs_own` and `rs_nearest` are squared correlations with the leading eigenvector of the own cluster and of the nearest other cluster. `component_loading` stores the coordinate $v_j\sqrt{\lambda_1}$. That is a loading, not a score for a row.

`VarClusACE.transform` returns the selected original columns or the selected encoded columns. Cluster-component scores are the separate method `score_observations`.

The selector can keep a second representative when $\lambda_2\ge 0.75$, or when the cluster has at least five variables and `variance_proportion` is below 0.60. That rule chooses representatives after clustering. It does not decide whether a cluster splits.

The default call remains correlation, leading eigenvector, threshold 1, `max_clusters=None`, and `quality="balanced"` on `cluster_variables`. `VarClusACE()` still resolves `quality="auto"` and `backend="auto"`, with `component="principal"`, `matrix="correlation"`, and `proportion=None`. The JSON oracle still pins `backend="python"`, and its numbers stay the Python reference. The same test file replays that partition with `backend="auto"`, the correlation engine `VarClusACE()` selects. Rust pair-dots are used at or below 3,000 rows and 16 columns, and NumPy BLAS is used above either limit. Every frozen matrix is inside the Rust limit, so that replay used Rust. The partition matched the oracle, and $\lambda_1$, $\lambda_2$, `rs_own`, `rs_nearest`, and `variance_proportion` stayed inside the fixture tolerance. The Rust CPU kernel also divides the cross-product by the number of rows. That kernel is still a correlation kernel.

## Optional arguments

`component`, `matrix`, and `proportion` are optional. Omitting them leaves the default call above.

| Argument | Behavior |
|---|---|
| `component="principal"` | The component is the leading eigenvector. $R^2$ is the squared correlation with that vector. |
| `component="centroid"` | The component is the normalized vector of ones. Explained variance on a correlation block is $1^\top R 1/m$. $R^2$ and scores use that vector. The initial split still uses the two leading eigenvectors. |
| `matrix="covariance"` | The matrix is the centered Gram product divided by $n$, with no scaling and no clip to $[-1,1]$. When `max_second_eigenvalue` is left unset, the threshold is the average diagonal of that matrix, not 1. |
| `max_second_eigenvalue` | The candidate is the cluster with the largest second eigenvalue, and only if that eigenvalue is greater than the threshold. |
| `proportion` | The candidate is the cluster with the smallest explained proportion, and only if that proportion is less than the threshold. A value greater than 1 is read as a percentage, so 75 and 0.75 match. |
| `max_clusters` | Splitting stops once that many clusters exist. |
| `rs_own`, `rs_nearest` | Squared correlation with the fitted component of the own cluster and of the nearest other cluster. |
| `score_observations` | `ClusterModel.score_observations` and `VarClusACE.score_observations`. Correlation scores standardize with the training mean and population scale. Covariance scores only center. Coefficients are the eigenvector, or the equal centroid weights. `transform` still returns the selected columns. |

`component="centroid"` cannot be combined with an explicit `max_second_eigenvalue`. Use `proportion`.

When neither `max_second_eigenvalue` nor `proportion` is passed, the reference chooses the stop from the component and the matrix:

- centroid, and `max_clusters` is unset: `proportion=0.75`, and the second eigenvalue does not decide the split;
- centroid, and `max_clusters` is set: `proportion=1`;
- principal correlation: `max_second_eigenvalue=1`;
- principal covariance: `max_second_eigenvalue` is the average variance.

When both `max_second_eigenvalue` and `proportion` are set, the reference first splits a cluster whose second eigenvalue is above the threshold. Only if none is, it splits the cluster with the smallest explained proportion below `proportion`. Both controls do not have to fail on the same cluster.

`cluster_variables(X, max_clusters=k)` keeps the threshold at 1 on a correlation matrix. Changing that would move the frozen `max_clusters` results.

The proportion that decides a split is the variance explained by the fitted component divided by the trace of the cluster block. For principal correlation that is still $\lambda_1/m$. For centroid and for covariance it uses that component's own explained variance. `eigenvalue_1` and `eigenvalue_2` remain the eigenvalues of the block in every mode. The representative rule in `VarClusACE` still reads the reported `variance_proportion`; it is not a second stopping rule.

Native `backend="rust"` and `backend="gpu"` still build a correlation. Covariance stays on the Python reference and raises if those backends are requested.

## What the fixtures lock

`tests/test_cluster_variables_parity.py` replays `tests/fixtures/cluster_variables_parity.json`. The Python-reference replay pins `backend="python"`. The same file also replays `backend="auto"`. On this fixture that call used Rust and matched the same partitions.

Partitions match exactly. $\lambda_1$, $\lambda_2$, `rs_own`, `rs_nearest`, and `variance_proportion` match with relative tolerance $10^{-8}$ and absolute tolerance $10^{-8}$.

| Case | What it freezes |
|---|---|
| `population_correlation_divisor` | The $4\times 2$ matrix with rows $(1,2)$, $(3,6)$, $(5,4)$, $(7,8)$. Population scales give correlation $0.8$. Dividing that same population-scaled Gram by $n-1$ and then clipping yields $1$, so the final divisor is visible. `_safe_correlation` and `_python_correlation` both follow $/n$. |
| `two_latent_groups` | Partition `[[0, 1, 2], [3, 4, 5]]` under `fast`, `balanced`, and `exact`. Cluster 0 has $\lambda_1\approx 2.976$. The centroid quantity $1^\top R 1/m$ on that cluster is about $0.343$, so the reported eigenvalue is not a centroid variance. Multiplying the columns by $(1, 10, 0.01, 100, 0.2, 50)$ leaves the partition and the diagnostics unchanged. |
| `three_groups_max_clusters` | `max_clusters=2` stops at `[[0, 1, 4, 5], [2, 3]]` while one cluster still has $\lambda_2>1$ and `variance_proportion`<0.75. |
| `proportion_does_not_split` | One cluster of six variables remains. Its $\lambda_2$ is about $0.910$, at or below the default threshold of 1, and its `variance_proportion` is about $0.416$, below $0.75$. The low proportion does not cause a split. |
| `local_search_quality` | On this matrix, `fast` returns `[[0, 1, 4, 6], [2, 3, 5, 7]]`. `balanced` and `exact` return `[[0, 1, 4, 5, 6], [2, 3, 7]]`. |
| `singleton` | Eigenvalues $(1, 0)$ and `variance_proportion` 1. |
| `empty` | Zero columns produce an empty partition. |

The $181$-angle grid and the thresholds $30$ and $10^{-10}$ are recorded in the fixture and checked against `_quartimax_two`.

## What the numbers are

The correlation divides by $n$. The fixture isolates that divisor: the same population-scaled Gram divided by $n-1$ and then clipped does not match.

The initializer is the 181-angle search on $[-\pi/4, \pi/4]$.

On `proportion_does_not_split`, the default call still stops, because that path uses `max_second_eigenvalue=1`. `proportion` is unset, so the reported proportion near $0.42$ does not split the cluster. Passing `proportion=0.75` does split. That partition is the output of this reference.

The frozen fixture records `centroid`, `covariance`, `proportion_stopping_rule`, and `observation_scoring` as false because those flags describe the default path that the JSON locks. The options exist beside that path. Scoring coefficients are not columns of the frozen feature table.

`backend="auto"` uses the Rust CPU kernel at or below 3,000 rows and 16 columns when the native extension is installed, and NumPy BLAS above either limit. The replay of this fixture used Rust and matched the frozen partition. The JSON numbers are still the Python reference for the split, the quartimax grid, and the $/n$ formula. They were not rewritten from the Rust run.
