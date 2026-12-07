# Gap versus SAS PROC VARCLUS

Version documented: **0.4.0a1**.

`cluster_variables` is a divisive principal-component clustering of a correlation matrix. It is not an implementation of SAS PROC VARCLUS. The numerical fixtures in `tests/fixtures/cluster_variables_parity.json` freeze the current Python reference output. They are not SAS reference results, and they do not change the default algorithm.

The procedure described below is SAS/STAT 15.1, The VARCLUS Procedure ([SAS/STAT 15.1 user's guide](https://support.sas.com/documentation/onlinedoc/stat/151/varclus.pdf), consulted 7 December 2026). This page paraphrases that specification so later work does not invent a stopping rule. It does not copy SAS output into the engine.

## What the current engine does

`cluster_variables(..., backend="python")` builds the correlation with `_python_correlation`. `_safe_correlation` is the same formula and is still in `clustering.py`. Both of them:

1. center each column;
2. divide by the population standard deviation, replacing a zero scale with one;
3. form $Z^\top Z / n$;
4. symmetrize, clip to $[-1, 1]$, and set the diagonal to one.

The component of a cluster is the leading eigenvector of that correlation submatrix. $\lambda_1$ and $\lambda_2$ are the first two eigenvalues. The split candidate is the cluster with the largest $\lambda_2$. Splitting stops when every remaining $\lambda_2$ is at or below `max_second_eigenvalue` (default 1), when `max_clusters` is reached, or when every cluster is a singleton. The initial bipartition searches 181 quartimax-style angles on $[-\pi/4, \pi/4]$. `fast` and `balanced` reassign each variable to the nearer component, for at most 4 and 10 passes. Only `exact` evaluates single-variable moves, for at most 30 passes, and keeps a move only when

```math
J=\lambda_1(L)+\lambda_1(R)
```

improves by more than $10^{-10}$.

Reported columns are the partition, $\lambda_1$, $\lambda_2$, `rs_own`, `rs_nearest`, and

```math
\mathrm{variance\_proportion}=\lambda_1/m,
```

where $m$ is the number of variables in the cluster. `rs_own` and `rs_nearest` are squared correlations with the leading eigenvector of the own cluster and of the nearest other cluster. `component_loading` stores the coordinate $v_j\sqrt{\lambda_1}$. That is a loading, not a score for a row.

`VarClusACE.transform` returns the selected original columns or the selected encoded columns. It does not score observations with cluster-component coefficients.

The selector can keep a second representative when $\lambda_2\ge 0.75$, or when the cluster has at least five variables and `variance_proportion` is below 0.60. That rule chooses representatives after clustering. It does not decide whether a cluster splits.

The default call remains correlation, leading eigenvector, threshold 1, `max_clusters=None`, and `quality="balanced"` on `cluster_variables`. `VarClusACE` still resolves `quality="auto"` and `backend="auto"`. These fixtures pin `backend="python"` so the oracle does not depend on the native extension. The Rust CPU kernel also divides the cross-product by the number of rows. That shared divisor is not a centroid mode, a covariance mode, a PROPORTION stop, or observation scoring.

## What is absent

| PROC VARCLUS | Current `main` |
|---|---|
| Centroid component: unweighted average of the standardized variables, or of the raw variables when `COVARIANCE` is set | Absent. The only component is the leading eigenvector. `CENTROID` is not a parameter. |
| `COVARIANCE` | Absent. Every path standardizes and builds a correlation. |
| `PROPORTION=` as a splitting rule | Absent. `variance_proportion` is reported and is read by the representative rule above. It never accepts or rejects a split. |
| Observation scores (`OUTSTAT` `_TYPE_='SCORE'`, then PROC SCORE) | Absent. There are no scoring coefficients and no per-row component score. |
| Default variance divisor `VARDEF=DF` ($n-1$) | Not used. `_safe_correlation` and `_python_correlation` divide by $n$. |

`CENTROID` and `MAXEIGEN=` cannot be combined in PROC VARCLUS. This engine has neither the centroid component nor a switch that would enforce that restriction.

## SAS splitting rule, not implemented here

When neither `MAXEIGEN=` nor `PROPORTION=` is set, PROC VARCLUS chooses the default from the component:

- with `CENTROID`, the default stop is `PROPORTION=0.75`;
- without `CENTROID`, the stop is `MAXEIGEN`. The default value is 1 on a correlation matrix. On a covariance matrix it is the average variance of the variables being clustered.

When both `MAXEIGEN=` and `PROPORTION=` are set, PROC VARCLUS first splits a cluster that fails `MAXEIGEN`. Only if none does, it splits a cluster whose explained proportion is below `PROPORTION`. `MAXCLUSTERS=` caps the number of clusters. Setting `MAXCLUSTERS=` without `MAXEIGEN=` also changes the SAS default for `MAXEIGEN` (it becomes zero, with the centroid exceptions documented by SAS). The combination belongs in a future option set. It must be copied from that specification. It is not inferred inside the current core, and this change does not add it.

## What the fixtures lock

`tests/test_cluster_variables_parity.py` replays `tests/fixtures/cluster_variables_parity.json`.

Partitions match exactly. $\lambda_1$, $\lambda_2$, `rs_own`, `rs_nearest`, and `variance_proportion` match with relative tolerance $10^{-8}$ and absolute tolerance $10^{-8}$.

| Case | What it freezes |
|---|---|
| `population_correlation_divisor` | The $4\times 2$ matrix with rows $(1,2)$, $(3,6)$, $(5,4)$, $(7,8)$. Population scales give correlation $0.8$. Dividing that same population-scaled Gram by $n-1$ and then clipping yields $1$, so the final divisor is visible. `_safe_correlation` and `_python_correlation` both follow $/n$. |
| `two_latent_groups` | Partition `[[0, 1, 2], [3, 4, 5]]` under `fast`, `balanced`, and `exact`. Cluster 0 has $\lambda_1\approx 2.976$. The centroid quantity $1^\top R 1/m$ on that cluster is about $0.343$, so the reported eigenvalue is not a centroid variance. Multiplying the columns by $(1, 10, 0.01, 100, 0.2, 50)$ leaves the partition and the diagnostics unchanged. |
| `three_groups_max_clusters` | `max_clusters=2` stops at `[[0, 1, 4, 5], [2, 3]]` while one cluster still has $\lambda_2>1$ and `variance_proportion`<0.75. |
| `proportion_does_not_split` | One cluster of six variables remains. Its $\lambda_2$ is about $0.910$, at or below the default threshold of 1, and its `variance_proportion` is about $0.416$, below $0.75$. The low proportion does not cause a split. |
| `local_search_quality` | On this matrix, `fast` and `balanced` return `[[0, 1, 4, 6], [2, 3, 5, 7]]`. `exact` returns `[[0, 1, 4, 5, 6], [2, 3, 7]]`. |
| `singleton` | Eigenvalues $(1, 0)$ and `variance_proportion` 1. |
| `empty` | Zero columns produce an empty partition. |

The $181$-angle grid and the thresholds $30$ and $10^{-10}$ are recorded in the fixture and checked against `_quartimax_two`.

## What is deliberately not claimed

A correlation that uses $n-1$ in both the scale and the Gram product often matches a correlation that uses $n$ in both, because the two factors cancel. The fixture isolates the final divisor. It does not prove that a SAS run with `VARDEF=DF` would print a different correlation, and it does not prove that the numbers would agree. No SAS case has been checked in.

The 181-angle search is not claimed to match the orthoblique rotation PROC VARCLUS uses to initialize a split.

On `proportion_does_not_split`, default PROC VARCLUS in principal-component correlation mode would also stop, because that default uses `MAXEIGEN=1` rather than `PROPORTION=0.75`. The gap on that matrix is the missing control, not a different default partition. `PROPORTION=0.75` is the SAS default when `CENTROID` is selected and neither `MAXEIGEN=` nor `PROPORTION=` is supplied.

`backend="auto"` may run the Rust CPU kernel when the native extension is installed. These fixtures do not retune that dispatch. They pin the Python reference that the split, the quartimax grid, and the $/n$ formula must keep matching.
