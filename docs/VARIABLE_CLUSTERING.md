# Variable clustering

The clustering core groups original variables according to the correlation structure of their numerical clustering representations. The algorithm is divisive: it starts with one cluster and repeatedly splits the cluster with the largest second eigenvalue.

## Input to the clustering core

The clustering core never receives raw categorical values. It receives exactly one finite numerical vector per active original variable.

- binary/regression encodings generally contribute one column directly;
- multiclass blocks are collapsed by a first singular direction;
- target-free numeric blocks with a missing indicator are collapsed the same way;
- screened variables are excluded before the correlation matrix is constructed.

## Correlation construction

Columns are centered and divided by population standard deviation. The matrix is

```math
R=\frac1nZ^\top Z.
```

The implementation symmetrizes $R$, clips numerical drift to $[-1,1]$, and forces the diagonal to one.

Because constant variables are screened by default, this forced diagonal normally applies only to variables with usable variance. With `screening="none"`, constant inputs remain possible and should be treated as an audit/parity mode rather than the preferred production path.

## Split trigger

For each cluster $C$, compute the first two eigenvalues of its correlation submatrix:

```math
\lambda_1(C)\ge\lambda_2(C).
```

The cluster with the greatest $\lambda_2$ is the next split candidate. A cluster with $\lambda_2>1$ has more than one standardized-variable equivalent of residual dimension beyond its first component. The default threshold is one.

The hierarchy stops when:

- no cluster has more than one variable;
- the maximum second eigenvalue is at or below the threshold;
- or `max_clusters` has been reached.

## Initial bipartition

The first two eigenvectors are rotated using a two-axis quartimax-style grid search. The current reference implementation evaluates 181 angles from $-45^\circ$ to $+45^\circ$ in $0.5^\circ$ steps.

Each variable is assigned to the rotated axis with the larger absolute component correlation. If one side is empty, a deterministic midpoint split is used.

## Iterative reassignment

Given current clusters $L$ and $R$, each variable receives a squared-correlation score against both leading cluster components. The variable is provisionally assigned to the larger score.

This step repeats until assignments stabilize. `fast` stops after 4 passes and `balanced` after 10. `exact` may continue for 30 passes.

## Local objective search

The split objective is

```math
J(L,R)=\lambda_1(R_L)+\lambda_1(R_R).
```

A larger value means that the two resulting clusters are jointly better summarized by their first components.

### `fast`

Uses nearest-component reassignment only, for at most 4 passes.

### `balanced`

Uses the same nearest-component reassignment, for at most 10 passes, and then verifies a bounded set of ambiguous single-variable moves.

### `exact`

Evaluates all legal single-variable moves. It is an audit/reference mode, not the normal large-data default.

A move must improve the objective by more than $10^{-10}$.

## Cluster diagnostics

For every active variable the core reports:

- `cluster`: final cluster identifier;
- `rs_own`: squared correlation with its own cluster component;
- `rs_nearest`: largest squared correlation with any competing cluster component;
- `rs_ratio`: $(1-R^2_{own})/(1-R^2_{nearest})$;
- `component_loading`: leading eigenvector coordinate scaled by $\sqrt{\lambda_1}$.

Interpretation:

- high `rs_own` is desirable;
- low `rs_nearest` is desirable;
- low `rs_ratio` is desirable;
- `rs_ratio < 1` means the own cluster represents the variable better than the nearest alternative.

At cluster level:

- `n_features`;
- `eigenvalue_1`;
- `eigenvalue_2`;
- `variance_proportion = eigenvalue_1 / n_features`;
- `n_selected`, added by the selector.

## Structural representative score

The selector converts RS ratio to a bounded score:

```math
S_j=\frac{1}{1+RSRatio_j}.
```

This preserves ordering while mapping the score to $(0,1]$.

## Adaptive number of representatives

The default normally keeps one variable. It keeps two when the cluster has a material second dimension:

- `eigenvalue_2 >= 0.75`; or
- cluster size at least five and first-component variance proportion below 0.60.

This policy avoids discarding a meaningful second axis from a cluster that did not cross the full split threshold.

## Determinism

Given a fixed encoded matrix and parameter set, the clustering core is deterministic:

- eigenvalue ordering is deterministic up to standard numerical sign indeterminacy;
- absolute correlations make the initial axis assignment insensitive to eigenvector sign;
- ties are resolved by input order and stable Python/NumPy ordering;
- the quartimax grid is fixed.

The broader pipeline can vary with `random_state` because folds and quantile subsampling are randomized.

## Complexity and bottlenecks

The main stages are:

1. correlation: $O(np_a^2)$ time and $O(p_a^2)$ memory;
2. repeated symmetric eigendecompositions, nominally cubic in evaluated cluster width;
3. local-search trials, which update the leading eigenvalue with a rank-one bound and decompose a candidate only when that bound would accept the move;
4. diagnostics against all competing clusters.

An accepted principal-component move is recomputed with `eigh` and kept only when reference $J$ improves by more than $10^{-10}$.

## Relationship to predictive selection

Clustering itself uses only the encoded-feature correlation structure. The target influences the representation through cross-fitted encoding and influences representative ranking through out-of-fold predictive quality. The final score is therefore supervised without directly inserting the target into the eigensolver objective.

## Clustering options

The default call remains principal-component correlation with second-eigenvalue threshold 1. `_safe_correlation` divides by $n$. On that path, `variance_proportion` is $\lambda_1$ divided by cluster size and does not decide a split. That output is frozen by `tests/fixtures/cluster_variables_parity.json`.

Optional arguments add the remaining controls without moving that default:

- `component="centroid"` uses the normalized vector of ones for assignment, $R^2$, explained variance, and scores;
- `matrix="covariance"` clusters the centered Gram matrix divided by $n$, and takes the default second-eigenvalue limit from the average variance;
- `proportion` stops on explained variance, alone or after the second-eigenvalue test;
- `max_clusters` still caps the number of clusters;
- `score_observations` applies the fitted coefficients to new rows. `transform` still returns selected columns.

`VarClusACE()` keeps `component="principal"`, `matrix="correlation"`, and `proportion=None`. The written comparison, including the divisor and the `max_clusters` exception, is [Clustering options](CLUSTERING_OPTIONS.md).

## Performance semantics

`fast` uses vectorized reassignment only, capped at four rounds. `balanced` uses the same vectorized scoring but retains objective verification for a bounded set of ambiguous variables, capped at ten outer rounds. `exact` verifies all legal moves and is intended for small reference studies rather than interactive experimentation.
