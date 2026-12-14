# Validation strategy

## Validation layers

The project validates behavior at six levels:

1. preprocessing invariants;
2. clustering invariants;
3. selector and diagnostic contracts;
4. scikit-learn integration;
5. documentation/rendering integrity;
6. performance and future native parity.

## Current automated matrix

GitHub Actions runs on:

- Ubuntu latest, Python 3.12, 3.13, 3.14, and 3.15;
- macOS latest, Python 3.12, 3.13, 3.14, and 3.15;
- Windows latest, Python 3.12, 3.13, 3.14, and 3.15.

Each Python job installs the runtime/development requirements directly from `pyproject.toml`, builds a release wheel with maturin on the host runner, installs that wheel without re-resolving dependencies, runs `pytest -q`, and compiles source/tests/examples with `compileall`. The primary Rust job enforces `cargo check` and Clippy with warnings denied on Rust 1.100.1. A separate MSRV job compiles the crate with Rust 1.87, and a Python 3.15 wheel-smoke job builds through the pinned maturin GitHub Action, installs the wheel, and imports the package.

A separate documentation workflow runs on Python 3.15 and validates:

```bash
python scripts/normalize_math.py --check
python scripts/check_docs_links.py
mkdocs build --strict
python scripts/check_rendered_math.py site --docs-dir docs
```

The documentation workflow uses read-only repository permissions, pip caching, concurrency cancellation for superseded runs, and a bounded timeout.

## Current preprocessing tests

The suite verifies:

- mixed numeric/categorical binary data produce finite output;
- default binary mode is WOE;
- missing numeric values use an explicit training bin;
- new missing values and unseen levels remain finite;
- unseen WOE is neutral when no rare bucket exists;
- a random high-cardinality identifier has zero OOF gain even when full-sample IV is positive;
- one-class and ultra-rare targets fall back safely;
- multiclass expands one original feature to one column per class and preserves group mapping;
- regression uses target means and finite output;
- target-free mode handles mixed data and missing values;
- estimators are cloneable;
- all-missing, constant, and datetime columns do not fail.

## Current selector tests

The suite verifies:

- redundant variables are reduced;
- transformed new data has stable width;
- support masks align with selected original features;
- complete sklearn pipeline cross-validation produces finite and useful scores on a synthetic signal problem;
- `output="original"` preserves selected DataFrame columns;
- multiclass selection acts on original groups rather than expanded columns;
- selector cloning preserves constructor parameters.

## Current clustering parity fixtures

`tests/test_cluster_variables_parity.py` replays `tests/fixtures/cluster_variables_parity.json` against `cluster_variables(..., backend="python")`. A second replay uses `backend="auto"`, the choice made by `VarClusACE()`. Every frozen matrix has at most 3,000 rows and 16 columns, so that replay used the Rust pair-dot kernel and matched the frozen partition. Above either limit the same choice is NumPy BLAS. This fixture has no matrix in that region.

The fixture freezes the partition exactly, and freezes $\lambda_1$, $\lambda_2$, `rs_own`, `rs_nearest`, and `variance_proportion` at relative tolerance $10^{-8}$ and absolute tolerance $10^{-8}$. It also records that `_safe_correlation` divides by $n$ and that the quartimax initializer evaluates 181 angles. Those rows are the default principal-correlation path. `tests/test_cluster_options.py` covers centroid, covariance, the second-eigenvalue limit with `proportion`, own and nearest $R^2$, and observation scoring without changing the frozen rows. The fixtures are the Python reference oracle. The automatic-backend replay did not replace those numbers. See [Clustering options](CLUSTERING_OPTIONS.md).

## Current automatic-default tests

The suite verifies:

- all-missing, constant, and random categorical identifiers are screened;
- all-degenerate input still returns a non-empty finite matrix;
- a two-dimensional unsplit cluster can retain two representatives;
- degenerate targets imply zero predictive weight;
- `screening="none"` keeps all features active;
- `quality="auto"` switches to `fast` at 25k+ rows or >128 active variables.

## Mathematical invariants to test

### Encoding

- every returned value is finite;
- training OOF values do not use own-fold target statistics;
- unknown fallback is mode-correct;
- selected smoothing minimizes the enumerated candidate objective;
- full mappings use all training rows only after tuning;
- WOE remains within clip bounds;
- quality lies in $[0,1]$.

### Correlation

- symmetry within tolerance;
- diagonal equal to one;
- entries in $[-1,1]$;
- finite matrix;
- permutation equivariance after mapping indices back.

### Clustering

- clusters are disjoint;
- union of clusters equals active features;
- no empty cluster;
- stopping rule holds unless `max_clusters` binds;
- accepted local moves strictly improve objective beyond tolerance;
- singleton eigenvalues are `(1,0)`;
- RS values are finite and clipped to $[0,1]$;
- representative counts do not exceed cluster size.

### Selection

- support mask width equals original input width;
- selected original indices are unique and sorted;
- selected encoded columns correspond exactly to selected original groups;
- output is non-empty when input has at least one feature;
- screened features are never selected except a `fallback`;
- predictive weight is zero in target-free mode.

## Documentation invariants

The generated documentation must satisfy all of the following:

- every repository-local Markdown link resolves to an existing path;
- display equations use fenced `math` blocks outside literal examples;
- the number of source display equations equals the number of generated Arithmatex display containers;
- no `math` fence is emitted as syntax-highlighted source code;
- the representative categorical-cap equation is emitted inside an Arithmatex container;
- MathJax configuration and responsive math CSS are linked;
- the MathJax runtime version matches the version pinned in the validation script;
- `mkdocs build --strict` emits no warnings promoted to errors.

This catches the failure mode where TeX source such as `M_{\mathrm{explicit}}` is shown literally in a grey code box instead of being typeset.

## Property-based testing roadmap

Add Hypothesis tests for:

- random mixed schemas;
- arbitrary missing patterns;
- permutations of rows and columns;
- category renaming invariance;
- duplicate/constant feature injection;
- monotonic changes in smoothing and WOE clipping;
- schema mismatch behavior;
- extreme class imbalance;
- float32/float64 input parity.

## Reference-versus-native parity

Before introducing Rust or GPU execution, freeze a reference corpus containing:

- code vectors and bin edges;
- fold sufficient statistics;
- OOF encoded arrays;
- full mappings;
- correlation matrices;
- eigenvalues/eigenvectors up to sign/subspace tolerance;
- split partitions;
- final clusters;
- selected features;
- diagnostics.

### Suggested tolerances

- counts and integer codes: exact;
- bin edges: `rtol=1e-12`, `atol=1e-12` for same algorithm;
- encodings: `rtol=1e-8`, `atol=1e-10` in float64;
- correlation/eigenvalues: `rtol=1e-8`, `atol=1e-10`;
- eigenvectors: compare projection matrices or absolute correlations, not raw signs;
- cluster membership: exact unless a documented numerical tie exists;
- selected features: exact under deterministic tie handling.

## Predictive validation

Algorithm parity alone is insufficient. Evaluate downstream models with nested cross-validation and report:

- AUC/log loss for binary classification;
- macro/micro metrics and cross entropy for multiclass;
- RMSE/MAE/$R^2$ for regression;
- selected width;
- fit and transform time;
- stability across folds;
- calibration where relevant.

Compare:

1. all variables with a standard preprocessing baseline;
2. structural-only selection;
3. default structural/predictive selection;
4. fixed one representative per cluster;
5. adaptive representatives;
6. native categorical output where applicable.

## Leakage tests

Mandatory adversarial fixtures:

- unique random ID with random target;
- category appearing in only one row;
- fold-specific category;
- target copied into a categorical string;
- time-ordered target drift;
- duplicated rows across folds;
- external CV pipeline versus prefit selector.

The unique random ID test should continue to show positive full-sample IV but zero OOF predictive gain.

## Performance regression gates

Store raw JSON rather than only summarized charts. A release should fail a performance gate only after controlling for:

- hardware;
- CPU governor/load;
- Python and BLAS versions;
- warm-up;
- repeated runs and median;
- dataset seed;
- resolved automatic policies;
- selected output width.

Recommended gate: no more than 15% median regression on fixed reference shapes unless accompanied by an intentional quality/memory improvement.
