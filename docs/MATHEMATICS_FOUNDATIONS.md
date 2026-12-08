# Mathematical foundations

This document is the implementation-level mathematical specification for `varclus-ace 0.4.0a5`. It describes the formulas used by the tested reference behavior. Native Rust/GPU correlation follows the same documented correlation contract where supported; future acceleration that does not yet exist remains labelled as roadmap.

## 1. Notation

Let:

- $n$ be the number of observations;
- $p$ be the number of original input variables;
- $q$ be the number of encoded numerical columns;
- $K$ be the number of internal cross-fitting folds;
- $B_j$ be the number of bins or retained levels for original variable $j$;
- $C$ be the number of classes in a multiclass target;
- $X=(x_{ij})$ be the original mixed-type data;
- $Z\in\mathbb{R}^{n\times q}$ be the encoded matrix;
- $H\in\mathbb{R}^{n\times p}$ be the one-vector-per-original-feature clustering representation;
- $R\in\mathbb{R}^{p_a\times p_a}$ be the correlation matrix of the $p_a$ active variables remaining after screening;
- $\epsilon=\mathrm{finfo}(\text{float64}).\text{eps}$ be the numerical floor used in divisions and logarithms.

For supervised encodings, each observation $i$ has a fold assignment $f(i)\in\{0,\ldots,K-1\}$ and a feature-bin code $b_j(i)\in\{0,\ldots,B_j-1\}$.

## 2. Target dispatch

The target is required to be one-dimensional and have length $n$.

### 2.1 Binary classification

If the sorted unique labels are $(c_0,c_1)$, the default event is $c_1$. With an explicit `positive_label`, the event indicator is

```math
y_i = \mathbf{1}\{Y_i=\text{positive\_label}\}.
```

The default encoding mode is regularized WOE.

### 2.2 Multiclass classification

Classes are sorted and mapped to integer codes $0,\ldots,C-1$. The default representation is a $C$-dimensional one-vs-rest WOE vector for each original feature.

### 2.3 Regression

A continuous target is cast to `float64`. The default representation is a smoothed target mean. The current public validation accepts only a one-dimensional target.

### 2.4 No target or unusable target

The library switches to target-free preprocessing if:

- `y is None`;
- fewer than two observations are available;
- classification contains only one observed class;
- the least frequent class has fewer than two observations;
- regression contains non-finite target values;
- regression has variance at or below $\epsilon$;
- the target type is unsupported.

## 3. Cross-fitting folds

### 3.1 Classification

Let $n_c$ be the number of observations in class $c$. The actual number of stratified folds is

```math
K = \min\left(\text{cv},\min_c n_c\right),
```

with a lower bound of two. `StratifiedKFold` is shuffled using `random_state`.

### 3.2 Regression

The number of shuffled folds is

```math
K = \min(\text{cv},n),
```

again with a lower bound of two.

### 3.3 Subtractive sufficient statistics

The implementation aggregates global and per-fold sufficient statistics once. For any statistic $S$ indexed by bin and optionally class,

```math
S^{(-f)} = S^{(\mathrm{all})} - S^{(f)},
```

where $S^{(-f)}$ is the statistic used to encode observations in validation fold $f$. This avoids rediscovering bins or rescanning the whole feature separately for every fold.

## 4. Automatic feature-type inference

An explicit user override has priority. Otherwise:

- pandas datetime dtype $\rightarrow$ `datetime`;
- object, categorical, boolean, or string dtype $\rightarrow$ `categorical`;
- numeric dtype $\rightarrow$ `numerical`, except low-cardinality integer columns;
- any remaining dtype $\rightarrow$ `categorical`.

For an integer variable with $u$ observed unique values, the automatic categorical rule is

```math
u \le \min\left(32,\max\left(8,\lfloor\sqrt{n}\rfloor\right)\right)
```

and

```math
\frac{u}{n}\le 0.02.
```

Both conditions must hold.

Datetimes are converted to floating-point days since the Unix epoch:

```math
x_i^{(d)} = \frac{x_i^{(ns)}}{86{,}400{,}000{,}000{,}000}.
```

Unparseable datetimes become missing.

## 5. Numerical binning

### 5.1 Candidate number of bins

Let $n_f$ be the number of finite observations and $u$ the number of distinct finite values. If $u\le1$, one non-missing bin is used.

With `max_bins="auto"`, the heuristic candidate is

```math
B_h = \min\left(u,\max\left(4,\min\left(20,\mathrm{round}(\log_2(\max(n_f,2)))\right)\right)\right).
```

Candidate sets are:

- `fast`: $\{B_h\}$;
- `balanced`: $\{4,8,12,20,B_h\}$, clipped to $[2,u]$ and deduplicated;
- `thorough`: $\{3,4,6,8,12,16,20,32,B_h\}$, clipped and deduplicated.

An explicit integer uses a single candidate $\min(\max(2,B),u)$.

### 5.2 Quantile edges

For requested $B$ bins, internal edges are empirical quantiles

```math
e_r = Q\left(\frac{r}{B}\right),\qquad r=1,\ldots,B-1.
```

Non-finite and duplicate edges are removed. If more than `tuning_sample_size` finite values exist, a deterministic random sample of that size is used to estimate edges.

The bin code is equivalent to right-sided `searchsorted`:

```math
b(i)=\#\{r:e_r\le x_i\}.
```

If missing values occur in training, they receive a separate final bin.

### 5.3 Candidate objective

For supervised numerical variables, each bin-count candidate is evaluated using its best regularization value. The selected candidate minimizes

```math
J_B = L_{\mathrm{OOF}} + 0.0002\,B_{\mathrm{actual}},
```

where $L_{\mathrm{OOF}}$ is the target-specific out-of-fold loss and $B_{\mathrm{actual}}$ includes a training-time missing bin when present.

## 6. Categorical pooling

Let $n_l$ be the observed count of level $l$, $\rho$ be `rare_category_fraction`, and $m_0$ be `min_category_count`. The minimum retained count is

```math
m = \max\left(m_0,\lceil \rho n\rceil\right).
```

A level is retained explicitly if $n_l\ge m$. A missing level observed during training is retained regardless of count.

At most

```math
M_{\mathrm{explicit}}=\max(1,\text{max\_categories}-1)
```

levels are kept explicitly. If necessary, the most frequent levels are retained, while preserving the missing level. All other observed levels are mapped to `__ACE_RARE__`.

At transform time:

- known levels use their fitted encoding;
- unseen ordinary levels use the fitted rare bucket when it exists;
- otherwise unseen levels use the feature's `unknown_encoding`;
- a missing value not seen during training uses `unknown_encoding`, not the rare bucket.

## 7. Target-free encodings

### 7.1 Numerical and datetime variables

Let $\tilde{x}$ be the median of finite observations, and

```math
s_{IQR}=Q_{0.75}(x)-Q_{0.25}(x).
```

The scale is selected as:

```math
s =
\begin{cases}
s_{IQR}, & s_{IQR}>\epsilon,\\
\mathrm{sd}(x), & s_{IQR}\le\epsilon\text{ and }\mathrm{sd}(x)>\epsilon,\\
1, & \text{otherwise}.
\end{cases}
```

Missing values are median-imputed only in the internal numerical representation:

```math
x_i^* =
\begin{cases}
x_i,&x_i\text{ finite},\\
\tilde{x},&\text{otherwise},
\end{cases}
```

and transformed as

```math
z_i=\frac{x_i^*-\tilde{x}}{s}.
```

When missing values are observed and `add_missing_indicators="auto"`, an additional column

```math
m_i=\mathbf{1}\{x_i\text{ missing or non-finite}\}
```

is emitted.

The target-free quality diagnostic is

```math
q_j=\mathrm{Var}(z_j).
```

### 7.2 Categorical variables

With count $n_b$ and $B$ retained bins, add-one smoothed frequency is

```math
p_b=\frac{n_b+1}{n+B}.
```

The encoded value is

```math
z_i=\log p_{b(i)}.
```

The feature-quality diagnostic is entropy

```math
H=-\sum_{b=1}^{B}p_b\log p_b.
```

An unknown level without a rare bucket receives

```math
\log\left(\frac{1}{n+B}\right).
```
