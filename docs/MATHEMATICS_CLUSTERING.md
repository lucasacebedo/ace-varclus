# Clustering mathematics

## 12. Collapsing encoded blocks to one clustering vector

For original feature $j$, let $Z_j\in\mathbb{R}^{n\times q_j}$ be its encoded block.

If $q_j=1$,

```math
h_j=Z_j[:,0].
```

If $q_j>1$, each encoded column is standardized using population standard deviation:

```math
\tilde{Z}_{ijr}=\frac{Z_{ijr}-\bar{Z}_{jr}}{s_{jr}},
```

with $s_{jr}=1$ for zero-variance columns. Let

```math
\tilde{Z}_j=U\Sigma V^\top.
```

The clustering representation is

```math
h_j=\tilde{Z}_j v_1,
```

where $v_1$ is the first row of $V^\top$. If SVD fails numerically, the row-wise mean of standardized columns is used.

## 13. Screening

Let $q_j$ be the original-feature predictive quality and $v_j=\mathrm{Var}(h_j)$.

### 13.1 All missing

Feature $j$ is `all_missing` if its input profile has zero observed values.

### 13.2 Identifier-like categorical feature

In supervised mode, a categorical feature is `identifier_like` when all conditions hold:

```math
u_j\ge50,
```

```math
\frac{u_j}{n_{obs,j}}\ge0.95,
```

```math
q_j\le0.001.
```

### 13.3 Constant

A feature is `constant` if the observed input has at most one unique value or

```math
v_j\le10^{-12}.
```

### 13.4 Non-empty fallback

If no feature remains active, the highest-quality non-all-missing feature becomes `fallback`. If every feature is all missing, original feature index zero becomes the fallback.

## 14. Correlation matrix

For active clustering representation $H_a\in\mathbb{R}^{n\times p_a}$, column means are

```math
\bar{h}_j=\frac1n\sum_i h_{ij}.
```

Population scales are

```math
s_j=\sqrt{\frac1n\sum_i(h_{ij}-\bar{h}_j)^2}.
```

A zero scale is replaced by one. Standardized values are

```math
z_{ij}=\frac{h_{ij}-\bar{h}_j}{s_j}.
```

The correlation-like matrix is

```math
R=\frac1n Z^\top Z.
```

The divisor is the number of rows, $n$, not $n-1$. `_safe_correlation` and the Python reference path used by `cluster_variables` both use this formula. See [Clustering options](CLUSTERING_OPTIONS.md).

The implementation then symmetrizes, clips entries to $[-1,1]$, and sets the diagonal exactly to one:

```math
R\leftarrow\mathrm{clip}\left(\frac{R+R^\top}{2},-1,1\right),\qquad R_{jj}=1.
```

## 15. Cluster eigensystem and split criterion

For cluster $C$ with submatrix $R_C$, let eigenvalues be

```math
\lambda_1(C)\ge\lambda_2(C)\ge\cdots.
```

At each hierarchy step, the candidate cluster with the largest $\lambda_2(C)$ is chosen. Splitting stops when

```math
\max_C\lambda_2(C)\le\tau,
```

where $\tau=1$ by default, or when `max_clusters` is reached. On this default path $\lambda_1/|C|$ is stored as `variance_proportion` and is not part of the stop. Centroid components, covariance input, a `proportion` threshold, and observation scores are separate options in section 19. They are not used when those arguments are left at their defaults.

## 16. Two-axis rotation and initial split

Let $V=[v_1,v_2]$ contain the first two eigenvectors of $R_C$. The current alpha rotates these two eigenvectors directly over a grid of 181 angles

```math
\theta\in\left[-\frac\pi4,\frac\pi4\right].
```

With rotation

```math
Q(\theta)=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix},
```

rotated axes are $A(\theta)=VQ(\theta)$. The selected angle maximizes the quartimax-style objective

```math
Q_{4}(\theta)=\sum_i\left(A_{i1}(\theta)^4+A_{i2}(\theta)^4\right).
```

For an axis vector $a$, component correlations are

```math
r(a)=\frac{R_Ca}{\sqrt{a^\top R_Ca}}.
```

Feature $j$ initially goes left when

```math
|r_j(a_1)|\ge|r_j(a_2)|,
```

and right otherwise. If one side is empty, features are sorted by $|r_j(a_1)|-|r_j(a_2)|$ and split near the midpoint.

## 17. Iterative reassignment and local search

For a current left cluster $L$ with leading eigenvector $v_L$, feature $j$ receives score

```math
s_L(j)=\frac{(R_{jL}v_L)^2}{v_L^\top R_Lv_L}.
```

Similarly,

```math
s_R(j)=\frac{(R_{jR}v_R)^2}{v_R^\top R_Rv_R}.
```

The nearest-component proposal assigns $j$ left when $s_L(j)\ge s_R(j)$ and right otherwise.

The local objective is

```math
J(L,R)=\lambda_1(R_L)+\lambda_1(R_R).
```

- `fast` uses iterative nearest-component reassignment for at most 4 rounds and does not evaluate $J$;
- `balanced` uses the same reassignment for at most 10 rounds and then evaluates the most ambiguous

```math
A=\max\left(8,\lfloor2\sqrt{|L|+|R|}\rfloor\right)
```

features, ordered by $|s_L(j)-s_R(j)|$;
- `exact` evaluates every feature eligible to move without emptying its current cluster, for at most 30 rounds.

A move is accepted when the reference value of $J$ improves by more than $10^{-10}$. Centroid mode uses the normalized vector of ones in place of $v_L$ and $v_R$, and the same acceptance rule. The outer refinement stops when assignments no longer change.

For the principal component, a trial move does not decompose the candidate blocks. The donor eigenvalue is replaced by the rank-one value $\lambda_1-(\lambda_1-\lambda_2)v_i^2$, and the receiver eigenvalue is the largest root of the secular equation of the new border against the spike $\lambda_2 I+(\lambda_1-\lambda_2)v v^\top$. Both numbers upper-bound the true leading eigenvalues. `eigh` runs only when that upper bound on $J$ clears the current value by more than $10^{-10}$, and the move is kept only when the recomputed reference $J$ does too. Centroid trials evaluate the exact quadratic form.

## 18. Cluster diagnostics

For final cluster $C_k$ with leading eigenvector $v_k$ and

```math
\sigma_k=\sqrt{v_k^\top R_{C_k}v_k},
```

the squared correlation of feature $j$ with its own cluster component is

```math
R^2_{own,j}=\left(\frac{R_{j,C_k}v_k}{\sigma_k}\right)^2.
```

For every other cluster $C_l$,

```math
R^2_{j,l}=\left(\frac{R_{j,C_l}v_l}{\sqrt{v_l^\top R_{C_l}v_l}}\right)^2.
```

The nearest competing-cluster value is

```math
R^2_{nearest,j}=\max_{l\ne k}R^2_{j,l}.
```

The RS ratio is

```math
RSRatio_j=\frac{1-R^2_{own,j}}{\max(1-R^2_{nearest,j},\epsilon)}.
```

Lower values indicate a variable that is well represented by its own cluster and poorly represented by competitors.

The reported component loading is

```math
\ell_j=v_{k,j}\sqrt{\lambda_1(C_k)}.
```

Cluster variance proportion on the default path is

```math
P_k=\frac{\lambda_1(C_k)}{|C_k|}.
```

## 19. Optional component, matrix, proportion, and scores

These options do not run unless requested. The default call stays section 15.

The centroid component of cluster $C$ with $m=|C|$ is the normalized vector of ones,

```math
c=\frac{1}{\sqrt{m}}1.
```

Its explained variance is $c^\top S_C c=1^\top S_C 1/m$. $S$ is the correlation $R$ or the covariance below. Reassignment and $R^2$ use $c$. The initial bipartition still uses the leading two eigenvectors of section 16. The local objective replaces each $\lambda_1$ with the explained variance of $c$.

The covariance matrix does not scale columns:

```math
S=\frac1n(X-\bar X)^\top(X-\bar X),
```

then symmetrized. It is not clipped, and its diagonal is not replaced by one. The divisor is the same $n$ as the correlation, not $n-1$.

Explained proportion for a stopping decision, and for `variance_proportion` outside the default principal-correlation path, is

```math
P(C)=\frac{v_C^\top S_C v_C}{\mathrm{tr}(S_C)},
```

where $v_C$ is the leading eigenvector or the centroid vector. For principal correlation this fraction is $\lambda_1/m$.

Let $\tau$ be `max_second_eigenvalue` and $\pi$ be `proportion`. A value $\pi>1$ is divided by 100. While fewer than `max_clusters` clusters exist, the reference splits as follows:

- if $\tau$ is active, split the cluster with the largest $\lambda_2$ among those with $\lambda_2>\tau$;
- otherwise, if $\pi$ is active, split the cluster with the smallest $P(C)$ among those with $P(C)<\pi$;
- otherwise stop.

Centroid mode does not take $\tau$. Its default $\pi$ is 0.75, or 1 when `max_clusters` is set. Principal correlation with neither control passed uses $\tau=1$. Principal covariance uses the mean diagonal of $S$ as $\tau$. Passing `max_clusters` without $\tau$ does not change that historical $\tau$.

Own and nearest $R^2$ are squared correlations with the fitted component. For a variable with variance $S_{jj}$ and a component vector $v$ supported on member set $M$,

```math
R^2=\frac{(S_{jM}v)^2}{S_{jj}\,v^\top S_M v}.
```

On a correlation matrix $S_{jj}=1$, which is the formula in section 18.

Observation scores multiply the centered matrix, after dividing by the training population scales when the matrix is a correlation, by the coefficient matrix. Column $k$ is zero outside cluster $k$. Inside the cluster it holds $v$, the eigenvector or $c$. `transform` is unchanged.
