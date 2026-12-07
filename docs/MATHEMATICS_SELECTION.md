# Selection and complexity mathematics

## 19. Predictive score

Let $q_j\ge0$ be out-of-fold predictive quality. If no target-safe supervised encoding exists, all predictive scores are zero.

For positive qualities, define the 75th-percentile reference

```math
q_{0.75}=Q_{0.75}(\{q_j:q_j>10^{-9}\}).
```

Signal strength is

```math
s=\operatorname{clip}\left(\frac{q_{0.75}}{0.05},0,1\right).
```

Let $r_j$ be the average percentile rank of $q_j$ across all original features. Zero-quality features are forced to rank zero. Final predictive score is

```math
P_j=s\,r_j.
```

## 20. Adaptive structural/predictive blend

Structural score is

```math
S_j=\frac{1}{1+RSRatio_j}.
```

With `supervised_weight="auto"`, weight is

```math
w=
\begin{cases}
0,&\text{no usable supervised target or }s=0,\\
0.35+0.30s,&\text{otherwise}.
\end{cases}
```

Therefore $w\in[0.35,0.65]$ when supervised evidence exists.

The final selection score is

```math
F_j=(1-w)S_j+wP_j.
```

Within each cluster, variables are ordered by decreasing $F_j$, then increasing RS ratio, then increasing original feature index.

## 21. Adaptive representatives

An explicit integer is clipped to cluster size. With `representatives_per_cluster="auto"`, one representative is retained unless either:

```math
\lambda_2(C_k)\ge0.75,
```

or

```math
|C_k|\ge5\quad\text{and}\quad\frac{\lambda_1(C_k)}{|C_k|}<0.60.
```

When either rule holds, two representatives are retained, limited by cluster size.

## 22. Output assembly

Let $A$ be the selected original-feature index set. The support mask is

```math
m_j=\mathbf{1}\{j\in A\}.
```

For `output="encoded"`, every encoded column whose `feature_groups_` value belongs to $A$ is returned. Therefore a selected multiclass feature returns all of its class-specific WOE columns.

For `output="original"`, the selected raw input columns are returned.

## 23. Numerical safeguards

The implementation uses the following protections:

- all divisions use $\max(\cdot,\epsilon)$ where appropriate;
- probabilities are clipped away from zero and one;
- WOE is clipped to `[-woe_clip, +woe_clip]`;
- logistic logits are clipped to `[-35,35]`;
- duplicate quantile edges are removed;
- zero scales are replaced by one;
- correlation is explicitly symmetrized and clipped;
- empty training bins after fold exclusion receive neutral WOE;
- a non-empty feature fallback is enforced after screening.

## 24. Compact complexity summary

For $p$ original variables, $q$ encoded columns, and $p_a$ active clustering variables:

- schema profiling and one-pass factorization: approximately $O(np)$;
- supervised sufficient-statistics aggregation: approximately $O(np\,a_B)$ for numerical bin candidates plus $O(p\,a_Ba_\alpha KBC)$ small-matrix work; categorical aggregation is approximately $O(np)$ plus $O(p\,a_\alpha KBC)$;
- dense encoded materialization: $O(nq)$ time and memory;
- group collapse: $O(nq)$ plus small SVDs for multi-output blocks;
- correlation construction: $O(np_a^2)$ time and $O(p_a^2)$ memory;
- eigensolvers and local search: data-dependent, roughly cubic per evaluated cluster matrix and potentially higher under repeated local-search proposals;
- output slicing: $O(nq_s)$ for $q_s$ selected encoded columns.

See [Performance](PERFORMANCE.md) for a more careful bottleneck analysis.
