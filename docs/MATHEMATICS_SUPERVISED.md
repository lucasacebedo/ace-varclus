# Supervised encoding mathematics

## 8. Binary supervised encoding

For fold $f$ and bin $b$, define:

- $E_{fb}$: event count;
- $T_{fb}$: total count;
- $N_{fb}=T_{fb}-E_{fb}$: non-event count.

Global counts are $E_b=\sum_fE_{fb}$ and $N_b=\sum_fN_{fb}$. Training counts excluding fold $f$ are

```math
E_{b}^{(-f)}=E_b-E_{fb},\qquad N_b^{(-f)}=N_b-N_{fb}.
```

Let

```math
E^{(-f)}=\sum_b E_b^{(-f)},\quad N^{(-f)}=\sum_b N_b^{(-f)},\quad T^{(-f)}=E^{(-f)}+N^{(-f)}.
```

### 8.1 Fold prior

For smoothing parameter $\alpha>0$,

```math
\pi_f=\frac{E^{(-f)}+\alpha}{T^{(-f)}+2\alpha}.
```

### 8.2 WOE mapping

The smoothed event and non-event distributions are

```math
p_{E,fb}=\frac{E_b^{(-f)}+\alpha}{E^{(-f)}+\alpha B},
```

```math
p_{N,fb}=\frac{N_b^{(-f)}+\alpha}{N^{(-f)}+\alpha B}.
```

The fold-specific WOE is

```math
w_{fb}=\operatorname{clip}\left(\log\frac{p_{E,fb}}{p_{N,fb}},-c,c\right),
```

where $c=\text{woe\_clip}$, defaulting to 8. A bin with zero training observations after fold exclusion is assigned WOE zero.

Observation $i$ receives

```math
z_i=w_{f(i),b(i)}.
```

### 8.3 Probability implied by WOE

For quality evaluation, WOE is added to the fold prior log-odds:

```math
\eta_i=\log\frac{\pi_{f(i)}}{1-\pi_{f(i)}}+z_i,
```

```math
\hat{p}_i=\sigma(\eta_i)=\frac{1}{1+\exp(-\eta_i)}.
```

The implementation clips $\eta_i$ to $[-35,35]$ before exponentiation.

### 8.4 Binary target-rate mapping

When `encoding="target"`, the fold-specific smoothed event rate is

```math
m_{fb}=\frac{E_b^{(-f)}+\alpha\pi_f}{T_b^{(-f)}+\alpha},
```

and $z_i=m_{f(i),b(i)}$.

### 8.5 Out-of-fold losses and quality

Baseline log loss is

```math
L_0=-\frac1n\sum_{i=1}^{n}\left[y_i\log\pi_{f(i)}+(1-y_i)\log(1-\pi_{f(i)})\right].
```

Encoded log loss is

```math
L=-\frac1n\sum_{i=1}^{n}\left[y_i\log\hat{p}_i+(1-y_i)\log(1-\hat{p}_i)\right].
```

Leakage-resistant predictive quality is

```math
q=\max\left(0,1-\frac{L}{\max(L_0,\epsilon)}\right).
```

The selected $\alpha$ minimizes $L$.

### 8.6 Full-training mapping and information value

After tuning, the production mapping is recomputed from all training observations. With full-data event and non-event distributions $p_{E,b}$ and $p_{N,b}$,

```math
WOE_b=\operatorname{clip}\left(\log\frac{p_{E,b}}{p_{N,b}},-c,c\right),
```

```math
IV=\max\left(0,\sum_b(p_{E,b}-p_{N,b})WOE_b\right).
```

IV is descriptive only. It is not the predictive-quality signal used by selector ranking.

Unknown WOE is zero. Unknown target-rate encoding is the smoothed global event rate.

## 9. Regression target-mean encoding

For fold $f$ and bin $b$, let $C_{fb}$ be count and $S_{fb}$ be target sum. Excluding validation fold $f$:

```math
C_b^{(-f)}=C_b-C_{fb},\qquad S_b^{(-f)}=S_b-S_{fb}.
```

The fold training mean is

```math
\mu_f=\frac{\sum_b S_b^{(-f)}}{\max\left(\sum_b C_b^{(-f)},1\right)}.
```

The smoothed bin mean is

```math
m_{fb}=\frac{S_b^{(-f)}+\alpha\mu_f}{C_b^{(-f)}+\alpha}.
```

Observation $i$ receives $z_i=m_{f(i),b(i)}$.

The encoded mean squared error is

```math
MSE=\frac1n\sum_i(y_i-z_i)^2,
```

while the prior-only baseline is

```math
MSE_0=\frac1n\sum_i(y_i-\mu_{f(i)})^2.
```

Relative loss and quality are

```math
L=\frac{MSE}{\max(MSE_0,\epsilon)},
```

```math
q=\max(0,1-L).
```

The selected $\alpha$ minimizes relative loss. The full-data mapping uses the global mean $\mu$:

```math
m_b=\frac{S_b+\alpha\mu}{C_b+\alpha}.
```

Unknown levels receive $\mu$.

## 10. Multiclass one-vs-rest WOE

Let $C_{fbc}$ be the count in fold $f$, feature bin $b$, and target class $c$. Excluding fold $f$:

```math
C_{bc}^{(-f)}=C_{bc}-C_{fbc}.
```

For each class $c$, the one-vs-rest count in bin $b$ is

```math
R_{bc}^{(-f)}=\sum_{d\ne c}C_{bd}^{(-f)}.
```

Let $C_c^{(-f)}=\sum_b C_{bc}^{(-f)}$ and $R_c^{(-f)}=\sum_bR_{bc}^{(-f)}$. Then

```math
p_{c,fb}=\frac{C_{bc}^{(-f)}+\alpha}{C_c^{(-f)}+\alpha B},
```

```math
p_{\neg c,fb}=\frac{R_{bc}^{(-f)}+\alpha}{R_c^{(-f)}+\alpha B},
```

```math
w_{fbc}=\operatorname{clip}\left(\log\frac{p_{c,fb}}{p_{\neg c,fb}},-c_w,c_w\right).
```

Each observation produces a vector

```math
z_i=(w_{f(i),b(i),0},\ldots,w_{f(i),b(i),C-1}).
```

Fold class priors are

```math
\pi_{fc}=\frac{C_c^{(-f)}+\alpha}{T^{(-f)}+\alpha C}.
```

Quality probabilities use logits

```math
\eta_{ic}=\log\pi_{f(i)c}+z_{ic}
```

and softmax

```math
\hat{p}_{ic}=\frac{\exp(\eta_{ic}-\max_d\eta_{id})}{\sum_d\exp(\eta_{id}-\max_e\eta_{ie})}.
```

Cross-entropy losses are

```math
L=-\frac1n\sum_i\log\hat{p}_{i,y_i},
```

```math
L_0=-\frac1n\sum_i\log\pi_{f(i),y_i},
```

and quality is again

```math
q=\max\left(0,1-\frac{L}{\max(L_0,\epsilon)}\right).
```

The descriptive mutual information uses full-data joint frequencies $p_{bc}$:

```math
MI=\sum_{b,c:p_{bc}>0}p_{bc}\log\frac{p_{bc}}{p_b p_c}.
```

Unknown multiclass levels receive a zero WOE vector.

## 11. Smoothing search

Default candidate values are:

- `fast`: $\{2\}$;
- `balanced`: $\{0.5,2,10\}$;
- `thorough`: $\{0.25,0.5,1,2,5,10,25,50\}$.

An explicit positive value is used directly. The best value minimizes the target-specific out-of-fold loss.
