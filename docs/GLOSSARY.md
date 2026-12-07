# Glossary

**Active feature**  
Original variable retained after screening and sent to clustering.

**Bin**  
Numerical interval or categorical level/group assigned an integer code.

**Clustering representation**  
One finite numerical vector per original feature, used to construct the correlation matrix.

**Cross-fitting**  
Encoding each training observation with statistics estimated without its validation fold.

**Encoded column**  
A numerical output column produced by `MixedDataEncoder`. One original feature can produce several encoded columns.

**Event / positive label**  
Binary target class assigned value one for WOE and target-rate encoding.

**Fallback feature**  
Feature retained only because screening would otherwise produce zero active variables.

**Feature group**  
Mapping from encoded columns back to one original variable.

**Information Value (IV)**  
Binary full-data descriptive measure $\sum_b(p_{E,b}-p_{N,b})WOE_b$. It is not the selector's predictive-quality signal.

**Identifier-like**  
High-uniqueness categorical feature with negligible out-of-fold predictive gain under the current automatic rule.

**Internal fold**  
Fold used only to create leakage-resistant training encodings. It is distinct from outer model-validation folds.

**Leading component**  
Eigenvector associated with the largest eigenvalue of a cluster correlation submatrix.

**Missing bin**  
Explicit supervised bin/level for missing values observed during fit.

**OOF / out-of-fold**  
Prediction or encoding created from statistics excluding the observation's fold.

**Original feature**  
One input column supplied by the user.

**Predictive quality**  
Non-negative relative improvement of OOF loss over a prior-only baseline.

**Predictive score**  
Percentile rank of predictive quality multiplied by global signal strength.

**Rare bucket**  
Categorical bin combining infrequent or excess-cardinality levels.

**Representative**  
Selected original variable retained from a cluster.

**RS ratio**  
$(1-R^2_{own})/(1-R^2_{nearest})$; lower is structurally better.

**Screened feature**  
Original feature excluded before correlation and clustering.

**Signal strength**  
Clipped ratio of the 75th percentile of positive OOF gains to 0.05.

**Structural score**  
$1/(1+RSRatio)$.

**Target encoding**  
Replacing a bin/level with a regularized target statistic. In this library it is cross-fitted for training rows.

**Target-free mode**  
Robust numeric and log-frequency categorical representation used without a safe supervised target.

**Unknown encoding**  
Fallback applied to transform-time values not represented by a known or rare bin.

**Variance proportion**  
Leading cluster eigenvalue divided by cluster size.

**Weight of Evidence (WOE)**  
Log ratio of smoothed event and non-event bin distributions.
