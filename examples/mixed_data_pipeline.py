"""Minimal mixed-data example."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline

from varclus_ace import VarClusACE

rng = np.random.default_rng(42)
n = 5_000
X = pd.DataFrame(
    {
        "age": rng.normal(45, 12, n),
        "income": rng.lognormal(10.5, 0.5, n),
        "channel": rng.choice(["web", "branch", "partner", None], n),
        "region": rng.choice(["north", "south", "east", "west"], n),
    }
)
X.loc[rng.choice(n, 250, replace=False), "age"] = np.nan
y = ((X["age"].fillna(45) < 35) | (X["channel"] == "partner")).astype(int)

model = make_pipeline(
    VarClusACE(),
    HistGradientBoostingClassifier(random_state=42),
)
model.fit(X, y)

selector = model.named_steps["varclusace"]
print(selector.selected_features_)
print(selector.diagnostics_)
