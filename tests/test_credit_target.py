import numpy as np
import pandas as pd

from varclus_ace import VarClusACE


def test_custom_positive_label_is_forwarded_to_preprocessor():
    rng = np.random.default_rng(8)
    n = 500
    latent = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "income": 40_000 + 8_000 * latent + rng.normal(scale=2_000, size=n),
            "channel": np.where(latent > 0, "digital", "branch"),
        }
    )
    y = np.where(latent + rng.normal(scale=0.4, size=n) > 0, "bad", "good")
    selector = VarClusACE(
        positive_label="bad",
        optimization="fast",
        n_jobs=1,
        random_state=8,
    )
    transformed = selector.fit_transform(X, y)
    assert selector.preprocessor_.best_params_["mode"] == "woe"
    assert selector.preprocessor_.classes_.tolist() == ["bad", "good"]
    assert np.isfinite(transformed).all()
