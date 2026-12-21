import numpy as np
import pandas as pd

from govgraph.ml.train import build_pipeline, evaluate


def test_pipeline_handles_numeric_and_categorical_columns() -> None:
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "num_a": rng.normal(size=n),
            "num_b": rng.integers(0, 5, size=n),
            "cat_a": rng.choice(["x", "y", "z"], size=n),
            "defaulted": rng.integers(0, 2, size=n),
        }
    )
    pipeline = build_pipeline(df[["num_a", "num_b", "cat_a"]])
    pipeline.fit(df[["num_a", "num_b", "cat_a"]], df["defaulted"])
    proba = pipeline.predict_proba(df[["num_a", "num_b", "cat_a"]])[:, 1]
    assert proba.shape == (n,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_evaluate_returns_expected_metrics() -> None:
    y = pd.Series([0, 0, 1, 1])
    metrics = evaluate(y, np.array([0.1, 0.4, 0.6, 0.9]))
    assert metrics == {
        "accuracy": 1.0,
        "roc_auc": 1.0,
        "precision": 1.0,
        "recall": 1.0,
    }
