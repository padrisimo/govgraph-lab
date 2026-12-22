"""Unit tests for Phase 6 SHAP explanations and reason codes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from govgraph.ml.explain import (
    decline_reason_codes,
    global_importance,
    local_shap_contributions,
    shap_contributions,
    simple_feature_name,
)
from govgraph.ml.train import build_pipeline


def test_simple_feature_name_strips_view_prefix() -> None:
    assert simple_feature_name("application_features__age") == "age"
    assert simple_feature_name("behaviour_features__balance") == "balance"
    assert simple_feature_name("age") == "age"


def test_decline_reason_codes_keep_top_positive_contributions_in_order() -> None:
    contributions = pd.Series({"credit_amount": 0.4, "age": 0.2, "balance": -0.5})
    values = {"credit_amount": 5000, "age": 30, "balance": 100.0}
    codes = decline_reason_codes(values, contributions, top_n=2)
    assert [c["feature"] for c in codes] == ["credit_amount", "age"]
    assert codes[0]["value"] == "5000"
    assert "Credit amount (DM) = 5000" in codes[0]["text"]
    assert "+0.40 toward decline" in codes[0]["text"]
    assert all(c["contribution"] > 0 for c in codes)


def test_shap_contributions_aggregate_one_hot_columns_by_input_feature() -> None:
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(
        {
            "application_features__credit_amount": rng.normal(1000, 200, size=n),
            "application_features__checking_account": rng.choice(["A11", "A12", "A14"], size=n),
            "defaulted": rng.integers(0, 2, size=n),
        }
    )
    pipeline = build_pipeline(df.drop(columns="defaulted"))
    pipeline.fit(df.drop(columns="defaulted"), df["defaulted"])
    contributions = shap_contributions(pipeline, df.drop(columns="defaulted"))

    assert list(contributions.columns) == ["credit_amount", "checking_account"]
    assert contributions.shape == (n, 2)
    assert np.isfinite(contributions.to_numpy()).all()
    importance = global_importance(contributions, top_n=1)
    assert len(importance) == 1
    assert importance[0]["feature"] in contributions.columns
    assert importance[0]["mean_abs_shap"] >= 0


def test_local_shap_contributions_are_nonzero_for_single_row() -> None:
    rng = np.random.default_rng(0)
    credit = np.concatenate([rng.uniform(5, 45, 40), rng.uniform(55, 95, 40)])
    df = pd.DataFrame(
        {
            "application_features__credit_amount": credit,
            "behaviour_features__balance": rng.normal(3000, 500, size=80),
        }
    )
    pipeline = build_pipeline(df)
    pipeline.fit(df, (credit > 50).astype(int))
    row = df.head(1)
    global_values = shap_contributions(pipeline, row)
    local_values = local_shap_contributions(pipeline, row)
    assert local_values.shape == (1, 2)
    assert np.isfinite(local_values.to_numpy()).all()
    assert local_values.iloc[0].abs().sum() > 0
    assert np.isclose(global_values.iloc[0].abs().sum(), 0)
