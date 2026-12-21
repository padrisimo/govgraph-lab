"""Unit tests for Phase 6 fairness metrics and sensitive attribute derivation."""

from __future__ import annotations

import pandas as pd
import pytest

from govgraph.ml.fairness import (
    AGE_COLUMN,
    SEX_COLUMN,
    add_sensitive_attributes,
    evaluate_predictions,
    fairness_by_group,
)


def test_add_sensitive_attributes_buckets_age_and_maps_sex() -> None:
    df = pd.DataFrame(
        {
            AGE_COLUMN: [25, 30, 49, 50, 75],
            SEX_COLUMN: ["A91", "A92", "A93", "A94", "A95"],
        }
    )
    out = add_sensitive_attributes(df)
    assert out["age_bucket"].tolist() == ["<30", "30-49", "30-49", "50+", "50+"]
    assert out["sex"].tolist() == ["male", "female", "male", "male", "female"]
    assert "sex" not in df.columns  # input not mutated


def test_add_sensitive_attributes_rejects_unknown_sex_code() -> None:
    df = pd.DataFrame({AGE_COLUMN: [40], SEX_COLUMN: ["A99"]})
    with pytest.raises(ValueError, match="A99"):
        add_sensitive_attributes(df)


def test_fairness_by_group_computes_rates_and_gaps() -> None:
    # Positive prediction = declined (y_pred == 1).
    y_true = pd.Series([1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = pd.Series([1, 0, 0, 0, 1, 1, 1, 0])
    groups = pd.Series(["A"] * 4 + ["B"] * 4)
    result = fairness_by_group(y_true, y_pred, groups)
    by_group = {row["group"]: row for row in result["groups"]}

    assert by_group["A"]["count"] == 4
    assert by_group["A"]["selection_rate"] == pytest.approx(0.25)
    assert by_group["A"]["true_positive_rate"] == pytest.approx(0.5)
    assert by_group["A"]["false_positive_rate"] == pytest.approx(0.0)

    assert by_group["B"]["selection_rate"] == pytest.approx(0.75)
    assert by_group["B"]["true_positive_rate"] == pytest.approx(1.0)
    assert by_group["B"]["false_positive_rate"] == pytest.approx(0.5)

    assert result["demographic_parity_difference"] == pytest.approx(0.5)
    assert result["equalized_odds_difference"] == pytest.approx(0.5)


def test_evaluate_predictions_returns_hard_metrics() -> None:
    y = pd.Series([0, 1, 1, 0])
    metrics = evaluate_predictions(y, pd.Series([0, 1, 0, 0]))
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(1.0)
