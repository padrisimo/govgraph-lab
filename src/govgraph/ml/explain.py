"""Phase 6: SHAP explanations (global + local) and human-readable decline reason codes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

FEATURE_LABELS: dict[str, str] = {
    "checking_account": "Checking account status",
    "duration_months": "Credit duration (months)",
    "credit_history": "Credit history",
    "purpose": "Purpose of credit",
    "credit_amount": "Credit amount (DM)",
    "savings_account": "Savings account balance",
    "employment_since": "Employment duration",
    "installment_rate": "Installment rate (% income)",
    "personal_status_sex": "Personal status / sex code",
    "other_debtors": "Other debtors",
    "residence_since": "Years at residence",
    "property": "Property category",
    "age": "Age",
    "other_installment_plans": "Other installment plans",
    "housing": "Housing status",
    "existing_credits": "Existing credits",
    "job": "Job category",
    "num_dependents": "Dependents",
    "telephone": "Telephone registered",
    "foreign_worker": "Foreign worker indicator",
    "balance": "Account balance",
    "num_transactions": "Monthly transactions",
    "days_past_due": "Days past due",
    "credit_utilization": "Credit utilization",
}


def simple_feature_name(col: str) -> str:
    """`application_features__age` -> `age`; works on model columns too."""
    name = col
    for prefix in ("application_features__", "behaviour_features__"):
        if prefix in name:
            name = name.split(prefix, 1)[1]
            break
    return name


def _transformed_group(name: str, original_columns: list[str]) -> str:
    # ColumnTransformer names: "num__application_features__age" or
    # "cat__application_features__checking_account_A14".
    rest = name.split("__", 1)[1] if "__" in name else name
    match = max(
        (col for col in original_columns if rest == col or rest.startswith(col + "_")),
        key=len,
        default=rest,
    )
    return simple_feature_name(match)


def _aggregate_shap(
    pipeline: Pipeline,
    features: pd.DataFrame,
    values: np.ndarray,
) -> pd.DataFrame:
    preprocess = pipeline.named_steps["preprocess"]
    names = list(preprocess.get_feature_names_out())
    if values.ndim == 3:
        values = values[:, :, 1]
    original_columns = list(features.columns)
    groups = [_transformed_group(name, original_columns) for name in names]
    out = pd.DataFrame(0.0, index=features.index, columns=list(dict.fromkeys(groups)))
    for i, group in enumerate(groups):
        out[group] += values[:, i]
    return out


def shap_contributions(pipeline: Pipeline, features: pd.DataFrame) -> pd.DataFrame:
    """SHAP values in log-odds space, summed back to the original input features."""
    preprocess = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocess.transform(features)
    explainer = shap.LinearExplainer(classifier, transformed)
    values = np.asarray(explainer.shap_values(transformed))
    return _aggregate_shap(pipeline, features, values)


def local_shap_contributions(pipeline: Pipeline, features: pd.DataFrame) -> pd.DataFrame:
    """SHAP values for serving (one or few rows) against a zero transformed baseline.

    Using the input rows themselves as the SHAP background gives all-zero
    attributions for a single row, so serving uses a fixed zero reference instead.
    """
    preprocess = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocess.transform(features)
    background = np.zeros((1, transformed.shape[1]))
    explainer = shap.LinearExplainer(classifier, background)
    values = np.asarray(explainer.shap_values(transformed))
    return _aggregate_shap(pipeline, features, values)


def global_importance(contributions: pd.DataFrame, top_n: int = 10) -> list[dict[str, object]]:
    means = contributions.abs().mean().sort_values(ascending=False).head(top_n)
    return [{"feature": feature, "mean_abs_shap": float(value)} for feature, value in means.items()]


def format_value(value: object) -> str:
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.2f}"
    return str(value)


def decline_reason_codes(
    feature_values: dict[str, object],
    contributions: pd.Series,
    top_n: int = 3,
) -> list[dict[str, object]]:
    """Top positive SHAP contributions (toward declined) as readable reason codes."""
    ranked = contributions[contributions > 0].sort_values(ascending=False).head(top_n)
    codes: list[dict[str, object]] = []
    for feature, contribution in ranked.items():
        value = feature_values.get(feature, "n/a")
        label = FEATURE_LABELS.get(feature, feature)
        codes.append(
            {
                "feature": feature,
                "label": label,
                "value": format_value(value),
                "contribution": float(contribution),
                "text": (
                    f"{label} = {format_value(value)} (+{float(contribution):.2f} toward decline)"
                ),
            }
        )
    return codes
