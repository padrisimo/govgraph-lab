"""Phase 6: fairness metrics by sensitive attribute + mitigation trade-off.

Fairness definitions used here (illustrative, not legal advice):
- positive prediction = declined / flagged high-risk (defaulted == 1)
- selection_rate = share of applicants predicted declined
- demographic parity difference = max group selection_rate - min group selection_rate
- equalized odds difference = max(|TPR diff|, |FPR diff|) across groups
"""

from __future__ import annotations

import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

AGE_COLUMN = "application_features__age"
SEX_COLUMN = "application_features__personal_status_sex"
FOREIGN_WORKER_COLUMN = "application_features__foreign_worker"
PROTECTED_COLUMNS = [AGE_COLUMN, SEX_COLUMN, FOREIGN_WORKER_COLUMN]

# UCI German Credit personal_status_sex codes mix marital status and sex.
SEX_BY_STATUS_CODE = {
    "A91": "male",  # male: divorced/separated
    "A92": "female",  # female: divorced/separated/married
    "A93": "male",  # male: single
    "A94": "male",  # male: married/widowed
    "A95": "female",  # female: single
}


def add_sensitive_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Derive age_bucket and sex columns used for fairness slicing."""
    out = df.copy()
    out["age_bucket"] = pd.cut(
        out[AGE_COLUMN], bins=[0, 30, 50, 200], right=False, labels=["<30", "30-49", "50+"]
    ).astype(str)
    out["sex"] = out[SEX_COLUMN].map(SEX_BY_STATUS_CODE)
    if out["sex"].isna().any():
        unknown = sorted(set(out.loc[out["sex"].isna(), SEX_COLUMN].astype(str)))
        raise ValueError(f"Unknown personal_status_sex codes: {unknown}")
    return out


def fairness_by_group(
    y_true: pd.Series, y_pred: pd.Series, sensitive_features: pd.Series
) -> dict[str, object]:
    """Per-group selection/TPR/FPR plus parity and equalized-odds gaps."""
    frame = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "true_positive_rate": true_positive_rate,
            "false_positive_rate": false_positive_rate,
            "count": lambda yt, yp: len(yt),
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )
    groups = [
        {
            "group": str(group),
            "count": int(row["count"]),
            "selection_rate": float(row["selection_rate"]),
            "true_positive_rate": float(row["true_positive_rate"]),
            "false_positive_rate": float(row["false_positive_rate"]),
        }
        for group, row in frame.by_group.iterrows()
    ]
    return {
        "groups": groups,
        "demographic_parity_difference": float(
            demographic_parity_difference(
                y_true=y_true, y_pred=y_pred, sensitive_features=sensitive_features
            )
        ),
        "equalized_odds_difference": float(
            equalized_odds_difference(
                y_true=y_true, y_pred=y_pred, sensitive_features=sensitive_features
            )
        ),
    }


def evaluate_fairness(df: pd.DataFrame, y_pred: pd.Series) -> dict[str, dict[str, object]]:
    """Fairness slices for both sensitive attributes on an already-derived dataframe."""
    return {
        "age_bucket": fairness_by_group(df["defaulted"], y_pred, df["age_bucket"]),
        "sex": fairness_by_group(df["defaulted"], y_pred, df["sex"]),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Metrics for hard predictions (used by the mitigated model, which has no score)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def fit_unawareness_model(
    pit: pd.DataFrame, feature_cols: list[str], train_idx: pd.Index
) -> tuple[Pipeline, list[str]]:
    """Train the same pipeline without protected attributes (fairness through unawareness)."""
    from govgraph.ml.train import LABEL, build_pipeline

    cols = [c for c in feature_cols if c not in PROTECTED_COLUMNS]
    pipeline = build_pipeline(pit[cols])
    pipeline.fit(pit.loc[train_idx, cols], pit.loc[train_idx, LABEL])
    return pipeline, cols


def fit_equalized_odds_mitigator(
    pipeline: Pipeline,
    pit: pd.DataFrame,
    feature_cols: list[str],
    train_idx: pd.Index,
) -> ThresholdOptimizer:
    """Post-process the baseline model with group-specific thresholds on sex."""
    from govgraph.ml.train import LABEL

    mitigator = ThresholdOptimizer(
        estimator=clone(pipeline),
        constraints="equalized_odds",
        objective="balanced_accuracy_score",
        prefit=False,
        predict_method="predict_proba",
    )
    mitigator.fit(
        pit.loc[train_idx, feature_cols],
        pit.loc[train_idx, LABEL],
        sensitive_features=pit.loc[train_idx, "sex"],
    )
    return mitigator
