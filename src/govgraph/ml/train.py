"""Phase 4: train the credit model from Feast point-in-time features + MLflow.

Run: uv run python -m govgraph.ml.train   (or `make train`)

Steps: apply Feast definitions -> historical point-in-time features -> train/evaluate
-> log + register in MLflow -> materialize online store -> train/serve skew check
-> leakage demo (naive join over all history vs point-in-time join).
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from feast import FeatureStore
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from govgraph.features.credit_data import (
    APPLICATION_FEATURES,
    BEHAVIOUR_FEATURES,
    PROCESSED_DIR,
    ROOT,
)
from govgraph.features.feast_definitions import build_definitions

FEAST_REPO = ROOT / "src" / "govgraph" / "features" / "feast_repo"
RESULTS_DIR = ROOT / "evals" / "results"
MODEL_NAME = "govgraph_credit_scoring"
EXPERIMENT = "govgraph-credit-scoring"
SEED = 42
TEST_SIZE = 0.2
LABEL = "defaulted"


def git_sha() -> str:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    return f"{sha}-dirty" if dirty else sha


def apply_feast(repo_path: Path = FEAST_REPO, data_path: Path | None = None) -> FeatureStore:
    store = FeatureStore(repo_path=str(repo_path))
    store.apply(build_definitions(data_path))
    return store


def load_pit_dataset(store: FeatureStore, entity_df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time historical features for one application row per applicant."""
    service = store.get_feature_service("credit_scoring_v1")
    df = store.get_historical_features(
        entity_df=entity_df, features=service, full_feature_names=True
    ).to_df()
    return df.sort_values("applicant_id").reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns if c.startswith(("application_features__", "behaviour_features__"))
    ]


def build_pipeline(df: pd.DataFrame) -> Pipeline:
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in df.columns if c not in numeric]
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    return Pipeline([("preprocess", preprocess), ("classifier", clf)])


def evaluate(y_true: pd.Series, y_proba: np.ndarray) -> dict[str, float]:
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def fit_and_evaluate(
    df: pd.DataFrame, cols: list[str], train_idx: pd.Index, test_idx: pd.Index
) -> tuple[Pipeline, dict[str, float]]:
    pipeline = build_pipeline(df[cols])
    pipeline.fit(df.loc[train_idx, cols], df.loc[train_idx, LABEL])
    proba = pipeline.predict_proba(df.loc[test_idx, cols])[:, 1]
    return pipeline, evaluate(df.loc[test_idx, LABEL], proba)


def naive_join(apps: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Leaky baseline: aggregate ALL behavioural rows, including after application."""
    agg = (
        history.groupby("applicant_id")
        .agg(
            balance=("balance", "mean"),
            num_transactions=("num_transactions", "mean"),
            days_past_due=("days_past_due", "max"),
            credit_utilization=("credit_utilization", "mean"),
        )
        .reset_index()
    )
    return (
        apps.merge(agg, on="applicant_id", how="left")
        .sort_values("applicant_id")
        .reset_index(drop=True)
    )


def check_train_serve_skew(
    store: FeatureStore, apps: pd.DataFrame, history: pd.DataFrame
) -> dict[str, object]:
    """Compare offline historical vs materialized online values as of one timestamp."""
    as_of = apps["event_timestamp"].max()
    service = store.get_feature_service("credit_scoring_v1")
    entity_df = pd.DataFrame({"applicant_id": apps["applicant_id"], "event_timestamp": as_of})
    offline = (
        store.get_historical_features(
            entity_df=entity_df, features=service, full_feature_names=True
        )
        .to_df()
        .sort_values("applicant_id")
        .reset_index(drop=True)
    )
    start = min(history["event_timestamp"].min(), apps["event_timestamp"].min())
    store.materialize(start_date=start.to_pydatetime(), end_date=as_of.to_pydatetime())
    online = (
        store.get_online_features(
            features=service,
            entity_rows=[{"applicant_id": a} for a in apps["applicant_id"]],
            full_feature_names=True,
        )
        .to_df()
        .sort_values("applicant_id")
        .reset_index(drop=True)
    )
    checked = [
        c
        for c in offline.columns
        if c not in {"applicant_id", "event_timestamp"} and c in online.columns
    ]
    mismatches: list[dict[str, object]] = []
    for col in checked:
        a, b = offline[col], online[col]
        if pd.api.types.is_numeric_dtype(a):
            bad = ~np.isclose(a.astype(float), b.astype(float), rtol=0, atol=1e-9)
        else:
            bad = a.astype(str) != b.astype(str)
        for row in np.flatnonzero(np.asarray(bad)):
            mismatches.append(
                {
                    "applicant_id": offline.loc[row, "applicant_id"],
                    "feature": col,
                    "offline": a.iloc[row].item(),
                    "online": b.iloc[row].item(),
                }
            )
    return {
        "as_of": as_of.isoformat(),
        "entities": len(offline),
        "features_checked": len(checked),
        "mismatches": mismatches,
    }


def log_to_mlflow(
    pipeline: Pipeline,
    metrics: dict[str, float],
    params: dict[str, object],
    input_example: pd.DataFrame,
    tracking_uri: str,
) -> tuple[str, str]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="credit-logreg-pit") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"git_sha": git_sha(), "phase": "4", "dataset": "german_credit+synthetic"})
        info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            input_example=input_example,
            registered_model_name=MODEL_NAME,
        )
        run_id = run.info.run_id
        version = getattr(info, "registered_model_version", None)
    if version is None:
        versions = MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")
        version = max(int(v.version) for v in versions)
    return run_id, str(version)


def render_markdown(meta: dict, results: dict) -> str:
    pit = results["leakage_demo"]["point_in_time"]
    naive = results["leakage_demo"]["naive_join"]
    skew = results["skew_check"]
    lines = [
        f"# Phase 4 training run {meta['timestamp']}",
        "",
        f"- git SHA: `{meta['git_sha']}`",
        f"- model: `{results['config']['model']}` on feature service "
        f"`{results['config']['feature_service']}`",
        f"- rows: {results['config']['rows']} "
        f"(train {results['config']['train_rows']} / test {results['config']['test_rows']})",
        f"- MLflow run: `{results['mlflow_run_id']}`; registered model "
        f"`{MODEL_NAME}` v{results['model_version']}",
        "",
        "## Point-in-time vs naive join (leakage demo)",
        "",
        "| join | accuracy | roc_auc | precision | recall |",
        "|---|---|---|---|---|",
    ]
    for name, metrics in (("point_in_time", pit), ("naive_join", naive)):
        lines.append(
            f"| {name} | {metrics['accuracy']:.3f} | {metrics['roc_auc']:.3f} "
            f"| {metrics['precision']:.3f} | {metrics['recall']:.3f} |"
        )
    lines += [
        "",
        "## Train/serve skew check",
        "",
        f"- as of `{skew['as_of']}`: {skew['entities']} entities, "
        f"{skew['features_checked']} features compared, {len(skew['mismatches'])} mismatches",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    apps = pd.read_parquet(PROCESSED_DIR / "applications.parquet")
    history = pd.read_parquet(PROCESSED_DIR / "behaviour_history.parquet")
    store = apply_feast()

    entity_df = apps[["applicant_id", "event_timestamp", LABEL]].copy()
    pit = load_pit_dataset(store, entity_df)
    pit_cols = feature_columns(pit)
    train_idx, test_idx = train_test_split(
        pit.index, test_size=TEST_SIZE, random_state=SEED, stratify=pit[LABEL]
    )

    pipeline, pit_metrics = fit_and_evaluate(pit, pit_cols, train_idx, test_idx)

    naive = naive_join(apps, history)
    if not (naive["applicant_id"] == pit["applicant_id"]).all():
        raise RuntimeError("Naive and point-in-time datasets are not aligned by applicant_id")
    naive_cols = APPLICATION_FEATURES + BEHAVIOUR_FEATURES
    _, naive_metrics = fit_and_evaluate(naive, naive_cols, train_idx, test_idx)

    skew = check_train_serve_skew(store, apps, history)
    if skew["mismatches"]:
        raise RuntimeError(f"Train/serve skew detected: {skew['mismatches'][:5]}")

    params: dict[str, object] = {
        "model": "LogisticRegression",
        "class_weight": "balanced",
        "max_iter": 2000,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "rows": len(pit),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "feature_service": "credit_scoring_v1",
        "n_features": len(pit_cols),
    }
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    run_id, version = log_to_mlflow(
        pipeline, pit_metrics, params, pit.loc[train_idx, pit_cols].head(2), tracking_uri
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    meta = {"timestamp": timestamp, "git_sha": git_sha()}
    results = {
        "meta": meta,
        "config": {
            "model": "LogisticRegression(class_weight=balanced, max_iter=2000)",
            "feature_service": "credit_scoring_v1",
            "seed": SEED,
            "test_size": TEST_SIZE,
            "rows": len(pit),
            "train_rows": len(train_idx),
            "test_rows": len(test_idx),
            "features": pit_cols,
            "mlflow_tracking_uri": tracking_uri,
        },
        "mlflow_run_id": run_id,
        "model_name": MODEL_NAME,
        "model_version": version,
        "leakage_demo": {"point_in_time": pit_metrics, "naive_join": naive_metrics},
        "skew_check": skew,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"phase4-{timestamp}"
    (RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    markdown = render_markdown(meta, results)
    (RESULTS_DIR / f"{stem}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"saved: evals/results/{stem}.json and .md")


if __name__ == "__main__":
    main()
