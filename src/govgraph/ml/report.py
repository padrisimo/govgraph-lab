"""Phase 6: fairness, SHAP, model cards and Evidence nodes in Neo4j.

Run: uv run python -m govgraph.ml.report   (or `make report`)

Steps:
1. Load the point-in-time test split used in Phase 4.
2. Reuse registered model versions (baseline + fairness-through-unawareness variant,
   trained and registered once if missing).
3. Evaluate accuracy and fairness (age bucket, sex) per model version; compute SHAP
   global + local explanations and reason codes.
4. Run ThresholdOptimizer (equalized odds on sex) and report the trade-off.
5. Write fairness report + per-version model cards, then push Evidence nodes to Neo4j
   linked to obligations of Arts. 10, 13, 15 and print the evidence gap.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime

import mlflow
import mlflow.sklearn
import pandas as pd
from feast import FeatureStore
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split

from govgraph.catalog.export import build_snapshot, load_catalog, service_feature_ids
from govgraph.config import get_settings
from govgraph.features.credit_data import PROCESSED_DIR, ROOT
from govgraph.features.feast_definitions import build_definitions
from govgraph.graph.neo4j import get_driver
from govgraph.ml.evidence import EVIDENCE_ARTICLES, evidence_gap_summary, load_evidence
from govgraph.ml.explain import (
    decline_reason_codes,
    global_importance,
    shap_contributions,
    simple_feature_name,
)
from govgraph.ml.fairness import (
    PROTECTED_COLUMNS,
    add_sensitive_attributes,
    evaluate_fairness,
    evaluate_predictions,
    fit_equalized_odds_mitigator,
    fit_unawareness_model,
)
from govgraph.ml.model_card import render_model_card
from govgraph.ml.train import (
    EXPERIMENT,
    FEAST_REPO,
    LABEL,
    MODEL_NAME,
    SEED,
    TEST_SIZE,
    evaluate,
    feature_columns,
    git_sha,
    load_pit_dataset,
)

RESULTS_DIR = ROOT / "evals" / "results"
MODEL_CARDS_DIR = RESULTS_DIR / "model_cards"
THRESHOLD = 0.5


def feature_id(column: str) -> str:
    """Feast full feature column -> catalog feature id (view.feature)."""
    return column.replace("__", ".", 1)


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")


def _version_feature_ids(run, service: str, services: dict[str, list[str]]) -> list[str]:
    raw = run.data.params.get("features")
    if raw:
        return [str(item) for item in json.loads(raw)]
    return services[service]


def discover_versions(store: FeatureStore, uri: str) -> list[dict[str, object]]:
    """Registered model versions with their variant tag and feature ids."""
    client = MlflowClient(tracking_uri=uri)
    services = service_feature_ids(store)
    versions: list[dict[str, object]] = []
    registered = sorted(
        client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)
    )
    for mv in registered:
        run = client.get_run(mv.run_id)
        service = run.data.params.get("feature_service", "credit_scoring_v1")
        if service not in services:
            raise ValueError(f"Model version {mv.version} uses unknown feature service {service}")
        versions.append(
            {
                "id": f"{mv.name}:v{mv.version}",
                "name": mv.name,
                "version": int(mv.version),
                "run_id": mv.run_id,
                "variant": run.data.tags.get("phase6_variant", "baseline"),
                "model_type": run.data.params.get("model"),
                "registered_at": datetime.fromtimestamp(
                    mv.creation_timestamp / 1000, tz=UTC
                ).isoformat(),
                "run_git_sha": run.data.tags.get("git_sha"),
                "feature_service": service,
                "features": _version_feature_ids(run, service, services),
            }
        )
    if not versions:
        raise RuntimeError(
            f"No registered model versions named {MODEL_NAME}; run `make train` first"
        )
    return versions


def ensure_unawareness_version(
    pit: pd.DataFrame,
    feature_cols: list[str],
    train_idx: pd.Index,
    test_idx: pd.Index,
    uri: str,
    sha: str,
    rows: int,
) -> None:
    """Train + register the no-protected-attributes variant once."""
    client = MlflowClient(tracking_uri=uri)
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        run = client.get_run(mv.run_id)
        if run.data.tags.get("phase6_variant") == "unawareness":
            return
    pipeline, cols = fit_unawareness_model(pit, feature_cols, train_idx)
    proba = pipeline.predict_proba(pit.loc[test_idx, cols])[:, 1]
    metrics = evaluate(pit.loc[test_idx, LABEL], proba)
    params: dict[str, object] = {
        "model": "LogisticRegression",
        "class_weight": "balanced",
        "max_iter": 2000,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "rows": rows,
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "feature_service": "credit_scoring_v1",
        "n_features": len(cols),
        "features": json.dumps([feature_id(c) for c in cols]),
        "protected_excluded": json.dumps([simple_feature_name(c) for c in PROTECTED_COLUMNS]),
    }
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="credit-logreg-unawareness") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "git_sha": sha,
                "phase": "6",
                "phase6_variant": "unawareness",
                "dataset": "german_credit+synthetic",
            }
        )
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            input_example=pit.loc[train_idx, cols].head(2),
            registered_model_name=MODEL_NAME,
        )


def evaluate_model_version(
    version: dict[str, object],
    pit: pd.DataFrame,
    feature_cols: list[str],
    test_idx: pd.Index,
    uri: str,
) -> dict[str, object]:
    """Metrics, fairness slices and SHAP explanations for one registered model version."""
    known_features = set(version["features"])  # type: ignore[arg-type]
    cols = [c for c in feature_cols if feature_id(c) in known_features]
    if len(cols) != len(known_features):
        missing = sorted(known_features - {feature_id(c) for c in cols})
        raise ValueError(f"Model version {version['id']} uses unknown features: {missing}")

    mlflow.set_tracking_uri(uri)
    pipeline = mlflow.sklearn.load_model(f"runs:/{version['run_id']}/model")
    test_df = pit.loc[test_idx].copy()
    features = test_df[cols]
    proba = pipeline.predict_proba(features)[:, 1]
    y_pred = pd.Series((proba >= THRESHOLD).astype(int), index=test_df.index)
    test_df["y_pred"] = y_pred

    contributions = shap_contributions(pipeline, features)
    declined = test_df.loc[y_pred == 1].sort_values("applicant_id")
    chosen = declined.index[0] if len(declined) else test_df.sort_values("applicant_id").index[0]
    row_index = test_df.index.get_loc(chosen)
    values = {simple_feature_name(c): features.loc[chosen, c] for c in cols}
    local_example = {
        "applicant_id": str(test_df.loc[chosen, "applicant_id"]),
        "decline_probability": float(proba[row_index]),
        "reason_codes": decline_reason_codes(values, contributions.loc[chosen], top_n=3),
    }
    return {
        **version,
        "metrics": evaluate(test_df[LABEL], proba),
        "fairness": evaluate_fairness(test_df, y_pred),
        "importance": global_importance(contributions, top_n=10),
        "local_example": local_example,
    }


def evaluate_mitigation(
    baseline_version: dict[str, object],
    pit: pd.DataFrame,
    feature_cols: list[str],
    train_idx: pd.Index,
    test_idx: pd.Index,
    uri: str,
) -> dict[str, object]:
    """ThresholdOptimizer with equalized odds on sex, compared to the baseline."""
    mlflow.set_tracking_uri(uri)
    baseline = mlflow.sklearn.load_model(f"runs:/{baseline_version['run_id']}/model")
    mitigator = fit_equalized_odds_mitigator(baseline, pit, feature_cols, train_idx)
    test_df = pit.loc[test_idx].copy()
    y_pred = pd.Series(
        mitigator.predict(
            test_df[feature_cols], sensitive_features=test_df["sex"], random_state=SEED
        ),
        index=test_df.index,
    )
    test_df["y_pred"] = y_pred
    metrics = evaluate_predictions(test_df[LABEL], y_pred)
    baseline_accuracy = baseline_version["metrics"]["accuracy"]  # type: ignore[index]
    return {
        "variant": "mitigated_threshold_optimizer",
        "method": "fairlearn.postprocessing.ThresholdOptimizer",
        "constraints": "equalized_odds",
        "objective": "balanced_accuracy_score",
        "sensitive_attribute": "sex",
        "metrics": metrics,
        "fairness": evaluate_fairness(test_df, y_pred),
        "accuracy_cost_vs_baseline": float(metrics["accuracy"] - baseline_accuracy),
    }


def _fairness_table(title: str, fairness: dict[str, object]) -> list[str]:
    lines = [
        f"**{title}** — demographic parity diff `{fairness['demographic_parity_difference']:.3f}`, "
        f"equalized odds diff `{fairness['equalized_odds_difference']:.3f}`",
        "",
        "| group | count | selection rate | TPR | FPR |",
        "|---|---|---|---|---|",
    ]
    for row in fairness["groups"]:  # type: ignore[index]
        lines.append(
            f"| {row['group']} | {row['count']} | {row['selection_rate']:.3f} "
            f"| {row['true_positive_rate']:.3f} | {row['false_positive_rate']:.3f} |"
        )
    lines.append("")
    return lines


def render_fairness_report(results: dict[str, object]) -> str:
    meta = results["meta"]
    versions = results["versions"]
    mitigation = results["mitigation"]
    evidence = results["evidence"]
    baseline = next(v for v in versions if v["variant"] == "baseline")  # type: ignore[union-attr]
    unaware = next((v for v in versions if v["variant"] == "unawareness"), None)

    lines = [
        f"# Phase 6 fairness report — {meta['timestamp']}",
        "",
        f"- git SHA: `{meta['git_sha']}`",
        "- Positive prediction = declined / flagged high-risk (`defaulted = 1`), "
        f"threshold {THRESHOLD}. Selection rate = decline rate.",
        "- Sensitive attributes: `age_bucket` (<30, 30-49, 50+) and `sex` "
        "(derived from UCI `personal_status_sex`).",
        "- Educational analysis, not legal advice.",
        "",
        "## Variant comparison",
        "",
        "| variant | model version | accuracy | roc_auc | precision | recall "
        "| DP diff age | EO diff age | DP diff sex | EO diff sex |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in versions:
        m, f = v["metrics"], v["fairness"]
        lines.append(
            f"| {v['variant']} | `{v['id']}` | {m['accuracy']:.3f} "
            f"| {m['roc_auc']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} "
            f"| {f['age_bucket']['demographic_parity_difference']:.3f} "
            f"| {f['age_bucket']['equalized_odds_difference']:.3f} "
            f"| {f['sex']['demographic_parity_difference']:.3f} "
            f"| {f['sex']['equalized_odds_difference']:.3f} |"
        )
    m, f = mitigation["metrics"], mitigation["fairness"]
    lines.append(
        f"| {mitigation['variant']} | not registered | {m['accuracy']:.3f} | n/a "
        f"| {m['precision']:.3f} | {m['recall']:.3f} "
        f"| {f['age_bucket']['demographic_parity_difference']:.3f} "
        f"| {f['age_bucket']['equalized_odds_difference']:.3f} "
        f"| {f['sex']['demographic_parity_difference']:.3f} "
        f"| {f['sex']['equalized_odds_difference']:.3f} |"
    )

    lines += ["", "## Per-version fairness detail", ""]
    for v in versions:
        included = [
            name
            for name in ("age", "personal_status_sex", "foreign_worker")
            if any(feature_id_ends_with(x, name) for x in v["features"])
        ]
        top = ", ".join(
            f"`{row['feature']}` ({row['mean_abs_shap']:.3f})" for row in v["importance"][:5]
        )
        lines += [
            f"### `{v['id']}` ({v['variant']})",
            "",
            f"- features: {len(v['features'])}; protected attributes included: "
            f"{included or 'none'}",
            "",
            *_fairness_table("age_bucket", v["fairness"]["age_bucket"]),
            *_fairness_table("sex", v["fairness"]["sex"]),
            f"Top global SHAP features: {top}",
            "",
        ]

    lines += ["## Fairness through unawareness", ""]
    if unaware:
        delta_acc = unaware["metrics"]["accuracy"] - baseline["metrics"]["accuracy"]
        delta_auc = unaware["metrics"]["roc_auc"] - baseline["metrics"]["roc_auc"]
        delta_eo_sex = (
            unaware["fairness"]["sex"]["equalized_odds_difference"]
            - baseline["fairness"]["sex"]["equalized_odds_difference"]
        )
        delta_dp_age = (
            unaware["fairness"]["age_bucket"]["demographic_parity_difference"]
            - baseline["fairness"]["age_bucket"]["demographic_parity_difference"]
        )
        lines += [
            f"Removing `age`, `personal_status_sex` and `foreign_worker` changed accuracy by "
            f"`{delta_acc:+.3f}`, ROC AUC by `{delta_auc:+.3f}`, sex equalized-odds difference by "
            f"`{delta_eo_sex:+.3f}` and age demographic-parity difference by `{delta_dp_age:+.3f}` "
            f"(baseline `{baseline['id']}` -> unawareness `{unaware['id']}`).",
            "",
            "Dropping the sensitive columns does not remove their signal: other features "
            "(credit history, checking account, credit amount, job, ...) act as proxies.",
            "",
        ]
    else:
        lines += ["No unawareness model version was registered.", ""]

    lines += [
        "## Mitigation trade-off",
        "",
        f"`ThresholdOptimizer` ({mitigation['constraints']} constraint on "
        f"`{mitigation['sensitive_attribute']}`, objective `{mitigation['objective']}`) applied to "
        f"baseline `{baseline['id']}`:",
        "",
        f"- accuracy: `{mitigation['metrics']['accuracy']:.3f}` "
        f"({mitigation['accuracy_cost_vs_baseline']:+.3f} vs baseline)",
        f"- balanced accuracy: `{mitigation['metrics']['balanced_accuracy']:.3f}`",
        "- sex equalized-odds difference: "
        f"`{mitigation['fairness']['sex']['equalized_odds_difference']:.3f}` vs baseline "
        f"`{baseline['fairness']['sex']['equalized_odds_difference']:.3f}`",
        "- age equalized-odds difference: "
        f"`{mitigation['fairness']['age_bucket']['equalized_odds_difference']:.3f}` vs baseline "
        f"`{baseline['fairness']['age_bucket']['equalized_odds_difference']:.3f}`",
        "",
        "Post-processing changes only the decision thresholds per group; the underlying "
        "model and feature set stay the same. The trade-off is lower overall accuracy or "
        "unintended effects on other groups not constrained.",
        "",
        "## Local explanation example",
        "",
        f"Baseline `{baseline['id']}`, applicant `{baseline['local_example']['applicant_id']}` "
        f"(predicted decline, probability {baseline['local_example']['decline_probability']:.3f}):",
        "",
    ]
    for i, code in enumerate(baseline["local_example"]["reason_codes"], start=1):
        lines.append(f"{i}. {code['text']}")

    lines += [
        "",
        "## Graph evidence and obligation gap",
        "",
        f"Loaded into Neo4j: {evidence['evidence']['evidence']} Evidence nodes, "
        f"{evidence['evidence']['about_model_versions']} ABOUT edges, "
        f"{evidence['evidence']['satisfies_obligations']} SATISFIES edges.",
        "",
        f"Obligations with evidence: {evidence['gap']['obligations_with_evidence']}; "
        f"obligations without evidence: {evidence['gap']['obligations_without_evidence']}.",
        "",
        "| article | obligations | with evidence | without evidence |",
        "|---|---|---|---|",
    ]
    for row in evidence["gap"]["by_article"]:
        if row["with_evidence"] or row["article"] in (10, 13, 15):
            lines.append(
                f"| {row['article']} | {row['obligations']} | {row['with_evidence']} "
                f"| {row['without_evidence']} |"
            )
    lines += [
        "",
        "Evidence links support Articles 10, 13 and 15 of Regulation (EU) 2024/1689 as "
        "extracted in the graph; they do not establish compliance.",
        "",
    ]
    return "\n".join(lines)


def feature_id_ends_with(feature: str, name: str) -> bool:
    return feature.split(".")[-1] == name


def main() -> None:
    sha = git_sha()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    uri = tracking_uri()

    apps = pd.read_parquet(PROCESSED_DIR / "applications.parquet")
    store = FeatureStore(repo_path=str(FEAST_REPO))
    store.apply(build_definitions())
    pit = add_sensitive_attributes(
        load_pit_dataset(store, apps[["applicant_id", "event_timestamp", LABEL]].copy())
    )
    cols = feature_columns(pit)
    train_idx, test_idx = train_test_split(
        pit.index, test_size=TEST_SIZE, random_state=SEED, stratify=pit[LABEL]
    )

    ensure_unawareness_version(pit, cols, train_idx, test_idx, uri, sha, len(pit))
    versions = discover_versions(store, uri)
    evaluated = [
        evaluate_model_version(version, pit, feature_cols=cols, test_idx=test_idx, uri=uri)
        for version in versions
    ]
    baseline = next(v for v in evaluated if v["variant"] == "baseline")
    mitigation = evaluate_mitigation(baseline, pit, cols, train_idx, test_idx, uri)

    generated_at = datetime.now(UTC).isoformat()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_CARDS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / f"phase6-{timestamp}.md"
    json_path = RESULTS_DIR / f"phase6-{timestamp}.json"

    evidence_rows: list[dict] = []
    for version in evaluated:
        stem = f"{MODEL_NAME}-v{version['version']}"
        card_path = MODEL_CARDS_DIR / f"{stem}.md"
        shap_path = MODEL_CARDS_DIR / f"{stem}-shap.json"
        info = {
            "model": MODEL_NAME,
            "version": version["version"],
            "model_type": version["model_type"],
            "run_id": version["run_id"],
            "registered_at": version["registered_at"],
            "git_sha": sha,
            "generated_at": generated_at,
            "features": version["features"],
            "protected_attributes": ["age", "personal_status_sex", "foreign_worker"],
            "metrics": version["metrics"],
            "fairness": version["fairness"],
            "importance": version["importance"],
            "local_example": version["local_example"],
        }
        card_path.write_text(render_model_card(info), encoding="utf-8")
        shap_path.write_text(
            json.dumps(
                {
                    "model_version": version["id"],
                    "importance": version["importance"],
                    "local_example": version["local_example"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rel_card = str(card_path.relative_to(ROOT))
        rel_shap = str(shap_path.relative_to(ROOT))
        rel_report = str(report_path.relative_to(ROOT))
        common = {
            "generated_at": generated_at,
            "git_sha": sha,
            "model_version": version["id"],
        }
        evidence_rows += [
            {
                **common,
                "id": f"evidence:fairness_report:{version['id']}",
                "type": "fairness_report",
                "name": f"Fairness report {version['id']}",
                "path": rel_report,
                "articles": EVIDENCE_ARTICLES["fairness_report"],
            },
            {
                **common,
                "id": f"evidence:shap_explanation:{version['id']}",
                "type": "shap_explanation",
                "name": f"SHAP explanation {version['id']}",
                "path": rel_shap,
                "articles": EVIDENCE_ARTICLES["shap_explanation"],
            },
            {
                **common,
                "id": f"evidence:model_card:{version['id']}",
                "type": "model_card",
                "name": f"Model card {version['id']}",
                "path": rel_card,
                "articles": EVIDENCE_ARTICLES["model_card"],
            },
        ]

    database = get_settings().neo4j_database
    with get_driver() as driver:
        snapshot = build_snapshot(store)
        load_catalog(driver, snapshot, database=database)
        evidence_counts = load_evidence(driver, evidence_rows, database=database)
        gap = evidence_gap_summary(driver, database=database)

    results = {
        "meta": {"timestamp": timestamp, "git_sha": sha},
        "config": {
            "model_name": MODEL_NAME,
            "seed": SEED,
            "test_size": TEST_SIZE,
            "threshold": THRESHOLD,
            "positive_class": "declined (defaulted=1)",
            "sensitive_attributes": ["age_bucket", "sex"],
            "protected_attributes": [simple_feature_name(c) for c in PROTECTED_COLUMNS],
            "mlflow_tracking_uri": uri,
        },
        "versions": evaluated,
        "mitigation": mitigation,
        "evidence": {"evidence": evidence_counts, "gap": gap},
    }
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    markdown = render_fairness_report(results)
    report_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"saved: evals/results/phase6-{timestamp}.json and .md")
    print(f"model cards: evals/results/model_cards/{MODEL_NAME}-v*.md")


if __name__ == "__main__":
    main()
