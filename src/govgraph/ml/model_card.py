"""Phase 6: render a markdown model card from MLflow metadata + evaluation results."""

from __future__ import annotations


def _fairness_table(fairness: dict[str, object]) -> list[str]:
    lines = [
        "| group | count | selection rate | TPR | FPR |",
        "|---|---|---|---|---|",
    ]
    for row in fairness["groups"]:  # type: ignore[index]
        lines.append(
            f"| {row['group']} | {row['count']} | {row['selection_rate']:.3f} "
            f"| {row['true_positive_rate']:.3f} | {row['false_positive_rate']:.3f} |"
        )
    lines += [
        "",
        f"- Demographic parity difference: **{fairness['demographic_parity_difference']:.3f}**",
        f"- Equalized odds difference: **{fairness['equalized_odds_difference']:.3f}**",
        "",
    ]
    return lines


def render_model_card(info: dict[str, object]) -> str:
    """Model card for one registered model version.

    `info` keys: model, version, run_id, registered_at, git_sha, model_type, features,
    metrics, fairness, importance, local_example, protected_attributes, generated_at.
    """
    fairness = info["fairness"]
    metrics = info["metrics"]
    local = info["local_example"]
    protected = set(info["protected_attributes"])  # type: ignore[arg-type]
    feature_names = [name.split(".")[-1] for name in info["features"]]  # type: ignore[union-attr]
    included = sorted(protected & set(feature_names))
    missing = sorted(protected - set(feature_names))

    lines = [
        f"# Model card — {info['model']} v{info['version']}",
        "",
        "> Educational artifact. Not legal advice and no claim of regulatory compliance.",
        "",
        "## Model details",
        "",
        f"- Model name: `{info['model']}`",
        f"- Version: `{info['version']}`",
        f"- Model type: `{info['model_type']}`",
        f"- MLflow run: `{info['run_id']}`",
        f"- Registered at: `{info['registered_at']}`",
        f"- Report git SHA: `{info['git_sha']}`",
        f"- Generated at: `{info['generated_at']}`",
        "",
        "## Intended use",
        "",
        "Educational creditworthiness scoring for a fictional bank. Credit scoring of natural "
        "persons is treated as a high-risk use case in this scenario (EU AI Act Annex III); "
        "this card documents evidence for internal review, not compliance.",
        "",
        "## Data and features",
        "",
        "- Training data: UCI Statlog (German Credit Data) + synthetic behavioural history "
        "(seed 42; documented in `data/SOURCES.md`).",
        f"- Features used ({len(feature_names)}): "
        + ", ".join(f"`{name}`" for name in sorted(feature_names)),
        f"- Protected attributes included: {included or 'none'}",
        f"- Protected attributes excluded: {missing or 'none'}",
        "",
        "## Evaluation metrics (held-out test split)",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for name in ("accuracy", "roc_auc", "precision", "recall"):
        value = metrics.get(name)
        lines.append(f"| {name} | {value:.3f} |" if value is not None else f"| {name} | n/a |")

    lines += [
        "",
        "Fairness setup: positive prediction = declined / flagged high-risk (`defaulted = 1`), "
        "threshold 0.5; selection rate is therefore the decline rate. Sensitive attributes: "
        "`age_bucket` (<30, 30-49, 50+) and `sex` (derived from UCI `personal_status_sex`).",
        "",
        "## Fairness — age bucket",
        "",
        *_fairness_table(fairness["age_bucket"]),
        "## Fairness — sex",
        "",
        *_fairness_table(fairness["sex"]),
        "## Explainability (SHAP, global top features)",
        "",
        "| feature | mean abs SHAP (log-odds) |",
        "|---|---|",
    ]
    for row in info["importance"]:  # type: ignore[union-attr]
        lines.append(f"| `{row['feature']}` | {row['mean_abs_shap']:.3f} |")

    lines += [
        "",
        f"## Local explanation example — applicant `{local['applicant_id']}` "
        f"(predicted decline, probability {local['decline_probability']:.3f})",
        "",
    ]
    for i, code in enumerate(local["reason_codes"], start=1):
        lines.append(f"{i}. {code['text']}")
    lines += [
        "",
        "Reason codes list the largest positive SHAP contributions toward a decline; they are "
        "model explanations, not the exhaustive decision logic.",
        "",
        "## Limitations and ethical considerations",
        "",
        "- Small, dated teaching dataset (1000 rows, 1990s UCI codes); findings are illustrative, "
        "not generalizable to real lending.",
        "- Synthetic behavioural history is generated; the model is not suitable for real "
        "decisions.",
        "- Fairness metrics depend on the chosen sensitive attribute, label and threshold; "
        "demographic parity and equalized odds can conflict.",
        "- Removing sensitive columns (fairness through unawareness) does not remove proxy "
        "signals.",
        "- Human oversight, audit trail and monitoring are out of scope for this phase.",
        "",
        "## Evidence mapping",
        "",
        "- Fairness report supports evidence for Art. 10 (data governance, bias examination) "
        "and Art. 15 (accuracy/robustness) of Regulation (EU) 2024/1689.",
        "- Model card supports evidence for Art. 10, Art. 13 (transparency) and Art. 15.",
        "- Article numbers refer to the ingested EU AI Act text in `data/raw/`.",
        "",
    ]
    return "\n".join(lines)
