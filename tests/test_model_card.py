"""Unit tests for the Phase 6 model card renderer."""

from __future__ import annotations

from govgraph.ml.model_card import render_model_card


def _fairness() -> dict[str, object]:
    return {
        "groups": [
            {
                "group": "A",
                "count": 10,
                "selection_rate": 0.5,
                "true_positive_rate": 0.6,
                "false_positive_rate": 0.2,
            }
        ],
        "demographic_parity_difference": 0.1,
        "equalized_odds_difference": 0.2,
    }


def test_render_model_card_contains_key_sections_and_numbers() -> None:
    info = {
        "model": "demo_model",
        "version": 2,
        "model_type": "LogisticRegression",
        "run_id": "run123",
        "registered_at": "2026-12-21T00:00:00+00:00",
        "git_sha": "abc123",
        "generated_at": "2026-12-21T01:00:00+00:00",
        "features": ["application_features.age", "behaviour_features.balance"],
        "protected_attributes": ["age", "personal_status_sex", "foreign_worker"],
        "metrics": {"accuracy": 0.75, "roc_auc": 0.8, "precision": 0.5, "recall": 0.7},
        "fairness": {"age_bucket": _fairness(), "sex": _fairness()},
        "importance": [{"feature": "balance", "mean_abs_shap": 0.42}],
        "local_example": {
            "applicant_id": "A-0001",
            "decline_probability": 0.9,
            "reason_codes": [{"text": "Account balance = 10 (+0.5 toward decline)"}],
        },
    }
    card = render_model_card(info)
    assert "# Model card — demo_model v2" in card
    assert "MLflow run: `run123`" in card
    assert "Protected attributes included: ['age']" in card
    assert "Protected attributes excluded: ['foreign_worker', 'personal_status_sex']" in card
    assert "| accuracy | 0.750 |" in card
    assert "Demographic parity difference: **0.100**" in card
    assert "Account balance = 10 (+0.5 toward decline)" in card
    assert "Not legal advice" in card
    assert "Art. 13" in card
