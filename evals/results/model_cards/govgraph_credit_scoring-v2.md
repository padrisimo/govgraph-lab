# Model card — govgraph_credit_scoring v2

> Educational artifact. Not legal advice and no claim of regulatory compliance.

## Model details

- Model name: `govgraph_credit_scoring`
- Version: `2`
- Model type: `LogisticRegression`
- MLflow run: `ac9d2fcaee384c7badabed2562a10f5d`
- Registered at: `2026-12-21T15:19:05.247000+00:00`
- Report git SHA: `439d5f6-dirty`
- Generated at: `2026-12-21T15:21:15.206597+00:00`

## Intended use

Educational creditworthiness scoring for a fictional bank. Credit scoring of natural persons is treated as a high-risk use case in this scenario (EU AI Act Annex III); this card documents evidence for internal review, not compliance.

## Data and features

- Training data: UCI Statlog (German Credit Data) + synthetic behavioural history (seed 42; documented in `data/SOURCES.md`).
- Features used (21): `balance`, `checking_account`, `credit_amount`, `credit_history`, `credit_utilization`, `days_past_due`, `duration_months`, `employment_since`, `existing_credits`, `housing`, `installment_rate`, `job`, `num_dependents`, `num_transactions`, `other_debtors`, `other_installment_plans`, `property`, `purpose`, `residence_since`, `savings_account`, `telephone`
- Protected attributes included: none
- Protected attributes excluded: ['age', 'foreign_worker', 'personal_status_sex']

## Evaluation metrics (held-out test split)

| metric | value |
|---|---|
| accuracy | 0.740 |
| roc_auc | 0.800 |
| precision | 0.545 |
| recall | 0.800 |

Fairness setup: positive prediction = declined / flagged high-risk (`defaulted = 1`), threshold 0.5; selection rate is therefore the decline rate. Sensitive attributes: `age_bucket` (<30, 30-49, 50+) and `sex` (derived from UCI `personal_status_sex`).

## Fairness — age bucket

| group | count | selection rate | TPR | FPR |
|---|---|---|---|---|
| 30-49 | 89 | 0.371 | 0.850 | 0.232 |
| 50+ | 32 | 0.375 | 0.667 | 0.308 |
| <30 | 79 | 0.544 | 0.794 | 0.356 |

- Demographic parity difference: **0.174**
- Equalized odds difference: **0.183**

## Fairness — sex

| group | count | selection rate | TPR | FPR |
|---|---|---|---|---|
| female | 61 | 0.475 | 0.850 | 0.293 |
| male | 139 | 0.424 | 0.775 | 0.283 |

- Demographic parity difference: **0.051**
- Equalized odds difference: **0.075**

## Explainability (SHAP, global top features)

| feature | mean abs SHAP (log-odds) |
|---|---|
| `checking_account` | 0.640 |
| `credit_history` | 0.371 |
| `purpose` | 0.354 |
| `savings_account` | 0.353 |
| `duration_months` | 0.298 |
| `installment_rate` | 0.288 |
| `credit_amount` | 0.270 |
| `employment_since` | 0.235 |
| `other_installment_plans` | 0.206 |
| `property` | 0.203 |

## Local explanation example — applicant `A-0002` (predicted decline, probability 0.700)

1. Credit duration (months) = 48 (+0.81 toward decline)
2. Checking account status = A12 (+0.37 toward decline)
3. Credit amount (DM) = 5951 (+0.28 toward decline)

Reason codes list the largest positive SHAP contributions toward a decline; they are model explanations, not the exhaustive decision logic.

## Limitations and ethical considerations

- Small, dated teaching dataset (1000 rows, 1990s UCI codes); findings are illustrative, not generalizable to real lending.
- Synthetic behavioural history is generated; the model is not suitable for real decisions.
- Fairness metrics depend on the chosen sensitive attribute, label and threshold; demographic parity and equalized odds can conflict.
- Removing sensitive columns (fairness through unawareness) does not remove proxy signals.
- Human oversight, audit trail and monitoring are out of scope for this phase.

## Evidence mapping

- Fairness report supports evidence for Art. 10 (data governance, bias examination) and Art. 15 (accuracy/robustness) of Regulation (EU) 2024/1689.
- Model card supports evidence for Art. 10, Art. 13 (transparency) and Art. 15.
- Article numbers refer to the ingested EU AI Act text in `data/raw/`.
