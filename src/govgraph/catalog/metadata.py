"""Curated catalog metadata: owners, descriptions and data classifications.

Feast's registry gives us the technical metadata (entities, views, features, TTL).
The business metadata that Feast does not carry (ownership, descriptions, sensitivity)
lives here, one place, so the export is deterministic and reviewable.

Educational disclaimer: classification is a teaching label, not a legal determination.
"""

from __future__ import annotations

from pydantic import BaseModel

from govgraph.features.credit_data import APPLICATION_FEATURES, BEHAVIOUR_FEATURES

VALID_CLASSIFICATIONS = ("PERSONAL", "SPECIAL_CATEGORY")


class TeamSpec(BaseModel):
    id: str
    name: str
    description: str


class DataClassSpec(BaseModel):
    name: str
    description: str


class DatasetSpec(BaseModel):
    id: str
    name: str
    path: str
    owner: str
    source: str
    description: str


class ColumnSpec(BaseModel):
    dataset: str
    name: str
    description: str
    classification: str


TEAMS: list[TeamSpec] = [
    TeamSpec(
        id="credit_data_team",
        name="Credit Data Team",
        description="Owns the credit application dataset derived from UCI German Credit.",
    ),
    TeamSpec(
        id="behavioural_data_team",
        name="Behavioural Data Team",
        description="Owns the synthetic monthly behavioural-history dataset.",
    ),
    TeamSpec(
        id="model_risk_team",
        name="Model Risk Team",
        description="Owns the credit-scoring model versions and their documentation.",
    ),
]

DATA_CLASSES: list[DataClassSpec] = [
    DataClassSpec(
        name="PERSONAL",
        description=(
            "Data linked to an identifiable applicant (illustrative GDPR Art. 4(1) mapping; "
            "teaching label, not legal advice)."
        ),
    ),
    DataClassSpec(
        name="SPECIAL_CATEGORY",
        description=(
            "Sensitive attribute or proxy for a protected characteristic, used for fairness "
            "testing (illustrative GDPR Art. 9 mapping; teaching label, not legal advice)."
        ),
    ),
]

DATASETS: dict[str, DatasetSpec] = {
    "applications": DatasetSpec(
        id="applications",
        name="Credit applications",
        path="data/processed/applications.parquet",
        owner="credit_data_team",
        source="UCI Statlog (German Credit Data)",
        description=(
            "One row per credit application: 20 UCI attributes plus synthetic applicant_id "
            "and event_timestamp (and the training label defaulted)."
        ),
    ),
    "behaviour_history": DatasetSpec(
        id="behaviour_history",
        name="Synthetic behavioural history",
        path="data/processed/behaviour_history.parquet",
        owner="behavioural_data_team",
        source="Synthetic generator (seed 42, govgraph.features.credit_data)",
        description=(
            "Monthly balances, transactions, days past due and credit utilization per "
            "applicant; pre-application months are outcome-independent, later months depend "
            "on the default outcome for the leakage demo."
        ),
    ),
}

# Feature-source columns: every Feast feature must have exactly one entry here.
_APPLICATION_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "checking_account": (
        "Status of existing checking account (categorical code).",
        "PERSONAL",
    ),
    "duration_months": ("Credit duration in months.", "PERSONAL"),
    "credit_history": ("Credit history (categorical code).", "PERSONAL"),
    "purpose": ("Purpose of the credit (categorical code).", "PERSONAL"),
    "credit_amount": ("Credit amount in Deutsche Mark.", "PERSONAL"),
    "savings_account": (
        "Savings account or bonds balance band (categorical code).",
        "PERSONAL",
    ),
    "employment_since": ("Present employment since (categorical band).", "PERSONAL"),
    "installment_rate": (
        "Installment rate as percentage of disposable income.",
        "PERSONAL",
    ),
    "personal_status_sex": (
        "Personal status and sex (categorical code); sensitive fairness attribute.",
        "SPECIAL_CATEGORY",
    ),
    "other_debtors": ("Other debtors or guarantors (categorical code).", "PERSONAL"),
    "residence_since": ("Years at present residence.", "PERSONAL"),
    "property": ("Owned property category (categorical code).", "PERSONAL"),
    "age": ("Age in years.", "PERSONAL"),
    "other_installment_plans": (
        "Other installment plans (bank, stores or none).",
        "PERSONAL",
    ),
    "housing": ("Housing status (rent, own or for free).", "PERSONAL"),
    "existing_credits": ("Number of existing credits at this bank.", "PERSONAL"),
    "job": ("Job category (unskilled, skilled, management, ...).", "PERSONAL"),
    "num_dependents": (
        "Number of people liable to provide maintenance for.",
        "PERSONAL",
    ),
    "telephone": ("Whether a telephone is registered (categorical code).", "PERSONAL"),
    "foreign_worker": (
        "Foreign worker indicator (categorical code); sensitive nationality/ethnic-origin "
        "proxy used for fairness testing.",
        "SPECIAL_CATEGORY",
    ),
}

_BEHAVIOUR_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "balance": ("Synthetic monthly account balance (EUR).", "PERSONAL"),
    "num_transactions": ("Synthetic monthly transaction count.", "PERSONAL"),
    "days_past_due": ("Synthetic days past due at month end.", "PERSONAL"),
    "credit_utilization": ("Synthetic credit utilization ratio at month end.", "PERSONAL"),
}

COLUMNS: dict[tuple[str, str], ColumnSpec] = {
    **{
        ("applications", name): ColumnSpec(
            dataset="applications", name=name, description=description, classification=kind
        )
        for name, (description, kind) in _APPLICATION_DESCRIPTIONS.items()
    },
    **{
        ("behaviour_history", name): ColumnSpec(
            dataset="behaviour_history",
            name=name,
            description=description,
            classification=kind,
        )
        for name, (description, kind) in _BEHAVIOUR_DESCRIPTIONS.items()
    },
}


def column_spec(dataset: str, column: str) -> ColumnSpec:
    key = (dataset, column)
    if key not in COLUMNS:
        raise KeyError(
            f"No catalog metadata for column {dataset}.{column}; add it to catalog/metadata.py"
        )
    return COLUMNS[key]


def validate_metadata() -> list[str]:
    """Return consistency errors; empty list means the catalog metadata is complete."""
    errors: list[str] = []
    team_ids = {team.id for team in TEAMS}
    class_names = {item.name for item in DATA_CLASSES}
    for dataset in DATASETS.values():
        if dataset.owner not in team_ids:
            errors.append(f"dataset {dataset.id}: unknown owner {dataset.owner}")
    # Every feature declared in credit_data must be documented, and no extras.
    required = {("applications", n) for n in APPLICATION_FEATURES} | {
        ("behaviour_history", n) for n in BEHAVIOUR_FEATURES
    }
    for key in sorted(required - COLUMNS.keys()):
        errors.append(f"missing metadata for {key[0]}.{key[1]}")
    for key in sorted(COLUMNS.keys() - required):
        errors.append(f"extra metadata for {key[0]}.{key[1]} (not a feature column)")
    for spec in COLUMNS.values():
        if spec.dataset not in DATASETS:
            errors.append(f"column {spec.dataset}.{spec.name}: unknown dataset")
        if spec.classification not in class_names:
            errors.append(f"column {spec.dataset}.{spec.name}: unknown class {spec.classification}")
        if not spec.description.strip():
            errors.append(f"column {spec.dataset}.{spec.name}: empty description")
    return errors
