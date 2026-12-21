"""Download UCI German Credit data and build the synthetic Phase 4 tables.

Run: uv run python -m govgraph.features.credit_data   (or `make data`)

The source dataset has no ids or timestamps. We add applicant_id + event_timestamp
deterministically and generate a monthly behavioural history whose post-application
months depend on the outcome, so the leakage demo has something real to leak.
"""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CREDIT_RAW_DIR = RAW_DIR / "german_credit"
ZIP_PATH = RAW_DIR / "german_credit.zip"

URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
ZIP_SHA256 = "e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b"

SEED = 42
N_APPLICANTS = 1000
APPLICATION_START = "2025-01-01"
APPLICATION_DAYS = 365
HISTORY_START = "2024-01-01"
HISTORY_MONTHS = 30

# (column, dtype) in the order of UCI german.data; last field is the target (1=good, 2=bad).
RAW_COLUMNS: list[tuple[str, str]] = [
    ("checking_account", "str"),
    ("duration_months", "int"),
    ("credit_history", "str"),
    ("purpose", "str"),
    ("credit_amount", "int"),
    ("savings_account", "str"),
    ("employment_since", "str"),
    ("installment_rate", "int"),
    ("personal_status_sex", "str"),
    ("other_debtors", "str"),
    ("residence_since", "int"),
    ("property", "str"),
    ("age", "int"),
    ("other_installment_plans", "str"),
    ("housing", "str"),
    ("existing_credits", "int"),
    ("job", "str"),
    ("num_dependents", "int"),
    ("telephone", "str"),
    ("foreign_worker", "str"),
]
APPLICATION_FEATURES = [name for name, _ in RAW_COLUMNS]
CATEGORICAL_FEATURES = [name for name, dtype in RAW_COLUMNS if dtype == "str"]
NUMERIC_FEATURES = [name for name, dtype in RAW_COLUMNS if dtype == "int"]
BEHAVIOUR_FEATURES = ["balance", "num_transactions", "days_past_due", "credit_utilization"]


def download(force: bool = False) -> Path:
    """Fetch the pinned zip and extract german.data + german.doc."""
    CREDIT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    data_file = CREDIT_RAW_DIR / "german.data"
    doc_file = CREDIT_RAW_DIR / "german.doc"
    if data_file.exists() and doc_file.exists() and not force:
        return data_file

    if force or not ZIP_PATH.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (govgraph-lab)"})
        with urllib.request.urlopen(req, timeout=60) as res:  # noqa: S310 — fixed https URL
            ZIP_PATH.write_bytes(res.read())
    digest = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    if digest != ZIP_SHA256:
        raise RuntimeError(
            f"Unexpected checksum for {ZIP_PATH}: {digest}. "
            "Review the upstream file and update ZIP_SHA256 + data/SOURCES.md."
        )
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for member in ("german.data", "german.doc"):
            (CREDIT_RAW_DIR / member).write_bytes(zf.read(member))
    return data_file


def parse_german_data(path: Path) -> pd.DataFrame:
    """Parse the space-separated UCI file into typed columns."""
    rows: list[dict[str, object]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != len(RAW_COLUMNS) + 1:
            raise ValueError(f"{path}:{line_no}: expected 21 fields, got {len(parts)}")
        row: dict[str, object] = {}
        for value, (name, dtype) in zip(parts[:-1], RAW_COLUMNS, strict=True):
            row[name] = int(value) if dtype == "int" else value
        row["credit_risk"] = int(parts[-1])
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) != N_APPLICANTS:
        raise ValueError(f"Expected {N_APPLICANTS} rows, got {len(df)}")
    return df


def build_applications(raw: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Add synthetic applicant ids, application timestamps and the binary label."""
    rng = np.random.default_rng(seed)
    apps = raw.copy()
    apps.insert(0, "applicant_id", [f"A-{i:04d}" for i in range(1, len(apps) + 1)])
    start = pd.Timestamp(APPLICATION_START, tz="UTC")
    offsets = rng.integers(0, APPLICATION_DAYS * 86400, size=len(apps))
    apps.insert(1, "event_timestamp", start + pd.to_timedelta(offsets, unit="s"))
    apps["defaulted"] = (apps.pop("credit_risk") == 2).astype(int)
    return apps


def generate_behaviour_history(
    apps: pd.DataFrame, seed: int = SEED, months: int = HISTORY_MONTHS
) -> pd.DataFrame:
    """Monthly synthetic balances/transactions around each application date.

    Pre-application months are outcome-independent noise (the label only exists
    in the future). Months strictly after the application carry a strong
    outcome-dependent deterioration for defaulters. That future signal is what
    a naive (non point-in-time) join leaks.
    """
    rng = np.random.default_rng(seed + 1)
    month_starts = pd.date_range(HISTORY_START, periods=months, freq="MS", tz="UTC")
    rows: list[dict[str, object]] = []
    for app in apps.sort_values("applicant_id").itertuples(index=False):
        risk = int(app.defaulted)
        months_after = 0
        for ts in month_starts:
            post = ts > app.event_timestamp
            if post:
                months_after += 1
            if not post:
                balance = rng.normal(3200, 800)
                dpd = int(rng.integers(0, 2))
                utilization = rng.normal(0.40, 0.10)
                n_tx = rng.normal(20, 5)
            elif risk:
                balance = rng.normal(2200 - 120 * months_after, 400)
                dpd = min(90, 10 * months_after + int(rng.integers(0, 5)))
                utilization = rng.normal(0.65 + 0.03 * months_after, 0.08)
                n_tx = rng.normal(12 - 0.3 * months_after, 3)
            else:
                balance = rng.normal(3200, 800)
                dpd = int(rng.integers(0, 2))
                utilization = rng.normal(0.40, 0.10)
                n_tx = rng.normal(20, 5)
            rows.append(
                {
                    "applicant_id": app.applicant_id,
                    "event_timestamp": ts,
                    "balance": round(max(0.0, float(balance)), 2),
                    "num_transactions": max(0, int(round(n_tx))),
                    "days_past_due": dpd,
                    "credit_utilization": round(min(1.5, max(0.0, float(utilization))), 2),
                }
            )
    return pd.DataFrame(rows)


def prepare(processed_dir: Path = PROCESSED_DIR, seed: int = SEED) -> dict[str, int]:
    """Download raw data if needed and write Feast offline parquet tables."""
    raw = parse_german_data(download())
    apps = build_applications(raw, seed=seed)
    history = generate_behaviour_history(apps, seed=seed)
    processed_dir.mkdir(parents=True, exist_ok=True)
    apps.to_parquet(processed_dir / "applications.parquet", index=False)
    history.to_parquet(processed_dir / "behaviour_history.parquet", index=False)
    return {"applications": len(apps), "behaviour_history": len(history)}


def main() -> None:
    counts = prepare()
    print(
        f"wrote {counts['applications']} applications and "
        f"{counts['behaviour_history']} behaviour rows"
    )


if __name__ == "__main__":
    main()
