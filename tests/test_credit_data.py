import pandas as pd

from govgraph.features.credit_data import (
    CREDIT_RAW_DIR,
    build_applications,
    generate_behaviour_history,
    parse_german_data,
)

RAW_DATA = CREDIT_RAW_DIR / "german.data"


def test_parse_german_credit_has_expected_shape_and_labels() -> None:
    raw = parse_german_data(RAW_DATA)
    assert len(raw) == 1000
    assert raw["credit_risk"].value_counts().to_dict() == {1: 700, 2: 300}
    assert {"checking_account", "duration_months", "personal_status_sex", "age"} <= set(raw.columns)


def test_applications_are_deterministic_with_synthetic_ids_and_timestamps() -> None:
    raw = parse_german_data(RAW_DATA).head(50)
    first = build_applications(raw, seed=42)
    second = build_applications(raw, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert list(first["applicant_id"]) == [f"A-{i:04d}" for i in range(1, 51)]
    assert int(first["defaulted"].sum()) == int((raw["credit_risk"] == 2).sum())
    assert first["event_timestamp"].dt.tz is not None
    assert first["event_timestamp"].between("2025-01-01", "2026-01-01").all()


def test_behaviour_history_is_deterministic_and_has_pre_and_post_rows() -> None:
    apps = build_applications(parse_german_data(RAW_DATA).head(20), seed=42)
    first = generate_behaviour_history(apps, seed=42)
    second = generate_behaviour_history(apps, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 20 * 30
    for app in apps.itertuples(index=False):
        rows = first[first["applicant_id"] == app.applicant_id]
        assert (rows["event_timestamp"] <= app.event_timestamp).any()
        assert (rows["event_timestamp"] > app.event_timestamp).any()


def test_post_application_deterioration_depends_on_outcome() -> None:
    apps = build_applications(parse_german_data(RAW_DATA).head(50), seed=42)
    history = generate_behaviour_history(apps, seed=42)
    merged = history.merge(
        apps[["applicant_id", "event_timestamp", "defaulted"]],
        on="applicant_id",
        suffixes=("", "_app"),
    )
    post = merged[merged["event_timestamp"] > merged["event_timestamp_app"]]
    max_dpd = post.groupby("defaulted")["days_past_due"].max().to_dict()
    assert max_dpd[1] >= 10
    assert max_dpd[0] < 10
