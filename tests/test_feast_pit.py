import numpy as np
import pandas as pd
import pytest
from feast import FeatureStore

from govgraph.features.credit_data import (
    BEHAVIOUR_FEATURES,
    CREDIT_RAW_DIR,
    build_applications,
    generate_behaviour_history,
    parse_german_data,
)
from govgraph.features.feast_definitions import build_definitions
from govgraph.ml.train import check_train_serve_skew, load_pit_dataset, naive_join

RAW_DATA = CREDIT_RAW_DIR / "german.data"
N_TEST_APPS = 40


@pytest.fixture(scope="module")
def store_and_data(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("feast_test")
    data_dir = tmp / "processed"
    data_dir.mkdir()
    apps = build_applications(parse_german_data(RAW_DATA).head(N_TEST_APPS), seed=42)
    history = generate_behaviour_history(apps, seed=42)
    apps.to_parquet(data_dir / "applications.parquet", index=False)
    history.to_parquet(data_dir / "behaviour_history.parquet", index=False)

    repo = tmp / "feast_repo"
    repo.mkdir()
    (repo / "feature_store.yaml").write_text(
        f"""project: govgraph_test
registry: {tmp / "registry.db"}
provider: local
online_store:
  type: sqlite
  path: {tmp / "online_store.db"}
entity_key_serialization_version: 3
auth:
  type: no_auth
"""
    )
    store = FeatureStore(repo_path=str(repo))
    store.apply(build_definitions(data_dir))
    return store, apps, history


def test_historical_features_use_latest_row_not_after_event_timestamp(store_and_data) -> None:
    store, apps, history = store_and_data
    entity_df = apps[["applicant_id", "event_timestamp", "defaulted"]].copy()
    features = load_pit_dataset(store, entity_df)

    expected = features.set_index("applicant_id")
    for app in apps.itertuples(index=False):
        eligible = history[
            (history["applicant_id"] == app.applicant_id)
            & (history["event_timestamp"] <= app.event_timestamp)
        ].sort_values("event_timestamp")
        assert not eligible.empty
        latest = eligible.iloc[-1]
        later = history[
            (history["applicant_id"] == app.applicant_id)
            & (history["event_timestamp"] > app.event_timestamp)
        ]
        assert not later.empty
        row = expected.loc[app.applicant_id]
        for name in BEHAVIOUR_FEATURES:
            assert np.isclose(row[f"behaviour_features__{name}"], latest[name]), (
                app.applicant_id,
                name,
            )
        # The applicant has future rows with different values, so using them would fail above.
        if int(app.defaulted) == 1:
            assert not np.isclose(
                row["behaviour_features__days_past_due"], later["days_past_due"].max()
            )


def test_historical_features_respect_mid_period_timestamp(store_and_data) -> None:
    store, apps, history = store_and_data
    sample = apps.head(5)
    as_of = sample["event_timestamp"] + pd.DateOffset(days=45)
    entity_df = pd.DataFrame({"applicant_id": sample["applicant_id"], "event_timestamp": as_of})
    features = load_pit_dataset(store, entity_df).set_index("applicant_id")
    for applicant_id, timestamp in zip(sample["applicant_id"], as_of, strict=True):
        eligible = history[
            (history["applicant_id"] == applicant_id) & (history["event_timestamp"] <= timestamp)
        ].sort_values("event_timestamp")
        latest = eligible.iloc[-1]
        row = features.loc[applicant_id]
        for name in BEHAVIOUR_FEATURES:
            assert np.isclose(row[f"behaviour_features__{name}"], latest[name])


def test_train_serve_skew_check_matches_offline_and_online(store_and_data) -> None:
    store, apps, history = store_and_data
    result = check_train_serve_skew(store, apps, history)
    assert result["entities"] == len(apps)
    assert result["features_checked"] == 24
    assert result["mismatches"] == []


def test_naive_join_uses_future_rows(store_and_data) -> None:
    store, apps, history = store_and_data
    naive = naive_join(apps, history).set_index("applicant_id")
    defaulter = apps[apps["defaulted"] == 1].iloc[0]
    all_rows = history[history["applicant_id"] == defaulter.applicant_id]
    pre_rows = all_rows[all_rows["event_timestamp"] <= defaulter.event_timestamp]
    assert naive.loc[defaulter.applicant_id, "days_past_due"] == all_rows["days_past_due"].max()
    assert naive.loc[defaulter.applicant_id, "days_past_due"] > pre_rows["days_past_due"].max()
