# Data sources and checksums

Only public or synthetic data. No real personal data.

## Downloaded source texts

| Local file | Document | Source URL | Retrieved | SHA-256 |
|---|---|---|---|---|
| `data/raw/eu_ai_act_2024_1689_en.html` | Regulation (EU) 2024/1689 (Artificial Intelligence Act), English, HTML | https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng | 2026-12-20 | `7f1492f07f27bcd4bb0e75b03c4244cc6441eb306afd27d8b623d1a7509af382` |

Notes:

- Downloaded with `uv run python -m govgraph.ingest.download` (1,534,752 bytes).
- EUR-Lex is behind an AWS WAF: it sometimes answers HTTP 202 with an empty/short JS-challenge
  body. The script validates the HTML (must contain `id="art_1"` and `class="oj-ti-art"`) and
  retries; if it still fails, retry later or fetch in a browser and keep the same file.
- The SHA-256 is pinned in `src/govgraph/ingest/download.py`. If upstream content changes, the
  script warns; review the new document and update this table before reloading the graph.
- Do not hand-edit files under `data/raw/`.

## Synthetic data

### UCI German Credit (teaching dataset)

| Local file | Document | Source URL | Retrieved | SHA-256 |
|---|---|---|---|---|
| `data/raw/german_credit.zip` | Statlog (German Credit Data) zip | https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip | 2026-12-21 | `e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b` |
| `data/raw/german_credit/german.data` | 1000 rows, 20 attributes + target (1=good, 2=bad) | extracted from zip | 2026-12-21 | `b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871` |
| `data/raw/german_credit/german.doc` | attribute/code documentation | extracted from zip | 2026-12-21 | `69b92cb551111bc37098698288849c96f0fd87ce81a2e54451ff39aa1e53fe49` |

Downloaded/extracted by `uv run python -m govgraph.features.credit_data` (`make data`), which pins the
zip checksum and fails if upstream changes. The dataset is dated and small; conclusions are illustrative.

### Synthetic enrichment (seed = 42, deterministic)

- **`data/processed/applications.parquet`**: `applicant_id` = `A-0001`..`A-1000`; `event_timestamp` =
  application time uniformly sampled in 2025-01-01..2025-12-31 UTC; `defaulted` = 1 when the UCI target
  is 2 (bad credit, 300 rows) else 0 (700 rows). All 20 original attributes keep their UCI codes.
- **`data/processed/behaviour_history.parquet`**: 30 monthly rows per applicant (2024-01-01..2026-06-01,
  first of month UTC) with `balance`, `num_transactions`, `days_past_due`, `credit_utilization`.
  Months **before or at** the application timestamp are outcome-independent noise. Months **strictly
  after** the application simulate outcome-dependent deterioration for defaulters (falling balance,
  rising days past due and utilization). This is deliberately synthetic so the naive-vs-point-in-time
  leakage demo has future signal to leak; it is not a realistic behavioural model.
- Generator: `src/govgraph/features/credit_data.py`, `numpy.random.default_rng(seed)` /
  `default_rng(seed + 1)`. Re-running `make data` reproduces the same files.
