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

(Added from Phase 4 onwards: German Credit ids/timestamps and behavioural history generator; document seed here.)
