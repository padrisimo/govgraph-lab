# GovGraph Lab

Educational project: build, by doing, **GraphRAG over Neo4j** and **AI governance** for a fictional credit-scoring system.

> Educational only. Not legal advice. No claim of regulatory compliance.

Scenario: a fictional bank runs a credit-scoring model (high-risk under the EU AI Act). Two halves meet in one graph:

1. A governed ML pipeline: feature store -> model -> scoring API with explanations, fairness reports, audit trail.
2. A governance copilot: a GraphRAG assistant that answers compliance/audit questions over the regulatory KG and the operational/lineage KG, with citations.

Full plan, architecture and acceptance criteria: [`SPEC.md`](SPEC.md). Working rules: [`AGENTS.md`](AGENTS.md).

## Status

| Phase | Scope | Status |
|-------|-------|--------|
| 0a | Repo skeleton: uv, ruff, pytest, Neo4j+APOC in Compose, Makefile, config, CI | **done** |
| 0b | `LLMClient`/`Embedder` interfaces, Bedrock + fake, Bedrock smoke test | **done** |
| 1 | Graph fundamentals: EU AI Act parsed into Neo4j, 18 Cypher queries | **done** |
| 2 | Ontology + LLM KG extraction (48 grounded obligations, roles, concepts) | **done** |
| 3 | Retrieval strategies (vector, hybrid, GraphRAG, Text2Cypher) + evals | **done** |
| 4 | Tabular ML + Feast feature store (point-in-time, MLflow, leakage demo) | **done** |
| 5 | Catalog & lineage in the graph | **done** |
| 6 | Fairness, SHAP, model card, Evidence nodes | **done** |
| 7 | Hash-chained audit trail & human oversight | **done** |
| 8 | LangGraph governance copilot agent: router, citations, guardrails, HITL, tracing | **done** |
| 9 | AWS deployment (optional) | pending |

AWS deployment is not wired up yet. Bedrock is used by `make extract` (cached), `make embed` (cached), `make eval` and `make smoke`; tests never call Bedrock. MLflow runs locally from `make train` (SQLite `mlflow.db` + `./mlruns` artifacts).

## Retrieval evaluation (Phase 3)

`make eval` compares four strategies on `evals/golden.yaml` (32 questions: 14 single-hop, 8 multi-hop, 6 aggregation, 4 global) and writes a timestamped report to `evals/results/`. Last saved run (`eval-20261221T132916Z`, k=5):

| strategy | recall@5 | MRR | faithful | relevant |
|---|---|---|---|---|
| vector | 0.554 | 0.706 | 0.969 | 0.656 |
| hybrid (vector + BM25, RRF) | **0.660** | 0.698 | 0.938 | 0.656 |
| graphrag (vector seed + REFERENCES/concept expansion) | 0.479 | 0.628 | 0.969 | 0.562 |
| text2cypher (read-only validated) | 0.322 | 0.469 | 0.938 | 0.094 |

- Hybrid wins overall and on single-hop (recall 1.000), multi-hop and global.
- Text2Cypher is the only strategy that works on aggregation/count questions (recall 0.854, MRR 1.000), and is poor on open questions.
- Local GraphRAG expansion did not beat vector at k=5 here; global community summaries are not built yet.
- The LLM judge was calibrated on 10 hand-labelled answers (`evals/judge_calibration.yaml`): agreement 1.00 faithful, 0.80 relevant.

Full reasoning and the Cypher/CLI cheat-sheet are in [`docs/LEARNING_LOG.md`](docs/LEARNING_LOG.md).

## Feature store + tabular ML (Phase 4)

`make data` downloads UCI German Credit (checksum pinned) and generates synthetic `applicant_id`,
`event_timestamp` and a monthly behavioural history. `make train` applies the Feast repo
(`src/govgraph/features/feast_repo/`), trains a logistic regression on point-in-time features, logs and
registers it in MLflow, materializes the SQLite online store, runs a train/serve skew check and the
leakage demo. Last saved run (`phase4-20261221T142656Z`, 800/200 split, seed 42):

| join | accuracy | roc_auc | precision | recall |
|---|---|---|---|---|
| point_in_time (Feast `get_historical_features`) | 0.745 | 0.806 | 0.554 | 0.767 |
| naive_join (aggregates all history, including future) | 1.000 | 1.000 | 1.000 | 1.000 |

Train/serve skew check: 1000 entities, 24 features, 0 offline-vs-online mismatches as of
`2025-12-31T16:09:26Z`. Unit tests recompute point-in-time joins in pandas and prove no feature after
`event_timestamp` is used. Synthetic data details/seed are in [`data/SOURCES.md`](data/SOURCES.md).

## Catalog & lineage (Phase 5)

`make catalog` exports the Feast registry (entities, feature views, features, TTL, sources), curated
dataset/column metadata (owner team, description, classification `PERSONAL`/`SPECIAL_CATEGORY`,
freshness = latest event timestamp) and MLflow registered model versions into the operational Neo4j
graph. Lineage path: `ModelVersion -[:USES_FEATURE]-> Feature -[:DERIVED_FROM]-> Column -[:IN]->
Dataset -[:OWNED_BY]-> Team`, all loaded idempotently with `MERGE`.

Acceptance query (`src/govgraph/graph/cypher/phase5_lineage.cypher`): "which model versions consume
personal-data features and who owns the sources?" returns `govgraph_credit_scoring:v1` with 24
personal-data features sourced from *Credit applications* (Credit Data Team) and *Synthetic behavioural
history* (Behavioural Data Team); `personal_status_sex` and `foreign_worker` are flagged
`SPECIAL_CATEGORY`. The Phase 8 copilot will route line/structured questions to these read-only queries.

## Fairness, explainability, model card (Phase 6)

`make report` evaluates every registered model version on the held-out test split, writes a fairness
report (`evals/results/phase6-<ts>.{json,md}`) and a model card + SHAP file per version
(`evals/results/model_cards/`), then pushes `Evidence` nodes into Neo4j linked to obligations of
Arts. 10, 13 and 15. Registered versions: `v1` baseline (24 features) and `v2` fairness-through-
unawareness (21 features, no protected attributes). Last saved run (`phase6-20261221T152113Z`):

| variant | accuracy | roc_auc | DP diff age | EO diff age | DP diff sex | EO diff sex |
|---|---|---|---|---|---|---|
| baseline v1 | 0.745 | 0.806 | 0.206 | 0.167 | 0.087 | 0.125 |
| unawareness v2 | 0.740 | 0.800 | 0.174 | 0.183 | 0.051 | 0.075 |
| ThresholdOptimizer (EO on sex) | 0.735 | n/a | 0.186 | 0.183 | 0.003 | 0.075 |

Positive prediction = declined (`defaulted = 1`); selection rate is the decline rate. Dropping the
three protected columns changed accuracy by -0.005 and barely moved fairness — other features act as
proxies. SHAP global top features for v1: `checking_account` (0.643), `purpose` (0.359),
`savings_account` (0.352). Local reason codes for a declined applicant are in the report and model
cards. Graph evidence: 6 `Evidence` nodes, 56 `SATISFIES` edges, covering all 14 extracted
obligations of Arts. 10, 13, 15; the gap query now returns the remaining 34 obligations as
"without evidence". Full explanation in [`docs/LEARNING_LOG.md`](docs/LEARNING_LOG.md).

## Audit trail & human oversight (Phase 7)

`make api` serves the scoring API (`POST /score`, `GET /review/queue`, `POST /review/{id}`,
`GET /audit/{id}`). Every score records a feature snapshot with source event timestamps, model
version, score, threshold, top SHAP reason codes and routing to human review in an append-only,
hash-chained SQLite log (`data/audit/`); each entry includes the previous entry's SHA-256 hash and
SQLite triggers block UPDATE/DELETE. Borderline scores within ±0.05 of the threshold become
`pending_review`; a reviewer approves or overrides and the action is appended as a review entry and
a `(:Decision)-[:REVIEWED_BY]->(:Person)` edge (`(:Decision)-[:MADE_BY]->(:ModelVersion)` is written
when scoring). `verify_chain` recomputes the chain and `make audit-demo` saves a run to
`evals/results/`.

The SQLite chain is the source of truth; Neo4j is a derived projection. `/score` and `/review/{id}`
report `graph_synced` (`false` if the Neo4j write failed while the audit entry was safely recorded);
`make sync-graph` replays the verified chain into Neo4j idempotently to repair the derived view.
Serving also checks the Feast feature-service provenance tag
(`govgraph.data_provenance=public-or-synthetic`) and refuses to log snapshots from undeclared or real
data. The logged snapshot contains raw credit attributes, so `/audit/{id}` is an unauthenticated demo
endpoint: never use this project with real personal data.

Last demo run (`phase7-20261222T130653Z`, model `govgraph_credit_scoring:v2`, threshold 0.5):

| applicant | score | model outcome | outcome | routed to review | seq |
|---|---|---|---|---|---|
| A-0022 | 0.503 | declined | pending_review -> approved (reviewer alice, override) | yes | 1 -> 4 |
| A-0012 | 0.935 | declined | declined | no | 2 |
| A-0009 | 0.025 | approved | approved | no | 3 |

`GET /audit/{id}` returns the 21-feature snapshot with source timestamps, model version, top
reason codes, chain hashes and review history; `verify_chain` accepts the original 4-entry log and
reports `ok=False`, `first_bad_seq=1` (`entry_hash does not match entry content`) on a copy with one
byte flipped in entry 1. This supports evidence for logging/human-oversight/explanation obligations
(Arts. 12, 14, 86 of Regulation (EU) 2024/1689 as ingested); it is educational, not a compliance
determination. Full explanation in [`docs/LEARNING_LOG.md`](docs/LEARNING_LOG.md).

## Governance copilot agent (Phase 8)

`make api` also serves the LangGraph copilot: `POST /ask` (`{"question": "...", "thread_id": "..."}`)
and `POST /ask/{thread_id}/resume` (`{"approval": {...}}`). The graph routes each question with an
LLM router to one of four read-only tools, then answers with mandatory citations:

| route | tool | what it does |
|---|---|---|
| `regulatory` | `RegulatoryTool` | Phase 3 GraphRAG over the EU AI Act graph |
| `structured` | `StructuredTool` | validated read-only Text2Cypher for counts, references and lineage |
| `decision` | `DecisionTool` | explain + audit a credit decision from the hash-chained log |
| `gap` | `GapTool` | curated Cypher: obligations with no `Evidence` node |
| `write_request` | human-approval node | `interrupt()` gate; no write tools exist in the lab |

Flow: `input_guardrail -> router -> tool -> answer -> grounding -> output_guardrail`. Retrieved
sources are untrusted data: regex-detected prompt-injection sentences are masked before reaching
the LLM (`injection_flagged=true`), every answer sentence must cite an exact retrieved label
(`[Art. 14]`, `[decision <id>]`, `[row 1]`), and the grounding check retries once then replaces
ungrounded output with an explicit abstention. Each node emits a trace step with latency, model
id and token usage (real Converse usage tokens, cached hits marked).

Guardrails: deterministic local PII (input block, output redaction) and denied-topic checks always
run; an optional `BedrockGuardrail` adapter calls `bedrock-runtime.apply_guardrail` when
`BEDROCK_GUARDRAIL_ID` is set, falling back to local with a warning if unavailable. In this AWS
account, creating/listing managed guardrails is currently blocked by an SCP
(`bedrock:ListGuardrails` AccessDenied), so the saved run uses the local guardrail. Non-read state
changes interrupt for human approval and resume with the decision recorded; no state is ever
mutated by the agent. Checkpointer is `InMemorySaver` (thread state is lost on restart; durable
checkpointer is a Phase 9+ upgrade).

Saved eval run `phase8-20261222T182458Z` on the full 32-question golden set (Nova Lite / Titan V2,
k=5; routing: 27 regulatory, 5 structured):

| system | recall@5 | MRR | faithful | relevant | grounded |
|---|---|---|---|---|---|
| **agent (LangGraph)** | 0.592 | 0.756 | 0.969 | 0.531 | 0.969 |
| hybrid (Phase 3) | 0.660 | 0.698 | 0.938 | 0.656 | n/a |
| vector (Phase 3) | 0.554 | 0.706 | 0.969 | 0.656 | n/a |
| graphrag (Phase 3) | 0.479 | 0.628 | 0.969 | 0.562 | n/a |
| text2cypher (Phase 3) | 0.322 | 0.469 | 0.938 | 0.094 | n/a |

Agent cases (lineage, decision/audit, gap) all pass, as do injected-instruction masking,
guardrail blocks/redaction and the HITL interrupt/resume case in the same report. Honest caveat:
Nova Lite often abstains on terse computed aggregation rows, so aggregation relevance is 0.000 in
this run despite retrieval recall 0.688; the saved JSON keeps every row and trace. Full explanation
in [`docs/LEARNING_LOG.md`](docs/LEARNING_LOG.md); run `make agent-eval` to reproduce.

## Quick start

Requires Python 3.12, [`uv`](https://docs.astral.sh/uv/), Docker + Docker Compose.

```sh
cp .env.example .env      # then set NEO4J_PASSWORD (>= 8 chars)
uv sync
make up                   # start Neo4j (+ APOC), wait until healthy
make ingest               # parse data/raw EU AI Act -> Neo4j (idempotent)
make extract              # Bedrock obligation extraction (cached) -> data/processed + Neo4j
make embed                # Titan V2 embeddings of articles/obligations (cached) + vector indexes
make eval                 # retrieval/answer eval A-D on evals/golden.yaml -> evals/results/
make data                 # UCI German Credit + synthetic parquet tables
make train                # Feast PIT training, MLflow registry, skew check, leakage demo
make catalog              # export Feast + metadata + MLflow lineage into Neo4j
make report               # fairness + SHAP + model cards per version + Evidence nodes
make api                  # FastAPI scoring API on 127.0.0.1:8000
make audit-demo           # score + review + audit + tamper check -> evals/results/phase7-*
make agent-eval           # LangGraph agent on full golden set + cases -> evals/results/phase8-*
make sync-graph           # replay verified audit chain into Neo4j (repair derived view)
make test                 # unit tests, no Docker or LLM needed
make test-int             # integration tests against local Neo4j
make lint                 # ruff check + format check
make smoke                # optional: real Bedrock call (needs AWS credentials + model access)
make down
```

Neo4j Browser: <http://localhost:7474> (user `neo4j`, password from `.env`).

## Layout

```
src/govgraph/    llm/ graph/ ingest/ retrieval/ features/ ml/ audit/ agent/ api/
ontology/        OWL/Turtle ontology + mapping to Neo4j schema (later)
data/            raw/ (with SOURCES.md) and processed/
evals/           golden sets, runners, results/
docs/            LEARNING_LOG.md, INTERVIEW_NOTES.md, ADRs/
infra/           IaC (Phase 9)
tests/           unit tests; tests/integration/ needs `make up`
```
