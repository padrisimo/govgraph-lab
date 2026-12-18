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
| 0b | `LLMClient`/`Embedder` interfaces, Bedrock + fake, Bedrock smoke test | pending |
| 1 | Graph fundamentals, EU AI Act parsed into Neo4j, Cypher | pending |
| 2 | Ontology + LLM KG extraction | pending |
| 3 | Retrieval strategies (vector, hybrid, GraphRAG, Text2Cypher) + evals | pending |
| 4 | Tabular ML + Feast feature store | pending |
| 5 | Catalog & lineage in the graph | pending |
| 6 | Fairness, SHAP, model card | pending |
| 7 | Hash-chained audit trail & human oversight | pending |
| 8 | LangGraph agent | pending |
| 9 | AWS deployment (optional) | pending |

MLflow, Bedrock and AWS are not wired up yet.

## Quick start

Requires Python 3.12, [`uv`](https://docs.astral.sh/uv/), Docker + Docker Compose.

```sh
cp .env.example .env      # then set NEO4J_PASSWORD (>= 8 chars)
uv sync
make up                   # start Neo4j (+ APOC), wait until healthy
make test                 # unit tests, no Docker or LLM needed
make test-int             # integration test against local Neo4j
make lint                 # ruff check + format check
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
