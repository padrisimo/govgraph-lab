.PHONY: up down test test-int lint smoke ingest extract embed eval data train catalog report api audit-demo agent-eval sync-graph

up:  ## start local services (Neo4j) and wait until healthy
	docker compose up -d --wait

down:
	docker compose down

test:  ## unit tests only; no Docker or LLM needed
	uv run pytest tests --ignore=tests/integration

test-int:  ## integration tests; needs `make up`
	uv run pytest tests/integration

lint:
	uv run ruff check . && uv run ruff format --check .

ingest:  ## parse data/raw EU AI Act and load it into Neo4j (idempotent)
	uv run python -m govgraph.ingest.load_ai_act

extract:  ## extract obligations with Bedrock (cached) and load them into Neo4j
	uv run python -m govgraph.ingest.run_extraction

smoke:  ## run Bedrock smoke test (needs AWS credentials + model access)
	uv run python scripts/smoke_bedrock.py

embed:  ## embed articles+obligations with Titan V2 (cached) and create vector indexes
	uv run python -m govgraph.retrieval.embeddings

eval: embed  ## run retrieval/answer evals for strategies A-D -> evals/results/
	uv run python evals/run_eval.py

data:  ## download UCI German Credit + generate synthetic applications/behaviour parquet
	uv run python -m govgraph.features.credit_data

train: data  ## apply Feast, train + register in MLflow, check skew, run leakage demo
	uv run python -m govgraph.ml.train

catalog:  ## export Feast registry, dataset metadata and model lineage into Neo4j
	uv run python -m govgraph.catalog.export

report:  ## fairness, SHAP, model cards per version + Evidence nodes in Neo4j
	uv run python -m govgraph.ml.report

api:  ## run the scoring API (/score, /review/{id}, /audit/{id}); needs make up/train/catalog
	uv run uvicorn govgraph.api.app:app --host 127.0.0.1 --port 8000

audit-demo:  ## score, review, audit and tamper-check demo -> evals/results/phase7-*
	uv run python -m govgraph.audit.demo

agent-eval: embed  ## run LangGraph agent eval on full golden set + agent cases -> phase8 results
	uv run python evals/run_agent_eval.py

AUDIT_DB ?= data/audit/audit_log.db

sync-graph:  ## replay the verified audit chain into Neo4j (AUDIT_DB=path; repairs derived view)
	uv run python -m govgraph.audit.graph $(AUDIT_DB)
