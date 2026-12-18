.PHONY: up down test test-int lint smoke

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

smoke:  ## run Bedrock smoke test (needs AWS credentials + model access)
	uv run python scripts/smoke_bedrock.py
