# Learning Log — GovGraph Lab

Notes written while building. Concepts, decisions, mistakes, cheat-sheets.

## Phase 0a — Repo skeleton (2026-12-18)

### Concepts

- **Neo4j** is a *property graph* database: nodes carry labels and key/value properties; relationships are
  first-class, typed, directed, and can also carry properties. Unlike RDF, the schema is not global and
  inferred from a vocabulary — labels/types live in the data and are enforced by app code and constraints.
  It speaks **Bolt** (binary protocol, port 7687) and exposes an HTTP browser on port 7474.
- **Cypher** is the declarative query language: `(node:Label {prop: value})-[r:TYPE]->(other)`. Parameters are
  passed separately (`$param`) — never interpolated into the string — so values can't change query structure.
- **APOC** ("Awesome Procedures on Cypher") is the long-standing library of extra procedures/functions for
  Neo4j. We don't need it yet; it will help later with things Cypher is clumsy for (graph refactoring,
  batch loading, export, path utilities). In the Docker image we enable it with `NEO4J_PLUGINS=["apoc"]`,
  which copies the APOC jar matching the server version into the plugins directory at container start.
  We also allowlist `apoc.*` in `dbms.security.procedures.*` so the procedures can be called.
- **Why pin versions**: Neo4j majors/minors change behaviour, procedure availability and plugin matching;
  Bedrock model IDs and client libraries change too. Pinning the image tag (`neo4j:5.26.35-community`) and
  keeping exact dependency versions in `uv.lock` makes results reproducible and upgrades a deliberate act.
  Tags like `5.26-community` are floating; `5.26.35-community` is a fixed point.
- **Config via env**: `pydantic-settings` maps `NEO4J_URI` -> `Settings.neo4j_uri` (case-insensitive),
  read from the process env and `.env`. A required field with no default (`neo4j_password`) fails fast at
  startup (`ValidationError`) rather than at the first DB call. `.env` is gitignored; `.env.example` is the
  documented contract.
- **Unit vs integration tests**: unit tests (`make test`) never touch Docker or an LLM; integration tests
  (`make test-int`) live in `tests/integration/` and need `make up`. CI runs only the unit ones.

### Decisions

| Decision | Why |
|---|---|
| `neo4j:5.26.35-community` (LTS 5.26 branch, exact patch) | 5.x LTS is the stable, best-documented line; exact patch for reproducibility |
| Named Docker volumes `neo4j_data`, `neo4j_logs` | Data survives `make down` (not `make down -v`) |
| Healthcheck via `cypher-shell ... 'RETURN 1'` | `up` waits for a server that actually accepts queries, not just an open port |
| `neo4j` driver only (not `neo4j-graphrag`) in Phase 0a | Smallest dependency that does the job; `neo4j-graphrag` comes with Phase 2/3 |
| `pydantic-settings` required `neo4j_password` | Fail fast; no secret defaults in code |
| GitHub Actions pinned to major tags (`checkout@v7`, `setup-uv@v10`) | Verified current releases before writing; major tag gets patches |

### Mistakes / gotchas from this session

- `uv init` with `readme = "README.md"` in `pyproject.toml` fails to build until the file exists. Create README first.
- Healthcheck used `$$NEO4J_PASSWORD` inside the container, but we only pass `NEO4J_AUTH` — the container has no
  `NEO4J_PASSWORD` env var, so auth failed repeatedly and the container stayed `unhealthy`. Interpolating
  `${NEO4J_PASSWORD}` from `.env` at compose time fixed it. Trade-off: the value is visible in
  `docker inspect`; acceptable for local dev only.
- APOC was installed and loaded (190 procedures in `SHOW PROCEDURES`) even though `apoc.version()` "did not
  exist as a procedure" — it is a **function**, call it in a `RETURN`, not with `CALL`.
- Neo4j 5 replaced `CALL dbms.procedures()` with `SHOW PROCEDURES` / `SHOW FUNCTIONS`.

### Cheat-sheet

```sh
# Docker Compose
make up                 # docker compose up -d --wait (blocks until Neo4j is healthy)
make down
docker compose logs -f neo4j
docker compose exec neo4j cypher-shell -u neo4j -p "$NEO4J_PASSWORD"
```

```cypher
// inside cypher-shell
RETURN 1 AS one;                              // connectivity
RETURN apoc.version() AS apoc;                // APOC function (not CALL)
SHOW PROCEDURES YIELD name WHERE name CONTAINS 'apoc' RETURN count(*);
SHOW FUNCTIONS;
```

```sh
# Python / uv
uv run pytest tests --ignore=tests/integration   # unit
uv run pytest tests/integration                  # needs make up
uv run ruff check . && uv run ruff format --check .
uv run python -c "from govgraph.config import get_settings; print(get_settings().neo4j_uri)"
```
