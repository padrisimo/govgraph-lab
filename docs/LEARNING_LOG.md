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

## Phase 1 — Graph fundamentals, no LLM (2026-12-20)

### Concepts

- **Property graph vs RDF**: a property graph has local labels/types (`(:Article)-[:REFERENCES]->(:Article)`)
  and key/value properties inline. RDF is a global triple model with IRIs and a shared vocabulary; semantics
  (OWL/SHACL) are separate. Property graphs are simpler to query ad hoc with Cypher; RDF is better when you
  need interoperability across vocabularies. We store the ontology as OWL in Phase 2 and map it to labels.
- **Deterministic parsing first**: EUR-Lex HTML has stable structural markers (`div id="cpt_I"`, `div id="art_1"`,
  `class="oj-ti-art"`, `class="oj-sti-art"`). A stdlib `HTMLParser` extracts Regulation -> Chapter -> Article ->
  Annex -> Annex III points with no LLM: exact, repeatable, free. An LLM would add cost, nondeterminism and
  legal-fact risk for something a parser can do perfectly.
- **Idempotent load with MERGE**: `MERGE (a:Article {number: $n}) SET a.title = ...` creates or matches, so
  re-running `make ingest` never duplicates. Constraints (unique `Article.number`, `Chapter.number`,
  `Annex.number`, `Regulation.id`, `AnnexPoint.id`) catch mistakes (e.g. two articles with the same number).
- **Schema vs free data**: Neo4j enforces uniqueness constraints and supports indexes; anything else (required
  properties, relation shapes) is a convention enforced in app code/tests.
- **Fulltext index vs vector index**: `CREATE FULLTEXT INDEX article_fulltext ...` queries by keyword
  (`CALL db.index.fulltext.queryNodes('article_fulltext', 'human oversight')`, Lucene syntax). It is lexical,
  not semantic; vector indexes come in Phase 3 with embeddings.
- **REFERENCES edges**: extracted with conservative regex (`Articles? N` + `Articles X to Y` ranges) from each
  article's own text. 312 edges. We under-extract lists like "Articles 6 and 8" (only 6) on purpose: no invented
  citations. These edges make variable-length path queries (`[:REFERENCES*1..3]`) and shortestPath possible.
- **Source has artifacts**: Article 1 title is `"Subject matter`"` — a backtick in EUR-Lex's own HTML. We keep
  the source text untouched and note it; do not hand-edit raw documents.

### Decisions

| Decision | Why |
|---|---|
| stdlib `HTMLParser` (no bs4/lxml) | HTML is machine-generated and consistent; no extra dependency |
| Node model: `Regulation -[:HAS_CHAPTER]-> Chapter -[:HAS_ARTICLE]-> Article`, `Regulation -[:HAS_ANNEX]-> Annex -[:HAS_POINT]-> AnnexPoint` | Matches ontology v0; chapters/articles queried by roman/int number |
| Article stores `title`, `text`, `section`, and chapter via relationship | Text needed for Phase 2 extraction; relationship avoids duplicating chapter info on nodes |
| References: `(a)-[:REFERENCES]->(b)` with `rel.method='deterministic-regex'` | Provenance for derived edges; conservative regex |
| `data/raw/eu_ai_act_2024_1689_en.html` committed (1.5 MB) | Reproducible offline; pinned SHA-256 in download script and `SOURCES.md` |

### Mistakes / gotchas

- EUR-Lex sits behind an **AWS WAF**: occasional `HTTP 202` with an empty body (`x-amzn-waf-action: challenge`).
  First fetch worked; later ones were challenged. The download script validates the HTML and fails loudly; if
  the pinned file is already in `data/raw/`, it skips the network entirely.
- `tests/integration/test_load_ai_act.py` wipes the graph in fixture setup and teardown; if `make ingest` isn't
  re-run afterwards, ad-hoc notebooks see an empty DB. Integration tests are self-contained.
- `shortestPath` from Article 1 returned no rows because Article 1 has **no outgoing REFERENCES** (many articles
  only cite Articles 5/6 etc.). Use Article 2 -> 113 ([2, 6, 113]).
- Article 6 is in Chapter III, **Section 1**; section lives on `cpt_III.sct_1` divs, not chapters. Chapters use
  `oj-ti-section-1/2` too, so distinguish by div id (`cpt_X` vs `cpt_X.sct_N`).

### Cypher cheat-sheet (see `src/govgraph/graph/cypher/phase1_explore.cypher` for 18 runnable queries)

```cypher
// Totals by label
MATCH (n) WITH labels(n)[0] AS label, count(*) AS nodes RETURN label, nodes ORDER BY nodes DESC;

// Aggregation with grouping
MATCH (c:Chapter)-[:HAS_ARTICLE]->(a:Article)
RETURN c.number AS chapter, count(a) AS articles ORDER BY chapter;

// Parameterised lookup
MATCH (a:Article {number: $number}) RETURN a.title, size(split(a.text, '\n')) AS paragraphs;

// Outgoing / incoming references
MATCH (a:Article {number: 6})-[:REFERENCES]->(b:Article) RETURN b.number;
MATCH (a:Article)-[:REFERENCES]->(b:Article {number: 6}) RETURN a.number;

// Top-N by in-degree
MATCH (a:Article)-[:REFERENCES]->(b:Article)
RETURN b.number, count(a) AS cited_by ORDER BY cited_by DESC LIMIT 10;

// OPTIONAL MATCH + null check (articles nobody cites)
MATCH (a:Article) OPTIONAL MATCH (x:Article)-[:REFERENCES]->(a)
WITH a, count(x) AS refs WHERE refs = 0 RETURN a.number;

// Variable-length paths (1..3 hops) and hop count / shortestPath
MATCH p = (a:Article {number: 6})-[:REFERENCES*1..3]->(c:Article)
RETURN c.number, min(length(p)) AS min_hops ORDER BY min_hops, c.number LIMIT 15;
MATCH p = shortestPath((a:Article {number: 2})-[:REFERENCES*..8]-(b:Article {number: 113}))
RETURN [n IN nodes(p) | n.number] AS path, length(p) AS hops;

// Mutual edges
MATCH (a:Article)-[:REFERENCES]->(b:Article)-[:REFERENCES]->(a) WHERE a.number < b.number RETURN a.number, b.number;

// UNWIND a literal list
UNWIND [1, 6, 14, 50, 113] AS n
MATCH (a:Article {number: n}) RETURN a.number, a.title ORDER BY a.number;

// Collect per group
MATCH (c:Chapter)-[:HAS_ARTICLE]->(a:Article)
WITH c, collect(DISTINCT a.section) AS sections RETURN c.number, sections;

// Fulltext (Lucene syntax)
CALL db.index.fulltext.queryNodes('article_fulltext', 'human oversight')
YIELD node, score RETURN node.number, node.title, score ORDER BY score DESC LIMIT 5;

// Schema introspection
SHOW CONSTRAINTS; SHOW INDEXES; CALL db.awaitIndexes(30);
```

```sh
# Explore in browser: http://localhost:7474 (neo4j / NEO4J_PASSWORD)
# Reload: make ingest
```
