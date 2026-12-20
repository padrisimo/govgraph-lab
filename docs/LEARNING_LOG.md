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

## Phase 2 — Ontology + LLM knowledge-graph extraction (2026-12-20)

### Concepts

- **Ontology vs schema vs taxonomy**: the ontology (`ontology/govgraph.ttl`, OWL/Turtle) is the
  conceptual model and constraints; the schema is what we store/enforce in Neo4j (labels,
  relationship types, uniqueness constraints, indexes); a taxonomy is only a category hierarchy
  (e.g. risk categories). Neo4j does not enforce OWL, so the ontology-to-label mapping is a
  documented convention (`ontology/README.md`) checked by code/tests.
- **OWL in Turtle**: classes (`owl:Class`), object properties with `rdfs:domain`/`rdfs:range`
  (`gov:hasArticle`, `gov:defines`), datatype properties (`gov:modality`), prefixes.
  Validated by parsing with `rdflib` in a throwaway `uv run --with rdflib` command (not a project
  dependency): 27 classes, 21 object properties, 10 datatype properties.
- **Schema-constrained LLM output**: put `ExtractionResult.model_json_schema()` (pydantic) in the
  system prompt, ask for JSON only, parse with `model_validate_json`, strip markdown fences, and
  retry once with the validation error if invalid.
- **Grounding guard (the important part)**: the model must copy a contiguous verbatim span from
  the source. We normalise whitespace/typographic quotes and drop any obligation that is not a
  literal substring of its chunk. `modality` is derived from the quoted text (`shall`/`must` →
  MUST, `should` → SHOULD), not trusted from the model. Without this, Nova Lite *invented*
  obligations from descriptive Annex III titles.
- **Deterministic pre-filter**: only chunks containing `shall|must|should` are sent to the LLM.
  Annex III points are descriptive category labels, so they produce zero extraction units — the
  normative requirements are in the articles.
- **Provenance everywhere**: extracted `Obligation` nodes and all derived relationships carry
  `sourceDocument`, `chunkId`, `runId`, `modelId` (also `article` on the node). Relationships
  `DEFINES`, `HAS_SUBJECT_ROLE`, `ADDRESSES` each repeat provenance so an edge can be audited.
- **Entity resolution**: normalise role/concept names to a lower-case collapsed key, with a small
  role alias map (`Providers` → `provider`, `authorized representative` → `authorised
  representative`); MERGE on `normalizedName` so roles/concepts deduplicate across obligations.
- **Disk LLM cache**: `CachedLLMClient` hashes `model_id + system + messages + kwargs` (SHA-256)
  and stores the response under `data/cache/llm/<hash>.json` (gitignored). Re-running
  `make extract` costs nothing; changing the prompt/model produces a new key (new calls).
- **Derived vs source layers**: `Article`/`Chapter` come from deterministic parsing (Phase 1);
  `Obligation`/`Role`/`Concept` are derived from the current prompt+model, so `make extract`
  deletes the derived layer before loading the fresh JSON.

### Decisions

| Decision | Why |
|---|---|
| Scope: Articles 6 and 8–15; Annex III excluded as obligation source | Annex III points are descriptive headings without normative language; forcing extraction produced invented obligations |
| Prompt v2 requires verbatim quote + 1–3 concepts + an actor list | The model paraphrased and over-labelled concepts; verbatim quotes also make grounding checkable |
| Drop ungrounded / non-normative model output in code, not just in prompt | Small models ignore "do not invent" rules; code enforcement is deterministic |
| `data/processed/obligations.json` committed (48 records) | Reproducible artifact for review and Phase 3 without LLM calls; inputs are public |
| `make extract` replaces the derived layer (`_CLEAR_EXTRACTED`) | Avoids stale obligations when prompt/model changes; Phase 1 nodes preserved |
| One retry on invalid JSON only | One repair turn is enough; repeated invalid output fails loudly |

### Mistakes / gotchas

- **v1 hallucination incident**: first extraction (prompt v1, 30 units incl. Annex III) produced
  94 obligations, 7 of them completely invented for Annex III headings ("Education and
  vocational training providers must ensure that their training programs include modules on the
  ethical use of AI"). Discarded entirely; fixed with the normative pre-filter + verbatim
  grounding guard; v2 produced 48 grounded obligations (all 48 pass substring check).
- `str.format` on the prompt template crashed on JSON `{...}` braces — use `replace("{schema}", ...)`.
- Nova Lite mislabels modality on a few "should"/"may" sentences; deriving modality from the
  text fixed it deterministically (in-scope articles contain 0 "should", so all 48 are MUST).
- Role attribution is the weakest point: passive "High-risk AI systems shall…" duties were
  labelled `provider` (correct in Chapter III Section 2), but classification/scope rules in
  Art. 6/9 were also labelled `provider` (4 of 30 sampled marked partial). See
  `docs/obligation_review.md`.
- `make test-int` wipes the graph in fixtures (`test_queries.py` leaves only Phase 1 nodes);
  re-run `make ingest && make extract` (cached) afterwards if you want the full graph loaded.
- `.env.example` used on-demand Nova IDs (`amazon.nova-lite-v1:0`); in EU regions the working ID
  is the inference profile `eu.amazon.nova-lite-v1:0`. Fixed in `.env.example`.

### Phase 2 precision check (details in `docs/obligation_review.md`)

- 30 of 48 obligations sampled with `random.Random(42)`: 30/30 verbatim quotes, **26/30 (86.7%)
  fully correct**, 4/30 partial (classification/scope rules with inferred role), 0 fabricated.
- 48 obligations → 3 roles (43 provider, 4 commission, 1 deployer), 68 concepts (noisy; curate
  in Phase 3). `make extract` re-run hits cache (48 rows, semantic idempotence).

```cypher
// Obligations of an article with provenance and subject role
MATCH (a:Article {number: 14})-[:DEFINES]->(o:Obligation)-[:HAS_SUBJECT_ROLE]->(r:Role)
RETURN o.id, o.modality, r.name, o.chunkId, o.runId, o.modelId, o.text;

// Counts per article and role
MATCH (a:Article)-[:DEFINES]->(o:Obligation)-[:HAS_SUBJECT_ROLE]->(r:Role)
RETURN a.number AS article, r.name AS role, count(*) AS obligations ORDER BY article, role;

// Concepts linked to obligations (with shared concept counts)
MATCH (o:Obligation)-[:ADDRESSES]->(c:Concept)
RETURN c.name, count(o) AS obligations ORDER BY obligations DESC LIMIT 10;
```
