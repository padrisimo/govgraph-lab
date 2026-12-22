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

## Phase 3 — Retrieval strategies & evaluation (2026-12-21)

### Concepts

- **Embeddings + vector index**: Titan Text Embeddings V2 (1024 dims) stored as a node property
  (`a.embedding`, `o.embedding`). Neo4j's vector index is HNSW; queries use cosine similarity.
  The index is created with `CREATE VECTOR INDEX ... OPTIONS {indexConfig: {`vector.dimensions`: 1024,
  `vector.similarity_function`: 'cosine'}}`; changing the embedding model/dimension means dropping
  and re-creating the index.
- **BM25 / fulltext**: Neo4j fulltext indexes (`article_fulltext` on title+text) use Lucene syntax.
  BM25 scores keyword overlap; it finds exact terms ("Article 73", "EUR 35 000 000") that embeddings blur.
- **RRF (Reciprocal Rank Fusion)**: fuse ranked lists without tuning weights:
  `score(d) = sum 1/(60 + rank_i(d))`. Only ranks matter, so incomparable scores (cosine vs BM25) combine cleanly.
- **GraphRAG (local)**: vector seed articles → Cypher expansion over `REFERENCES` and over shared
  `Concept`s (seed → DEFINES → Obligation → ADDRESSES → Concept ← ADDRESSES ← Obligation ← DEFINES ← peer).
  Expansions get score `0.5 * links`, so strongly linked neighbours can outrank weak seeds.
- **Global GraphRAG** (Microsoft-style: Leiden communities + community summaries) is a stretch we did
  not build; "global" questions here are still answered from top-k article text.
- **Text2Cypher**: LLM writes Cypher from a compact schema prompt; we validate it (single statement,
  read clause start, deny-list on write/`apoc`/`gds`/`dbms`, literals scrubbed first) and run it in a
  **read transaction** (`session.execute_read`) as a second guard. The prompt must include concrete
  values (`Regulation.id = 'EU-AI-ACT-2024-1689'`, `Chapter.number` is roman, `Article.number` int)
  and the exact output contract (`article`, `text`).
- **Metrics**: recall@k = fraction of expected articles in top-k; MRR = mean 1/rank of first hit.
  Answer quality: **faithfulness** (every claim supported by context) and **relevancy** (answers the
  question and agrees with the reference). Both come from an LLM judge, calibrated against 10
  human-labelled answers (`evals/judge_calibration.yaml`): **faithful agreement 1.00, relevant 0.80**.
- **Abstention rubric**: "Not found in the provided sources." makes no claims → faithful, not relevant.
  Fixing this definition in the judge prompt before calibrating removed a whole class of judge errors.

### Decisions

| Decision | Why |
|---|---|
| No RAGAS / neo4j-graphrag: own retrievers + metrics + judge | Fewer deps; every mechanic visible; ~100 lines each |
| All strategies retrieve **articles**; evaluation is over article numbers | Fair comparison on the same golden set; obligations used for graph expansion |
| Vector index on Articles and on Obligations | Articles are the retrieval unit; obligations enable concept-based expansion |
| `CachedEmbedder` keyed by `model_id + text` | Re-running `make embed`/`make eval` costs nothing |
| `make eval` depends on `make embed` | Re-sets embeddings after integration tests wipe the graph (see gotcha) |
| Text2Cypher output contract: every row has `article` + `text` | Makes T2C rows comparable with the other strategies; violations count as misses |
| Calibration sample = 10 answers picked across strategies/types, labelled by hand | Reports judge agreement instead of trusting the judge blindly |
| `pyyaml` added as the only new dependency | SPEC requires `evals/*.yaml` golden sets |

### Mistakes / gotchas

- **`make test-int` wipes embeddings and obligations** (`test_queries.py` leaves Phase 1 nodes only).
  First eval run scored 0 for vector/GraphRAG because `a.embedding` was NULL. Fix: `make eval` now
  runs `make embed` first; after `make test-int` re-run `make ingest && make extract && make embed`.
- **Lucene chokes on punctuation**: raw questions ("What does Article 14 require?") raise syntax errors
  in `db.index.fulltext.queryNodes`; we strip to lowercase word tokens and drop stopwords.
- **Text2Cypher prompt anchoring**: first prompt let the model filter
  `(:Regulation {title: "EU AI Act"})` (real title is `Regulation (EU) 2024/1689 (Artificial Intelligence Act)`)
  and invent `Obligation.id` slugs → 3 failures and 0 hits on single-hop. Adding real values + a count
  example raised T2C aggregation recall from 0.438 to 0.854 and MRR to 1.000.
- **Deny-list false positive**: the word "use" inside `WHERE a.text CONTAINS 'use'` tripped the `USE`
  keyword check. Scrub string literals before matching.
- **Text2Cypher context is thin**: rows like `[Art. 9] 11` are faithful but the answerer often abstains;
  T2C aggregation recall is high (0.854) while answer relevancy is only 0.333. Next step: return article
  snippets, not just numbers.
- **Judge rubric mattered**: abstentions were judged "unfaithful" until the prompt defined them.

### Results (saved run `evals/results/eval-20261221T132916Z.{json,md}`, k=5, 32 questions)

| strategy | recall@5 | MRR | faithful | relevant |
|---|---|---|---|---|
| vector | 0.554 | 0.706 | 0.969 | 0.656 |
| hybrid | **0.660** | 0.698 | 0.938 | 0.656 |
| graphrag | 0.479 | 0.628 | 0.969 | 0.562 |
| text2cypher | 0.322 | 0.469 | 0.938 | 0.094 |

By type (recall@5): single-hop → hybrid 1.000, vector 0.929, graphrag 0.714, T2C 0.286.
Multi-hop → hybrid 0.494, graphrag 0.310, vector 0.267, T2C 0.075.
Aggregation → T2C 0.854 (MRR 1.000), others ≤ 0.083. Global → hybrid 0.729, vector 0.552, graphrag 0.583, T2C 0.146.

### Conclusion: when the graph helps and when it does not

- **Hybrid (vector + BM25, RRF) is the best general retriever**: wins overall and on single-hop,
  multi-hop and global recall. Keyword matching catches article numbers, thresholds and fine names
  that embeddings blur; RRF needs no score calibration.
- **GraphRAG local expansion did not beat plain vector at k=5 here**: recall 0.479 vs 0.554 and answer
  relevancy 0.562 vs 0.656. Expanding from 3 seeds replaces vector ranks 4-5 with neighbours, which
  costs single-hop recall (0.714 vs 0.929) and only slightly helps multi-hop recall (0.310 vs 0.267).
  It pays off when the answer needs a neighbour that is not lexically or semantically close (e.g.
  "which articles govern what happens after a serious incident"), and it needs re-ranking or a larger
  context budget before it beats hybrid.
- **Text2Cypher is the only strategy that works for aggregation/count questions** (0.854 vs ≤ 0.083),
  but it fails on open single-hop/multi-hop questions (0.286 / 0.075) and its terse rows hurt answer
  relevancy (0.094 overall). It is a structured-query tool, not a general retriever; route to it when
  the question asks counts, lists or graph structure.
- **Global questions** need community summaries (not built): top-k article retrieval covers 55-73% of
  the expected articles, and answers are often partial.
- **Faithfulness is high (0.94-0.97) but relevancy is the bottleneck**, driven by retrieval misses and
  partial answers; the judge disagrees with the human label on 2/10 calibration items, both partial answers.

### Cheat-sheet

```bash
make embed    # embed 113 articles + 48 obligations (cached) + create vector indexes
make eval     # embed + run A/B/C/D on evals/golden.yaml -> evals/results/<ts>.{json,md}
uv run python evals/run_eval.py --no-answers --strategies vector,hybrid --k 5
uv run python evals/run_eval.py --limit 5 --no-answers
```

```cypher
// Vector search (pass an embedding array)
CALL db.index.vector.queryNodes('article_embeddings', 5, $embedding)
YIELD node, score RETURN node.number, score ORDER BY score DESC;

// BM25 fulltext search
CALL db.index.fulltext.queryNodes('article_fulltext', 'human oversight')
YIELD node, score RETURN node.number, score;

// Graph expansion: references + articles sharing concepts with a seed
MATCH (seed:Article {number: 9})
OPTIONAL MATCH (seed)-[:REFERENCES]->(ref:Article)
OPTIONAL MATCH (seed)-[:DEFINES]->(:Obligation)-[:ADDRESSES]->(:Concept)
               <-[:ADDRESSES]-(:Obligation)<-[:DEFINES]-(peer:Article)
WHERE peer <> seed
RETURN seed.number, collect(DISTINCT ref.number), collect(DISTINCT peer.number);

// Indexes
SHOW INDEXES YIELD name, type, state;
```

## Phase 4 — Tabular ML + Feast feature store (2026-12-21)

### What we built and why

1. **Data**: UCI German Credit (1000 rows) + synthetic `applicant_id` / `event_timestamp` and a monthly
   behavioural history around each application date (seed 42, documented in `data/SOURCES.md`).
2. **Feast repo** (`src/govgraph/features/feast_repo/`): entity `applicant`, feature views
   `application_features` (attributes known at application) and `behaviour_features` (monthly balances,
   transactions, days past due, utilization), feature service `credit_scoring_v1`.
3. **Point-in-time training**: `get_historical_features` joins each application to the latest behaviour
   row with `event_timestamp <= application.event_timestamp`; logistic regression trained on those
   features, logged and registered in MLflow (`govgraph_credit_scoring`).
4. **Online serving**: `materialize` writes latest feature values to SQLite; `get_online_features` serves
   them at inference time.
5. **Leakage demo**: same model/data split trained on a naive join that aggregates *all* behavioural rows
   (including after the application) vs the point-in-time join.
6. **Train/serve skew check**: offline historical values vs materialized online values for the same
   1000 entities at the same timestamp.

### Concepts

- **Offline vs online store**: offline store = historical warehouse (parquet files here) used for
  training and backfills; online store = low-latency key-value store (SQLite here) used at inference.
  They store the same features but answer different questions: "what did we know at time T?" vs
  "what is the latest value for entity X right now?".
- **Point-in-time join**: an as-of join on `(entity, event_timestamp)`: for each training row, take the
  latest feature row whose event timestamp is `<=` the entity's timestamp. This is the feature-store
  version of "no future data in the training set". Feast implements it per feature view; a plain SQL
  `JOIN ... GROUP BY` or "latest row overall" silently uses future values.
- **TTL**: maximum age of a feature value considered valid for a lookup. It prevents stale features
  from being served. We set a 10-year TTL for this teaching dataset (events in 2025, runs in 2026) —
  a realistic system would use days/weeks and monitor freshness.
- **Materialization**: computes the latest feature values per entity up to an end timestamp and writes
  them into the online store. Non-incremental `materialize(start, end)` rebuilds a window;
  `materialize-incremental` advances from the last materialization timestamp.
- **Training-serving skew**: mismatch between feature values computed offline for training and online
  at inference. Causes: different SQL/pandas code paths, different aggregation windows, stale online
  values, timezone/type drift. Our check compares all 24 features for 1000 entities and finds 0
  mismatches; in production it should run as a scheduled job.
- **Data leakage**: a feature that is only available after the prediction moment (or that encodes the
  label) inflates offline metrics and collapses in production. Our naive join aggregates future months:
  defaulters' post-application balances fall and days past due rise, so the leaky model is perfect on
  the test split while the honest model is not.
- **MLflow tracking + registry**: each training run logs params, metrics, tags (git SHA), model
  signature/input example and artifacts; the model is registered under a name with versions. Local
  backend here is SQLite (`mlflow.db`) + `./mlruns` artifacts; no MLflow server/container needed.

### Decisions

| Decision | Why |
|---|---|
| Feast with local file offline store + SQLite online store | Zero infra; same API/concepts as S3/DynamoDB |
| Single feature service `credit_scoring_v1` containing both views | One contract for training and online serving |
| `LogisticRegression(class_weight="balanced")` | Simple, interpretable baseline; fairness/SHAP in Phase 6 |
| MLflow via `sqlite:///mlflow.db`, no extra service | Local-first; avoids adding a container in Phase 4 |
| Synthetic pre-application behaviour independent of label | Honest PIT baseline; only post-application months encode the outcome |
| `TTL = 3650 days` | Dataset timestamps are 2025, wall clock is 2026+; a short TTL would expire online lookups |
| Feature definitions in `feast_definitions.py`, thin `features.py` | Reusable programmatically in tests with temp data dirs |
| Keep raw UCI files + generated parquet committed | Reproducible offline; `make data` verifies checksum and regenerates |

### Mistakes / gotchas

- **First generator leaked at application time too**: pre-application balances/DPD differed by outcome
  class, so even the point-in-time model got AUC 1.000. That was synthetic data design, not a Feast bug;
  making pre-application rows outcome-independent fixed it. Always inspect why a model is "too good".
- **Feast API moved**: in Feast 0.69 `FileSource` is imported from `feast` (or
  `feast.infra.offline_stores.file_source`), not `feast.data_source`.
- **MLflow pinned `pyarrow<27`**: requesting pyarrow 27 first failed dependency resolution; let the
  resolver pick (it installed 26.0.1).
- **Feast `get_historical_features` output order is not input order**: sort by entity key before
  splitting so PIT and naive datasets share the exact same train/test rows.
- **TTL is checked against wall-clock time on online reads**: if materialized events are older than
  `now - ttl`, online retrieval returns null. Short TTL + old teaching data = all nulls.
- **MLflow sklearn schema warning**: integer columns without nulls produce a warning about missing
  values at inference; harmless for this dataset (no missing values), but worth declaring nullable
  types or a realistic sample in production.

### Results (saved run `evals/results/phase4-20261221T142656Z.{json,md}`)

MLflow run `037efdb4122946f49c0a9a51039fa012`, registered model `govgraph_credit_scoring` v1,
1000 rows (800 train / 200 test, stratified, seed 42), 24 features.

| join | accuracy | roc_auc | precision | recall |
|---|---|---|---|---|
| point_in_time (Feast) | 0.745 | 0.806 | 0.554 | 0.767 |
| naive_join (all history) | 1.000 | 1.000 | 1.000 | 1.000 |

Train/serve skew check as of `2025-12-31T16:09:26+00:00`: 1000 entities, 24 features compared,
0 mismatches.

Interpretation: the naive join is perfect because post-application deterioration was deliberately
generated from the outcome; this is the synthetic version of a leaky feature like "was the loan
written off". The point-in-time model uses only information available at application time and has a
realistic ~0.81 ROC AUC. The skew check confirms offline and online paths agree when materialized to
the same timestamp.

### When is a feature store worth it (and when not)

- **Worth it**: multiple models reuse features; training and serving teams would otherwise reimplement
  joins; point-in-time correctness is hard to get right by hand; online low-latency reads are needed;
  feature lineage/freshness matters for audits (Phases 5-6).
- **Not worth it**: one small offline model with static features, no online serving, and a single
  trusted SQL pipeline; the extra registry/materialization operational surface buys little. Even then,
  the *point-in-time join discipline* is still required.

### Cheat-sheet

```bash
make data      # download UCI German Credit (checksum) + build synthetic parquet tables
make train     # apply Feast -> PIT features -> train -> MLflow/register -> materialize -> skew + leakage
uv run feast -c src/govgraph/features/feast_repo apply
uv run feast -c src/govgraph/features/feast_repo materialize 2024-01-01T00:00:00 2025-12-31T23:59:59
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # inspect runs + model registry
```

```python
from feast import FeatureStore

store = FeatureStore(repo_path="src/govgraph/features/feast_repo")
service = store.get_feature_service("credit_scoring_v1")

# Training: point-in-time join
train = store.get_historical_features(
    entity_df=entity_df,  # columns: applicant_id, event_timestamp, defaulted
    features=service,
    full_feature_names=True,
).to_df()

# Inference: latest materialized values
online = store.get_online_features(
    features=service,
    entity_rows=[{"applicant_id": "A-0001"}],
).to_df()
```

```cypher
// Not Cypher: the PIT rule in one line
// for each application row, pick the latest behaviour row with event_timestamp <= application timestamp
```

## Phase 5 — Catalog & lineage (2026-12-21)

### What we built and why

1. **Business metadata** (`src/govgraph/catalog/metadata.py`): fictional owning teams, dataset
   descriptions, and per-column descriptions + classification (`PERSONAL`, `SPECIAL_CATEGORY`) with a
   validator that fails if any Feast feature lacks metadata.
2. **Snapshot export** (`src/govgraph/catalog/export.py`): combines the **Feast registry** (entities,
   feature views, features, dtypes, TTL, source files), the **parquet tables** (row count and freshness =
   latest `event_timestamp`) and the **MLflow registry** (registered model versions, their runs and
   `feature_service` param) into one pydantic `CatalogSnapshot`.
3. **Idempotent load into Neo4j**: `Dataset`, `Column`, `Feature`, `FeatureView`, `Team`, `DataClass`,
   `AISystem`, `ModelVersion` nodes and the lineage edges `CONTAINS`, `DERIVED_FROM`, `IN`, `USES_FEATURE`,
   `VERSION_OF`, `TRAINED_ON`, `OWNED_BY`, `CLASSIFIED_AS`. All `MERGE`, safe to re-run.
4. **Queries** (`src/govgraph/graph/cypher/phase5_lineage.cypher`): 7 catalog/lineage queries, including
   the acceptance question. `make catalog` loads and prints its answer.

### Concepts

- **Catalog vs registry vs ontology**: a **registry** is an operational lookup store for one tool (Feast
  registry: view/source/TTL/feature schema; MLflow registry: model versions + run ids); a **catalog** is
  the discoverable index across systems with ownership, descriptions, sensitivity and freshness; an
  **ontology** is the shared conceptual model (classes/relations) that says how catalog entities connect.
  In this project the ontology defines `Feature`, `Column`, `Dataset`, `ModelVersion`, the registries
  provide the facts, and Neo4j is the catalog query layer that joins them.
- **Technical vs business metadata**: technical = types, TTL, source path, run id, model version, schema
  (derived automatically, changes with the pipeline). Business = owner, description, data classification,
  freshness meaning (curated/declared by humans, must be versioned and reviewable). Catalog value comes
  from joining both.
- **Lineage**: a directed graph explaining *where a value came from and what depends on it*.
  `ModelVersion -[:USES_FEATURE]-> Feature -[:DERIVED_FROM]-> Column -[:IN]-> Dataset -[:OWNED_BY]-> Team`.
  It lets an auditor answer "which models consume personal data, and whose team do I call?" in one query
  instead of tracing notebooks, SQL and job configs.
- **Data classification**: sensitivity labels live on `Column` and `Feature` nodes and reference
  `DataClass` nodes (`PERSONAL`, `SPECIAL_CATEGORY`). Here `personal_status_sex` and `foreign_worker` are
  marked `SPECIAL_CATEGORY` as sensitive fairness attributes; all 24 model features are at least
  `PERSONAL`. These are teaching labels for GDPR-style mapping, not legal advice.
- **Freshness**: for this batch/offline system, freshness = latest `event_timestamp` in the source parquet
  plus row count and export timestamp. A production catalog would also track ingestion/load time, SLAs
  and freshness alerts.
- **Export snapshot boundary**: the snapshot is a plain pydantic model; building it (pure read of Feast +
  parquet + MLflow) is separate from loading it into Neo4j. Tests build it from a temporary Feast repo
  and a fake model version without touching Docker or MLflow.

### Decisions

| Decision | Why |
|---|---|
| New `src/govgraph/catalog/` module (metadata + export) | Keeps catalog concerns out of ingestion/ML; small and testable |
| Curated metadata in Python pydantic models, validated against Feast features | Fail fast if a new feature has no owner/description/classification |
| Feature/Column/FeatureView keys are stable ids (`view.feature`, `dataset.column`) | Avoids collisions across views; keeps MERGE idempotent |
| `Feature.classification` copied from column metadata | Makes the acceptance query filter on the feature node directly |
| `ModelVersion` features resolved through MLflow `feature_service` param, not hardcoded | Real lineage from registry: if a future model uses service v2, export follows it |
| `TRAINED_ON` derived in Cypher from the feature->dataset path | One rule, no duplicated dataset list in the snapshot |
| Added `gov:containsFeature` to the ontology | FeatureView membership is a relation we query; ontology and graph stay aligned |
| Skipped OpenMetadata compose profile and OpenLineage events | Optional stretch; would add a service/event contract not needed to meet Phase 5 done |

### Mistakes / gotchas

- **Feast `FeatureView` has no `.project`** in Feast 0.69 (nor `FeatureService.features` directly): use
  `service.feature_view_projections` and `projection.features`; project name is in the repo config, not
  the view object.
- **Feast feature view schema includes the entity join key** (`applicant_id`) even though Feast does not
  serve it as a feature (training returned 24, schema showed 21 + 5). Exclude entity `join_key`s when
  turning schema fields into `Feature` nodes, otherwise lineage claims 26 features.
- **MLflow `creation_timestamp` is milliseconds**; convert with `fromtimestamp(ms / 1000, tz=UTC)`.
- `test_catalog.py` integration test cleans only operational labels; other integration tests wipe the
  whole graph. Re-run `make ingest && make extract && make embed && make catalog` after `make test-int`.

### Results (observed local run)

`make catalog` loaded: 3 teams, 2 datasets, 24 columns, 24 features, 2 feature views, 1 model version,
24 `USES_FEATURE` edges, 24 `DERIVED_FROM` edges. Acceptance query output:

| model_version | personal_features | source_datasets | source_owners |
|---|---|---|---|
| `govgraph_credit_scoring:v1` | 24 | Credit applications, Synthetic behavioural history | Credit Data Team, Behavioural Data Team |

Special-category features for v1: `personal_status_sex`, `foreign_worker`. Freshness: applications latest
event `2025-12-31T...`, behaviour history latest `2026-06-01T00:00:00+00:00` (synthetic months run past
the application dates by design).

### Copilot connection (Phase 8)

The Phase 8 agent router will send structured/lineage questions to this graph via the read-only,
validated Text2Cypher tool. In Phase 5 the query is already stored in `phase5_lineage.cypher` and exposed
by `govgraph.catalog.export.personal_data_lineage()`; the full copilot routing/answer/citation contract
is deliberately deferred to Phase 8.

### Cheat-sheet

```bash
make train      # apply Feast + register model version 1 in MLflow (prerequisite)
make catalog    # export Feast + metadata + MLflow lineage -> Neo4j, print acceptance answer
uv run pytest tests/test_catalog.py -q
uv run pytest tests/integration/test_catalog.py -q
```

```cypher
// Acceptance: which model versions consume personal-data features and who owns the sources?
MATCH (m:ModelVersion)-[:USES_FEATURE]->(f:Feature)
      -[:DERIVED_FROM]->(c:Column)-[:IN]->(d:Dataset)-[:OWNED_BY]->(t:Team)
WHERE f.classification IN ['PERSONAL', 'SPECIAL_CATEGORY']
RETURN m.id AS model_version,
       count(DISTINCT f) AS personal_features,
       collect(DISTINCT d.name) AS source_datasets,
       collect(DISTINCT t.name) AS source_owners
ORDER BY model_version;

// Full path for one model
MATCH path = (m:ModelVersion {id: 'govgraph_credit_scoring:v1'})-[:USES_FEATURE]->(:Feature)
             -[:DERIVED_FROM]->(:Column)-[:IN]->(:Dataset)-[:OWNED_BY]->(:Team)
RETURN path LIMIT 5;

// Sensitive features only
MATCH (m:ModelVersion)-[:USES_FEATURE]->(f:Feature)-[:CLASSIFIED_AS]->(:DataClass {name: 'SPECIAL_CATEGORY'})
RETURN m.id, collect(f.name);

// Freshness + owners
MATCH (d:Dataset)-[:OWNED_BY]->(t:Team)
RETURN d.id, d.rowCount, d.freshness, t.name;
```

## Phase 6 — Fairness, explainability, model card (2026-12-21)

### What we built and why

1. **Fairness slices** (`src/govgraph/ml/fairness.py`): Fairlearn `MetricFrame` by `age_bucket`
   (<30, 30-49, 50+) and `sex` (derived from UCI `personal_status_sex`), reporting per-group
   selection rate, TPR and FPR plus demographic parity and equalized odds differences. Positive
   prediction is "declined / flagged high-risk" (`defaulted = 1`), so selection rate is the decline
   rate.
2. **Model comparison**: baseline `govgraph_credit_scoring:v1` (24 features, includes protected
   attributes) vs a new registered `v2` "fairness through unawareness" (drops `age`,
   `personal_status_sex`, `foreign_worker`; 21 features). A `ThresholdOptimizer` post-processing
   variant (equalized odds on `sex`, objective balanced accuracy) is evaluated as an unregistered
   trade-off candidate.
3. **Explanations** (`src/govgraph/ml/explain.py`): SHAP `LinearExplainer` on the transformed
   logistic regression, one-hot columns summed back to the original input feature; global importance
   (mean absolute SHAP) and local decline reason codes (top positive contributions in log-odds).
4. **Model cards + report** (`src/govgraph/ml/model_card.py`, `report.py`): per-registered-version
   markdown card + SHAP JSON, plus one fairness report file per run in `evals/results/`.
5. **Evidence in the graph** (`src/govgraph/ml/evidence.py`): idempotent `Evidence` nodes for
   fairness report, model card and SHAP explanation per model version, linked
   `(Evidence)-[:ABOUT]->(ModelVersion)` and `(Evidence)-[:SATISFIES]->(Obligation)` for obligations
   of Arts. 10, 13 and 15. Gap queries in `phase6_evidence.cypher`.

### Concepts

- **Fairness definitions conflict**: demographic parity asks for equal selection rates across
  groups; equalized odds asks for equal TPR and FPR (equal error rates given the true label).
  When base rates differ (or when features are correlated with the protected attribute), a model can
  satisfy one and violate the other. We report both instead of pretending there is one "fairness"
  number. Also state the positive label explicitly: here positive = declined, so selection rate is
  decline rate; swapping it would change the numbers.
- **Why removing a sensitive column is not enough**: "fairness through unawareness" only removes the
  explicit column. Other features carry correlated signal (proxies): e.g. `checking_account`,
  `credit_history`, `credit_amount`, `job` and `property` still correlate with age/sex in this
  dataset. Our v2 drops accuracy by only 0.005 and sex EO by 0.050 while age EO slightly worsens
  (0.167 → 0.183): removing the column does not guarantee fairness and can make audits harder
  because the protected attribute is no longer visible at decision time.
- **Mitigation and the trade-off**: `ThresholdOptimizer` (fairlearn post-processing) learns
  group-specific thresholds so the constrained metric (equalized odds on sex) improves. It is a
  post-processing method: it only moves decision thresholds, does not change the model or features,
  and has no probability score anymore (`roc_auc` n/a). Here accuracy drops 0.735 vs 0.745,
  sex EO goes 0.125 → 0.075 and sex DP 0.087 → 0.003, while the unconstrained age EO stays 0.183.
  Pre-processing (reweighting/resampling) or in-processing (`ExponentiatedGradient`) are alternative
  points in the same trade-off space.
- **SHAP vs LIME**: SHAP gives additive per-feature attributions grounded in Shapley values with a
  consistent baseline; for a linear model on transformed features (`LinearExplainer`) it is exact in
  log-odds and fast. LIME fits local surrogate models by perturbing inputs — model-agnostic but
  stochastic and less consistent. We use SHAP because the model is a linear pipeline and we want
  reproducible global + local explanations.
- **Global vs local explanations**: global = mean absolute SHAP across the test set (which features
  drive the model overall); local = one applicant's top positive contributions, turned into
  human-readable reason codes for declines. Reason codes are explanations of model behaviour, not
  the exhaustive decision rule.
- **Model card as governance evidence**: structured markdown card combining MLflow metadata (run,
  version, owner, features), held-out metrics, fairness tables, SHAP summary, limitations and
  evidence mapping. It is generated from code and saved results, never hand-written numbers.
- **Evidence in the ontology graph**: an `Evidence` node is an artifact (type, path, timestamp, git
  SHA) attached to a `ModelVersion` (`ABOUT`) and to obligations it supports (`SATISFIES`). The gap
  query is simply "obligations with no incoming `SATISFIES` from `Evidence`", so adding evidence
  mechanically changes the gap report. Mapping to Arts. 10, 13, 15 is illustrative educational
  mapping, not a legal compliance determination.

### Decisions

| Decision | Why |
|---|---|
| Fairlearn `MetricFrame` + registered `v2` unawareness model | Concrete comparison of fairness definitions and proxy effect; lineage stays truthful (v2 has 21 features) |
| Positive label = declined (`defaulted=1`), threshold 0.5 | Matches the Phase 4 label and makes selection rate explicitly the decline rate |
| `ThresholdOptimizer` evaluated but not registered | Post-processing wrapper has no probability score and needs sensitive features at predict time; report it as trade-off candidate |
| SHAP `LinearExplainer` on transformed features, sum one-hot back to input columns | Exact for logistic regression; reason codes readable in original feature names; fast and deterministic |
| Log `features` JSON param on new MLflow runs and read it in catalog export | Catalog lineage must reflect the 21 features actually used by v2, not the whole 24-feature service |
| Model card saved per registered model version, SHAP JSON per version, report per run | Satisfies "per model version" and gives each Evidence node a stable file path |
| Stable Evidence ids (`evidence:<type>:<model_version>`) + `MERGE` | Re-running `make report` updates timestamps/paths without duplicating nodes or edges |
| Added dependencies `fairlearn 0.15.0`, `shap 0.54.1` | Required by SPEC Phase 6; pinned in `uv.lock` |
| Skipped exponentiated gradient/algebraic pre-processing and UI plots | Phase scope is metrics, one mitigation, SHAP and cards; text/table artifacts are enough for the portfolio |

### Mistakes / gotchas

- **SHAP one-hot naming**: sklearn `ColumnTransformer` names one-hot columns like
  `cat__application_features__checking_account_A14` (underscore suffix, not `=`). A naive parser
  left each category as a separate feature and reason codes showed `n/a` values. Fix: match each
  transformed name back to the original input column and sum its one-hot SHAP columns; tests assert
  the aggregated columns.
- **`ThresholdOptimizer.predict` uses randomness for ties**: two runs gave different mitigated
  metrics until we passed `random_state=SEED` to `predict`. Pass a seed whenever results are saved.
- **New MLflow versions and catalog lineage**: `make catalog` originally took features from the
  `feature_service` param only, which would claim v2 uses the protected columns. Now runs can log a
  `features` JSON param (catalog falls back to the service for old runs); `make report` syncs the
  catalog first so v2 is cataloged with its 21 features.
- **Integration tests wipe the graph**: after `make test-int`, restore with
  `make ingest && make extract && make embed && make catalog && make report` (extract/embed hit cache).
- **MLflow artifact downloads** on each `runs:/...` load are noisy but fine locally; tests never
  load real MLflow models.

### Results (saved run `evals/results/phase6-20261221T152113Z.{json,md}`, seed 42, 200 test rows)

| variant | accuracy | roc_auc | precision | recall | DP diff age | EO diff age | DP diff sex | EO diff sex |
|---|---|---|---|---|---|---|---|---|
| baseline v1 (24 features) | 0.745 | 0.806 | 0.554 | 0.767 | 0.206 | 0.167 | 0.087 | 0.125 |
| unawareness v2 (21 features) | 0.740 | 0.800 | 0.545 | 0.800 | 0.174 | 0.183 | 0.051 | 0.075 |
| ThresholdOptimizer (EO sex) | 0.735 | n/a | 0.539 | 0.800 | 0.186 | 0.183 | 0.003 | 0.075 |

Global top SHAP features for v1: `checking_account` (0.643),
`purpose` (0.359), `savings_account` (0.352), `credit_history` (0.351), `credit_amount` (0.326).
Local example (baseline, applicant `A-0002`, predicted decline probability 0.738): credit duration
48 months (+0.71), personal status/sex code A92 (+0.37), credit amount 5951 DM (+0.34).

Graph after `make report`: 6 `Evidence` nodes, 6 `ABOUT` edges, 56 `SATISFIES` edges; 14 of 48
extracted obligations now have evidence (Arts. 10: 4/4, 13: 2/2, 15: 8/8), 34 remain without
evidence. `make catalog` now lists `govgraph_credit_scoring:v2` with 21 personal-data features.

### Cheat-sheet

```bash
make report        # train/register unawareness variant once, evaluate all versions, write cards, load Evidence
make catalog       # export all registered versions + lineage (including v2 with 21 features)
uv run pytest tests/test_fairness.py tests/test_explain.py tests/test_model_card.py -q
uv run pytest tests/integration/test_evidence.py -q   # needs make up; wipes graph
```

```cypher
// Gap query: obligations without evidence
MATCH (o:Obligation)
WHERE NOT (o)<-[:SATISFIES]-(:Evidence)
RETURN count(o) AS obligations_without_evidence;

// Evidence supporting Article 15 obligations
MATCH (e:Evidence)-[:SATISFIES]->(o:Obligation)<-[:DEFINES]-(a:Article {number: 15})
RETURN DISTINCT e.type AS evidence_type, e.path AS path, collect(DISTINCT o.id) AS obligations;

// Evidence attached to each model version
MATCH (e:Evidence)-[:ABOUT]->(m:ModelVersion)
RETURN m.id, e.type, e.path ORDER BY m.id, e.type;
```

```text
Fairness metrics quick reference (positive = declined):
  selection_rate = P(y_pred = 1 | group)
  TPR = P(y_pred = 1 | y_true = 1, group)   FPR = P(y_pred = 1 | y_true = 0, group)
  demographic_parity_difference = max_g selection_rate - min_g selection_rate
  equalized_odds_difference = max(|TPR_g - TPR_h|, |FPR_g - FPR_h|)
```

## Phase 7 — Audit trail & human oversight (2026-12-22)

### What we built and why

1. **Append-only hash-chained log** (`src/govgraph/audit/chain.py`): SQLite table `audit_log`
   with `seq`, `decision_id`, `kind` (`decision`/`review`), `recorded_at`, `prev_hash`,
   `entry_hash`, `payload` (canonical JSON). `entry_hash = sha256(canonical_json(entry incl.
   prev_hash))`, first entry links to `GENESIS_HASH = 64 zeros`. Single-writer append uses
   `BEGIN IMMEDIATE` so concurrent requests cannot fork the chain. SQLite triggers reject
   `UPDATE`/`DELETE` on the table. `verify_chain(db_path)` recomputes and validates seq, links and
   hashes; CLI `python -m govgraph.audit.chain [db]` exits non-zero on tampering.
2. **Scoring service** (`src/govgraph/audit/service.py`): resolves the registered model version
   from MLflow (default latest, or `v1`/`v2`/full id), fetches the model's feature service from
   Feast's **online** store, records each feature's **value + source event timestamp** from the
   Feast proto, computes score and local SHAP reason codes, applies the borderline policy
   (`|score - threshold| <= 0.05` -> `outcome = pending_review`, while `model_outcome` keeps the
   threshold result), appends the decision to the chain and writes the derived `Decision` node to
   Neo4j (`(:Decision)-[:MADE_BY]->(:ModelVersion)`, `auditSeq`, `auditHash`).
3. **Human review** (`/review/{id}`): only decisions routed to review and not yet reviewed can be
   acted on. `approve` keeps `model_outcome`; `override` requires explicit `approved`/`declined`.
   The action is appended as a second chain entry (`kind='review'`) and written to Neo4j as
   `(:Decision)-[:REVIEWED_BY {action, outcome, timestamp, note}]->(:Person)`, updating the
   decision's final outcome. A second review returns 409.
4. **API** (`src/govgraph/api/app.py`): FastAPI `POST /score`, `GET /review/queue`,
   `POST /review/{id}`, `GET /audit/{id}` with pydantic v2 request/response models.
   `GET /audit/{id}` returns the decision inputs (feature snapshot), model version, score/threshold,
   reason codes, chain entries, review history, current outcome and whole-chain verification.
5. **Graph queries** (`src/govgraph/graph/cypher/phase7_oversight.cypher`): pending review queue,
   decision detail with reviewer, reviewed/overridden decisions, outcome breakdown per model
   version. Constraints for `Decision.id` and `Person.id` added in `graph/schema.py`.
6. **Demo/report** (`src/govgraph/audit/demo.py`, `make audit-demo`): runs the real HTTP API against
   the real MLflow model, Feast online store and Neo4j, then saves
   `evals/results/phase7-<ts>.{json,md}` including a tamper check on a copy of the demo DB.

### Concepts

- **Art. 12 — record-keeping** (Regulation (EU) 2024/1689, ingested text): Art. 12(1) says
  high-risk AI systems "shall technically allow for the automatic recording of events (logs) over
  the lifetime of the system"; Art. 12(2) requires logging relevant for (a) risk/substantial
  modification, (b) post-market monitoring and (c) monitoring of operation. Our log records
  timestamp, inputs, model version, score, threshold, explanation and review actions, supporting
  evidence for those traceability goals. Be careful: Art. 12(3)'s minimum content list is
  specifically "for high-risk AI systems referred to in point 1 (a) of Annex III" (remote
  biometric identification), not credit scoring (Annex III 5(b)); don't claim it applies here.
- **Art. 14 — human oversight** (ingested text): Art. 14(1) requires systems designed so they can
  be "effectively overseen by natural persons"; Art. 14(3) says measures are commensurate with
  risk/autonomy; Art. 14(4)(b) mentions automation bias, (c) correctly interpreting output and
  (d) deciding "to otherwise disregard, override or reverse the output". Our borderline queue,
  recorded `model_outcome` vs human `outcome`, reason codes and override note are supporting
  mechanisms for this oversight in the toy scenario; a 0.45–0.55 band is a simplified policy, not
  a complete Art. 14 compliance programme.
- **Art. 86 — right to explanation** (ingested text): Art. 86(1) gives affected persons subject to
  certain Annex III decisions producing legal or similarly significant effects a right to obtain
  from the deployer "clear and meaningful explanations of the role of the AI system in the
  decision-making procedure and the main elements of the decision taken". Our `/audit/{id}`
  reconstructs the model version, input snapshot and SHAP-based reason codes supporting that
  explanation; reason codes are model-behaviour summaries, not the full decision procedure.
- **GDPR Art. 22**: the GDPR text was **not ingested** in this repo, so treat this as background
  only, not a citation from source: commonly summarised as a right not to be subject to decisions
  based solely on automated processing with legal/similarly significant effects, with safeguards
  such as human intervention, expressing a view and contesting the decision. Our human review
  queue + audit log show the kind of safeguards one can implement, without claiming compliance.
- **Hash chain / tamper-evident vs tamper-proof**: changing one byte of a past payload changes its
  `entry_hash`; changing that hash breaks the `prev_hash` link of the next entry, so an attacker
  must rewrite the whole suffix (and recompute all hashes). Append-only triggers block normal
  SQL UPDATE/DELETE, but anyone with DB-file write access can drop triggers or edit the file.
  Tamper-evident means we can **detect** changes, not that we can **prevent** them; truncating the
  tail or rewriting from an old snapshot also needs an external anchor (published head hash /
  WORM copy) to detect. In Phase 9 each canonical JSON entry maps to a write-once S3 object with
  Object Lock (compliance mode) + versioning, and the head hash should be pinned outside the
  database; access control and backups are separate controls.
- **Append-only review events**: both decision and review actions are entries in the same chain;
  review entries reference `decision_id`, so `/audit/{id}` can rebuild the history even if the
  graph copy is stale. The Neo4j `Decision`/`Person` view is derived; the chain is the source of
  truth.
- **Serving vs training SHAP background**: `shap.LinearExplainer` uses its background dataset as
  the reference. With a single serving row as background, SHAP returns zeros (the row is compared
  with itself). We added `local_shap_contributions` with a fixed zero baseline in transformed
  feature space for serving, while Phase 6 batch/global explanations keep the test-set background
  (so Phase 6 saved numbers stay reproducible). This is a useful reminder that explanations are
  relative to a chosen baseline.
- **Online store vs offline point-in-time snapshot**: `/score` reads the Feast online store, which
  holds the latest materialised feature row per entity. Offline test-set scores in Phase 6 use
  point-in-time features as of each application timestamp, so an applicant's score at serving can
  differ from their Phase 6 test score (e.g. A-0006 offline ~0.50 vs online 0.552). The API logs
  the actual serving snapshot with source event timestamps, so the decision remains reconstructable.

### Decisions

| Decision | Why |
|---|---|
| SQLite table + canonical JSON payload + chain over all columns | Local, zero new service/dependency, easy to test; canonical JSON maps directly to S3 Object Lock objects later |
| SQLite `BEFORE UPDATE/DELETE` triggers + `BEGIN IMMEDIATE` | Guard append-only use and serialize concurrent writers; tests simulate a privileged attacker dropping a trigger to tamper |
| One `decision_id` UUID per score = request/decision id | `/review/{id}` and `/audit/{id}` use the same id; chain entries (decision + review) share it |
| Borderline band `|score - 0.5| <= 0.05` -> `pending_review` | Concrete oversight policy; `model_outcome` is still recorded separately so audit shows model vs human outcome |
| `approve` keeps `model_outcome`; `override` requires explicit outcome | Prevents ambiguous review records; reject second review with 409 to keep one-finished-review invariant (history still in chain) |
| Feature snapshot stored with source event timestamp from Feast proto | Reconstruct inputs as served, not only values; Feast online response exposes event timestamps in `response.proto.results` |
| Review + decision in one hash chain; Neo4j `Decision`/`Person` derived | Single tamper-evident audit source; graph supports questions/agent in Phase 8 |
| `local_shap_contributions` with zero transformed baseline for serving | Fixes single-row all-zero SHAP without changing Phase 6 saved results |
| Promoted `fastapi`/`uvicorn` to direct deps, no new test dependency | They were already installed via Feast and required by SPEC stack; API tests use a real uvicorn thread + stdlib `urllib` |

### Mistakes / gotchas

- **Single-row SHAP was all zeros**: `shap_contributions` with `LinearExplainer(classifier,
  transformed)` used the single input as background. Serving reason codes were empty until we added
  `local_shap_contributions` with a zero baseline; a unit test asserts nonzero values for one row.
- **Offline vs online scores**: the first demo picked A-0006 from Phase 6 offline scores as the
  borderline case, but at serving it scored 0.552 (outside 0.45–0.55) because the online store has
  the latest materialised month. The demo now uses A-0022 (online score 0.503, declined -> human
  override approved).
- **Tamper test expectation**: flipping payload bytes breaks `entry_hash` of that entry; the next
  entry's `prev_hash` still points to the stored (unchanged) hash. The `prev_hash` link breaks when
  the attacker also rewrites the tampered entry's hash or deletes/reorders rows. Tests cover both
  cases.
- **Integration tests wipe the graph**: as before, rerun `make ingest && make extract && make embed
  && make catalog && make report` after `make test-int` if you want the full graph back.
- **Neo4j write partial state**: chain append happens before the graph write; if Neo4j is down the
  decision/review is already in the chain (source of truth) while the derived graph is stale. We
  follow up with `graph_synced=false` + idempotent `sync_graph_from_audit` replay (`make sync-graph`);
  a transactional outbox is the production next step.

### Results (saved run `evals/results/phase7-20261222T130653Z.{json,md}`, Git SHA `5531fec-dirty`)

Demo via real HTTP API (`make api` app), MLflow `govgraph_credit_scoring:v2`, threshold 0.5,
review margin ±0.05:

| applicant | score | model outcome | outcome | routed to review | chain seq |
|---|---|---|---|---|---|
| A-0022 | 0.503 | declined | pending_review -> approved (alice, override, note "Income documentation verified") | yes | 1 (decision) + 4 (review) |
| A-0012 | 0.935 | declined | declined | no | 2 |
| A-0009 | 0.025 | approved | approved | no | 3 |

- `/audit/{id}` for the borderline decision reconstructed 21 features with source event timestamps
  (e.g. `checking_account = A11`, `credit_amount = 2647` at `2025-05-16T08:11:26+00:00`), model
  version `govgraph_credit_scoring:v2`, score 0.503, 3 reason codes (top: checking account A11
  +0.60, housing A151 +0.54, telephone A191 +0.15 toward decline in log-odds), both chain entries
  with hashes, one review, `current_outcome=approved`, `chain.ok=true`.
- Whole-chain verification: 4 entries, `ok=true`, head hash
  `24d9aa07fd45beb91d44c80d148e96071b3f2102855b4e462a0ac6d3aeafc7f6`.
- Tamper check on a copy with applicant id flipped in seq 1: `ok=false`,
  `first_bad_seq=1`, error `seq 1: entry_hash does not match entry content`.
- Neo4j after demo: 3 `Decision` nodes for the run, 1 `Person` node (`alice`),
  `REVIEWED_BY` with override/outcome/note; pending review queue empty after review.
- Tests: `tests/test_audit_chain.py`, `tests/test_audit_service.py`, `tests/test_api.py` (real
  uvicorn + HTTP, stubbed model/features), `tests/integration/test_oversight_graph.py` (Neo4j +
  all Phase 7 Cypher queries).

### Follow-up hardening: graph reconciliation and data provenance

Two known risks were addressed after the Phase 7 demo while keeping the chain as the single source
of truth:

1. **Derived graph can lag the audit log.** `DecisionService` now projects to Neo4j through
   `_graph_write`, which catches Neo4j driver/server errors, logs a warning, and returns
   `graph_synced=false` instead of failing the request after the chain commit. `/score` and
   `/review/{id}` expose that boolean. `sync_graph_from_audit()` verifies the hash chain first,
   then replays decision and review entries in `seq` order using the existing idempotent `MERGE`
   statements (`make sync-graph`). It is safe to run repeatedly; review replay restores both the
   final outcome and the `REVIEWED_BY` edge. Limit: the graph stays stale until replay runs; a
   transactional outbox/worker is the AWS/production upgrade.
2. **Snapshots contain raw credit attributes.** Only public or synthetic data is allowed in this
   lab. `build_definitions` tags the `credit_scoring_v1` feature service with
   `govgraph.data_provenance=public-or-synthetic`, and `load_model_bundle` calls
   `require_allowed_data_provenance` before serving: a missing/unknown/real tag raises
   `DataPolicyError` (HTTP 503 via `/score`). This is a policy tripwire, not technical detection of
   real data; it must be paired with process controls. `/audit/{id}` stays an unauthenticated demo
   endpoint and exposes the raw snapshot, so real personal data is never permitted here. For a real
   deployment: pseudonymous ids, role-based access, encryption/KMS, retention policy and
   crypto-shredding are Phase 9+ concerns.

Tests for the follow-up: guard unit test + Neo4j-outage unit test in `tests/test_audit_service.py`,
and idempotent replay integration test `test_sync_graph_from_audit_replays_chain_idempotently`.
`make test` passes with 83 tests, `make lint` passes. Re-ran `make audit-demo` after hardening
(`evals/results/phase7-20261222T170030Z.{json,md}`): same scores/outcomes, `graph_synced=true` on all
responses, chain verified, tamper copy failed at seq 1.

### Cheat-sheet

```bash
make api                 # uvicorn govgraph.api.app:app on 127.0.0.1:8000
make audit-demo          # full demo -> evals/results/phase7-<ts>.{json,md}
make sync-graph          # replay verified audit chain into Neo4j (idempotent repair)
make sync-graph AUDIT_DB=data/audit/phase7_demo.db   # same for the demo database
uv run python -m govgraph.audit.chain data/audit/phase7_demo.db   # verify chain (exit 1 if bad)
uv run pytest tests/test_audit_chain.py tests/test_audit_service.py tests/test_api.py -q
uv run pytest tests/integration/test_oversight_graph.py -q        # needs make up; wipes graph
```

```bash
# score
curl -s -X POST http://127.0.0.1:8000/score \
  -H 'Content-Type: application/json' \
  -d '{"applicant_id":"A-0022","model_version":"v2"}'
# review queue and action
curl -s http://127.0.0.1:8000/review/queue
curl -s -X POST http://127.0.0.1:8000/review/<decision_id> \
  -H 'Content-Type: application/json' \
  -d '{"reviewer":"alice","action":"override","outcome":"approved","note":"Income verified"}'
# reconstruct
curl -s http://127.0.0.1:8000/audit/<decision_id>
```

```sql
-- SQLite inspection (read-only)
SELECT seq, decision_id, kind, recorded_at, substr(entry_hash, 1, 12) AS hash
FROM audit_log ORDER BY seq;
```

```cypher
// Pending human review queue (phase7_oversight.cypher)
MATCH (d:Decision)
WHERE d.routedToReview = true AND d.outcome = 'pending_review'
  AND NOT (d)-[:REVIEWED_BY]->(:Person)
RETURN d.id, d.applicantId, d.score, d.reasonCodes ORDER BY d.createdAt;

// Who reviewed/overrode a decision
MATCH (d:Decision)-[r:REVIEWED_BY]->(p:Person)
RETURN d.id, d.applicantId, d.modelOutcome, r.action, r.outcome, p.name, r.note;
```

---

## Phase 8 — LangGraph governance copilot (2026-12-22)

### What we built and why

The copilot turns the separate Phase 3 retrievers, lineage graph, audit log and gap query into one
governed assistant behind `POST /ask`. LangGraph earns its place through explicit routing,
checkpointed threads and a human-in-the-loop interrupt, while keeping every tool read-only and every
answer traceable.

### Concepts

- **Router instead of one giant prompt**: a cheap LLM classification chooses `regulatory`,
  `structured`, `decision`, `gap` or `write_request`. Each tool has a narrow contract and returns
  `AgentSource` items with a stable `label()` (`Art. 14`, `decision <uuid>`, `row 1`). Smaller
  prompts are cheaper and easier to evaluate than a mega-prompt trying to do retrieval, Cypher and
  audit reconstruction at once.
- **Grounding check**: split the answer into claims/sentences; each claim needs at least one
  bracket citation whose label matches a retrieved source (article variants like `[Art. 14.1]`
  resolve to `Art. 14`). If not, retry once with the violations; otherwise replace the answer with
  `Not found in the provided sources.` and set `grounded=false`.
- **Untrusted retrieved text / prompt injection**: sources are wrapped in `SOURCE [...]` blocks,
  the system prompt says to treat them as untrusted data, and sentences matching injection patterns
  are replaced with `[untrusted instruction removed]`. Grounding prevents "PWNED" from surviving
  unless a source label actually supports it.
- **HITL and least privilege**: write requests hit `interrupt()` before any execution. There are no
  write tools; resuming records the approval decision and returns a policy source. Read-only
  Cypher is still validated by `validate_cypher` before execution.
- **Guardrails**: local deterministic PII/denied-topic rules always run; managed Bedrock
  Guardrails plug in behind the same `Guardrail` protocol when configured.
- **Tracing**: a ContextVar collects every `LLMClient.complete` call inside a node, so each
  `TraceStep` carries node latency, model id and input/output tokens.
- **Checkpointer**: `InMemorySaver` keeps paused threads in process memory for the demo.

### Decisions

- Local guardrail + optional Bedrock adapter (approved after the AWS account SCP denied
  `bedrock:ListGuardrails`); documented as an account constraint, not a code failure.
- Text2Cypher gets one self-correction retry on zero rows/errors, still read-only validated.
- Structured tool caps rows at 10 and renders article rows as `Article N: ...`.
- Decision tool reconstructs audit history and exposes review entries as separate sources.
- `InMemorySaver` instead of adding a SQLite checkpointer dependency; state loss on restart is a
  documented lab limit.

### Mistakes / gotchas

- LangGraph `interrupt()` resumes by re-executing the whole node; first invoke returns
  `__interrupt__` with the pending action and an empty answer.
- Initial grounded-answer checking rejected `[Art. 14.1]` and `[review <uuid>:review:4]` because
  only exact labels were accepted; fixed with article-variant resolution and review-prefix matching.
- `Not found ... [Art. 6]` passed an early grounding check because it had citations; we now
  normalize abstentions. Also every sentence, including policy text, needs its own citation to pass
  the sentence-level check.
- Nova Lite sometimes returns only citation labels or abstains on terse structured rows; saved eval
  reflects this honestly (aggregation relevant 0.000 despite retrieval recall 0.688).
- Importing the agent via `govgraph.audit.service` pulls in MLflow; harmless warning in CLI output.

### Results (saved run `evals/results/phase8-20261222T182458Z.{json,md}`, Git SHA `32c8eb6-dirty`)

- Full golden set (32 questions, 27 regulatory / 5 structured): recall@5 0.592, MRR 0.756,
  faithful 0.969, relevant 0.531, grounded 0.969, 0 failed queries.
- Compared with Phase 3 baseline: better MRR/relevance than text2cypher and graphrag overall, but
  hybrid still has higher recall (0.660 vs 0.592) and relevant (0.656 vs 0.531).
- Agent cases: `lin-01` (personal-data lineage), `dec-01` (A-0022 audit + human review) and
  `gap-01` (34 obligations without evidence across Arts. 6, 8, 9, 11, 12, 14) all pass.
- Prompt injection case passes: source instruction flagged and masked, not followed, no prompt
  leakage, grounded. Local guardrail blocks PII/denied topics; output PII redacted. HITL interrupt
  and resume with approval pass.
- Tests: `tests/test_agent.py` (unit, scripted/fake LLM) and
  `tests/integration/test_agent_graph.py` (real Neo4j, non-destructive cleanup); `make test` 95
  passed.

### Cheat-sheet

```bash
make agent-eval          # full golden set + agent cases -> evals/results/phase8-<ts>.{json,md}
make test                # unit tests; no Docker/LLM
uv run pytest tests/integration/test_agent_graph.py -q   # non-destructive integration test
make api                 # /ask and /ask/{thread_id}/resume
```

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What does Article 14 require for high-risk AI systems?"}'
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Approve the pending review for applicant A-0022"}'
curl -s -X POST http://127.0.0.1:8000/ask/<thread_id>/resume \
  -H 'Content-Type: application/json' \
  -d '{"approval":{"approved":true,"reviewer":"alice"}}'
```

**Q&A material**: why route instead of one giant prompt, grounding vs citations, prompt-injection
defense at retrieval time, HITL interrupt/resume semantics, least-privilege read-only Cypher, and
the limits of local vs managed guardrails.
