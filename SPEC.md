# GovGraph Lab — Specification

> Educational project. Not legal advice. No claim of regulatory compliance.

## 1. Purpose

Learn, by building, three areas that are usually weak spots for AI engineers moving into architect roles:

| # | Learning area | What "learned" means here |
|---|---------------|---------------------------|
| A | **GraphRAG / Neo4j** | Build a KG from text, design the ontology, implement vector, hybrid and graph retrieval, and *measure* when the graph beats plain RAG |
| B | **AI governance** | Fairness testing, explainability, audit trail, human oversight, and mapping all of it to EU AI Act / GDPR / NIST AI RMF obligations |
| C | **Feature stores, ontologies, data catalogs** | Point-in-time correct features, train/serve consistency, metadata + lineage that connects datasets → features → models → decisions |

Secondary deliverables: a portfolio-quality repo, `docs/INTERVIEW_NOTES.md`, practical Bedrock + AWS deployment experience.

## 2. Scenario

A fictional bank runs a **credit-scoring model**. Creditworthiness assessment of natural persons is a **high-risk** use case under the EU AI Act (Annex III), so we must show evidence for obligations such as risk management (Art. 9), data governance (Art. 10), technical documentation (Art. 11), record-keeping (Art. 12), transparency (Art. 13), human oversight (Art. 14) and accuracy/robustness (Art. 15), plus GDPR Art. 22 (automated individual decisions).

The system has two halves that meet in one graph:

1. **Governed ML pipeline**: feature store → model → scoring API with explanations, fairness reports and an audit trail.
2. **Governance copilot**: a GraphRAG assistant that answers compliance/audit questions over the **regulatory KG** *and* the **operational/lineage KG** of our own system, with citations.

### Example questions the copilot must handle (these seed the eval set)

| Type | Question |
|------|----------|
| Single-hop | "What does Art. 14 require regarding human oversight?" |
| Multi-hop | "Which obligations apply to our credit model, and what evidence do we have for each?" |
| Lineage | "Which features used by model v3 are flagged as personal data, and who owns their source datasets?" |
| Decision | "Why was application `A-1042` declined? Was a human involved?" |
| Comparison | "Did fairness metrics regress between model v2 and v3 for age groups?" |
| Gap analysis | "Which high-risk obligations currently have no evidence attached?" |
| Global | "Summarise the main themes of the high-risk requirements chapter." |

## 3. Scope

**In**: public/synthetic data, local-first development, Bedrock for LLM/embeddings, optional AWS deployment.
**Out**: real customer data, production-grade security hardening, UI polish (use Neo4j Browser, Swagger UI, MLflow UI; a minimal UI is optional at the end), multi-tenancy.

## 4. Architecture

```
 Regulatory docs (EU AI Act, GDPR, NIST AI RMF)         German Credit + synthetic history
          │ parse / chunk by article                              │
          ▼                                                       ▼
   LLM extraction (schema-constrained)                    Feast (offline/online)
          │                                                       │
          ▼                                                       ▼
 ┌───────────────────────────── Neo4j ─────────────────────────────┐        MLflow
 │ Regulatory KG: Regulation→Article→Obligation→RiskCategory       │◄──── (runs, registry)
 │ Operational KG: AISystem→ModelVersion→Feature→Dataset→Owner     │
 │                 Evidence, Decision, Control                      │
 │ Indexes: vector (chunks/obligations), fulltext, constraints     │
 └─────────────────────────────────────────────────────────────────┘
          ▲                    ▲                          ▲
   retrieval strategies   audit log (hash-chained)   fairness / SHAP / model card
   A vector  B hybrid                 ▲                          │
   C GraphRAG  D Text2Cypher          │                          ▼
          ▲                           │                  Evidence nodes in graph
          └──────── Governance copilot (LangGraph, Phase 8) ─────┘
                                │
                      FastAPI: /ask /score /explain/{id} /audit/{id}
```

## 5. Stack and rationale

| Concern | Choice | Why | Compare later with |
|---------|--------|-----|--------------------|
| Language/tooling | Python 3.12, `uv`, ruff, pytest | Fast, reproducible | — |
| Graph DB | **Neo4j** (Docker local; AuraDB in cloud) | Vector index + Cypher + GDS in one engine; market-standard for GraphRAG | Amazon Neptune |
| KG + retrievers | `neo4j-graphrag` (KG builder pipeline, Vector/Hybrid/VectorCypher/Text2Cypher retrievers) plus our own thin wrappers | Official, small, readable, shows the mechanics | LangChain `LLMGraphTransformer`, LlamaIndex PropertyGraphIndex, Microsoft GraphRAG |
| LLM | **Bedrock Converse API**; cheaper model for extraction, stronger for answers | Practise Bedrock; uniform API across models | Local Ollama (offline dev) |
| Embeddings | **Titan Text Embeddings V2** on Bedrock | Cheap, configurable dims | Cohere Embed, open-source `bge-m3` (embedding-model evaluation exercise) |
| Orchestration | Plain Python first; **LangGraph from Phase 8** | Understand retrieval mechanics before adding orchestration; LangGraph earns its place with routing, checkpointing, HITL | — |
| Feature store | **Feast** (file/parquet offline + SQLite online → S3 + DynamoDB in cloud) | Open-source, concepts transfer | SageMaker Feature Store |
| ML | scikit-learn / LightGBM; **MLflow** tracking + model registry | Simple model, focus on governance around it | — |
| Governance | **Fairlearn**, **SHAP**, generated model card | Standard tooling for bias + explainability | AIF360, Evidently |
| Catalog | Feast registry + metadata modelled in Neo4j; optional **OpenMetadata** (compose profile `catalog`) | Learn the concepts first; then see a real catalog tool | AWS Glue Data Catalog, DataHub |
| Ontology | Turtle/OWL file (Protégé) mapped to Neo4j labels/relations; optional `n10s` (neosemantics) for RDF import + SHACL | Learn ontology vs property-graph schema | — |
| API | FastAPI | — | — |
| Guardrails | Bedrock Guardrails (PII, denied topics) + own grounding/citation check | — | — |
| IaC (Phase 9) | AWS CDK (TypeScript) **or** Terraform — decide with the human in Phase 9 | — | — |

Models and Bedrock region: configured via env (`AWS_REGION`, `BEDROCK_LLM_MODEL_ID`, `BEDROCK_EXTRACT_MODEL_ID`, `BEDROCK_EMBED_MODEL_ID`). Use an EU region; verify model availability and access in that region.

## 6. Ontology v0 (starting proposal; refine in Phase 2)

Regulatory layer (from text):
- `Regulation`, `Chapter`, `Article`, `Recital`, `Annex`
- `Obligation` (text, modality: MUST/SHOULD, subject role, condition)
- `RiskCategory` (prohibited, high-risk, limited, minimal)
- `Role` (provider, deployer, authority, data subject)
- `Concept` (e.g. "human oversight", "bias", "logging")

Operational layer (from our pipeline):
- `AISystem`, `ModelVersion`, `Dataset`, `Column`, `Feature`, `FeatureView`
- `Evidence` (type: fairness_report, model_card, test_result, audit_log, doc), `Control`
- `Decision` (application id, score, outcome, timestamp), `Person`/`Team` (owner, reviewer)

Key relations:
```
(Article)-[:DEFINES]->(Obligation)       (Obligation)-[:APPLIES_TO]->(RiskCategory)
(Obligation)-[:ADDRESSES]->(Concept)     (Article)-[:REFERENCES]->(Article|Annex)
(AISystem)-[:CLASSIFIED_AS]->(RiskCategory)
(ModelVersion)-[:VERSION_OF]->(AISystem) (ModelVersion)-[:TRAINED_ON]->(Dataset)
(ModelVersion)-[:USES_FEATURE]->(Feature) (Feature)-[:DERIVED_FROM]->(Column)-[:IN]->(Dataset)
(Dataset)-[:OWNED_BY]->(Team)            (Column|Feature)-[:CLASSIFIED_AS]->(DataClass)  // e.g. PERSONAL, SPECIAL_CATEGORY
(Evidence)-[:SATISFIES]->(Obligation)    (Evidence)-[:ABOUT]->(ModelVersion|Dataset)
(Decision)-[:MADE_BY]->(ModelVersion)    (Decision)-[:REVIEWED_BY]->(Person)
```
Every edge produced by extraction has `source`, `chunk_id`, `run_id`, `model_id`.

## 7. Data

- **Tabular**: UCI *Statlog (German Credit Data)*, 1,000 rows. It includes age, sex-related and foreign-worker attributes, which makes it a standard fairness case study. It is small and dated; treat it as a teaching dataset.
  - It has **no timestamps or entity ids**. Add `applicant_id` and `event_timestamp` synthetically, and generate a **synthetic behavioural history** table (e.g. monthly balances/transactions per applicant, seeded) so Feast point-in-time joins are meaningful. Document the generator and seed in `data/SOURCES.md`.
- **Regulatory text**: EU AI Act (Regulation (EU) 2024/1689) and GDPR (Regulation (EU) 2016/679) from EUR-Lex; NIST AI RMF 1.0 (public). Download with a script, record URL/date/checksum. Do not hand-edit source texts.
- Verify the current application dates and any amendments to the AI Act before writing them in docs; do not hardcode timelines from memory.

## 8. Phases

Effort: S ≈ one session, M ≈ 2–3 sessions, L ≈ 4+.

### Phase 0 — Scaffold & infra (S)
**Tasks**: repo, `uv` project, ruff/pytest, `docker-compose.yml` (Neo4j with APOC; MLflow with local file/SQLite backend), Makefile, GitHub Actions (lint + unit tests), `.env.example`, `LLMClient`/`Embedder` interfaces with `BedrockClient` and `FakeClient`, **Bedrock smoke test** (one Converse call + one embedding) using an AWS profile.
**Done when**: `make up && make test` works from a clean clone; smoke test script prints a completion and an embedding dimension.
**Explain**: Converse API vs InvokeModel; why LLM access sits behind an interface.

### Phase 1 — Graph fundamentals, no LLM (S–M)
**Tasks**: parse the EU AI Act into `Regulation → Chapter → Article` (+ Annex III points) deterministically; load with constraints and indexes; explore in Neo4j Browser; write 15+ Cypher queries (paths, aggregations, `OPTIONAL MATCH`, `WITH`, `UNWIND`, variable-length paths).
**Done when**: structure loads idempotently (`MERGE`); `docs/LEARNING_LOG.md` has a Cypher cheat-sheet; tests assert counts of articles/chapters.
**Explain**: property graph vs RDF; labels, relationships, properties; when a graph model fits.

### Phase 2 — Ontology & KG extraction (M)
**Tasks**: design `ontology/govgraph.ttl` (Protégé optional) and map it to the Neo4j schema (constraints); LLM extraction of `Obligation`, `Role`, `Concept`, cross-references for Arts. 6 and 8–15 and Annex III using **pydantic-constrained JSON output**; entity resolution (normalise roles/concepts, dedupe); provenance on all edges; disk cache for LLM calls; manual precision check on a random sample of 30 extracted obligations.
**Done when**: re-running with the cache is deterministic and free; ≥ 80% of the sampled obligations are judged correct, with the review table committed in `docs/`; every obligation links to its article and source text.
**Explain**: ontology vs schema vs taxonomy; why constrain extraction; entity-resolution trade-offs; cost of KG construction.

### Phase 3 — Retrieval strategies & evaluation (M–L)
**Tasks**: embeddings (Titan V2), vector + fulltext indexes; implement **A** vector-only, **B** hybrid (vector + BM25 with RRF), **C** GraphRAG (vector seed → Cypher expansion over `REFERENCES/DEFINES/ADDRESSES`), **D** Text2Cypher (read-only, validated); build a **golden set of ≥ 30 questions** (single-hop, multi-hop, aggregation, global) with expected articles/obligations; evaluate retrieval (recall@k, MRR) and answers (faithfulness, answer relevancy; RAGAS or custom LLM-judge calibrated on a human-labelled subset); stretch: GDS Leiden communities + community summaries for "global" questions (Microsoft-style).
**Done when**: `make eval` produces a report comparing A/B/C/D per question type, with a written conclusion of when the graph helps and when it does not.
**Explain**: HNSW basics, RRF, reranking, local vs global GraphRAG, Text2Cypher failure modes.

### Phase 4 — Tabular ML + feature store (M)
**Tasks**: Feast repo (entities, feature views, feature service); offline retrieval with `get_historical_features` (point-in-time), `materialize` to online store, `get_online_features` at inference; train model with features from Feast; log to MLflow and register; **leakage demo**: a naive join vs a point-in-time join, showing how metrics get inflated.
**Done when**: tests prove point-in-time correctness (no feature from after `event_timestamp`); a train/serve skew check compares offline vs online values for the same entity/time.
**Explain**: offline vs online store, TTL, materialization, training-serving skew, when a feature store is worth it (and when not).

### Phase 5 — Catalog & lineage (M)
**Tasks**: export Feast registry + dataset/column metadata (owner, description, classification e.g. PERSONAL / SPECIAL_CATEGORY, freshness) into the operational KG; lineage `Dataset→Column→Feature→ModelVersion`; stretch: `catalog` compose profile with OpenMetadata ingesting the same metadata for comparison; stretch: emit OpenLineage events.
**Done when**: a Cypher query answers "which model versions consume personal-data features and who owns the sources?" and the copilot retrieves it.
**Explain**: catalog vs registry vs ontology; business vs technical metadata; why lineage matters for audits.

### Phase 6 — Fairness, explainability, model card (M)
**Tasks**: Fairlearn `MetricFrame` by age bucket and sex-related attribute (selection rate, TPR/FPR; demographic parity and equalized odds differences); compare model **with and without** protected attributes ("fairness through unawareness" and proxy features); mitigation (`ThresholdOptimizer` or `ExponentiatedGradient`) and the accuracy-vs-fairness trade-off; SHAP global + local explanations; human-readable reason codes for declines; **auto-generated model card** (markdown) from MLflow + evaluation; push `Evidence` nodes to the graph and link them to Arts. 10, 13, 15.
**Done when**: `make report` generates model card + fairness report per model version; the evidence appears in the graph and the gap query ("obligations without evidence") reflects it.
**Explain**: fairness definitions and why they conflict, why removing a sensitive column is not enough, SHAP vs LIME, global vs local explanations.

### Phase 7 — Audit trail & human oversight (M)
**Tasks**: `/score` logs every decision: request id, model version, feature snapshot (values + timestamps), score, threshold, top SHAP reasons, whether routed to human review; **append-only, hash-chained log** (each entry includes the hash of the previous one) stored locally (SQLite/Postgres) and designed for S3 Object Lock in AWS; `Decision` nodes in the graph; borderline scores go to a review queue (`/review/{id}` approve/override, recorded as `REVIEWED_BY`); `/audit/{id}` reconstructs the full decision; `verify_chain` detects tampering.
**Done when**: a test flips one byte in a past entry and `verify_chain` fails; `/audit/{id}` returns inputs, model version, explanation and review history.
**Explain**: Art. 12 (record-keeping), Art. 14 (human oversight), Art. 86 (explanation of individual decisions), GDPR Art. 22; what tamper-evident means and what it does not guarantee.

### Phase 8 — Agent orchestration with LangGraph (M)
**Tasks**: router node classifies the question → regulatory (GraphRAG), structured/lineage (Text2Cypher, read-only + validation), decision-specific (explain + audit), gap analysis (curated Cypher); answer node must **cite retrieved ids**; grounding check rejects uncited claims; Bedrock Guardrails for PII/denied topics; checkpointer + human-in-the-loop interrupt for any non-read action; tracing of every node (latency, tokens, model id).
**Done when**: the full eval set runs through the agent, with results compared against Phase 3 baselines; prompt-injection test cases (instructions hidden in ingested text) are handled.
**Explain**: why a router instead of one giant prompt; agent failure modes; least-privilege tools.

### Phase 9 — AWS deployment (L, optional)
**Tasks**: IaC for ECS Fargate (API), Neo4j AuraDB (managed; or EC2 if self-hosting is desired), S3 (data, MLflow artifacts, audit log with Object Lock), DynamoDB (Feast online store), Secrets Manager, Bedrock + Guardrails, CloudWatch logs/alarms, **AWS Budget alarm first**; `make deploy` / `make destroy`.
**Done when**: the deployed API answers `/ask` and `/score`; no public database endpoint; cost estimate and teardown documented.
**Explain**: IAM least privilege for Bedrock, data residency choices, cost drivers (LLM extraction, NAT gateways, always-on services).

### Stretch (any time after Phase 6)
Drift detection (Evidently) with a retraining trigger; compare SageMaker Feature Store; n10s + SHACL validation of the KG; embedding-model comparison (Titan vs Cohere vs `bge-m3`) on the golden set; red-team suite for the copilot; minimal React UI.

## 9. Evaluation principles

- Golden sets live in `evals/*.yaml`, versioned; each question has type, expected sources and a reference answer.
- Compare strategies on the **same** questions and report per type; averages hide where the graph helps.
- LLM-as-judge must be calibrated against a human-labelled subset; report the agreement.
- Record config + git SHA + model ids in every result file. No result without a saved run.

## 10. Interview mapping

| Interview topic | Where it is built |
|-----------------|-------------------|
| GraphRAG vs vector RAG, KG construction | Phases 2–3 |
| Ontology, data modelling, catalogs, lineage | Phases 2, 5 |
| Feature store, point-in-time, skew | Phase 4 |
| Responsible AI: bias, explainability, audit, regulation | Phases 6–7 |
| Multi-agent / routing / HITL / security | Phase 8 |
| Cloud AI platform, cost, IAM | Phases 0, 9 |

## 11. Risks and pitfalls

- **Cost**: LLM extraction can be expensive. Use the cheaper model, cache everything, extract only the chapters in scope.
- **Scope creep**: do not start Phase N+1 until Phase N meets its acceptance criteria.
- **Over-trusting extraction**: always spot-check; the graph is only as good as the extraction.
- **Dated/small dataset**: conclusions about fairness are illustrative, not general.
- **Regulatory accuracy**: quote and cite article numbers from the ingested text; the copilot must say "not found in sources" instead of guessing.
- **Version drift**: Neo4j, Feast, neo4j-graphrag and Bedrock model IDs change; pin versions and re-check docs.

## 12. References

- EU AI Act, Regulation (EU) 2024/1689 and GDPR, Regulation (EU) 2016/679 (EUR-Lex)
- NIST AI Risk Management Framework 1.0
- Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (Microsoft, 2024)
- Neo4j GraphRAG Python documentation; Neo4j GraphRAG field guide
- Feast documentation (point-in-time joins, online/offline stores)
- Fairlearn user guide; SHAP documentation
