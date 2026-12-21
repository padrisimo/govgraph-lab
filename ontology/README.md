# Ontology and mapping to the Neo4j schema

`govgraph.ttl` is the conceptual model (OWL/Turtle). Neo4j is a property graph, so the mapping
below turns OWL classes into node labels, object properties into relationship types, and datatype
properties into node/relationship properties. The mapping is enforced in code and tests, not by
the database (Neo4j only enforces uniqueness constraints and indexes).

Ontology vs schema vs taxonomy:

- **Ontology**: formal meaning and constraints of the concepts and relations (this file).
- **Schema**: the storage shape we actually enforce (labels, relationship types, constraints and
  indexes in Neo4j, `src/govgraph/graph/schema.py`).
- **Taxonomy**: a hierarchy of categories only (e.g. risk categories or concept groups), a subset
  of an ontology.

## Classes -> Neo4j labels

| OWL class | Neo4j label | Key property (constraint) | Status |
|---|---|---|---|
| `gov:Regulation` | `:Regulation` | `id` unique | loaded (Phase 1) |
| `gov:Chapter` | `:Chapter` | `number` unique | loaded (Phase 1) |
| `gov:Article` | `:Article` | `number` unique | loaded (Phase 1) |
| `gov:Annex` | `:Annex` | `number` unique | loaded (Phase 1) |
| `gov:AnnexPoint` | `:AnnexPoint` | `id` unique (`"<annex>-<number>"`) | loaded (Phase 1) |
| `gov:Obligation` | `:Obligation` | `id` unique | loaded (Phase 2) |
| `gov:Role` | `:Role` | `normalizedName` unique | loaded (Phase 2) |
| `gov:Concept` | `:Concept` | `normalizedName` unique | loaded (Phase 2) |
| `gov:RiskCategory` | `:RiskCategory` | `name` unique | reserved (Phase 6+) |
| `gov:Evidence` | `:Evidence` | `id` unique | reserved (Phase 6) |
| `gov:Control` | `:Control` | `id` unique | reserved |
| `gov:AISystem`, `gov:ModelVersion`, `gov:Dataset`, `gov:Column`, `gov:Feature`, `gov:FeatureView` | same name | `id`/`name` unique | loaded (Phase 5) |
| `gov:Team` | `:Team` | `id` unique | loaded (Phase 5) |
| `gov:DataClass` | `:DataClass` | `name` unique (`PERSONAL`, `SPECIAL_CATEGORY`) | loaded (Phase 5) |
| `gov:Decision`, `gov:Person` | same name | `id` | reserved (Phase 7) |

## Object properties -> Neo4j relationship types

| OWL property | Relationship | Direction | Status |
|---|---|---|---|
| `gov:hasChapter` | `:HAS_CHAPTER` | `(Regulation)->(Chapter)` | loaded |
| `gov:hasArticle` | `:HAS_ARTICLE` | `(Chapter)->(Article)` | loaded |
| `gov:hasAnnex` | `:HAS_ANNEX` | `(Regulation)->(Annex)` | loaded |
| `gov:hasPoint` | `:HAS_POINT` | `(Annex)->(AnnexPoint)` | loaded |
| `gov:references` | `:REFERENCES` | `(Article)->(Article)` | loaded (deterministic regex) |
| `gov:defines` | `:DEFINES` | `(Article)->(Obligation)` | loaded (Phase 2) |
| `gov:hasSubjectRole` | `:HAS_SUBJECT_ROLE` | `(Obligation)->(Role)` | loaded (Phase 2) |
| `gov:addresses` | `:ADDRESSES` | `(Obligation)->(Concept)` | loaded (Phase 2) |
| `gov:appliesTo` | `:APPLIES_TO` | `(Obligation)->(RiskCategory)` | reserved |
| `gov:classifiedAs` | `:CLASSIFIED_AS` | `(AISystem)->(RiskCategory)` | reserved (Phase 6) |
| `gov:versionOf`, `gov:trainedOn`, `gov:usesFeature` | `:VERSION_OF`, `:TRAINED_ON`, `:USES_FEATURE` | operational | loaded (Phase 5) |
| `gov:containsFeature` | `:CONTAINS` | `(FeatureView)->(Feature)` | loaded (Phase 5) |
| `gov:derivedFrom`, `gov:inDataset`, `gov:ownedBy`, `gov:classifiedDataAs` | `:DERIVED_FROM`, `:IN`, `:OWNED_BY`, `:CLASSIFIED_AS` | lineage | loaded (Phase 5) |
| `gov:satisfies`, `gov:about` | `:SATISFIES`, `:ABOUT` | `(Evidence)->...` | reserved (Phase 6) |
| `gov:madeBy`, `gov:reviewedBy` | `:MADE_BY`, `:REVIEWED_BY` | `(Decision)->...` | reserved (Phase 7) |

## Datatype properties

Node properties: `number`, `title`, `text`, `modality` (`MUST`/`SHOULD`), `condition`,
`normalizedName`.

Provenance on extracted nodes and relationships (Phase 2):

- `sourceDocument` — raw file name (`eu_ai_act_2024_1689_en.html`)
- `article` — article number the chunk came from
- `chunkId` — `<article>:<chunk index>`
- `runId` — extraction run identifier (also in `evals/results/` style outputs)
- `modelId` — the Bedrock model ID that produced the extraction

## Notes

- `gov:number` range is `xsd:string` because chapter/annex numerals are roman; Neo4j stores article
  and point numbers as integers and chapter/annex numbers as strings.
- Role and Concept names are normalized (`normalizedName`, lower-case, trimmed, collapsed spaces)
  and merged on that key; the first-seen display label is kept in `name`.
- `RiskCategory` is declared now but not applied to obligations in Phase 2: assigning categories is a
  legal judgement we prefer to do explicitly (and evidence-backed) in Phase 6 rather than guess.
