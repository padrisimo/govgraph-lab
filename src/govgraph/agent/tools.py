"""Read-only tools for the governance copilot (Phase 8).

Every tool returns AgentSource objects whose `label()` is the citation id the answer must use.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from neo4j import Driver

from govgraph.agent.models import AgentSource, ToolResult
from govgraph.audit.chain import DEFAULT_DB_PATH, AuditLog
from govgraph.audit.service import DecisionNotFoundError, DecisionService
from govgraph.llm.interfaces import Embedder, LLMClient
from govgraph.retrieval.base import Source
from govgraph.retrieval.graphrag import GraphRagRetriever
from govgraph.retrieval.text2cypher import UnsafeCypherError, validate_cypher

AGENT_CYPHER_SYSTEM = """You translate questions about the GovGraph Lab knowledge graph into one
read-only Neo4j Cypher query. Return ONLY the Cypher query, no explanation, no markdown fences.

Regulatory graph:
(:Regulation {id})-[:HAS_CHAPTER]->(:Chapter {number, title})
(:Chapter)-[:HAS_ARTICLE]->(:Article {number, title, text, section})
(:Article)-[:DEFINES]->(:Obligation {id, text, modality, condition, article})
(:Obligation)-[:HAS_SUBJECT_ROLE]->(:Role {name, normalizedName})
(:Obligation)-[:ADDRESSES]->(:Concept {name, normalizedName})
(:Article)-[:REFERENCES]->(:Article)

Operational graph:
(:AISystem {id, name, description})
(:ModelVersion {id, name, version, runId, featureService, modelType, registeredAt})
(:Feature {id, name, classification})-[:DERIVED_FROM]->(:Column {id, name, classification})
  -[:IN]->(:Dataset {id, name, rowCount, freshness})-[:OWNED_BY]->(:Team {id, name})
(ModelVersion)-[:VERSION_OF]->(AISystem)
(ModelVersion)-[:USES_FEATURE]->(Feature)
(Evidence)-[:ABOUT]->(ModelVersion); (Evidence)-[:SATISFIES]->(Obligation)
(Decision)-[:MADE_BY]->(ModelVersion); (Decision)-[:REVIEWED_BY]->(Person {id, name})
(:Decision {id, applicantId, score, threshold, modelOutcome, outcome, routedToReview, createdAt})
(:Evidence {id, type, name, path})

Rules:
- One single read-only statement; never write; never CALL apoc/gds/dbms/db.*.
- Obligation.id is a hash: never filter on it; match obligations through their Article or text.
- Feature.classification values are uppercase 'PERSONAL' or 'SPECIAL_CATEGORY': filter with
  f.classification IN ['PERSONAL','SPECIAL_CATEGORY'], never toLower on classification.
- Use toLower(...) CONTAINS for keyword filters.
- Return at most 10 rows, most relevant first.
- For regulatory questions ALWAYS include `article` (Article.number integer) and a short `text`.
- For lineage questions return the identifying ids and names
  (model_version, feature, dataset, owner).

Examples:
- Count obligations of a named article:
  MATCH (a:Article {number: 10})-[:DEFINES]->(o:Obligation)
  RETURN a.number AS article, toString(COUNT(o)) AS text
- Articles referencing Article 6:
  MATCH (a:Article)-[:REFERENCES]->(:Article {number: 6})
  RETURN a.number AS article, a.title AS text ORDER BY a.number
- Personal-data lineage:
  MATCH (m:ModelVersion)-[:USES_FEATURE]->(f:Feature)
  -[:DERIVED_FROM]->(:Column)-[:IN]->(d:Dataset)-[:OWNED_BY]->(t:Team)
  WHERE f.classification IN ['PERSONAL','SPECIAL_CATEGORY']
  RETURN m.id AS model_version, count(DISTINCT f) AS personal_features,
  collect(DISTINCT d.name) AS source_datasets, collect(DISTINCT t.name) AS source_owners
"""

GAP_OBLIGATIONS = """
MATCH (a:Article)-[:DEFINES]->(o:Obligation)
WHERE NOT (o)<-[:SATISFIES]-(:Evidence)
RETURN a.number AS article, o.id AS obligation_id, o.text AS text
ORDER BY a.number, o.id
"""

_DECISION_ID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_APPLICANT_ID = re.compile(r"\bA-\d{4,}\b", re.I)


def _as_agent_source(source: Source) -> AgentSource:
    return AgentSource(
        kind=source.kind,
        id=source.id,
        article=source.article,
        text=source.text,
        score=source.score,
    )


class RegulatoryTool:
    """Strategy C (GraphRAG) over the regulatory KG."""

    def __init__(
        self, driver: Driver, embedder: Embedder, database: str = "neo4j", k: int = 5
    ) -> None:
        self._retriever = GraphRagRetriever(driver, embedder, database=database, seed_k=3)
        self._k = k

    def retrieve(self, question: str) -> ToolResult:
        sources = self._retriever.retrieve(question, k=self._k)
        return ToolResult(sources=[_as_agent_source(s) for s in sources])


class StructuredTool:
    """Text2Cypher over regulatory + operational graph, read-only and validated."""

    def __init__(self, driver: Driver, llm: LLMClient, database: str = "neo4j") -> None:
        self._driver = driver
        self._llm = llm
        self._database = database
        self.last_query: str | None = None
        self.last_error: str | None = None

    def _run(self, cypher: str) -> list[dict]:
        with self._driver.session(database=self._database) as session:
            return session.execute_read(lambda tx: [record.data() for record in tx.run(cypher)])

    def retrieve(self, question: str) -> ToolResult:
        self.last_query, self.last_error = None, None
        rows: list[dict] = []
        cypher = ""
        messages: list[dict[str, str]] = [
            {"role": "user", "content": f"Question: {question}\nCypher:"}
        ]
        for attempt in range(2):
            try:
                raw = self._llm.complete(messages, system=AGENT_CYPHER_SYSTEM, max_tokens=400)
                cypher = validate_cypher(raw)
                self.last_query = cypher
                rows = self._run(cypher)[:10]
            except UnsafeCypherError as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                return ToolResult(meta={"error": self.last_error, "query": self.last_query})
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                if attempt == 1:
                    return ToolResult(meta={"error": self.last_error, "query": self.last_query})
            else:
                self.last_error = None
                if rows or attempt == 1:
                    break
            # One self-correction attempt for zero rows / execution error.
            messages = [
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\nPrevious query:\n{cypher}\n"
                        f"Problem: {self.last_error or 'returned 0 rows'}. "
                        "Check property casing (classification is uppercase) and relationships; "
                        "return one corrected read-only Cypher query."
                    ),
                }
            ]

        sources: list[AgentSource] = []
        for index, row in enumerate(rows, start=1):
            article = row.get("article")
            if isinstance(article, float) and article.is_integer():
                article = int(article)
            article = article if isinstance(article, int) else None
            text = row.get("text")
            if not isinstance(text, str) or not text:
                text = json.dumps(row, sort_keys=True, default=str)
            if article is not None:
                text = f"Article {article}: {text} (computed query result)"
            sources.append(
                AgentSource(
                    kind="article" if article is not None else "row",
                    id=str(article) if article is not None else str(index),
                    article=article,
                    text=text,
                )
            )
        return ToolResult(sources=sources, meta={"query": cypher, "rows": len(rows)})


class DecisionTool:
    """Explain + audit a decision from the hash-chained SQLite audit log."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    def _find_decision_id(self, question: str) -> str | None:
        id_match = _DECISION_ID.search(question)
        if id_match:
            return id_match.group(0)
        applicant_match = _APPLICANT_ID.search(question)
        if not applicant_match or not self.db_path.exists():
            return None
        applicant = applicant_match.group(0).upper()
        matches = [
            entry
            for entry in AuditLog(self.db_path).entries()
            if entry["kind"] == "decision"
            and isinstance(entry["payload"], dict)
            and str(entry["payload"].get("applicant_id", "")).upper() == applicant
        ]
        return str(matches[-1]["decision_id"]) if matches else None

    def retrieve(self, question: str) -> ToolResult:
        decision_id = self._find_decision_id(question)
        if decision_id is None:
            return ToolResult(
                sources=[
                    AgentSource(
                        kind="audit",
                        id="not-found",
                        text=f"No decision found in the audit log for question: {question}",
                    )
                ],
                meta={"found": False},
            )
        try:
            audit = DecisionService(db_path=self.db_path).audit(decision_id)
        except (DecisionNotFoundError, FileNotFoundError):
            return ToolResult(
                sources=[
                    AgentSource(
                        kind="audit",
                        id="not-found",
                        text=f"No decision found in the audit log with id {decision_id}",
                    )
                ],
                meta={"found": False},
            )
        decision = audit["decision"]
        assert isinstance(decision, dict)
        reason_codes = decision.get("reason_codes") or []
        reasons = "; ".join(
            str(reason.get("text", reason)) if isinstance(reason, dict) else str(reason)
            for reason in reason_codes
        )
        snapshot = decision.get("feature_snapshot") or {}
        lines = [
            f"Decision {decision_id} for applicant {decision.get('applicant_id')}: "
            f"model {decision.get('model_version')}, score {float(decision.get('score', 0)):.3f} "
            f"(threshold {decision.get('threshold')}), model outcome {decision.get('outcome')} / "
            f"{decision.get('model_outcome')}, routed to human review: "
            f"{decision.get('routed_to_review')}, current outcome: {audit['current_outcome']}.",
            f"Recorded at {audit['recorded_at']}; feature snapshot has {len(snapshot)} features; "
            f"chain verified: {audit['chain']['ok']}.",
        ]
        if reasons:
            lines.append(f"Top SHAP reason codes: {reasons}.")
        review_lines = [
            f"review seq {review['seq']} by {review.get('reviewer')}: "
            f"action {review.get('action')}, final outcome {review.get('outcome')}, "
            f"note: {review.get('note')}"
            for review in audit["reviews"]
        ]
        if review_lines:
            lines.append("Human oversight history: " + "; ".join(review_lines) + ".")
        sources = [AgentSource(kind="decision", id=decision_id, text=" ".join(lines))]
        for review in audit["reviews"]:
            review_id = f"{decision_id}:review:{review['seq']}"
            sources.append(
                AgentSource(
                    kind="review",
                    id=review_id,
                    text=(
                        f"Review seq {review['seq']} by {review.get('reviewer')}: "
                        f"action {review.get('action')}, final outcome {review.get('outcome')}, "
                        f"note: {review.get('note')}. Recorded at {review.get('recorded_at')}."
                    ),
                )
            )
        return ToolResult(
            sources=sources,
            meta={
                "found": True,
                "decision_id": decision_id,
                "reviews": len(audit["reviews"]),
                "chain_ok": audit["chain"]["ok"],
            },
        )


class GapTool:
    """Curated read-only Cypher: obligations with no Evidence node attached."""

    def __init__(self, driver: Driver, database: str = "neo4j") -> None:
        self._driver = driver
        self._database = database

    def retrieve(self, question: str) -> ToolResult:
        records, _, _ = self._driver.execute_query(GAP_OBLIGATIONS, database_=self._database)
        by_article: dict[int, list[str]] = {}
        for record in records:
            article = int(record["article"])
            by_article.setdefault(article, []).append(str(record["obligation_id"]))
        sources = [
            AgentSource(
                kind="article",
                id=str(article),
                article=article,
                text=(
                    f"{len(items)} obligations without evidence "
                    f"(obligation ids: {', '.join(items)})."
                ),
            )
            for article, items in sorted(by_article.items())
        ]
        if not sources:
            sources = [
                AgentSource(
                    kind="gap",
                    id="none",
                    text="Every extracted obligation currently has at least one Evidence node.",
                )
            ]
        return ToolResult(
            sources=sources,
            meta={
                "obligations_without_evidence": sum(len(items) for items in by_article.values()),
                "articles": sorted(by_article),
            },
        )
