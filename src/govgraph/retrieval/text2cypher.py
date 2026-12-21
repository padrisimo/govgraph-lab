"""Strategy D: Text2Cypher. The LLM writes Cypher, we validate it and run it read-only."""

from __future__ import annotations

import re

from neo4j import Driver

from govgraph.llm.interfaces import LLMClient
from govgraph.retrieval.base import Source

SYSTEM_PROMPT = """You translate questions about the EU AI Act into read-only Neo4j Cypher.
Return ONLY the Cypher query, no explanation, no markdown fences.

Graph schema:
(:Regulation {id: 'EU-AI-ACT-2024-1689', title})-[:HAS_CHAPTER]->(:Chapter {number, title})
(:Chapter)-[:HAS_ARTICLE]->(:Article {number, title, text, section})
(:Article)-[:DEFINES]->(:Obligation {id, text, modality, condition, article})
(:Obligation)-[:HAS_SUBJECT_ROLE]->(:Role {name, normalizedName})
(:Obligation)-[:ADDRESSES]->(:Concept {name, normalizedName})
(:Article)-[:REFERENCES]->(:Article)
(:Regulation)-[:HAS_ANNEX]->(:Annex {number, title})-[:HAS_POINT]->(:AnnexPoint {id, title})

Data facts:
- Article.number is an integer 1..113; never filter on Regulation.title or Chapter.title.
- Chapter.number is a roman numeral string like 'III'; Article.section is an integer.
- Obligation.id is a hash: never filter on it; match obligations through their Article or text.
- Use toLower(a.text) CONTAINS 'term' for keyword filters.

Rules:
- One single read-only statement. Never write.
- Every returned row must have `article` (an Article.number integer) and `text` (a short string).
  For a count question: RETURN <article number> AS article, toString(COUNT(...)) AS text.
- Example count: MATCH (a:Article {number: 10})-[:DEFINES]->(o:Obligation)
  RETURN a.number AS article, toString(COUNT(o)) AS text
- Return at most 10 rows, most relevant first.
"""

# Deny-list is a second line of defence: queries also run inside a read transaction.
_FORBIDDEN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|GRANT|REVOKE|LOAD|FOREACH|USE)\b"
    r"|\bCALL\s+(apoc|gds|dbms|db\.create|db\.schema)",
    re.IGNORECASE,
)
_ALLOWED_START = re.compile(
    r"^(MATCH|OPTIONAL\s+MATCH|WITH|RETURN|UNWIND|CALL\s+db\.index)\b", re.I
)
# Words like "use" are fine inside string literals; scrub literals before the deny check.
_LITERALS = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`")


class UnsafeCypherError(ValueError):
    pass


def validate_cypher(cypher: str) -> str:
    """Return the cleaned statement or raise UnsafeCypherError."""
    cleaned = re.sub(r"^```(?:cypher)?\s*|\s*```$", "", cypher.strip(), flags=re.I).strip()
    if not cleaned:
        raise UnsafeCypherError("empty query")
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if ";" in cleaned:
        raise UnsafeCypherError("multiple statements")
    if not _ALLOWED_START.match(cleaned):
        raise UnsafeCypherError("must start with a read clause")
    match = _FORBIDDEN.search(_LITERALS.sub("''", cleaned))
    if match:
        raise UnsafeCypherError(f"forbidden token: {match.group(0)}")
    return cleaned


def generate_cypher(llm: LLMClient, question: str) -> str:
    raw = llm.complete(
        [{"role": "user", "content": f"Question: {question}\nCypher:"}],
        system=SYSTEM_PROMPT,
        max_tokens=400,
    )
    return validate_cypher(raw)


def rows_to_sources(rows: list[dict], limit: int = 5) -> list[Source]:
    sources: list[Source] = []
    seen: set[int] = set()
    for row in rows:
        article = row.get("article")
        if isinstance(article, float) and article.is_integer():
            article = int(article)
        article = article if isinstance(article, int) else None
        if article is not None:
            if article in seen:
                continue
            seen.add(article)
        text = row.get("text")
        if text is None:
            text = ", ".join(f"{key}={value}" for key, value in row.items() if key != "article")
        sources.append(
            Source(
                kind="row",
                id=str(article) if article is not None else f"row-{len(sources)}",
                article=article,
                text=str(text),
            )
        )
        if len(sources) >= limit:
            break
    return sources


class Text2CypherRetriever:
    def __init__(self, driver: Driver, llm: LLMClient, database: str = "neo4j") -> None:
        self._driver = driver
        self._llm = llm
        self._database = database
        self.last_query: str | None = None
        self.last_error: str | None = None

    def _run(self, cypher: str) -> list[dict]:
        with self._driver.session(database=self._database) as session:
            return session.execute_read(lambda tx: [record.data() for record in tx.run(cypher)])

    def retrieve(self, question: str, k: int = 5) -> list[Source]:
        self.last_query, self.last_error = None, None
        try:
            cypher = generate_cypher(self._llm, question)
            self.last_query = cypher
            return rows_to_sources(self._run(cypher), limit=k)
        except Exception as exc:  # generated query failed: record it, count as a miss
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []
