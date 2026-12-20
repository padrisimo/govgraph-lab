// Phase 1 exploration queries over the EU AI Act regulatory graph.
// Format: each query starts with "// name: <id>" followed by an optional "// desc: ..." line.
// Parameters are passed from Python (see tests/integration/test_queries.py).

// name: overview_counts
// desc: Node counts per label and relationship type (basic aggregation).
MATCH (n)
WITH labels(n)[0] AS label, count(*) AS nodes
RETURN label, nodes
ORDER BY nodes DESC;

// name: chapters_with_article_counts
// desc: Articles per chapter using WITH + count.
MATCH (c:Chapter)-[:HAS_ARTICLE]->(a:Article)
RETURN c.number AS chapter, c.title AS title, count(a) AS articles
ORDER BY chapter;

// name: articles_in_chapter_iii
// desc: List articles of Chapter III (high-risk AI), ordered by number.
MATCH (c:Chapter {number: 'III'})-[:HAS_ARTICLE]->(a:Article)
RETURN a.number AS number, a.title AS title
ORDER BY a.number;

// name: article_lookup
// desc: Parameterised lookup of one article.
MATCH (a:Article {number: $number})
RETURN a.number AS number, a.title AS title, size(split(a.text, '\n')) AS paragraphs;

// name: direct_references_from_article_6
// desc: Outgoing REFERENCES of Article 6.
MATCH (a:Article {number: 6})-[:REFERENCES]->(b:Article)
RETURN b.number AS referenced_article, b.title AS title
ORDER BY b.number;

// name: who_references_article_6
// desc: Articles citing Article 6.
MATCH (a:Article)-[:REFERENCES]->(b:Article {number: 6})
RETURN a.number AS citing_article, a.title AS title
ORDER BY a.number;

// name: most_referenced_articles
// desc: Top 10 most cited articles (in-degree).
MATCH (a:Article)-[:REFERENCES]->(b:Article)
RETURN b.number AS article, b.title AS title, count(a) AS cited_by
ORDER BY cited_by DESC, article
LIMIT 10;

// name: articles_without_incoming_references
// desc: OPTIONAL MATCH: articles nobody cites.
MATCH (a:Article)
OPTIONAL MATCH (x:Article)-[:REFERENCES]->(a)
WITH a, count(x) AS refs
WHERE refs = 0
RETURN a.number AS article, a.title AS title
ORDER BY article;

// name: articles_without_outgoing_references
// desc: OPTIONAL MATCH: articles that cite nothing.
MATCH (a:Article)
OPTIONAL MATCH (a)-[:REFERENCES]->(b:Article)
WITH a, count(b) AS refs
WHERE refs = 0
RETURN a.number AS article, a.title AS title
ORDER BY article;

// name: reference_paths_length_2_from_6
// desc: Variable-length path: articles you reach in exactly two REFERENCES steps from Art. 6.
MATCH (a:Article {number: 6})-[:REFERENCES*2]->(c:Article)
RETURN DISTINCT c.number AS article, c.title AS title
ORDER BY article;

// name: reference_paths_variable_length
// desc: Variable-length path (1..3 hops) from Art. 6, with hop count.
MATCH p = (a:Article {number: 6})-[:REFERENCES*1..3]->(c:Article)
RETURN c.number AS article, min(length(p)) AS min_hops
ORDER BY min_hops, article
LIMIT 15;

// name: shortest_path_2_to_113
// desc: shortestPath between Article 2 and Article 113 (Art. 1 has no references).
MATCH p = shortestPath((a:Article {number: 2})-[:REFERENCES*..8]-(b:Article {number: 113}))
RETURN [n IN nodes(p) | n.number] AS path, length(p) AS hops;

// name: mutual_references
// desc: Pairs of articles that cite each other.
MATCH (a:Article)-[:REFERENCES]->(b:Article)-[:REFERENCES]->(a)
WHERE a.number < b.number
RETURN a.number AS a, b.number AS b
ORDER BY a, b
LIMIT 20;

// name: unwound_article_titles
// desc: UNWIND a literal list of article numbers and look up their titles.
UNWIND [1, 6, 14, 50, 113] AS n
MATCH (a:Article {number: n})
RETURN a.number AS number, a.title AS title
ORDER BY number;

// name: articles_without_section
// desc: WITH + aggregation: articles not inside a section, grouped by chapter.
MATCH (c:Chapter)-[:HAS_ARTICLE]->(a:Article)
WHERE a.section IS NULL
RETURN c.number AS chapter, count(a) AS articles_without_section
ORDER BY chapter;

// name: annex_iii_points
// desc: Annex III numbered areas.
MATCH (:Annex {number: 'III'})-[:HAS_POINT]->(p:AnnexPoint)
RETURN p.number AS number, p.title AS title
ORDER BY number;

// name: fulltext_human_oversight
// desc: Fulltext index lookup (Lucene syntax) over article title + text.
CALL db.index.fulltext.queryNodes('article_fulltext', 'human oversight')
YIELD node, score
RETURN node.number AS article, node.title AS title, round(score, 2) AS score
ORDER BY score DESC
LIMIT 5;

// name: chapters_with_sections_summary
// desc: DISTINCT section numbers per chapter as a collected list.
MATCH (c:Chapter)-[:HAS_ARTICLE]->(a:Article)
WITH c, collect(DISTINCT a.section) AS sections
RETURN c.number AS chapter, c.title AS title, sections
ORDER BY chapter;
