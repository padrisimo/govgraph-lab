from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.ingest.extraction_schemas import ExtractedObligationRecord
from govgraph.ingest.load_ai_act import RAW_HTML, load_ai_act
from govgraph.ingest.load_obligations import count_obligations, load_obligations
from govgraph.ingest.parse_ai_act import parse_ai_act


def _record(**over: object) -> ExtractedObligationRecord:
    base: dict[str, object] = {
        "id": "ob1",
        "source_type": "Article",
        "source_key": "6",
        "chunk_id": "art6:c0",
        "text": "Providers shall classify the AI system as high-risk.",
        "modality": "MUST",
        "subject_role": "Providers",
        "normalized_role": "provider",
        "condition": None,
        "concepts": ["Risk Management"],
        "normalized_concepts": ["risk management"],
        "source_document": "eu_ai_act_2024_1689_en.html",
        "run_id": "run123",
        "model_id": "test-model",
    }
    base.update(over)
    return ExtractedObligationRecord(**base)  # type: ignore[arg-type]


def test_load_obligations_creates_nodes_edges_provenance_and_is_idempotent() -> None:
    database = get_settings().neo4j_database
    records = [
        _record(),
        _record(
            id="ob2",
            source_type="AnnexPoint",
            source_key="III-1",
            chunk_id="anxIII-p1:c0",
            text="Biometrics systems are listed in Annex III.",
            concepts=[],
            normalized_concepts=[],
        ),
    ]
    with get_driver() as driver:
        driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)
        load_ai_act(driver, parse_ai_act(RAW_HTML), database=database)
        load_obligations(driver, records, database=database)

        counts = count_obligations(driver, database)
        assert counts["obligations"] == 2
        assert counts["roles"] == 1
        assert counts["concepts"] == 1
        assert counts["defines_from_articles"] == 1
        assert counts["defines_from_annex_points"] == 1
        assert counts["has_subject_role"] == 2
        assert counts["addresses"] == 1

        edge, _, _ = driver.execute_query(
            """
            MATCH (:Article {number: 6})-[r:DEFINES]->(o:Obligation {id: 'ob1'})
            RETURN r.sourceDocument AS doc, r.chunkId AS chunk, r.runId AS run,
                   r.modelId AS model, o.modality AS modality, o.text AS text
            """,
            database_=database,
        )
        row = dict(edge[0])
        assert row == {
            "doc": "eu_ai_act_2024_1689_en.html",
            "chunk": "art6:c0",
            "run": "run123",
            "model": "test-model",
            "modality": "MUST",
            "text": "Providers shall classify the AI system as high-risk.",
        }

        load_obligations(driver, records, database=database)
        assert count_obligations(driver, database) == counts
