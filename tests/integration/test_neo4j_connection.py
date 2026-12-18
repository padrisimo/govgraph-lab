from neo4j import GraphDatabase

from govgraph.config import get_settings


def test_connects_to_local_neo4j_with_apoc() -> None:
    settings = get_settings()
    with GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_username, settings.neo4j_password)
    ) as driver:
        driver.verify_connectivity()
        record = driver.execute_query("RETURN 1 AS one, apoc.version() AS apoc").records[0]
        assert record["one"] == 1
        assert record["apoc"]
