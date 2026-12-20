from collections.abc import Iterator
from contextlib import contextmanager

from neo4j import Driver, GraphDatabase

from govgraph.config import get_settings


@contextmanager
def get_driver() -> Iterator[Driver]:
    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_username, settings.neo4j_password)
    )
    try:
        yield driver
    finally:
        driver.close()
