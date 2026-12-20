from pathlib import Path

import pytest

from govgraph.ingest.models import AIActDocument
from govgraph.ingest.parse_ai_act import parse_ai_act

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "eu_ai_act_2024_1689_en.html"


@pytest.fixture(scope="module")
def doc() -> AIActDocument:
    return parse_ai_act(RAW)


def test_counts_match_the_official_structure(doc: AIActDocument) -> None:
    assert len(doc.chapters) == 13
    assert len(doc.articles) == 113
    assert len(doc.annexes) == 13
    assert len(doc.annex_points) == 8


def test_articles_are_numbered_1_to_113_and_linked_to_chapters(doc: AIActDocument) -> None:
    assert [a.number for a in doc.articles] == list(range(1, 114))
    chapter_numbers = {c.number for c in doc.chapters}
    assert {a.chapter for a in doc.articles} == chapter_numbers
    assert all(a.title and len(a.text) > 20 for a in doc.articles)


def test_article_6_is_high_risk_classification_in_chapter_iii_section_1(doc: AIActDocument) -> None:
    art6 = next(a for a in doc.articles if a.number == 6)
    assert art6.title == "Classification rules for high-risk AI systems"
    assert art6.chapter == "III"
    assert art6.section == 1


def test_chapter_and_annex_titles(doc: AIActDocument) -> None:
    assert doc.chapters[0].number == "I"
    assert doc.chapters[0].title == "GENERAL PROVISIONS"
    annex_iii = next(a for a in doc.annexes if a.number == "III")
    assert annex_iii.title == "High-risk AI systems referred to in Article 6(2)"
    assert doc.annex_points[0].number == 1
    assert doc.annex_points[0].title.startswith("Biometrics")
