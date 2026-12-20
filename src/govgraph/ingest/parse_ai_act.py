"""Deterministic parser for the EU AI Act HTML from EUR-Lex (ELI view).

No LLM: the EUR-Lex HTML has stable structural ids (`cpt_I`, `art_1`, `anx_III`) and classes
(`oj-ti-art`, `oj-sti-art`, `oj-ti-section-1/2`, `oj-doc-ti`) we rely on.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from govgraph.ingest.models import AIActDocument, Annex, AnnexPoint, Article, Chapter

REGULATION_TITLE = "Regulation (EU) 2024/1689 (Artificial Intelligence Act)"

_ARTICLE_HEADING = re.compile(r"^Article\s+(\d+)$")
_CHAPTER_HEADING = re.compile(r"^CHAPTER\s+([IVXLC]+)$")
_SECTION_HEADING = re.compile(r"^SECTION\s+(\d+)$")
_ANNEX_HEADING = re.compile(r"^ANNEX\s+([IVXLC]+)$")
_POINT_NUMBER = re.compile(r"^(\d+)\.$")
_ART_DIV = re.compile(r"^art_(\d+)$")
_CHAPTER_DIV = re.compile(r"^cpt_([IVXLC]+)$")
_SECTION_DIV = re.compile(r"^cpt_([IVXLC]+)\.sct_(\d+)$")
_ANNEX_DIV = re.compile(r"^anx_([IVXLC]+)$")


def _clean(text: str) -> str:
    return " ".join(text.split())


class _AIActParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.chapters: list[Chapter] = []
        self.articles: list[Article] = []
        self.annexes: list[Annex] = []
        self.annex_points: list[AnnexPoint] = []

        self._div_ids: list[str] = []
        self._p_class: str | None = None
        self._p_chunks: list[str] = []

        self._chapter: str | None = None
        self._section: int | None = None
        self._current_article: dict[str, object] | None = None
        self._annex: str | None = None
        self._annex_title_pending = False

        # Annex III points live in a table: td 0 = "N.", td 1 = first paragraph = title.
        self._table_depth = 0
        self._td_index = -1
        self._point_number: int | None = None
        self._point_title_done = False

    # ---- helpers ---------------------------------------------------------
    def _nearest_div(self, pattern: re.Pattern[str]) -> re.Match[str] | None:
        for div_id in reversed(self._div_ids):
            m = pattern.match(div_id)
            if m:
                return m
        return None

    # ---- HTMLParser hooks ------------------------------------------------
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        if tag == "div":
            self._div_ids.append(attr.get("id") or "")
            m = _ANNEX_DIV.match(attr.get("id") or "")
            if m:
                self._annex = m.group(1)
                self._annex_title_pending = True
        elif tag == "p":
            self._p_class = attr.get("class")
            self._p_chunks = []
        elif tag == "table":
            self._table_depth += 1
        elif tag == "tr" and self._table_depth == 1:
            self._td_index = -1
            self._point_number = None
            self._point_title_done = False
        elif tag == "td" and self._table_depth == 1:
            self._td_index += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "p":
            text = _clean("".join(self._p_chunks))
            cls = self._p_class or ""
            self._p_class = None
            self._handle_paragraph(cls, text)
        elif tag == "table":
            self._table_depth = max(0, self._table_depth - 1)
        elif tag == "div" and self._div_ids:
            div_id = self._div_ids.pop()
            self._close_div(div_id)

    def handle_data(self, data: str) -> None:
        if self._p_class is not None:
            self._p_chunks.append(data)

    # ---- paragraph / div events -----------------------------------------
    def _handle_paragraph(self, cls: str, text: str) -> None:
        if not text:
            return
        if cls == "oj-ti-section-1":
            m = _CHAPTER_HEADING.match(text)
            if m and self._nearest_div(_CHAPTER_DIV):
                self._chapter = m.group(1)
                self._section = None
            return
        if cls == "oj-ti-section-2":
            tit = self._nearest_div(re.compile(r"^cpt_([IVXLC]+)\.tit_1$"))
            if tit and self._chapter is not None:
                self.chapters.append(Chapter(number=tit.group(1), title=text))
            return
        if cls == "oj-ti-art":
            m = _ARTICLE_HEADING.match(text)
            if not m:
                return
            section = self._nearest_div(_SECTION_DIV)
            chapter = self._nearest_div(_CHAPTER_DIV)
            self._current_article = {
                "number": int(m.group(1)),
                "title": "",
                "chapter": chapter.group(1) if chapter else "",
                "section": int(section.group(2)) if section else None,
                "paragraphs": [],
            }
            return
        if cls == "oj-sti-art" and self._current_article is not None:
            self._current_article["title"] = text
            return
        if cls == "oj-doc-ti" and self._annex is not None:
            m = _ANNEX_HEADING.match(text)
            if m:
                self._annex = m.group(1)
                self._annex_title_pending = True
            elif self._annex_title_pending:
                self.annexes.append(Annex(number=self._annex, title=text))
                self._annex_title_pending = False
            return
        if cls == "oj-normal" and self._annex == "III" and self._table_depth == 1:
            if self._td_index == 0:
                m = _POINT_NUMBER.match(text)
                if m:
                    self._point_number = int(m.group(1))
                    self._point_title_done = False
            elif self._td_index == 1 and self._point_number is not None:
                if not self._point_title_done:
                    self.annex_points.append(
                        AnnexPoint(annex="III", number=self._point_number, title=text)
                    )
                    self._point_title_done = True
            return
        if cls == "oj-normal" and self._current_article is not None:
            paragraphs = self._current_article["paragraphs"]
            assert isinstance(paragraphs, list)
            paragraphs.append(text)

    def _close_div(self, div_id: str) -> None:
        m = _ART_DIV.match(div_id)
        if m and self._current_article is not None:
            paragraphs = self._current_article["paragraphs"]
            assert isinstance(paragraphs, list)
            self.articles.append(
                Article(
                    number=int(self._current_article["number"]),  # type: ignore[arg-type]
                    title=str(self._current_article["title"]),
                    chapter=str(self._current_article["chapter"]),
                    section=self._current_article["section"],  # type: ignore[arg-type]
                    text="\n".join(paragraphs),
                )
            )
            self._current_article = None
            return
        if _ANNEX_DIV.match(div_id):
            self._annex = None


def parse_ai_act(path: Path) -> AIActDocument:
    parser = _AIActParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return AIActDocument(
        title=REGULATION_TITLE,
        chapters=parser.chapters,
        articles=parser.articles,
        annexes=parser.annexes,
        annex_points=parser.annex_points,
    )
