from pydantic import BaseModel


class Chapter(BaseModel):
    number: str  # roman numeral, e.g. "III"
    title: str


class Article(BaseModel):
    number: int
    title: str
    chapter: str  # roman numeral of the chapter it belongs to
    section: int | None = None
    text: str


class Annex(BaseModel):
    number: str  # roman numeral, e.g. "III"
    title: str


class AnnexPoint(BaseModel):
    annex: str
    number: int
    title: str


class AIActDocument(BaseModel):
    title: str
    chapters: list[Chapter]
    articles: list[Article]
    annexes: list[Annex]
    annex_points: list[AnnexPoint]
