"""Deterministic chunking for extraction. Groups paragraphs up to max_chars without losing text.

A single paragraph longer than max_chars stays whole (articles are paragraph-delimited).
"""


def chunk_text(text: str, max_chars: int = 1500) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in (p.strip() for p in text.split("\n")):
        if not paragraph:
            continue
        if current and size + len(paragraph) > max_chars:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(paragraph)
        size += len(paragraph)
    if current:
        chunks.append("\n".join(current))
    return chunks
