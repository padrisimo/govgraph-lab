"""Common shape for retrieval results, independent of the strategy that produced them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    kind: str  # "article" | "obligation" | "row"
    id: str
    article: int | None  # article number used for retrieval evaluation
    text: str
    score: float = 0.0

    def label(self) -> str:
        return f"Art. {self.article}" if self.article else f"{self.kind} {self.id}"


def format_context(sources: list[Source], max_chars: int = 6000) -> str:
    """Render retrieved sources as labelled context blocks, capped by total characters."""
    parts: list[str] = []
    used = 0
    for source in sources:
        body = source.text.strip()
        if used + len(body) > max_chars:
            body = body[: max(0, max_chars - used)]
        parts.append(f"[{source.label()}] {body}")
        used += len(body)
        if used >= max_chars:
            break
    return "\n\n".join(parts)
