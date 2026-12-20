"""Deterministic article cross-reference extraction from article body text.

Conservative on purpose: only direct "Article N" mentions and explicit "Articles X to Y"
ranges are extracted. Lists like "Articles 6 and 8" only yield 6 (the first number), so we may
miss edges but we do not invent them.

shortcut: plural lists ("Articles 6 and 8") are under-extracted; upgrade if reference-based
retrieval needs them.
"""

from __future__ import annotations

import re

_SINGLE = re.compile(r"\bArticles?\s+(\d+)")
_RANGE = re.compile(r"\bArticles\s+(\d+)\s+to\s+(\d+)")


def extract_references(text: str) -> set[int]:
    refs = {int(m.group(1)) for m in _SINGLE.finditer(text)}
    for m in _RANGE.finditer(text):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi:
            refs.update(range(lo, hi + 1))
    return refs
