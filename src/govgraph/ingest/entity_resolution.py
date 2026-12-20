"""Simple deterministic entity resolution for roles and concepts.

Normalizes names to a canonical key and merges on that key. Trade-off: cheap, predictable and
explainable; misses synonyms not listed in the alias map (upgrade with embeddings or a curated
list if extraction shows too many near-duplicates).
"""

from __future__ import annotations

from typing import Literal

# Canonical forms for common variants the LLM produces for the same role.
_ROLE_ALIASES = {
    "providers": "provider",
    "deployers": "deployer",
    "importers": "importer",
    "distributors": "distributor",
    "users": "user",
    "operators": "operator",
    "notified bodies": "notified body",
    "market surveillance authorities": "market surveillance authority",
    "national competent authorities": "national competent authority",
    "authorised representatives": "authorised representative",
    "authorized representatives": "authorised representative",
    "authorized representative": "authorised representative",
    "the provider": "provider",
    "the deployer": "deployer",
}


def normalize_name(name: str, *, kind: Literal["role", "concept"]) -> str:
    base = " ".join(name.lower().split())
    if kind == "role":
        return _ROLE_ALIASES.get(base, base)
    return base
