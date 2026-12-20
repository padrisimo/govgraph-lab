from govgraph.ingest.references import extract_references


def test_extracts_single_refs_and_explicit_ranges() -> None:
    text = "See Article 6(2) for classification and Articles 8 to 10 for duties."
    assert extract_references(text) == {6, 8, 9, 10}


def test_plural_lists_are_conservative() -> None:
    # We may miss 8, but we never invent targets.
    assert extract_references("Articles 6 and 8") == {6}
