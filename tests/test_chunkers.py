from govgraph.ingest.chunkers import chunk_text


def test_groups_paragraphs_up_to_max_chars() -> None:
    text = "\n".join(["a" * 10, "b" * 10, "c" * 10])
    chunks = chunk_text(text, max_chars=25)
    assert chunks == ["a" * 10 + "\n" + "b" * 10, "c" * 10]


def test_keeps_long_single_paragraph_whole_and_ignores_blank_lines() -> None:
    long_paragraph = "x" * 100
    chunks = chunk_text(f"\n\n{long_paragraph}\n\n", max_chars=10)
    assert chunks == [long_paragraph]


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_text("  \n \n") == []


def test_no_text_is_lost() -> None:
    paragraphs = [f"paragraph {i} " + "z" * 30 for i in range(10)]
    chunks = chunk_text("\n".join(paragraphs), max_chars=80)
    assert len(chunks) > 1
    rejoined = "\n".join(chunks)
    for p in paragraphs:
        assert p in rejoined
