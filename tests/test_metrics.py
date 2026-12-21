from govgraph.retrieval.metrics import recall_at_k, reciprocal_rank, rrf_fuse


def test_recall_at_k_counts_hits_in_top_k():
    assert recall_at_k({9, 10}, [9, 3, 10], k=3) == 1.0
    assert recall_at_k({9, 10}, [9, 3, 10], k=1) == 0.5
    assert recall_at_k({9}, [3, 4], k=5) == 0.0


def test_recall_ignores_duplicates_beyond_top_k():
    assert recall_at_k({9, 10}, [9, 9, 9], k=3) == 0.5


def test_reciprocal_rank_uses_first_hit():
    assert reciprocal_rank({9, 10}, [3, 9, 10]) == 0.5
    assert reciprocal_rank({9}, [1, 2, 3]) == 0.0


def test_rrf_fuse_prefers_documents_ranked_high_in_both_lists():
    fused = rrf_fuse([["a", "b", "c"], ["b", "d", "a"]])
    assert fused[0] == "b"  # rank 2 + rank 1
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_fuse_empty_lists():
    assert rrf_fuse([[], []]) == []
