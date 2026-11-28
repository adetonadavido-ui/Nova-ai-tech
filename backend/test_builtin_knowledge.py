"""Regression tests for the shared cross-domain knowledge atlas."""

from builtin_knowledge import load_passages, search_builtin


def test_world_knowledge_atlas_is_loaded_into_shared_core():
    passages = load_passages()
    atlas = [item for item in passages if "world_knowledge_atlas.md" in item["filename"]]
    assert atlas
    assert all(item["permission_scope"] == "shared_core" for item in atlas)


def test_atlas_retrieval_covers_distinct_subject_areas():
    cases = {
        "microeconomics inflation monetary policy": "economics",
        "evolution natural selection biodiversity": "biology",
        "clinical guidance public health": "health",
        "historical primary sources archaeology": "history",
        "linguistics grammar translation": "language",
        "astronomy planets stars galaxies": "astronomy",
    }
    for query, expected_term in cases.items():
        results = search_builtin(query, limit=10)
        assert results, f"No shared knowledge returned for {query!r}"
        combined = " ".join(item["chunk_content"].casefold() for item in results)
        assert expected_term in combined, (query, expected_term, combined[:500])


def test_atlas_does_not_claim_to_be_a_complete_encyclopaedia():
    results = search_builtin("all human knowledge complete encyclopaedia limitations", limit=10)
    combined = " ".join(item["chunk_content"].casefold() for item in results)
    assert "not a complete encyclopaedia" in combined


def test_pending_synthetic_dialogues_are_not_exposed_in_shared_core():
    passages = load_passages()
    filenames = {item["filename"] for item in passages}
    assert any("computing-foundations.md" in name for name in filenames)
    assert not any("dialogue-math-01-v1.md" in name for name in filenames)
