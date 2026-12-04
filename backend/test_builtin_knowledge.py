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


def test_reviewed_synthetic_dialogue_stays_out_of_shared_core(tmp_path, monkeypatch):
    import json
    import builtin_knowledge
    corpus_root = tmp_path / "training" / "corpus"
    texts = corpus_root / "texts"
    texts.mkdir(parents=True)
    (texts / "dialogue-approved.md").write_text(
        "approved science knowledge photosynthesis light energy plants " * 30,
        encoding="utf-8",
    )
    manifest = {"documents": [{
        "path": "texts/dialogue-approved.md",
        "data_type": "synthetic_instruction_dialogue",
        "review_status": "independently_human_reviewed",
        "human_reviewed": True,
    }]}
    (corpus_root / "corpus_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(builtin_knowledge, "CORPUS_MANIFEST", corpus_root / "corpus_manifest.json")
    monkeypatch.setattr(builtin_knowledge, "ROOTS", (tmp_path / "empty-core", texts))
    assert builtin_knowledge.load_passages() == []


def test_reviewed_reference_document_remains_eligible_for_shared_core(tmp_path, monkeypatch):
    import json
    import builtin_knowledge
    corpus_root = tmp_path / "training" / "corpus"
    texts = corpus_root / "texts"
    texts.mkdir(parents=True)
    (texts / "reference.md").write_text(
        "approved science knowledge photosynthesis light energy plants " * 30,
        encoding="utf-8",
    )
    manifest = {"documents": [{
        "path": "texts/reference.md",
        "data_type": "reference",
        "review_status": "independently_human_reviewed",
        "human_reviewed": True,
    }]}
    (corpus_root / "corpus_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(builtin_knowledge, "CORPUS_MANIFEST", corpus_root / "corpus_manifest.json")
    monkeypatch.setattr(builtin_knowledge, "ROOTS", (tmp_path / "empty-core", texts))
    passages = builtin_knowledge.load_passages()
    assert passages
    assert all("reference.md" in item["filename"] for item in passages)
