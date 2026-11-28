from advanced_intelligence import (
    build_advanced_intelligence_report,
    build_deep_reasoning_blueprint,
    build_knowledge_discovery,
    build_long_term_memory_intelligence,
    build_multi_agent_research_blueprint,
    build_truth_reliability_report,
    extract_entity_candidates,
)


def test_reasoning_plan_is_bounded_and_does_not_expose_private_reasoning():
    report = build_deep_reasoning_blueprint("Research and compare three approaches for a new system architecture.")
    assert report["complexity"] == "multi_stage"
    assert 1 <= len(report["steps"]) <= 6
    assert all(step["status"] == "planned" for step in report["steps"])
    assert "private chain-of-thought" in report["private_reasoning_policy"]


def test_knowledge_discovery_reports_gaps_without_claiming_truth():
    report = build_knowledge_discovery("Explain photosynthesis and chlorophyll")
    assert report["status"] == "no_evidence"
    assert report["possible_gaps"]
    assert "not semantic understanding" in report["limitations"][0]


def test_knowledge_discovery_tracks_lexical_coverage():
    report = build_knowledge_discovery(
        "Explain photosynthesis",
        [{"source_name": "Biology", "content": "Photosynthesis converts light energy."}],
    )
    assert "photosynthesis" in report["lexically_covered_terms"]


def test_entity_candidates_are_not_identity_resolved():
    report = extract_entity_candidates("Ada Lovelace studied mathematics at King's College.")
    assert any(row["text"] == "Ada Lovelace" for row in report["entities"])
    assert all(row["identity_resolved"] is False for row in report["entities"])
    assert report["relationships"] == []


def test_multi_agent_blueprint_does_not_claim_parallel_agents():
    report = build_multi_agent_research_blueprint("Research a difficult topic", 3)
    assert report["execution_mode"] == "opt_in_concurrent_specialist_calls"
    assert report["parallel_agents_running"] == "only_when_runtime_setting_enabled"
    assert all(row["status"] == "planned" for row in report["workstreams"])


def test_memory_layer_never_writes_memory():
    report = build_long_term_memory_intelligence({"included_chars": 120, "conflicts": [{"key": "goal"}]})
    assert report["memory_present"] is True
    assert report["conflict_count"] == 1
    assert "No automatic memory writes" in report["write_policy"]


def test_reliability_does_not_invent_confidence_or_release_approval():
    report = build_truth_reliability_report(answer="An answer")
    assert report["confidence_score"] is None
    assert report["release_approval"] is False
    assert report["status"] == "needs_review"


def test_advanced_report_connects_all_subsystems():
    report = build_advanced_intelligence_report("Compare two ideas", evidence=[{"source_name": "A", "content": "ideas"}], answer="A result")
    assert report["schema"] == "nova-advanced-intelligence-v3.0"
    assert set(report) >= {
        "reasoning", "knowledge_discovery", "entity_reasoning",
        "multi_agent_research", "long_term_memory", "truth_reliability",
    }
