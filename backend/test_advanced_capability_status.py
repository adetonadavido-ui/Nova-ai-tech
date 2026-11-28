from advanced_intelligence import build_advanced_capability_status


def test_capability_status_distinguishes_implemented_and_missing_features():
    report = build_advanced_capability_status()
    assert report["platform_version"] == "3.2"
    assert report["capabilities"]["specialist_review_pipeline"] == "implemented_deterministic_single_model"
    assert report["capabilities"]["independent_parallel_model_agents"] == "not_implemented"
    assert report["capabilities"]["persistent_user_memory_crud"] == "implemented_single_summary_user_controlled"
    assert report["capabilities"]["scratch_pretraining"] == "blocked_pending_independent_corpus_review"
    assert report["capabilities"]["production_model_release"] == "not_approved"
