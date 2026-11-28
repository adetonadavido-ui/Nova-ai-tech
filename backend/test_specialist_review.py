from specialist_review import run_specialist_review


def test_specialist_pipeline_runs_bounded_roles_and_marks_real_execution():
    report = run_specialist_review(
        "Explain photosynthesis",
        "Photosynthesis occurs in chloroplasts.",
        [{"source_name": "Biology", "content": "Photosynthesis occurs in chloroplasts."}],
        {"counts": {"supported_by_cited_text": 1}},
        {"status": "checked"},
    )
    assert report["execution_mode"] == "deterministic_sequential_roles"
    assert report["independent_model_agents"] is False
    assert all(row["status"] in {"completed", "not_run"} for row in report["workstreams"])
    assert report["synthesis"]["status"] == "diagnostics_aggregated"


def test_specialist_pipeline_flags_missing_evidence_and_claim_review():
    report = run_specialist_review("Explain an unknown topic", "A claim is presented.")
    skeptic = next(row for row in report["workstreams"] if row["role"] == "skeptic")
    assert skeptic["status"] == "not_run"
    assert skeptic["result"]["requires_human_review"] is True
    assert report["synthesis"]["human_review_required"] is True


def test_entity_auditor_never_claims_identity_verification():
    report = run_specialist_review(
        "Who is Ada Lovelace?",
        "Ada Lovelace created an algorithm.",
        [{"source_name": "History", "content": "Ada Lovelace is discussed."}],
    )
    auditor = next(row for row in report["workstreams"] if row["role"] == "entity_auditor")
    assert auditor["result"]["candidate_count"] >= 1
    assert all(row["identity_verified"] is False for row in auditor["result"]["candidates"])
